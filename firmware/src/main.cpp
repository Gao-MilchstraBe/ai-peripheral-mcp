/**
 * AI 外设控机 MCP — ESP32-S3 固件主入口
 *
 * 协议与安全约束见docs/design-v0.1.md 第 1.2、3、4 节：
 * - UART0 115200 8N1，UTF-8 JSONL（单行 <= 512B，以 '\n' 结尾）
 * - 严格同步一问一答，执行完毕立即回执；运行期禁止向 UART0 打印非 JSONL 调试文本
 * - 使用 Arduino-ESP32 核心自带 USBHID（底层内置 TinyUSB），禁止单独引入外部 TinyUSB 库
 * - 防卡键固件两层兜底：
 *   1. 按下态软件看门狗（默认 10s 占位待上板标定，仅约束跨帧 mouse_down；
 *      仅对同按下姿态相关指令 move / 对应键 mouse_up / release_all 续期或撤防；
 *      若释放发送失败则保持启防并进入每 200ms 的 pending_release_retry 后台重试链）
 *   2. 硬件 TWDT + IWDT（TWDT 默认 5s 占位待上板标定，显式开启超时 panic 复位并订阅主任务
 *      及双核 Idle 任务；IWDT 在编译期断言开启且 panic 复位）
 */

#include <Arduino.h>
#include <USB.h>
#include <esp_idf_version.h>
#include <esp_task_wdt.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <sdkconfig.h>
#include <tusb.h>

#include "hid_abs_mouse.h"
#include "hid_keyboard.h"
#include "hold_watchdog.h"
#include "protocol_handler.h"

// 编译期强制校验 USB-OTG / UART0 隔离与 IWDT / Panic 复位策略，绝不暗中依赖框架默认值
#if !defined(ARDUINO_USB_MODE) || (ARDUINO_USB_MODE != 0)
#error "ARDUINO_USB_MODE must be 0 (USB-OTG / TinyUSB) so OTG exposes native USB HID"
#endif

#if !defined(ARDUINO_USB_CDC_ON_BOOT) || (ARDUINO_USB_CDC_ON_BOOT != 0)
#error "ARDUINO_USB_CDC_ON_BOOT must be 0 so Serial remains on hardware UART0"
#endif

#if !defined(CONFIG_ESP_INT_WDT) || (CONFIG_ESP_INT_WDT != 1)
#error "CONFIG_ESP_INT_WDT must be enabled in ESP-IDF SDK for interrupt/critical-section lockup protection"
#endif

#if !defined(CONFIG_ESP_SYSTEM_PANIC_PRINT_REBOOT) && !defined(CONFIG_ESP_SYSTEM_PANIC_SILENT_REBOOT)
#error "Panic handler must be configured to reboot on TWDT/IWDT timeout rather than halting"
#endif

#ifndef FW_VERSION
#define FW_VERSION "0.1.0"
#endif

namespace {

constexpr uint32_t kUartBaudRate = 115200;

// 占位值：5s，硬件到货后须结合 128 字符 type 实机总耗时（含 256 次 USB 报告发送与主机轮询）共同实测标定
constexpr uint32_t kTwdtTimeoutSeconds = 5;

ai_peripheral::HidKeyboard g_keyboard;
ai_peripheral::HidAbsMouse g_abs_mouse;
ai_peripheral::HoldWatchdog g_hold_watchdog(ai_peripheral::kMouseHoldWatchdogMs);
ai_peripheral::JsonlLineBuffer g_line_buffer;

bool hw_is_usb_mounted(void*) {
    return tud_mounted();
}

bool hw_is_usb_suspended(void*) {
    return tud_suspended();
}

bool hw_request_remote_wakeup(void*) {
    return tud_remote_wakeup();
}

uint64_t hw_uptime_ms(void*) {
    const int64_t us = esp_timer_get_time();
    return us > 0 ? static_cast<uint64_t>(us / 1000LL) : 0ULL;
}

uint32_t hw_now_ms(void*) {
    return millis();
}

ai_peripheral::SystemHooks g_system_hooks{
    &hw_is_usb_mounted,
    &hw_is_usb_suspended,
    &hw_request_remote_wakeup,
    &hw_uptime_ms,
    &hw_now_ms,
    FW_VERSION,
    nullptr,
};

ai_peripheral::CommandDispatcher g_dispatcher(
    g_abs_mouse,
    g_keyboard,
    g_hold_watchdog,
    g_system_hooks,
    ai_peripheral::kHidReleaseStuckResetMs);

void init_watchdogs() {
    // 显式重配/初始化 TWDT：开启 trigger_panic=true，监控双核 Idle 任务并订阅当前串口/HID 主任务。
    //
    // 关于 Arduino-ESP32 2.0.17 预编译内置 TinyUSB 任务 "usbd" 的覆盖说明与真实边界：
    // 1. 预编译核心的 usb_device_task("usbd") 仅循环调用 tud_task()，在无 USB 事件或未插线时会
    //    无限阻塞在 FreeRTOS 队列上，且未内置 esp_task_wdt_reset()；直接对其 esp_task_wdt_add()
    //    会导致每 5s 必然误触发 panic 无限重启。此外 2.0.17 预编译库未启用 CFG_TUD_SOF 回调。
    // 2. USBHID::SendReport() 具有 100ms 有限超时，不会令主循环永久阻塞；因此不能假定 "usbd"
    //    死锁会自动饿死主循环。本固件采用以下分层覆盖路径：
    //    a) 若 "usbd"（高优先级 configMAX_PRIORITIES-1）自旋卡死 CPU，会饿死同核 Idle 任务，
    //       由双核 Idle 订阅触发 TWDT panic 复位；
    //    b) 若 "usbd" 阻塞导致释放报告持续失败，且满足「USB 已挂载 && 未挂起(!tud_suspended())
    //       && 存在疑似按下态/pending_release_retry」持续满 kHidReleaseStuckResetMs（占位 5s，
    //       待上板标定；停喂判定跟 200ms 重试节拍走，最多晚约 199ms），
    //       CommandDispatcher::should_feed_twdt() 转为 false，主循环停喂 TWDT
    //       作为最后手段触发硬件复位重枚举；倒计时期间仍继续重试释放，一旦成功、拔线或进入
    //       suspend 即立刻恢复喂狗（非单向闩锁）；
    //    c) 明确边界：若 mouse_down 成功后协议栈才卡死且期间无新指令，失败计时不会立即起步，
    //       而是先等软件看门狗（占位 10s）到期触发首次释放失败，再经 kHidReleaseStuckResetMs
    //       （占位 5s）才停喂 TWDT（占位 5s）；
    //    d) 若中断/临界区长时间关中断卡死，由编译期已断言开启的双核 IWDT 触发复位。
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    esp_task_wdt_config_t twdt_cfg{};
    twdt_cfg.timeout_ms = kTwdtTimeoutSeconds * 1000U;
    twdt_cfg.idle_core_mask = (1U << portNUM_PROCESSORS) - 1U;
    twdt_cfg.trigger_panic = true;

    const esp_err_t reconfig_err = esp_task_wdt_reconfigure(&twdt_cfg);
    if (reconfig_err == ESP_ERR_INVALID_STATE) {
        (void)esp_task_wdt_init(&twdt_cfg);
    }
#else
    // ESP-IDF 4.x: esp_task_wdt_init 在已初始化时直接重配超时与 panic=true
    (void)esp_task_wdt_init(kTwdtTimeoutSeconds, true);
    for (BaseType_t core = 0; core < portNUM_PROCESSORS; ++core) {
        TaskHandle_t idle_handle = xTaskGetIdleTaskHandleForCPU(core);
        if (idle_handle != nullptr && esp_task_wdt_status(idle_handle) == ESP_ERR_NOT_FOUND) {
            (void)esp_task_wdt_add(idle_handle);
        }
    }
#endif

    if (esp_task_wdt_status(nullptr) == ESP_ERR_NOT_FOUND) {
        (void)esp_task_wdt_add(nullptr);
    }
}

void init_usb_hid() {
    // 使用 Arduino-ESP32 核心自带 USBHID 注册键盘与绝对坐标鼠标，再启动原生 USB OTG 栈
    (void)g_keyboard.begin();
    (void)g_abs_mouse.begin();
    USB.begin();
}

void feed_twdt() {
    // 仅在主循环正常前进路径上喂狗，绝不放入可能死锁的阻塞 HID 调用内部
    (void)esp_task_wdt_reset();
}

void write_serial_response(const char* resp, size_t len) {
    if (resp == nullptr || len == 0) {
        return;
    }
    Serial.write(reinterpret_cast<const uint8_t*>(resp), len);
    Serial.flush();
}

}  // namespace

void setup() {
    // UART0 115200 8N1 控制通道（ARDUINO_USB_CDC_ON_BOOT=0 保证不走 USB CDC）
    Serial.begin(kUartBaudRate);
    init_watchdogs();
    init_usb_hid();
}

void loop() {
    if (g_dispatcher.should_feed_twdt()) {
        feed_twdt();
    }
    (void)g_dispatcher.tick(millis());

    bool processed_any = false;
    while (Serial.available() > 0) {
        processed_any = true;
        const int raw = Serial.read();
        if (raw < 0) {
            break;
        }

        const auto state = g_line_buffer.feed_byte(static_cast<uint8_t>(raw));
        if (state == ai_peripheral::JsonlLineBuffer::FeedResult::kNeedMore) {
            continue;
        }

        char response_buf[ai_peripheral::kMaxJsonLineBytes + 1] = {};
        size_t response_len = 0;

        if (state == ai_peripheral::JsonlLineBuffer::FeedResult::kLineOverflow) {
            response_len = g_dispatcher.format_framing_error(
                "JSONL line exceeds 512 byte limit",
                response_buf,
                sizeof(response_buf));
        } else if (state == ai_peripheral::JsonlLineBuffer::FeedResult::kLineMalformed) {
            response_len = g_dispatcher.format_framing_error(
                "Malformed JSONL framing (embedded CR or NUL)",
                response_buf,
                sizeof(response_buf));
        } else {
            response_len = g_dispatcher.handle_line(
                g_line_buffer.line_data(),
                g_line_buffer.line_length(),
                response_buf,
                sizeof(response_buf));
        }

        write_serial_response(response_buf, response_len);
        // 每处理完一条完整指令即回到 loop() 顶部推进看门狗与喂狗判定
        break;
    }

    if (!processed_any) {
        // 让出 1ms 给同核 Idle 任务，避免误触发 Idle TWDT，同时保持极低串口延迟
        vTaskDelay(pdMS_TO_TICKS(1));
    }
}
