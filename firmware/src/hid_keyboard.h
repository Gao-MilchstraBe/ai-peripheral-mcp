#pragma once

#include <cstddef>
#include <cstdint>

#include "keymap.h"

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
#include "USBHID.h"
#endif

namespace ai_peripheral {

// Report ID：与 Arduino-ESP32 内置 USBHID 保持一致（Keyboard=1, Mouse=2）
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
constexpr uint8_t kHidKeyboardReportId = HID_REPORT_ID_KEYBOARD;
#else
constexpr uint8_t kHidKeyboardReportId = 0x01;
#endif

// 脉冲按键时长（毫秒，占位值，须上板结合实际 USB HID 发送耗时与 TWDT 共同实测标定）：
// 仅软件延时部分 128 字符 * (8 + 8)ms = 2048ms，不含 256 次 USB 报告发送与主机轮询开销。
constexpr uint32_t kTypeKeyHoldMs = 8;
constexpr uint32_t kTypeInterCharGapMs = 8;
constexpr uint32_t kHotkeyHoldMs = 25;
constexpr uint32_t kHotkeyReleaseGapMs = 10;

// 标准 8 字节 USB HID Boot Keyboard 报告载荷（不含 Report ID）
struct __attribute__((packed)) HidKeyboardReport {
    uint8_t modifiers;
    uint8_t reserved;
    uint8_t keys[6];
};

static_assert(sizeof(HidKeyboardReport) == 8, "HidKeyboardReport must be 8 bytes");

/**
 * 基于 Arduino-ESP32 核心自带 USBHID 的免驱键盘设备。
 *
 * 相较 Arduino 自带 USBHIDKeyboard::sendReport(void)，本模块直接通过
 * USBHID::SendReport 返回布尔状态，以便在 USB 断连或发送超时时向串口返回明确错误并补发释放；
 * 若二次补发释放仍失败，置位 last_release_recovery_failed() 交由上层持续重试与存活升级兜底。
 */
class HidKeyboard
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    : public USBHIDDevice
#endif
{
public:
    using ReportSenderFn = bool (*)(const HidKeyboardReport& report, void* ctx);
    using DelayFn = void (*)(uint32_t ms, void* ctx);

    HidKeyboard();
    HidKeyboard(ReportSenderFn sender, DelayFn delay_fn, void* ctx);

    bool begin();

    // 逐字输入可打印 ASCII 文本（1..128 字符）；中途失败立即尽最大努力 release_all
    bool type_ascii(const char* text, size_t len);

    // 组合键/单键短脉宽触发（1..6 键同时按下后全部释放）；中途失败立即尽最大努力 release_all
    bool hotkey(const KeySpec* specs, size_t count);

    // 释放所有键盘修饰键与普通按键
    bool release_all();

    // 仅用于 USB 物理未挂载/断连时清理本地恢复失败标志
    void reset_local_state() { last_release_recovery_failed_ = false; }

    bool last_release_recovery_failed() const { return last_release_recovery_failed_; }

    static const uint8_t* report_descriptor();
    static size_t report_descriptor_size();

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    uint16_t _onGetDescriptor(uint8_t* buffer) override;
#endif

private:
    bool send_report(const HidKeyboardReport& report);
    void wait_ms(uint32_t ms) const;

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    USBHID hid_;
    bool registered_ = false;
#endif

    ReportSenderFn sender_ = nullptr;
    DelayFn delay_fn_ = nullptr;
    void* hook_ctx_ = nullptr;
    bool last_release_recovery_failed_ = false;
};

}  // namespace ai_peripheral
