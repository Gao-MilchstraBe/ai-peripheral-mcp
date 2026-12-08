#pragma once

#include <cstddef>
#include <cstdint>

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
#include "USBHID.h"
#endif

namespace ai_peripheral {

// 绝对坐标范围：0..32767（详见docs/design-v0.1.md 第 2 节）
constexpr uint16_t kHidAbsCoordMax = 32767;

// 鼠标按键位掩码
constexpr uint8_t kMouseBtnLeft = 0x01;
constexpr uint8_t kMouseBtnRight = 0x02;
constexpr uint8_t kMouseBtnMiddle = 0x04;
constexpr uint8_t kMouseBtnAllMask = kMouseBtnLeft | kMouseBtnRight | kMouseBtnMiddle;

// Report ID：与 Arduino-ESP32 内置 USBHID 保持一致（Keyboard=1, Mouse=2）
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
constexpr uint8_t kHidAbsMouseReportId = HID_REPORT_ID_MOUSE;
#else
constexpr uint8_t kHidAbsMouseReportId = 0x02;
#endif

// 单击/双击短脉宽与双击间隔（毫秒，占位值，上板可按目标机响应复核）
constexpr uint32_t kMouseMoveSettleMs = 5;
constexpr uint32_t kMouseClickHoldMs = 15;
constexpr uint32_t kMouseDoubleClickGapMs = 50;

// USB HID 绝对坐标鼠标报告载荷（不含 Report ID，严格 6 字节小端打包）
struct __attribute__((packed)) HidAbsMouseReport {
    uint8_t buttons;  // bit0=left, bit1=right, bit2=middle
    uint16_t x;       // 0..32767 绝对 X
    uint16_t y;       // 0..32767 绝对 Y
    int8_t wheel;     // -127..127 相对垂直滚轮（正上负下）
};

static_assert(sizeof(HidAbsMouseReport) == 6, "HidAbsMouseReport must be 6 bytes");

/**
 * 基于 Arduino-ESP32 核心自带 USBHID 的绝对坐标鼠标（USB Tablet / Absolute Pointer 描述符）。
 * 底层走核心内置 TinyUSB，不引入外部 TinyUSB 库。
 */
class HidAbsMouse
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    : public USBHIDDevice
#endif
{
public:
    using ReportSenderFn = bool (*)(const HidAbsMouseReport& report, void* ctx);
    using DelayFn = void (*)(uint32_t ms, void* ctx);

    HidAbsMouse();
    HidAbsMouse(ReportSenderFn sender, DelayFn delay_fn, void* ctx);

    bool begin();

    // 绝对移动，坐标范围 0..32767
    bool move(uint16_t x, uint16_t y);

    // 移动并执行单击/双击（固件本地完成短脉宽按下并立即抬起；
    // 按下或抬起失败时立即补发一次释放，若补发仍失败则保守保留可能按下态并置位 last_release_recovery_failed）
    bool click(uint16_t x, uint16_t y, uint8_t button_mask, uint8_t clicks = 1);

    // 跨帧持续按下态操作（配合主循环软件看门狗约束；
    // 发送失败时先补发一次恢复原态释放，若补发仍失败则保守保留可能按下态）
    bool mouse_down(uint8_t button_mask);
    bool mouse_up(uint8_t button_mask);

    // 滚轮滚动：delta 范围 -127..127（正数向上，负数向下）
    bool scroll(int8_t delta);

    // 释放全部鼠标按键（防卡键兜底；仅当报告发送成功时才清零本地按下态，发送失败保守保留）
    bool release_all();

    // 仅清理本地按下态，不发送 USB 报告（仅用于 USB 物理未挂载/断连时的状态收敛）
    void reset_local_state() {
        buttons_state_ = 0;
        last_release_recovery_failed_ = false;
    }

    bool has_pressed_buttons() const { return buttons_state_ != 0; }
    uint8_t buttons_state() const { return buttons_state_; }
    bool last_release_recovery_failed() const { return last_release_recovery_failed_; }
    uint16_t last_x() const { return last_x_; }
    uint16_t last_y() const { return last_y_; }

    static const uint8_t* report_descriptor();
    static size_t report_descriptor_size();

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    uint16_t _onGetDescriptor(uint8_t* buffer) override;
#endif

private:
    bool send_report(int8_t wheel = 0);
    void wait_ms(uint32_t ms) const;

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    USBHID hid_;
    bool registered_ = false;
#endif

    ReportSenderFn sender_ = nullptr;
    DelayFn delay_fn_ = nullptr;
    void* hook_ctx_ = nullptr;

    uint8_t buttons_state_ = 0;
    bool last_release_recovery_failed_ = false;
    uint16_t last_x_ = 0;
    uint16_t last_y_ = 0;
};

}  // namespace ai_peripheral
