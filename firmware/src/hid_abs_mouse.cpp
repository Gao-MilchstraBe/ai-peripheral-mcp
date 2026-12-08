#include "hid_abs_mouse.h"

#include <cstring>

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
#include <Arduino.h>
#endif

namespace ai_peripheral {

namespace {

// 跨平台免驱（Windows / macOS / Linux）USB HID 绝对坐标鼠标报告描述符：
// - Report ID = kHidAbsMouseReportId
// - 3 个鼠标按键（左/右/中）+ 5 位填充 = 1 字节
// - 绝对 X/Y（Logical/Physical 0..32767，16 位无符号）= 4 字节
// - 相对垂直滚轮（Logical -127..127，8 位有符号）= 1 字节
constexpr uint8_t kAbsMouseDescriptor[] = {
    0x05, 0x01,                   // Usage Page (Generic Desktop)
    0x09, 0x02,                   // Usage (Mouse)
    0xA1, 0x01,                   // Collection (Application)
    0x85, kHidAbsMouseReportId,   //   Report ID
    0x09, 0x01,                   //   Usage (Pointer)
    0xA1, 0x00,                   //   Collection (Physical)
    // Buttons: 3 bits + 5 bits padding
    0x05, 0x09,                   //     Usage Page (Button)
    0x19, 0x01,                   //     Usage Minimum (Button 1)
    0x29, 0x03,                   //     Usage Maximum (Button 3)
    0x15, 0x00,                   //     Logical Minimum (0)
    0x25, 0x01,                   //     Logical Maximum (1)
    0x95, 0x03,                   //     Report Count (3)
    0x75, 0x01,                   //     Report Size (1)
    0x81, 0x02,                   //     Input (Data, Var, Abs)
    0x95, 0x01,                   //     Report Count (1)
    0x75, 0x05,                   //     Report Size (5)
    0x81, 0x03,                   //     Input (Const, Var, Abs)
    // Absolute X, Y: 0..32767
    0x05, 0x01,                   //     Usage Page (Generic Desktop)
    0x09, 0x30,                   //     Usage (X)
    0x09, 0x31,                   //     Usage (Y)
    0x15, 0x00,                   //     Logical Minimum (0)
    0x26, 0xFF, 0x7F,             //     Logical Maximum (32767)
    0x35, 0x00,                   //     Physical Minimum (0)
    0x46, 0xFF, 0x7F,             //     Physical Maximum (32767)
    0x75, 0x10,                   //     Report Size (16)
    0x95, 0x02,                   //     Report Count (2)
    0x81, 0x02,                   //     Input (Data, Var, Abs)
    // Relative vertical Wheel: -127..127
    0x09, 0x38,                   //     Usage (Wheel)
    0x15, 0x81,                   //     Logical Minimum (-127)
    0x25, 0x7F,                   //     Logical Maximum (127)
    0x35, 0x00,                   //     Physical Minimum (0)
    0x45, 0x00,                   //     Physical Maximum (0)
    0x75, 0x08,                   //     Report Size (8)
    0x95, 0x01,                   //     Report Count (1)
    0x81, 0x06,                   //     Input (Data, Var, Rel)
    0xC0,                         //   End Collection (Physical)
    0xC0                          // End Collection (Application)
};

constexpr uint32_t kHidSendTimeoutMs = 100;

uint16_t clamp_coord(uint16_t value) {
    return value > kHidAbsCoordMax ? kHidAbsCoordMax : value;
}

}  // namespace

HidAbsMouse::HidAbsMouse() {
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    if (!registered_) {
        registered_ = true;
        hid_.addDevice(this, sizeof(kAbsMouseDescriptor));
    }
#endif
}

HidAbsMouse::HidAbsMouse(ReportSenderFn sender, DelayFn delay_fn, void* ctx)
    : sender_(sender), delay_fn_(delay_fn), hook_ctx_(ctx) {}

const uint8_t* HidAbsMouse::report_descriptor() {
    return kAbsMouseDescriptor;
}

size_t HidAbsMouse::report_descriptor_size() {
    return sizeof(kAbsMouseDescriptor);
}

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
uint16_t HidAbsMouse::_onGetDescriptor(uint8_t* buffer) {
    std::memcpy(buffer, kAbsMouseDescriptor, sizeof(kAbsMouseDescriptor));
    return sizeof(kAbsMouseDescriptor);
}
#endif

bool HidAbsMouse::begin() {
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    hid_.begin();
    return true;
#else
    return sender_ != nullptr;
#endif
}

bool HidAbsMouse::move(uint16_t x, uint16_t y) {
    last_release_recovery_failed_ = false;
    const uint16_t prev_x = last_x_;
    const uint16_t prev_y = last_y_;
    last_x_ = clamp_coord(x);
    last_y_ = clamp_coord(y);
    if (!send_report(0)) {
        last_x_ = prev_x;
        last_y_ = prev_y;
        return false;
    }
    return true;
}

bool HidAbsMouse::click(uint16_t x, uint16_t y, uint8_t button_mask, uint8_t clicks) {
    last_release_recovery_failed_ = false;
    const uint8_t masked_btn = static_cast<uint8_t>(button_mask & kMouseBtnAllMask);
    if (masked_btn == 0 || (clicks != 1 && clicks != 2)) {
        return false;
    }

    const uint16_t prev_x = last_x_;
    const uint16_t prev_y = last_y_;
    last_x_ = clamp_coord(x);
    last_y_ = clamp_coord(y);

    // 先移动到目标绝对坐标（尚未按下本次点击键，失败时不制造新按下态）
    if (!send_report(0)) {
        last_x_ = prev_x;
        last_y_ = prev_y;
        return false;
    }
    wait_ms(kMouseMoveSettleMs);

    const uint8_t other_buttons = static_cast<uint8_t>(buttons_state_ & ~masked_btn);
    const uint8_t pressed_buttons = static_cast<uint8_t>(other_buttons | masked_btn);

    for (uint8_t i = 0; i < clicks; ++i) {
        buttons_state_ = pressed_buttons;
        if (!send_report(0)) {
            // SendReport 返回 false 不保证报告未入队，立即补发一次释放；
            // 若补发仍失败，保守保留 pressed_buttons 供软件看门狗与后台重试兜底。
            buttons_state_ = other_buttons;
            if (!send_report(0)) {
                buttons_state_ = pressed_buttons;
                last_release_recovery_failed_ = true;
            }
            return false;
        }
        wait_ms(kMouseClickHoldMs);

        buttons_state_ = other_buttons;
        if (!send_report(0)) {
            // 按下已成功而抬起失败：立即再补发一次释放；
            // 若补发仍失败，保守保留 pressed_buttons，绝不乐观清零。
            if (!send_report(0)) {
                buttons_state_ = pressed_buttons;
                last_release_recovery_failed_ = true;
            }
            return false;
        }

        if (i + 1 < clicks) {
            wait_ms(kMouseDoubleClickGapMs);
        }
    }
    return true;
}

bool HidAbsMouse::mouse_down(uint8_t button_mask) {
    last_release_recovery_failed_ = false;
    const uint8_t masked_btn = static_cast<uint8_t>(button_mask & kMouseBtnAllMask);
    if (masked_btn == 0) {
        return false;
    }
    const uint8_t prev = buttons_state_;
    const uint8_t pressed = static_cast<uint8_t>(prev | masked_btn);
    buttons_state_ = pressed;
    if (!send_report(0)) {
        // SendReport 超时/失败时，目标机可能已收到按下报告：先立即尝试补发一次恢复 prev 的释放；
        // 若补发仍失败，保守保留 pressed 态，由看门狗与后台重试继续兜底。
        buttons_state_ = prev;
        if (!send_report(0)) {
            buttons_state_ = pressed;
            last_release_recovery_failed_ = true;
        }
        return false;
    }
    return true;
}

bool HidAbsMouse::mouse_up(uint8_t button_mask) {
    last_release_recovery_failed_ = false;
    const uint8_t masked_btn = static_cast<uint8_t>(button_mask & kMouseBtnAllMask);
    if (masked_btn == 0) {
        return false;
    }
    const uint8_t prev = buttons_state_;
    buttons_state_ = static_cast<uint8_t>(prev & ~masked_btn);
    if (!send_report(0)) {
        // 抬起失败时立即再补发一次；若二次也失败，保守恢复 prev 按下态。
        if (!send_report(0)) {
            buttons_state_ = prev;
            last_release_recovery_failed_ = true;
        }
        return false;
    }
    return true;
}

bool HidAbsMouse::scroll(int8_t delta) {
    last_release_recovery_failed_ = false;
    // 滚轮合法范围 -127..127（int8_t 最小值为 -128，需显式拒绝）
    if (delta == static_cast<int8_t>(-128)) {
        return false;
    }
    return send_report(delta);
}

bool HidAbsMouse::release_all() {
    const uint8_t prev = buttons_state_;
    buttons_state_ = 0;
    if (!send_report(0)) {
        // 发送失败时不乐观清空本地按下态，以便上层继续重试与看门狗兜底
        buttons_state_ = prev;
        last_release_recovery_failed_ = true;
        return false;
    }
    last_release_recovery_failed_ = false;
    return true;
}

bool HidAbsMouse::send_report(int8_t wheel) {
    HidAbsMouseReport report{};
    report.buttons = buttons_state_;
    report.x = last_x_;
    report.y = last_y_;
    report.wheel = wheel;

    if (sender_ != nullptr) {
        return sender_(report, hook_ctx_);
    }

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    if (!hid_.ready()) {
        return false;
    }
    return hid_.SendReport(kHidAbsMouseReportId, &report, sizeof(report), kHidSendTimeoutMs);
#else
    return false;
#endif
}

void HidAbsMouse::wait_ms(uint32_t ms) const {
    if (ms == 0) {
        return;
    }
    if (delay_fn_ != nullptr) {
        delay_fn_(ms, hook_ctx_);
        return;
    }
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    delay(ms);
#endif
}

}  // namespace ai_peripheral
