#include "hid_keyboard.h"

#include <cstring>

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
#include <Arduino.h>
#endif

namespace ai_peripheral {

namespace {

// 标准 6KRO USB HID 键盘报告描述符（含 Report ID，兼容 Windows / macOS / Linux）
constexpr uint8_t kKeyboardDescriptor[] = {
    0x05, 0x01,                    // Usage Page (Generic Desktop)
    0x09, 0x06,                    // Usage (Keyboard)
    0xA1, 0x01,                    // Collection (Application)
    0x85, kHidKeyboardReportId,    //   Report ID
    // Modifier byte (8 bits)
    0x05, 0x07,                    //   Usage Page (Keyboard/Keypad)
    0x19, 0xE0,                    //   Usage Minimum (Left Control)
    0x29, 0xE7,                    //   Usage Maximum (Right GUI)
    0x15, 0x00,                    //   Logical Minimum (0)
    0x25, 0x01,                    //   Logical Maximum (1)
    0x75, 0x01,                    //   Report Size (1)
    0x95, 0x08,                    //   Report Count (8)
    0x81, 0x02,                    //   Input (Data, Var, Abs)
    // Reserved byte
    0x95, 0x01,                    //   Report Count (1)
    0x75, 0x08,                    //   Report Size (8)
    0x81, 0x01,                    //   Input (Const, Array, Abs)
    // LED output report (5 LEDs + 3 padding bits)
    0x95, 0x05,                    //   Report Count (5)
    0x75, 0x01,                    //   Report Size (1)
    0x05, 0x08,                    //   Usage Page (LEDs)
    0x19, 0x01,                    //   Usage Minimum (Num Lock)
    0x29, 0x05,                    //   Usage Maximum (Kana)
    0x91, 0x02,                    //   Output (Data, Var, Abs)
    0x95, 0x01,                    //   Report Count (1)
    0x75, 0x03,                    //   Report Size (3)
    0x91, 0x01,                    //   Output (Const, Array, Abs)
    // Key arrays (6 bytes)
    0x95, 0x06,                    //   Report Count (6)
    0x75, 0x08,                    //   Report Size (8)
    0x15, 0x00,                    //   Logical Minimum (0)
    0x26, 0xE7, 0x00,              //   Logical Maximum (231)
    0x05, 0x07,                    //   Usage Page (Keyboard/Keypad)
    0x19, 0x00,                    //   Usage Minimum (0)
    0x29, 0xE7,                    //   Usage Maximum (231)
    0x81, 0x00,                    //   Input (Data, Array, Abs)
    0xC0                           // End Collection
};

constexpr uint32_t kHidSendTimeoutMs = 100;

}  // namespace

HidKeyboard::HidKeyboard() {
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    if (!registered_) {
        registered_ = true;
        hid_.addDevice(this, sizeof(kKeyboardDescriptor));
    }
#endif
}

HidKeyboard::HidKeyboard(ReportSenderFn sender, DelayFn delay_fn, void* ctx)
    : sender_(sender), delay_fn_(delay_fn), hook_ctx_(ctx) {}

const uint8_t* HidKeyboard::report_descriptor() {
    return kKeyboardDescriptor;
}

size_t HidKeyboard::report_descriptor_size() {
    return sizeof(kKeyboardDescriptor);
}

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
uint16_t HidKeyboard::_onGetDescriptor(uint8_t* buffer) {
    std::memcpy(buffer, kKeyboardDescriptor, sizeof(kKeyboardDescriptor));
    return sizeof(kKeyboardDescriptor);
}
#endif

bool HidKeyboard::begin() {
#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    hid_.begin();
    return true;
#else
    return sender_ != nullptr;
#endif
}

bool HidKeyboard::type_ascii(const char* text, size_t len) {
    last_release_recovery_failed_ = false;
    if (!is_valid_type_text(text, len)) {
        return false;
    }

    const HidKeyboardReport empty{};
    for (size_t i = 0; i < len; ++i) {
        const AsciiKeyStroke stroke = lookup_printable_ascii(text[i]);
        if (!stroke.valid) {
            (void)release_all();
            return false;
        }

        HidKeyboardReport press{};
        press.modifiers = stroke.needs_shift ? kModLeftShift : 0;
        press.keys[0] = stroke.keycode;

        if (!send_report(press)) {
            (void)release_all();
            return false;
        }
        wait_ms(kTypeKeyHoldMs);

        if (!send_report(empty)) {
            (void)release_all();
            return false;
        }
        wait_ms(kTypeInterCharGapMs);
    }
    return true;
}

bool HidKeyboard::hotkey(const KeySpec* specs, size_t count) {
    last_release_recovery_failed_ = false;
    if (specs == nullptr || count == 0 || count > kMaxHotkeyKeys) {
        return false;
    }

    HidKeyboardReport press{};
    size_t key_count = 0;

    for (size_t i = 0; i < count; ++i) {
        if (!specs[i].valid) {
            return false;
        }
        if (specs[i].is_modifier) {
            press.modifiers = static_cast<uint8_t>(press.modifiers | specs[i].code);
            continue;
        }
        bool duplicate = false;
        for (size_t j = 0; j < key_count; ++j) {
            if (press.keys[j] == specs[i].code) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate && key_count < kMaxHotkeyKeys) {
            press.keys[key_count++] = specs[i].code;
        }
    }

    const HidKeyboardReport empty{};
    if (!send_report(press)) {
        (void)release_all();
        return false;
    }
    wait_ms(kHotkeyHoldMs);

    if (!send_report(empty)) {
        (void)release_all();
        return false;
    }
    wait_ms(kHotkeyReleaseGapMs);
    return true;
}

bool HidKeyboard::release_all() {
    const HidKeyboardReport empty{};
    if (!send_report(empty)) {
        last_release_recovery_failed_ = true;
        return false;
    }
    last_release_recovery_failed_ = false;
    return true;
}

bool HidKeyboard::send_report(const HidKeyboardReport& report) {
    if (sender_ != nullptr) {
        return sender_(report, hook_ctx_);
    }

#if defined(ARDUINO) && !defined(AI_PERIPHERAL_HOST_TEST)
    if (!hid_.ready()) {
        return false;
    }
    return hid_.SendReport(kHidKeyboardReportId, &report, sizeof(report), kHidSendTimeoutMs);
#else
    return false;
#endif
}

void HidKeyboard::wait_ms(uint32_t ms) const {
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
