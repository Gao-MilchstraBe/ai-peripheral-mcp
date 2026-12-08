#include "protocol_handler.h"

#include <ArduinoJson.h>

#include <cstring>

#include "keymap.h"

namespace ai_peripheral {

namespace {

constexpr const char* kErrInvalidJson = "INVALID_JSON";
constexpr const char* kErrUnknownCmd = "UNKNOWN_CMD";
constexpr const char* kErrInvalidArg = "INVALID_ARG";
constexpr const char* kErrUsbNotMounted = "USB_NOT_MOUNTED";

struct SpanReader {
    const char* data;
    size_t size;
    size_t pos;

    int read() {
        return pos < size ? static_cast<unsigned char>(data[pos++]) : -1;
    }

    size_t readBytes(char* buf, size_t n) {
        const size_t avail = size - pos;
        const size_t take = n < avail ? n : avail;
        if (take > 0) {
            std::memcpy(buf, data + pos, take);
            pos += take;
        }
        return take;
    }
};

bool is_json_whitespace_only(const char* data, size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
        const char c = data[i];
        if (c != ' ' && c != '\t') {
            return false;
        }
    }
    return true;
}

bool read_strict_int64(JsonVariantConst v, int64_t& out) {
    if (v.isNull() || v.is<bool>() || v.is<const char*>() ||
        v.is<JsonArrayConst>() || v.is<JsonObjectConst>()) {
        return false;
    }
    if (v.is<int64_t>()) {
        out = v.as<int64_t>();
        return true;
    }
    return false;
}

bool read_strict_string(JsonVariantConst v, JsonString& out) {
    if (!v.is<const char*>()) {
        return false;
    }
    out = v.as<JsonString>();
    return out.c_str() != nullptr;
}

bool string_has_no_embedded_nul(const JsonString& s) {
    return s.c_str() != nullptr && std::strlen(s.c_str()) == s.size();
}

bool parse_mouse_button(const JsonString& btn, uint8_t& out_mask) {
    if (!string_has_no_embedded_nul(btn)) {
        return false;
    }
    if (std::strcmp(btn.c_str(), "left") == 0) {
        out_mask = kMouseBtnLeft;
        return true;
    }
    if (std::strcmp(btn.c_str(), "right") == 0) {
        out_mask = kMouseBtnRight;
        return true;
    }
    if (std::strcmp(btn.c_str(), "middle") == 0) {
        out_mask = kMouseBtnMiddle;
        return true;
    }
    return false;
}

bool is_valid_coord(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(kHidAbsCoordMax);
}

bool object_has_only_allowed_keys(
    JsonObjectConst obj,
    const char* const* allowed,
    size_t allowed_count) {
    for (JsonPairConst kv : obj) {
        const char* key = kv.key().c_str();
        bool matched = false;
        for (size_t i = 0; i < allowed_count; ++i) {
            if (std::strcmp(key, allowed[i]) == 0) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            return false;
        }
    }
    return true;
}

size_t serialize_jsonl_doc(const JsonDocument& doc, char* out_buf, size_t out_cap) {
    if (out_buf == nullptr || out_cap < 2) {
        return 0;
    }
    // 预留末尾 '\n' 与 '\0'
    const size_t max_json = out_cap - 2;
    const size_t written = serializeJson(doc, out_buf, max_json + 1);
    if (written == 0 || written > max_json) {
        out_buf[0] = '\0';
        return 0;
    }
    out_buf[written] = '\n';
    out_buf[written + 1] = '\0';
    return written + 1;
}

}  // namespace

CommandDispatcher::CommandDispatcher(
    HidAbsMouse& mouse,
    HidKeyboard& keyboard,
    HoldWatchdog& hold_watchdog,
    const SystemHooks& hooks,
    uint32_t hid_stuck_reset_ms)
    : mouse_(mouse),
      keyboard_(keyboard),
      hold_watchdog_(hold_watchdog),
      hooks_(hooks),
      hid_stuck_reset_ms_(hid_stuck_reset_ms == 0 ? kHidReleaseStuckResetMs : hid_stuck_reset_ms) {
    prev_usb_mounted_ = is_usb_mounted();
    prev_usb_suspended_ = is_usb_suspended();
}

bool CommandDispatcher::is_usb_mounted() const {
    return hooks_.is_usb_mounted != nullptr && hooks_.is_usb_mounted(hooks_.ctx);
}

bool CommandDispatcher::is_usb_suspended() const {
    return hooks_.is_usb_suspended != nullptr && hooks_.is_usb_suspended(hooks_.ctx);
}

bool CommandDispatcher::request_remote_wakeup() const {
    return hooks_.request_remote_wakeup != nullptr && hooks_.request_remote_wakeup(hooks_.ctx);
}

uint64_t CommandDispatcher::uptime_ms() const {
    return hooks_.uptime_ms != nullptr ? hooks_.uptime_ms(hooks_.ctx) : 0;
}

uint32_t CommandDispatcher::now_ms() const {
    return hooks_.now_ms != nullptr ? hooks_.now_ms(hooks_.ctx) : 0;
}

void CommandDispatcher::clear_recovery_and_stuck_state() {
    pending_release_retry_ = false;
    last_release_retry_ms_ = 0;
    release_stuck_timer_active_ = false;
    release_stuck_since_ms_ = 0;
    consecutive_release_failures_ = 0;
    twdt_feed_inhibited_ = false;
    remote_wakeup_attempted_in_suspend_ = false;
}

void CommandDispatcher::note_release_failure(uint32_t current_ms) {
    pending_release_retry_ = true;
    last_release_retry_ms_ = current_ms;

    // USB 处于挂起态（如目标机休眠）时：仅保持后台重试与单次 remote wakeup，
    // 绝不累加卡死计时，更不得升级成停喂 TWDT 复位。
    if (is_usb_suspended()) {
        release_stuck_timer_active_ = false;
        consecutive_release_failures_ = 0;
        twdt_feed_inhibited_ = false;
        if (!remote_wakeup_attempted_in_suspend_) {
            (void)request_remote_wakeup();
            remote_wakeup_attempted_in_suspend_ = true;
        }
        return;
    }

    if (!release_stuck_timer_active_) {
        release_stuck_timer_active_ = true;
        release_stuck_since_ms_ = current_ms;
        consecutive_release_failures_ = 1;
    } else {
        ++consecutive_release_failures_;
    }

    const uint32_t stuck_elapsed = static_cast<uint32_t>(current_ms - release_stuck_since_ms_);
    if (stuck_elapsed >= hid_stuck_reset_ms_ &&
        consecutive_release_failures_ >= kHidReleaseStuckMinFailures) {
        twdt_feed_inhibited_ = true;
    }
}

bool CommandDispatcher::attempt_release_all(uint32_t current_ms) {
    if (!is_usb_mounted()) {
        mouse_.reset_local_state();
        keyboard_.reset_local_state();
        hold_watchdog_.disarm();
        clear_recovery_and_stuck_state();
        return true;
    }

    if (is_usb_suspended() && !remote_wakeup_attempted_in_suspend_) {
        (void)request_remote_wakeup();
        remote_wakeup_attempted_in_suspend_ = true;
    }

    const bool kbd_ok = keyboard_.release_all();
    const bool mouse_ok = mouse_.release_all();
    if (kbd_ok && mouse_ok) {
        hold_watchdog_.disarm();
        clear_recovery_and_stuck_state();
        return true;
    }

    // 任一释放报告失败：绝不撤防软件看门狗，也不乐观清空按下态；
    // 进入/维持 pending_release_retry，并由存活判据决定是否停喂 TWDT。
    note_release_failure(current_ms);
    return false;
}

bool CommandDispatcher::tick(uint32_t current_ms) {
    const bool mounted = is_usb_mounted();
    if (!mounted) {
        if (prev_usb_mounted_ ||
            mouse_.has_pressed_buttons() ||
            pending_release_retry_ ||
            twdt_feed_inhibited_) {
            // USB 未挂载时立即清理固件本地按下态、撤防看门狗并恢复 TWDT 喂狗；
            // 注意：该清理仅收敛固件本地状态，不保证目标机已释放按键或拖拽捕获（Windows 物理拔插 OTG 反例见设计 4.1 与 8.7）
            mouse_.reset_local_state();
            keyboard_.reset_local_state();
            hold_watchdog_.disarm();
            clear_recovery_and_stuck_state();
        }
        prev_usb_mounted_ = false;
        prev_usb_suspended_ = false;
        return false;
    }
    prev_usb_mounted_ = true;

    const bool suspended = is_usb_suspended();
    if (suspended) {
        // 目标机休眠/挂起期间不计入卡死超时，若此前已停喂 TWDT 也立刻恢复，避免反复误重启
        release_stuck_timer_active_ = false;
        consecutive_release_failures_ = 0;
        twdt_feed_inhibited_ = false;
    } else if (prev_usb_suspended_ && !suspended) {
        // 退出挂起态后允许下一次挂起周期重新尝试单次 remote wakeup
        remote_wakeup_attempted_in_suspend_ = false;
    }
    prev_usb_suspended_ = suspended;

    // 后台释放重试（即使已进入 TWDT 停喂倒计时，仍继续尝试释放；成功即立即恢复喂狗）
    if (pending_release_retry_) {
        if (static_cast<uint32_t>(current_ms - last_release_retry_ms_) >= kReleaseRetryIntervalMs) {
            (void)attempt_release_all(current_ms);
        }
        return false;
    }

    if (hold_watchdog_.is_expired(current_ms)) {
        ++watchdog_timeout_count_;
        (void)attempt_release_all(current_ms);
        return true;
    }
    return false;
}

size_t CommandDispatcher::format_framing_error(
    const char* message,
    char* out_buf,
    size_t out_cap) const {
    return write_error(false, 0, kErrInvalidJson, message, out_buf, out_cap);
}

size_t CommandDispatcher::handle_line(
    const char* line,
    size_t len,
    char* out_buf,
    size_t out_cap) {
    if (line == nullptr || len == 0 || is_json_whitespace_only(line, 0, len)) {
        return write_error(false, 0, kErrInvalidJson, "Empty JSONL line", out_buf, out_cap);
    }

    JsonDocument doc;
    SpanReader reader{line, len, 0};
    const DeserializationError parse_err = deserializeJson(doc, reader);
    if (parse_err != DeserializationError::Ok ||
        !is_json_whitespace_only(line, reader.pos, len)) {
        return write_error(false, 0, kErrInvalidJson, "Malformed JSONL request", out_buf, out_cap);
    }

    if (!doc.is<JsonObjectConst>()) {
        return write_error(
            false, 0, kErrInvalidJson, "JSONL request root must be an object", out_buf, out_cap);
    }

    const JsonObjectConst root = doc.as<JsonObjectConst>();

    // 可选整数 id 字段：若存在则必须为严格整数，否则回 INVALID_ARG 且不回显非法 id
    bool has_id = false;
    int64_t req_id = 0;
    bool has_cmd = false;
    JsonVariantConst cmd_var;

    for (JsonPairConst kv : root) {
        if (std::strcmp(kv.key().c_str(), "id") == 0) {
            if (!read_strict_int64(kv.value(), req_id)) {
                return write_error(
                    false, 0, kErrInvalidArg, "Field 'id' must be an integer", out_buf, out_cap);
            }
            has_id = true;
        } else if (std::strcmp(kv.key().c_str(), "cmd") == 0) {
            has_cmd = true;
            cmd_var = kv.value();
        }
    }

    if (!has_cmd) {
        return write_error(
            has_id, req_id, kErrInvalidArg, "Missing required field 'cmd'", out_buf, out_cap);
    }

    JsonString cmd_str;
    if (!read_strict_string(cmd_var, cmd_str) ||
        !string_has_no_embedded_nul(cmd_str) ||
        cmd_str.size() == 0) {
        return write_error(
            has_id, req_id, kErrInvalidArg, "Field 'cmd' must be a non-empty string", out_buf, out_cap);
    }

    const char* cmd = cmd_str.c_str();

    // 1. ping：不受 USB 挂载状态与释放重试状态限制，且绝不得续期软件看门狗
    if (std::strcmp(cmd, "ping") == 0) {
        constexpr const char* kAllowed[] = {"id", "cmd"};
        if (!object_has_only_allowed_keys(root, kAllowed, 2)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "ping does not accept extra arguments", out_buf, out_cap);
        }
        return write_ping_ok(has_id, req_id, out_buf, out_cap);
    }

    // 2. release_all：未挂载时清本地状态回 ok=true；已挂载时必须发送成功才回 ok=true，否则回 USB_NOT_MOUNTED 并进入重试链
    if (std::strcmp(cmd, "release_all") == 0) {
        constexpr const char* kAllowed[] = {"id", "cmd"};
        if (!object_has_only_allowed_keys(root, kAllowed, 2)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "release_all does not accept extra arguments", out_buf, out_cap);
        }
        if (!attempt_release_all(now_ms())) {
            return write_error(
                has_id,
                req_id,
                kErrUsbNotMounted,
                "Failed to send release_all HID report; background retry pending",
                out_buf,
                out_cap);
        }
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 先识别是否属于已知指令（未知指令返回 UNKNOWN_CMD，即使 USB 未挂载）
    const bool is_move = std::strcmp(cmd, "move") == 0;
    const bool is_click = std::strcmp(cmd, "click") == 0;
    const bool is_mouse_down = std::strcmp(cmd, "mouse_down") == 0;
    const bool is_mouse_up = std::strcmp(cmd, "mouse_up") == 0;
    const bool is_scroll = std::strcmp(cmd, "scroll") == 0;
    const bool is_type = std::strcmp(cmd, "type") == 0;
    const bool is_hotkey = std::strcmp(cmd, "hotkey") == 0;

    if (!is_move && !is_click && !is_mouse_down && !is_mouse_up &&
        !is_scroll && !is_type && !is_hotkey) {
        return write_error(
            has_id, req_id, kErrUnknownCmd, "Unknown command", out_buf, out_cap);
    }

    // 其余 7 条 HID 动作指令均要求 OTG USB 已枚举挂载
    if (!is_usb_mounted()) {
        return write_error(
            has_id,
            req_id,
            kErrUsbNotMounted,
            "HID device not mounted on target PC",
            out_buf,
            out_cap);
    }

    // 后台释放重试期间拒绝新的 HID 动作指令（防止与后台每 200ms 全释放打架，且避免 move 误续期拖拽）
    if (pending_release_retry_) {
        return write_error(
            has_id,
            req_id,
            kErrUsbNotMounted,
            "Pending release_all recovery in progress; HID action rejected",
            out_buf,
            out_cap);
    }

    // 3. move
    if (is_move) {
        constexpr const char* kAllowed[] = {"id", "cmd", "x", "y"};
        if (!object_has_only_allowed_keys(root, kAllowed, 4)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "move requires exact integer arguments 'x' and 'y'", out_buf, out_cap);
        }
        int64_t x = 0;
        int64_t y = 0;
        if (!read_strict_int64(root["x"], x) || !read_strict_int64(root["y"], y) ||
            !is_valid_coord(x) || !is_valid_coord(y)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "move coordinates must be integers in 0..32767", out_buf, out_cap);
        }
        if (!mouse_.move(static_cast<uint16_t>(x), static_cast<uint16_t>(y))) {
            return write_error(
                has_id, req_id, kErrUsbNotMounted, "Failed to send mouse move HID report", out_buf, out_cap);
        }
        // 仅在仍处于同一按下姿态（拖拽中）时续期软件看门狗
        if (mouse_.has_pressed_buttons()) {
            hold_watchdog_.renew_if_active(now_ms());
        }
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 4. click（绝不得续期既有拖拽看门狗；失败且补释失败时保守留态并启防看门狗 + 进入释放重试链）
    if (is_click) {
        constexpr const char* kAllowed[] = {"id", "cmd", "x", "y", "btn", "clicks"};
        if (!object_has_only_allowed_keys(root, kAllowed, 6)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "click accepts only 'x', 'y', optional 'btn' and 'clicks'", out_buf, out_cap);
        }
        int64_t x = 0;
        int64_t y = 0;
        if (!read_strict_int64(root["x"], x) || !read_strict_int64(root["y"], y) ||
            !is_valid_coord(x) || !is_valid_coord(y)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "click coordinates must be integers in 0..32767", out_buf, out_cap);
        }

        uint8_t btn_mask = kMouseBtnLeft;
        bool has_btn = false;
        bool has_clicks = false;
        JsonVariantConst btn_var;
        JsonVariantConst clicks_var;
        for (JsonPairConst kv : root) {
            if (std::strcmp(kv.key().c_str(), "btn") == 0) {
                has_btn = true;
                btn_var = kv.value();
            } else if (std::strcmp(kv.key().c_str(), "clicks") == 0) {
                has_clicks = true;
                clicks_var = kv.value();
            }
        }

        if (has_btn) {
            JsonString btn_str;
            if (!read_strict_string(btn_var, btn_str) || !parse_mouse_button(btn_str, btn_mask)) {
                return write_error(
                    has_id, req_id, kErrInvalidArg, "click 'btn' must be 'left', 'right', or 'middle'", out_buf, out_cap);
            }
        }

        int64_t clicks = 1;
        if (has_clicks) {
            if (!read_strict_int64(clicks_var, clicks) || (clicks != 1 && clicks != 2)) {
                return write_error(
                    has_id, req_id, kErrInvalidArg, "click 'clicks' must be 1 or 2", out_buf, out_cap);
            }
        }

        const bool click_ok = mouse_.click(
            static_cast<uint16_t>(x),
            static_cast<uint16_t>(y),
            btn_mask,
            static_cast<uint8_t>(clicks));
        if (!click_ok) {
            if (mouse_.last_release_recovery_failed()) {
                // 按下/抬起失败且二次补释亦失败：保守保留按下态、确保看门狗启防并进入后台释放重试链
                const uint32_t ts = now_ms();
                if (!hold_watchdog_.is_active()) {
                    hold_watchdog_.arm_or_renew(ts);
                }
                note_release_failure(ts);
            } else if (!mouse_.has_pressed_buttons()) {
                hold_watchdog_.disarm();
            }
            return write_error(
                has_id, req_id, kErrUsbNotMounted, "Failed to send mouse click HID report", out_buf, out_cap);
        }
        // click 绝不续期看门狗；仅若点击的恰好是唯一已按下的键导致无剩余按下态时撤防
        if (!mouse_.has_pressed_buttons()) {
            hold_watchdog_.disarm();
        }
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 5. mouse_down（启动/续期软件看门狗；失败且补释失败时保守保留按下态并启防看门狗 + 进入释放重试链）
    if (is_mouse_down) {
        constexpr const char* kAllowed[] = {"id", "cmd", "btn"};
        if (!object_has_only_allowed_keys(root, kAllowed, 3)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "mouse_down requires exact argument 'btn'", out_buf, out_cap);
        }
        JsonString btn_str;
        uint8_t btn_mask = 0;
        if (!read_strict_string(root["btn"], btn_str) || !parse_mouse_button(btn_str, btn_mask)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "mouse_down 'btn' must be 'left', 'right', or 'middle'", out_buf, out_cap);
        }
        const uint32_t ts = now_ms();
        if (!mouse_.mouse_down(btn_mask)) {
            if (mouse_.last_release_recovery_failed()) {
                if (!hold_watchdog_.is_active()) {
                    hold_watchdog_.arm_or_renew(ts);
                }
                note_release_failure(ts);
            }
            return write_error(
                has_id, req_id, kErrUsbNotMounted, "Failed to send mouse_down HID report", out_buf, out_cap);
        }
        hold_watchdog_.arm_or_renew(ts);
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 6. mouse_up（仅当释放的是当前已按下键时才撤防或续期；失败且补释失败时保守保留按下态并进入释放重试链）
    if (is_mouse_up) {
        constexpr const char* kAllowed[] = {"id", "cmd", "btn"};
        if (!object_has_only_allowed_keys(root, kAllowed, 3)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "mouse_up requires exact argument 'btn'", out_buf, out_cap);
        }
        JsonString btn_str;
        uint8_t btn_mask = 0;
        if (!read_strict_string(root["btn"], btn_str) || !parse_mouse_button(btn_str, btn_mask)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "mouse_up 'btn' must be 'left', 'right', or 'middle'", out_buf, out_cap);
        }
        const bool was_pressed = (mouse_.buttons_state() & btn_mask) != 0;
        if (!mouse_.mouse_up(btn_mask)) {
            if (mouse_.last_release_recovery_failed()) {
                const uint32_t ts = now_ms();
                if (mouse_.has_pressed_buttons() && !hold_watchdog_.is_active()) {
                    hold_watchdog_.arm_or_renew(ts);
                }
                note_release_failure(ts);
            } else if (!mouse_.has_pressed_buttons()) {
                hold_watchdog_.disarm();
            }
            return write_error(
                has_id, req_id, kErrUsbNotMounted, "Failed to send mouse_up HID report", out_buf, out_cap);
        }
        if (!mouse_.has_pressed_buttons()) {
            hold_watchdog_.disarm();
        } else if (was_pressed) {
            hold_watchdog_.renew_if_active(now_ms());
        }
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 7. scroll（绝不得续期软件看门狗）
    if (is_scroll) {
        constexpr const char* kAllowed[] = {"id", "cmd", "delta"};
        if (!object_has_only_allowed_keys(root, kAllowed, 3)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "scroll requires exact integer argument 'delta'", out_buf, out_cap);
        }
        int64_t delta = 0;
        if (!read_strict_int64(root["delta"], delta) ||
            delta < kScrollDeltaMin || delta > kScrollDeltaMax) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "scroll 'delta' must be an integer in -127..127", out_buf, out_cap);
        }
        if (!mouse_.scroll(static_cast<int8_t>(delta))) {
            return write_error(
                has_id, req_id, kErrUsbNotMounted, "Failed to send scroll HID report", out_buf, out_cap);
        }
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 8. type（绝不得续期软件看门狗；失败后若二次补释键盘也失败，纳入后台释放重试与存活升级链）
    if (is_type) {
        constexpr const char* kAllowed[] = {"id", "cmd", "text"};
        if (!object_has_only_allowed_keys(root, kAllowed, 3)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "type requires exact string argument 'text'", out_buf, out_cap);
        }
        JsonString text_str;
        if (!read_strict_string(root["text"], text_str) ||
            !is_valid_type_text(text_str.c_str(), text_str.size())) {
            return write_error(
                has_id,
                req_id,
                kErrInvalidArg,
                "type 'text' must be 1..128 printable ASCII characters (0x20..0x7E)",
                out_buf,
                out_cap);
        }
        if (!keyboard_.type_ascii(text_str.c_str(), text_str.size())) {
            if (keyboard_.last_release_recovery_failed()) {
                note_release_failure(now_ms());
            }
            return write_error(
                has_id, req_id, kErrUsbNotMounted, "Failed to send keyboard type HID report", out_buf, out_cap);
        }
        return write_ok(has_id, req_id, out_buf, out_cap);
    }

    // 9. hotkey（绝不得续期软件看门狗；失败后若二次补释键盘也失败，纳入后台释放重试与存活升级链）
    constexpr const char* kAllowed[] = {"id", "cmd", "keys"};
    if (!object_has_only_allowed_keys(root, kAllowed, 3)) {
        return write_error(
            has_id, req_id, kErrInvalidArg, "hotkey requires exact array argument 'keys'", out_buf, out_cap);
    }
    const JsonVariantConst keys_var = root["keys"];
    if (!keys_var.is<JsonArrayConst>()) {
        return write_error(
            has_id, req_id, kErrInvalidArg, "hotkey 'keys' must be an array of standard key names", out_buf, out_cap);
    }
    const JsonArrayConst keys_arr = keys_var.as<JsonArrayConst>();
    const size_t key_count = keys_arr.size();
    if (key_count == 0 || key_count > kMaxHotkeyKeys) {
        return write_error(
            has_id, req_id, kErrInvalidArg, "hotkey 'keys' must contain 1..6 keys", out_buf, out_cap);
    }

    KeySpec specs[kMaxHotkeyKeys];
    size_t idx = 0;
    for (JsonVariantConst item : keys_arr) {
        JsonString key_str;
        if (!read_strict_string(item, key_str) || !string_has_no_embedded_nul(key_str)) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "hotkey key must be a lowercase standard key name", out_buf, out_cap);
        }
        const KeySpec spec = lookup_key(key_str.c_str());
        if (!spec.valid) {
            return write_error(
                has_id, req_id, kErrInvalidArg, "Unknown hotkey key name", out_buf, out_cap);
        }
        specs[idx++] = spec;
    }

    if (!keyboard_.hotkey(specs, idx)) {
        if (keyboard_.last_release_recovery_failed()) {
            note_release_failure(now_ms());
        }
        return write_error(
            has_id, req_id, kErrUsbNotMounted, "Failed to send keyboard hotkey HID report", out_buf, out_cap);
    }
    return write_ok(has_id, req_id, out_buf, out_cap);
}

size_t CommandDispatcher::write_ok(
    bool has_id,
    int64_t req_id,
    char* out_buf,
    size_t out_cap) const {
    JsonDocument resp;
    if (has_id) {
        resp["id"] = req_id;
    }
    resp["ok"] = true;
    return serialize_jsonl_doc(resp, out_buf, out_cap);
}

size_t CommandDispatcher::write_ping_ok(
    bool has_id,
    int64_t req_id,
    char* out_buf,
    size_t out_cap) const {
    JsonDocument resp;
    if (has_id) {
        resp["id"] = req_id;
    }
    resp["ok"] = true;
    resp["usb_mounted"] = is_usb_mounted();
    resp["uptime_ms"] = uptime_ms();
    resp["fw"] = hooks_.fw_version != nullptr ? hooks_.fw_version : "0.1.0";
    return serialize_jsonl_doc(resp, out_buf, out_cap);
}

size_t CommandDispatcher::write_error(
    bool has_id,
    int64_t req_id,
    const char* err_code,
    const char* msg,
    char* out_buf,
    size_t out_cap) const {
    JsonDocument resp;
    if (has_id) {
        resp["id"] = req_id;
    }
    resp["ok"] = false;
    resp["err"] = err_code;
    resp["msg"] = msg;
    return serialize_jsonl_doc(resp, out_buf, out_cap);
}

}  // namespace ai_peripheral
