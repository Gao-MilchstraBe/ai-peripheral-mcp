/**
 * ESP32-S3 固件核心逻辑宿主机单元测试：
 * - keymap 全量 80 标准键名与 95 可打印 ASCII
 * - HID 绝对鼠标/键盘描述符与报告行为（含失败保守留态与二次补释）
 * - 512B JSONL 帧缓冲与溢出/非法字节恢复
 * - 9 指令成功/失败路径与错误码
 * - 软件按下态看门狗续期、32 位时钟回绕严测
 * - pending_release_retry 期间新动作拒绝、USB suspend 隔离与单次 remote wakeup、
 *   可恢复（非单向闩锁）的 TWDT 停喂升级链
 */

#include <ArduinoJson.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "hid_abs_mouse.h"
#include "hid_keyboard.h"
#include "hold_watchdog.h"
#include "keymap.h"
#include "protocol_handler.h"

using namespace ai_peripheral;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        if (!((a) == (b))) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s, %s)\n", __FILE__, __LINE__, #a, #b); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

struct FakeHardware {
    bool usb_mounted = true;
    bool usb_suspended = false;
    uint32_t now_ms = 1000;
    uint64_t uptime_ms = 1000;
    int remote_wakeup_calls = 0;

    // 失败注入：
    //  0 = 正常
    // -1 = 全部失败
    // >0 = 第 N 次（1-based）失败；若 fail_mouse_until >= fail_mouse_send_at 则区间内连续失败
    int fail_mouse_send_at = 0;
    int fail_mouse_until = 0;
    int fail_kbd_send_at = 0;
    int fail_kbd_until = 0;
    int mouse_send_calls = 0;
    int kbd_send_calls = 0;

    std::vector<HidAbsMouseReport> mouse_reports;
    std::vector<HidKeyboardReport> kbd_reports;
    uint32_t total_delay_ms = 0;

    static bool should_fail(int call_idx, int start, int until) {
        if (start == -1) {
            return true;
        }
        if (start <= 0) {
            return false;
        }
        const int end = until >= start ? until : start;
        return call_idx >= start && call_idx <= end;
    }

    static bool send_mouse(const HidAbsMouseReport& r, void* ctx) {
        auto* self = static_cast<FakeHardware*>(ctx);
        ++self->mouse_send_calls;
        if (should_fail(self->mouse_send_calls, self->fail_mouse_send_at, self->fail_mouse_until)) {
            return false;
        }
        self->mouse_reports.push_back(r);
        return true;
    }

    static bool send_kbd(const HidKeyboardReport& r, void* ctx) {
        auto* self = static_cast<FakeHardware*>(ctx);
        ++self->kbd_send_calls;
        if (should_fail(self->kbd_send_calls, self->fail_kbd_send_at, self->fail_kbd_until)) {
            return false;
        }
        self->kbd_reports.push_back(r);
        return true;
    }

    static void delay_ms(uint32_t ms, void* ctx) {
        auto* self = static_cast<FakeHardware*>(ctx);
        self->total_delay_ms += ms;
    }

    static bool is_mounted(void* ctx) {
        return static_cast<FakeHardware*>(ctx)->usb_mounted;
    }

    static bool is_suspended(void* ctx) {
        return static_cast<FakeHardware*>(ctx)->usb_suspended;
    }

    static bool request_wakeup(void* ctx) {
        auto* self = static_cast<FakeHardware*>(ctx);
        ++self->remote_wakeup_calls;
        return true;
    }

    static uint64_t get_uptime(void* ctx) {
        return static_cast<FakeHardware*>(ctx)->uptime_ms;
    }

    static uint32_t get_now(void* ctx) {
        return static_cast<FakeHardware*>(ctx)->now_ms;
    }
};

struct TestHarness {
    FakeHardware hw;
    HidAbsMouse mouse;
    HidKeyboard kbd;
    HoldWatchdog watchdog;
    SystemHooks hooks;
    CommandDispatcher dispatcher;

    explicit TestHarness(
        uint32_t wdt_ms = kMouseHoldWatchdogMs,
        uint32_t stuck_ms = kHidReleaseStuckResetMs)
        : mouse(&FakeHardware::send_mouse, &FakeHardware::delay_ms, &hw),
          kbd(&FakeHardware::send_kbd, &FakeHardware::delay_ms, &hw),
          watchdog(wdt_ms),
          hooks{
              &FakeHardware::is_mounted,
              &FakeHardware::is_suspended,
              &FakeHardware::request_wakeup,
              &FakeHardware::get_uptime,
              &FakeHardware::get_now,
              "0.1.0",
              &hw},
          dispatcher(mouse, kbd, watchdog, hooks, stuck_ms) {}

    std::string exec(const std::string& json_line) {
        char out[kMaxJsonLineBytes + 1] = {};
        const size_t n = dispatcher.handle_line(json_line.c_str(), json_line.size(), out, sizeof(out));
        EXPECT_TRUE(n > 0);
        EXPECT_TRUE(n <= kMaxJsonLineBytes);
        EXPECT_EQ(out[n - 1], '\n');
        return std::string(out, n);
    }

    JsonDocument exec_json(const std::string& json_line) {
        const std::string raw = exec(json_line);
        JsonDocument doc;
        const auto err = deserializeJson(doc, raw);
        EXPECT_TRUE(err == DeserializationError::Ok);
        return doc;
    }
};

void test_keymap_all_80_standard_keys() {
    const struct {
        const char* name;
        uint8_t mask;
    } modifiers[] = {
        {"ctrl", kModLeftCtrl},
        {"shift", kModLeftShift},
        {"alt", kModLeftAlt},
        {"meta", kModLeftMeta},
    };
    for (const auto& m : modifiers) {
        const KeySpec ks = lookup_key(m.name);
        EXPECT_TRUE(ks.valid);
        EXPECT_TRUE(ks.is_modifier);
        EXPECT_EQ(ks.code, m.mask);
    }

    const struct {
        const char* name;
        uint8_t code;
    } controls[] = {
        {"enter", 0x28},       {"esc", 0x29},         {"backspace", 0x2A},
        {"tab", 0x2B},         {"space", 0x2C},       {"capslock", 0x39},
        {"printscreen", 0x46}, {"insert", 0x49},      {"home", 0x4A},
        {"pageup", 0x4B},      {"delete", 0x4C},      {"end", 0x4D},
        {"pagedown", 0x4E},    {"right", 0x4F},       {"left", 0x50},
        {"down", 0x51},        {"up", 0x52},
    };
    for (const auto& c : controls) {
        const KeySpec ks = lookup_key(c.name);
        EXPECT_TRUE(ks.valid);
        EXPECT_TRUE(!ks.is_modifier);
        EXPECT_EQ(ks.code, c.code);
    }

    for (int i = 1; i <= 12; ++i) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "f%d", i);
        const KeySpec ks = lookup_key(buf);
        EXPECT_TRUE(ks.valid);
        EXPECT_TRUE(!ks.is_modifier);
        EXPECT_EQ(ks.code, static_cast<uint8_t>(0x39 + i));
    }

    for (char ch = 'a'; ch <= 'z'; ++ch) {
        char s[2] = {ch, '\0'};
        const KeySpec ks = lookup_key(s);
        EXPECT_TRUE(ks.valid);
        EXPECT_TRUE(!ks.is_modifier);
        EXPECT_EQ(ks.code, static_cast<uint8_t>(0x04 + (ch - 'a')));
    }

    for (char ch = '1'; ch <= '9'; ++ch) {
        char s[2] = {ch, '\0'};
        const KeySpec ks = lookup_key(s);
        EXPECT_TRUE(ks.valid);
        EXPECT_EQ(ks.code, static_cast<uint8_t>(0x1E + (ch - '1')));
    }
    EXPECT_EQ(lookup_key("0").code, 0x27);

    const struct {
        const char* name;
        uint8_t code;
    } puncts[] = {
        {"-", 0x2D}, {"=", 0x2E}, {"[", 0x2F},  {"]", 0x30}, {"\\", 0x31},
        {";", 0x33}, {"'", 0x34}, {"`", 0x35},  {",", 0x36}, {".", 0x37},
        {"/", 0x38},
    };
    for (const auto& p : puncts) {
        const KeySpec ks = lookup_key(p.name);
        EXPECT_TRUE(ks.valid);
        EXPECT_TRUE(!ks.is_modifier);
        EXPECT_EQ(ks.code, p.code);
    }

    const char* invalid_keys[] = {
        nullptr, "", " ", "A", "CTRL", "Enter", "return", "escape",
        "win", "cmd", "f0", "f13", "!", "@", "?", "中",
    };
    for (const char* bad : invalid_keys) {
        EXPECT_TRUE(!lookup_key(bad).valid);
    }
}

void test_printable_ascii_all_95_chars() {
    int valid_count = 0;
    for (int v = 0; v <= 255; ++v) {
        const AsciiKeyStroke st = lookup_printable_ascii(static_cast<char>(v));
        if (v >= 0x20 && v <= 0x7E) {
            EXPECT_TRUE(st.valid);
            EXPECT_TRUE(st.keycode != 0);
            ++valid_count;
        } else {
            EXPECT_TRUE(!st.valid);
        }
    }
    EXPECT_EQ(valid_count, 95);

    EXPECT_TRUE(!lookup_printable_ascii(' ').needs_shift);
    EXPECT_EQ(lookup_printable_ascii(' ').keycode, 0x2C);
    EXPECT_TRUE(lookup_printable_ascii('A').needs_shift);
    EXPECT_EQ(lookup_printable_ascii('A').keycode, 0x04);
    EXPECT_TRUE(!lookup_printable_ascii('a').needs_shift);
    EXPECT_EQ(lookup_printable_ascii('a').keycode, 0x04);
    EXPECT_TRUE(lookup_printable_ascii('!').needs_shift);
    EXPECT_EQ(lookup_printable_ascii('!').keycode, 0x1E);
    EXPECT_TRUE(lookup_printable_ascii('~').needs_shift);
    EXPECT_EQ(lookup_printable_ascii('~').keycode, 0x35);

    EXPECT_TRUE(!is_valid_type_text(nullptr, 0));
    EXPECT_TRUE(!is_valid_type_text("", 0));
    const std::string max128(128, 'x');
    const std::string over129(129, 'x');
    EXPECT_TRUE(is_valid_type_text(max128.c_str(), max128.size()));
    EXPECT_TRUE(!is_valid_type_text(over129.c_str(), over129.size()));
    const char with_nul[] = {'a', '\0', 'b'};
    EXPECT_TRUE(!is_valid_type_text(with_nul, sizeof(with_nul)));
    EXPECT_TRUE(!is_valid_type_text("hi\n", 3));
    EXPECT_TRUE(!is_valid_type_text("hi\t", 3));
    const std::string zh = "你好";
    EXPECT_TRUE(!is_valid_type_text(zh.c_str(), zh.size()));
}

void test_hid_descriptors_and_device_behavior() {
    const uint8_t* mdesc = HidAbsMouse::report_descriptor();
    const size_t mlen = HidAbsMouse::report_descriptor_size();
    EXPECT_TRUE(mdesc != nullptr && mlen > 30);
    bool found_max_32767 = false;
    for (size_t i = 0; i + 2 < mlen; ++i) {
        if (mdesc[i] == 0x26 && mdesc[i + 1] == 0xFF && mdesc[i + 2] == 0x7F) {
            found_max_32767 = true;
            break;
        }
    }
    EXPECT_TRUE(found_max_32767);
    EXPECT_TRUE(HidKeyboard::report_descriptor_size() > 40);

    FakeHardware hw;
    HidAbsMouse mouse(&FakeHardware::send_mouse, &FakeHardware::delay_ms, &hw);
    EXPECT_TRUE(mouse.begin());
    EXPECT_TRUE(mouse.move(40000, 32767));
    EXPECT_EQ(mouse.last_x(), kHidAbsCoordMax);
    EXPECT_EQ(mouse.last_y(), kHidAbsCoordMax);
    EXPECT_EQ(hw.mouse_reports.back().x, kHidAbsCoordMax);

    // 双击：move -> down1 -> up1 -> down2 -> up2 = 5 份报告
    hw.mouse_reports.clear();
    EXPECT_TRUE(mouse.click(16384, 8192, kMouseBtnLeft, 2));
    EXPECT_EQ(hw.mouse_reports.size(), 5u);
    EXPECT_EQ(hw.mouse_reports[0].buttons, 0);
    EXPECT_EQ(hw.mouse_reports[1].buttons, kMouseBtnLeft);
    EXPECT_EQ(hw.mouse_reports[2].buttons, 0);
    EXPECT_EQ(hw.mouse_reports[3].buttons, kMouseBtnLeft);
    EXPECT_EQ(hw.mouse_reports[4].buttons, 0);
    EXPECT_TRUE(!mouse.has_pressed_buttons());

    EXPECT_TRUE(!mouse.scroll(static_cast<int8_t>(-128)));
    EXPECT_TRUE(mouse.scroll(-127));
    EXPECT_EQ(hw.mouse_reports.back().wheel, -127);

    // 128 字符 type 校验报告数与纯软件延时总和（真实 USB 256 次发送耗时须上板另行标定 TWDT）
    HidKeyboard kbd(&FakeHardware::send_kbd, &FakeHardware::delay_ms, &hw);
    hw.total_delay_ms = 0;
    hw.kbd_reports.clear();
    const std::string max128(128, 'A');
    EXPECT_TRUE(kbd.type_ascii(max128.c_str(), max128.size()));
    EXPECT_EQ(hw.kbd_reports.size(), 256u);
    EXPECT_EQ(hw.total_delay_ms, 128u * (kTypeKeyHoldMs + kTypeInterCharGapMs));
    EXPECT_EQ(hw.kbd_reports.back().modifiers, 0);
    EXPECT_EQ(hw.kbd_reports.back().keys[0], 0);
}

void test_jsonl_line_buffer_framing_and_overflow() {
    JsonlLineBuffer buf;

    std::string exact(511, 'a');
    exact.push_back('\n');
    JsonlLineBuffer::FeedResult res = JsonlLineBuffer::FeedResult::kNeedMore;
    for (char c : exact) {
        res = buf.feed_byte(static_cast<uint8_t>(c));
    }
    EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kLineReady);
    EXPECT_EQ(buf.line_length(), 511u);

    std::string over(512, 'b');
    over.push_back('\n');
    for (size_t i = 0; i < over.size(); ++i) {
        res = buf.feed_byte(static_cast<uint8_t>(over[i]));
        if (i + 1 < over.size()) {
            EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kNeedMore);
        }
    }
    EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kLineOverflow);

    const std::string crlf = "{\"id\":1,\"cmd\":\"ping\"}\r\n";
    for (char c : crlf) {
        res = buf.feed_byte(static_cast<uint8_t>(c));
    }
    EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kLineReady);
    EXPECT_EQ(std::string(buf.line_data(), buf.line_length()), "{\"id\":1,\"cmd\":\"ping\"}");

    std::string crlf_over(511, 'c');
    crlf_over += "\r\n";
    for (char c : crlf_over) {
        res = buf.feed_byte(static_cast<uint8_t>(c));
    }
    EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kLineOverflow);

    const std::string bad_cr = "{\"cmd\":\r\"ping\"}\n";
    for (char c : bad_cr) {
        res = buf.feed_byte(static_cast<uint8_t>(c));
    }
    EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kLineMalformed);

    const char bad_nul[] = {'{', '"', 'c', 'm', 'd', '"', ':', '\0', '}', '\n'};
    for (char c : bad_nul) {
        res = buf.feed_byte(static_cast<uint8_t>(c));
    }
    EXPECT_EQ(res, JsonlLineBuffer::FeedResult::kLineMalformed);
}

void test_dispatcher_all_9_commands_success_paths() {
    TestHarness h;
    h.hw.uptime_ms = 125430;

    {
        auto doc = h.exec_json("{\"id\":1,\"cmd\":\"ping\"}");
        EXPECT_EQ(doc["id"].as<int>(), 1);
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_TRUE(doc["usb_mounted"].as<bool>());
        EXPECT_EQ(doc["uptime_ms"].as<uint64_t>(), 125430ULL);
        EXPECT_EQ(std::string(doc["fw"].as<const char*>()), "0.1.0");
    }
    {
        h.hw.usb_mounted = false;
        auto doc = h.exec_json("{\"cmd\":\"ping\"}");
        EXPECT_TRUE(!doc["id"].is<JsonVariantConst>());
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_TRUE(!doc["usb_mounted"].as<bool>());
        h.hw.usb_mounted = true;
    }

    {
        auto doc = h.exec_json("{\"id\":2,\"cmd\":\"move\",\"x\":16384,\"y\":32767}");
        EXPECT_EQ(doc["id"].as<int>(), 2);
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_EQ(h.mouse.last_x(), 16384);
        EXPECT_EQ(h.mouse.last_y(), 32767);
    }

    {
        auto doc = h.exec_json("{\"id\":3,\"cmd\":\"click\",\"x\":0,\"y\":0}");
        EXPECT_TRUE(doc["ok"].as<bool>());
        auto doc2 = h.exec_json("{\"id\":4,\"cmd\":\"click\",\"x\":500,\"y\":600,\"btn\":\"right\",\"clicks\":2}");
        EXPECT_TRUE(doc2["ok"].as<bool>());
        EXPECT_EQ(h.mouse.last_x(), 500);
        EXPECT_EQ(h.mouse.last_y(), 600);
    }

    {
        auto doc = h.exec_json("{\"id\":5,\"cmd\":\"mouse_down\",\"btn\":\"left\"}");
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
        EXPECT_TRUE(h.watchdog.is_active());

        auto doc2 = h.exec_json("{\"id\":6,\"cmd\":\"mouse_up\",\"btn\":\"left\"}");
        EXPECT_TRUE(doc2["ok"].as<bool>());
        EXPECT_EQ(h.mouse.buttons_state(), 0);
        EXPECT_TRUE(!h.watchdog.is_active());
    }

    {
        auto doc = h.exec_json("{\"id\":7,\"cmd\":\"scroll\",\"delta\":-3}");
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_EQ(h.hw.mouse_reports.back().wheel, -3);
    }

    {
        h.hw.kbd_reports.clear();
        auto doc = h.exec_json("{\"id\":8,\"cmd\":\"type\",\"text\":\"Hi!\"}");
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_EQ(h.hw.kbd_reports.size(), 6u);
        EXPECT_EQ(h.hw.kbd_reports[0].modifiers, kModLeftShift);
        EXPECT_EQ(h.hw.kbd_reports[0].keys[0], 0x0B);
        EXPECT_EQ(h.hw.kbd_reports[2].modifiers, 0);
        EXPECT_EQ(h.hw.kbd_reports[2].keys[0], 0x0C);
        EXPECT_EQ(h.hw.kbd_reports[4].modifiers, kModLeftShift);
        EXPECT_EQ(h.hw.kbd_reports[4].keys[0], 0x1E);
    }

    {
        h.hw.kbd_reports.clear();
        auto doc = h.exec_json("{\"id\":9,\"cmd\":\"hotkey\",\"keys\":[\"ctrl\",\"shift\",\"c\"]}");
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_EQ(h.hw.kbd_reports.size(), 2u);
        EXPECT_EQ(h.hw.kbd_reports[0].modifiers, static_cast<uint8_t>(kModLeftCtrl | kModLeftShift));
        EXPECT_EQ(h.hw.kbd_reports[0].keys[0], 0x06);
        EXPECT_EQ(h.hw.kbd_reports[1].modifiers, 0);
        EXPECT_EQ(h.hw.kbd_reports[1].keys[0], 0);

        auto doc6 = h.exec_json("{\"id\":10,\"cmd\":\"hotkey\",\"keys\":[\"ctrl\",\"shift\",\"alt\",\"meta\",\"f12\",\"a\"]}");
        EXPECT_TRUE(doc6["ok"].as<bool>());
    }

    {
        EXPECT_TRUE(h.exec_json("{\"id\":11,\"cmd\":\"mouse_down\",\"btn\":\"middle\"}")["ok"].as<bool>());
        auto doc = h.exec_json("{\"id\":12,\"cmd\":\"release_all\"}");
        EXPECT_TRUE(doc["ok"].as<bool>());
        EXPECT_EQ(h.mouse.buttons_state(), 0);
        EXPECT_TRUE(!h.watchdog.is_active());

        h.hw.usb_mounted = false;
        auto doc_unmounted = h.exec_json("{\"id\":13,\"cmd\":\"release_all\"}");
        EXPECT_TRUE(doc_unmounted["ok"].as<bool>());
    }
}

void test_dispatcher_failure_paths_and_error_codes() {
    TestHarness h;

    const char* bad_jsons[] = {
        "",
        "   ",
        "{broken",
        "[]",
        "123",
        "\"hello\"",
        "{\"id\":1,\"cmd\":\"ping\"} trailing",
    };
    for (const char* s : bad_jsons) {
        auto doc = h.exec_json(s);
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "INVALID_JSON");
    }

    {
        auto doc = h.exec_json("{\"id\":20,\"cmd\":\"teleport\"}");
        EXPECT_EQ(doc["id"].as<int>(), 20);
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "UNKNOWN_CMD");

        h.hw.usb_mounted = false;
        auto doc2 = h.exec_json("{\"id\":21,\"cmd\":\"teleport\"}");
        EXPECT_EQ(doc2["id"].as<int>(), 21);
        EXPECT_EQ(std::string(doc2["err"].as<const char*>()), "UNKNOWN_CMD");
        h.hw.usb_mounted = true;
    }

    {
        h.hw.usb_mounted = false;
        const char* hid_cmds[] = {
            "{\"id\":30,\"cmd\":\"move\",\"x\":10,\"y\":20}",
            "{\"id\":31,\"cmd\":\"click\",\"x\":10,\"y\":20}",
            "{\"id\":32,\"cmd\":\"mouse_down\",\"btn\":\"left\"}",
            "{\"id\":33,\"cmd\":\"mouse_up\",\"btn\":\"left\"}",
            "{\"id\":34,\"cmd\":\"scroll\",\"delta\":1}",
            "{\"id\":35,\"cmd\":\"type\",\"text\":\"a\"}",
            "{\"id\":36,\"cmd\":\"hotkey\",\"keys\":[\"enter\"]}",
        };
        for (const char* c : hid_cmds) {
            auto doc = h.exec_json(c);
            EXPECT_TRUE(!doc["ok"].as<bool>());
            EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
        }
        h.hw.usb_mounted = true;
    }

    const char* bad_args[] = {
        "{\"id\":\"1\",\"cmd\":\"ping\"}",
        "{\"id\":true,\"cmd\":\"ping\"}",
        "{\"id\":1.5,\"cmd\":\"ping\"}",
        "{\"id\":null,\"cmd\":\"ping\"}",
        "{\"id\":40}",
        "{\"id\":41,\"cmd\":123}",
        "{\"id\":42,\"cmd\":\"\"}",
        "{\"id\":43,\"cmd\":\"ping\",\"extra\":1}",
        "{\"id\":44,\"cmd\":\"release_all\",\"extra\":1}",
        "{\"id\":45,\"cmd\":\"move\",\"x\":-1,\"y\":0}",
        "{\"id\":46,\"cmd\":\"move\",\"x\":32768,\"y\":0}",
        "{\"id\":47,\"cmd\":\"move\",\"x\":10.5,\"y\":20}",
        "{\"id\":48,\"cmd\":\"move\",\"x\":true,\"y\":20}",
        "{\"id\":49,\"cmd\":\"move\",\"x\":10,\"y\":20,\"z\":30}",
        "{\"id\":50,\"cmd\":\"click\",\"x\":10,\"y\":20,\"btn\":\"side\"}",
        "{\"id\":51,\"cmd\":\"click\",\"x\":10,\"y\":20,\"clicks\":3}",
        "{\"id\":52,\"cmd\":\"click\",\"x\":10,\"y\":20,\"clicks\":0}",
        "{\"id\":53,\"cmd\":\"click\",\"x\":10,\"y\":20,\"btn\":null}",
        "{\"id\":54,\"cmd\":\"click\",\"x\":10,\"y\":20,\"clicks\":null}",
        "{\"id\":55,\"cmd\":\"mouse_down\",\"btn\":\"invalid\"}",
        "{\"id\":56,\"cmd\":\"mouse_up\"}",
        "{\"id\":57,\"cmd\":\"scroll\",\"delta\":-128}",
        "{\"id\":58,\"cmd\":\"scroll\",\"delta\":128}",
        "{\"id\":59,\"cmd\":\"scroll\",\"delta\":true}",
        "{\"id\":60,\"cmd\":\"type\",\"text\":\"\"}",
        "{\"id\":61,\"cmd\":\"type\",\"text\":\"hello\\nworld\"}",
        "{\"id\":62,\"cmd\":\"type\",\"text\":\"hello\\u0000world\"}",
        "{\"id\":63,\"cmd\":\"type\",\"text\":\"中文\"}",
        "{\"id\":64,\"cmd\":\"hotkey\",\"keys\":[]}",
        "{\"id\":65,\"cmd\":\"hotkey\",\"keys\":[\"CTRL\",\"c\"]}",
        "{\"id\":66,\"cmd\":\"hotkey\",\"keys\":[\"unknown\"]}",
        "{\"id\":67,\"cmd\":\"hotkey\",\"keys\":[\"ctrl\",\"a\",\"b\",\"c\",\"d\",\"e\",\"f\"]}",
        "{\"id\":68,\"cmd\":\"hotkey\",\"keys\":\"ctrl\"}",
    };
    for (const char* s : bad_args) {
        auto doc = h.exec_json(s);
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "INVALID_ARG");
    }

    {
        const std::string req = "{\"id\":69,\"cmd\":\"type\",\"text\":\"" + std::string(129, 'a') + "\"}";
        auto doc = h.exec_json(req);
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "INVALID_ARG");
    }
}

void test_mouse_and_keyboard_conservative_failure_recovery() {
    // 1. click 抬起失败一次、立即二次补释成功：目标机收到释放、不误进重试链
    {
        TestHarness h;
        h.hw.mouse_send_calls = 0;
        h.hw.fail_mouse_send_at = 3;  // 1:move(ok), 2:down(ok), 3:up(fail), 4:retry up(ok)
        auto doc = h.exec_json("{\"id\":1,\"cmd\":\"click\",\"x\":100,\"y\":200}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
        EXPECT_EQ(h.hw.mouse_send_calls, 4);
        EXPECT_EQ(h.hw.mouse_reports.back().buttons, 0);
        EXPECT_EQ(h.mouse.buttons_state(), 0);
        EXPECT_TRUE(!h.watchdog.is_active());
        EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
    }

    // 2. click 抬起失败且二次补释亦失败：保守保留按下态、启防看门狗并进入 pending_release_retry
    {
        TestHarness h;
        h.hw.mouse_send_calls = 0;
        h.hw.fail_mouse_send_at = 3;
        h.hw.fail_mouse_until = 4;  // 3:up(fail), 4:retry up(fail)
        auto doc = h.exec_json("{\"id\":2,\"cmd\":\"click\",\"x\":100,\"y\":200,\"btn\":\"right\"}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
        EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnRight);
        EXPECT_TRUE(h.watchdog.is_active());
        EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    }

    // 3. click 按下失败且二次补释亦失败：同样保守保留按下态并进入重试链
    {
        TestHarness h;
        h.hw.mouse_send_calls = 0;
        h.hw.fail_mouse_send_at = 2;
        h.hw.fail_mouse_until = 3;  // 1:move(ok), 2:down(fail), 3:recovery release(fail)
        auto doc = h.exec_json("{\"id\":3,\"cmd\":\"click\",\"x\":100,\"y\":200}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
        EXPECT_TRUE(h.watchdog.is_active());
        EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    }

    // 4. mouse_down 失败一次、立即补释成功：目标机收到释放，不留卡键态
    {
        TestHarness h;
        h.hw.mouse_send_calls = 0;
        h.hw.fail_mouse_send_at = 1;  // 1:down(fail), 2:recovery release(ok)
        auto doc = h.exec_json("{\"id\":4,\"cmd\":\"mouse_down\",\"btn\":\"left\"}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
        EXPECT_EQ(h.hw.mouse_send_calls, 2);
        EXPECT_EQ(h.hw.mouse_reports.back().buttons, 0);
        EXPECT_EQ(h.mouse.buttons_state(), 0);
        EXPECT_TRUE(!h.watchdog.is_active());
        EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
    }

    // 5. mouse_down 失败且补释亦失败：绝不乐观回滚，保守保留按下态、启动看门狗并进入重试链
    {
        TestHarness h;
        h.hw.fail_mouse_send_at = -1;
        auto doc = h.exec_json("{\"id\":5,\"cmd\":\"mouse_down\",\"btn\":\"left\"}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
        EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
        EXPECT_TRUE(h.watchdog.is_active());
        EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    }

    // 6. mouse_up 失败且二次重试亦失败：保留原按下态、不撤防看门狗并进入重试链
    {
        TestHarness h;
        EXPECT_TRUE(h.exec_json("{\"id\":6,\"cmd\":\"mouse_down\",\"btn\":\"left\"}")["ok"].as<bool>());
        h.hw.fail_mouse_send_at = -1;
        auto doc = h.exec_json("{\"id\":7,\"cmd\":\"mouse_up\",\"btn\":\"left\"}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
        EXPECT_TRUE(h.watchdog.is_active());
        EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    }

    // 7. hotkey / type 抬起失败：首次补释成功不进重试链；二次补释亦失败则纳入同一条重试链
    {
        TestHarness h;
        h.hw.kbd_send_calls = 0;
        h.hw.fail_kbd_send_at = 2;  // 1:press(ok), 2:release(fail), 3:release_all(ok)
        auto doc = h.exec_json("{\"id\":8,\"cmd\":\"hotkey\",\"keys\":[\"ctrl\",\"c\"]}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
        EXPECT_EQ(h.hw.kbd_reports.back().modifiers, 0);
        EXPECT_EQ(h.hw.kbd_reports.back().keys[0], 0);
        EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
    }
    {
        TestHarness h;
        h.hw.kbd_send_calls = 0;
        h.hw.fail_kbd_send_at = 2;
        h.hw.fail_kbd_until = 3;  // 2:release(fail), 3:release_all(fail)
        auto doc = h.exec_json("{\"id\":9,\"cmd\":\"type\",\"text\":\"a\"}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_TRUE(h.dispatcher.is_release_retry_pending());

        // 200ms 后后台 tick 重试全释放成功，自动退出重试链
        h.hw.fail_kbd_send_at = 0;
        h.hw.now_ms += kReleaseRetryIntervalMs;
        (void)h.dispatcher.tick(h.hw.now_ms);
        EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }
}

void test_hold_watchdog_renewal_and_strict_wraparound() {
    TestHarness h(10000);

    // t=1000: mouse_down("left") 启动看门狗（到期点 t=11000）
    h.hw.now_ms = 1000;
    EXPECT_TRUE(h.exec_json("{\"id\":1,\"cmd\":\"mouse_down\",\"btn\":\"left\"}")["ok"].as<bool>());
    EXPECT_TRUE(h.watchdog.is_active());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    // 无关指令绝不得续期
    h.hw.now_ms = 5000;
    EXPECT_TRUE(h.exec_json("{\"id\":2,\"cmd\":\"ping\"}")["ok"].as<bool>());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    h.hw.now_ms = 6000;
    EXPECT_TRUE(h.exec_json("{\"id\":3,\"cmd\":\"type\",\"text\":\"abc\"}")["ok"].as<bool>());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    h.hw.now_ms = 7000;
    EXPECT_TRUE(h.exec_json("{\"id\":4,\"cmd\":\"hotkey\",\"keys\":[\"ctrl\",\"c\"]}")["ok"].as<bool>());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    h.hw.now_ms = 8000;
    EXPECT_TRUE(h.exec_json("{\"id\":5,\"cmd\":\"scroll\",\"delta\":2}")["ok"].as<bool>());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    h.hw.now_ms = 8500;
    EXPECT_TRUE(h.exec_json("{\"id\":6,\"cmd\":\"click\",\"x\":100,\"y\":100,\"btn\":\"right\",\"clicks\":1}")["ok"].as<bool>());
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    h.hw.now_ms = 9000;
    EXPECT_TRUE(h.exec_json("{\"id\":7,\"cmd\":\"mouse_up\",\"btn\":\"right\"}")["ok"].as<bool>());
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    h.hw.now_ms = 9500;
    (void)h.exec_json("{bad json");
    EXPECT_EQ(h.watchdog.last_renew_ms(), 1000u);

    // t=10999 未超时，t=11000 到期自动释放全部键鼠并撤防
    EXPECT_TRUE(!h.dispatcher.tick(10999));
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
    EXPECT_TRUE(h.watchdog.is_active());

    h.hw.mouse_reports.clear();
    h.hw.kbd_reports.clear();
    EXPECT_TRUE(h.dispatcher.tick(11000));
    EXPECT_EQ(h.mouse.buttons_state(), 0);
    EXPECT_TRUE(!h.watchdog.is_active());
    EXPECT_EQ(h.dispatcher.watchdog_timeout_count(), 1u);
    EXPECT_TRUE(!h.hw.mouse_reports.empty() && h.hw.mouse_reports.back().buttons == 0);
    EXPECT_TRUE(!h.hw.kbd_reports.empty() && h.hw.kbd_reports.back().modifiers == 0);

    // 正常拖拽中 move 续期，mouse_up 撤防；非按下态 move 不启防
    h.hw.now_ms = 20000;
    EXPECT_TRUE(h.exec_json("{\"id\":8,\"cmd\":\"mouse_down\",\"btn\":\"left\"}")["ok"].as<bool>());
    h.hw.now_ms = 26000;
    EXPECT_TRUE(h.exec_json("{\"id\":9,\"cmd\":\"move\",\"x\":1000,\"y\":2000}")["ok"].as<bool>());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 26000u);
    h.hw.now_ms = 34000;
    EXPECT_TRUE(h.exec_json("{\"id\":10,\"cmd\":\"move\",\"x\":3000,\"y\":4000}")["ok"].as<bool>());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 34000u);
    EXPECT_TRUE(!h.dispatcher.tick(40000));
    h.hw.now_ms = 42000;
    EXPECT_TRUE(h.exec_json("{\"id\":11,\"cmd\":\"mouse_up\",\"btn\":\"left\"}")["ok"].as<bool>());
    EXPECT_TRUE(!h.watchdog.is_active());

    h.hw.now_ms = 43000;
    EXPECT_TRUE(h.exec_json("{\"id\":12,\"cmd\":\"move\",\"x\":5000,\"y\":5000}")["ok"].as<bool>());
    EXPECT_TRUE(!h.watchdog.is_active());

    // 多键同时按下：释对应键续期剩余按下态，全释撤防
    h.hw.now_ms = 50000;
    EXPECT_TRUE(h.exec_json("{\"id\":13,\"cmd\":\"mouse_down\",\"btn\":\"left\"}")["ok"].as<bool>());
    h.hw.now_ms = 52000;
    EXPECT_TRUE(h.exec_json("{\"id\":14,\"cmd\":\"mouse_down\",\"btn\":\"right\"}")["ok"].as<bool>());
    h.hw.now_ms = 58000;
    EXPECT_TRUE(h.exec_json("{\"id\":15,\"cmd\":\"mouse_up\",\"btn\":\"left\"}")["ok"].as<bool>());
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnRight);
    EXPECT_TRUE(h.watchdog.is_active());
    EXPECT_EQ(h.watchdog.last_renew_ms(), 58000u);
    h.hw.now_ms = 62000;
    EXPECT_TRUE(h.exec_json("{\"id\":16,\"cmd\":\"mouse_up\",\"btn\":\"right\"}")["ok"].as<bool>());
    EXPECT_EQ(h.mouse.buttons_state(), 0);
    EXPECT_TRUE(!h.watchdog.is_active());

    // 32 位 millis() 严格回绕测试（覆盖跨 0xFFFFFFFF 前后检查点，可抓出 now >= deadline 经典错法）：
    // arm=0xFFFFF000, timeout=10000 -> deadline 回绕至 0x00001710：
    // 若误写成 now >= deadline，则在回绕前 0xFFFFF001 / 0xFFFFFFF0 会立刻误判超时！
    h.hw.now_ms = 0xFFFFF000U;
    EXPECT_TRUE(h.exec_json("{\"id\":17,\"cmd\":\"mouse_down\",\"btn\":\"left\"}")["ok"].as<bool>());
    EXPECT_TRUE(!h.watchdog.is_expired(0xFFFFF000U));
    EXPECT_TRUE(!h.watchdog.is_expired(0xFFFFF001U));
    EXPECT_TRUE(!h.dispatcher.tick(0xFFFFFFF0U));
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
    EXPECT_TRUE(!h.dispatcher.tick(0xFFFFFFFFU));
    EXPECT_TRUE(!h.dispatcher.tick(0x00000000U));
    EXPECT_TRUE(!h.dispatcher.tick(0x00000010U));
    EXPECT_TRUE(!h.dispatcher.tick(0x0000170FU));
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
    EXPECT_TRUE(h.dispatcher.tick(0x00001710U));
    EXPECT_EQ(h.mouse.buttons_state(), 0);
    EXPECT_TRUE(!h.watchdog.is_active());
}

void test_release_retry_pending_blocks_interleaving_and_twdt_escalation_is_recoverable() {
    TestHarness h(10000, 5000);

    // 1. mouse_down 成功，随后协议栈卡死（mounted=true, suspended=false, HID 持续失败）
    h.hw.now_ms = 1000;
    EXPECT_TRUE(h.exec_json("{\"id\":1,\"cmd\":\"mouse_down\",\"btn\":\"left\"}")["ok"].as<bool>());
    h.hw.fail_mouse_send_at = -1;
    h.hw.fail_kbd_send_at = -1;

    // 10s 看门狗到期前：未触发释放尝试，保持喂狗
    EXPECT_TRUE(!h.dispatcher.tick(10999));
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());

    // t=11000 看门狗到期，首次释放失败：绝不撤防、不清空按下态、进入 pending_release_retry
    EXPECT_TRUE(h.dispatcher.tick(11000));
    EXPECT_EQ(h.mouse.buttons_state(), kMouseBtnLeft);
    EXPECT_TRUE(h.watchdog.is_active());
    EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());

    // 2. pending_release_retry 期间插入新动作指令：全部拒绝且 move 不得续期；ping 放行；release_all 失败不谎报 ok=true
    h.hw.now_ms = 11100;
    const uint32_t saved_renew = h.watchdog.last_renew_ms();
    const int mouse_calls_before = h.hw.mouse_send_calls;
    const char* rejected_cmds[] = {
        "{\"id\":2,\"cmd\":\"move\",\"x\":500,\"y\":500}",
        "{\"id\":3,\"cmd\":\"click\",\"x\":500,\"y\":500}",
        "{\"id\":4,\"cmd\":\"mouse_down\",\"btn\":\"right\"}",
        "{\"id\":5,\"cmd\":\"mouse_up\",\"btn\":\"left\"}",
        "{\"id\":6,\"cmd\":\"scroll\",\"delta\":1}",
        "{\"id\":7,\"cmd\":\"type\",\"text\":\"a\"}",
        "{\"id\":8,\"cmd\":\"hotkey\",\"keys\":[\"enter\"]}",
    };
    for (const char* cmd : rejected_cmds) {
        auto doc = h.exec_json(cmd);
        EXPECT_TRUE(!doc["ok"].as<bool>());
        EXPECT_EQ(std::string(doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
    }
    EXPECT_EQ(h.hw.mouse_send_calls, mouse_calls_before);
    EXPECT_EQ(h.watchdog.last_renew_ms(), saved_renew);

    // ping 仍正常回执
    {
        auto ping_doc = h.exec_json("{\"id\":9,\"cmd\":\"ping\"}");
        EXPECT_TRUE(ping_doc["ok"].as<bool>());
        EXPECT_TRUE(ping_doc["usb_mounted"].as<bool>());
    }
    // 显式 release_all 在已挂载但发送失败时回 ok=false（不谎报成功）
    {
        auto rel_doc = h.exec_json("{\"id\":10,\"cmd\":\"release_all\"}");
        EXPECT_TRUE(!rel_doc["ok"].as<bool>());
        EXPECT_EQ(std::string(rel_doc["err"].as<const char*>()), "USB_NOT_MOUNTED");
    }

    // 3. 持续每 200ms 后台重试，满 5000ms（t=16000）前保持喂狗，满 5000ms 时停喂 TWDT
    for (uint32_t t = 11200; t < 16000; t += 200) {
        (void)h.dispatcher.tick(t);
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }
    (void)h.dispatcher.tick(16000);
    EXPECT_TRUE(!h.dispatcher.should_feed_twdt());
    EXPECT_TRUE(h.dispatcher.is_release_retry_pending());

    // 4. 非单向闩锁恢复路径 A：停喂 TWDT 倒计时期间 HID 恢复 -> 下一拍释放成功并立刻恢复喂狗！
    h.hw.fail_mouse_send_at = 0;
    h.hw.fail_kbd_send_at = 0;
    (void)h.dispatcher.tick(16200);
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
    EXPECT_EQ(h.mouse.buttons_state(), 0);
    EXPECT_TRUE(!h.watchdog.is_active());

    // 恢复后新指令立刻恢复正常
    h.hw.now_ms = 16300;
    EXPECT_TRUE(h.exec_json("{\"id\":11,\"cmd\":\"move\",\"x\":100,\"y\":200}")["ok"].as<bool>());

    // 5. 非单向闩锁恢复路径 B：停喂 TWDT 期间 USB 物理拔线 -> 立刻清状态、撤防并恢复喂狗
    h.hw.now_ms = 20000;
    h.hw.fail_mouse_send_at = -1;
    h.hw.fail_kbd_send_at = -1;
    (void)h.exec_json("{\"id\":12,\"cmd\":\"mouse_down\",\"btn\":\"left\"}");
    for (uint32_t t = 20200; t <= 25000; t += 200) {
        (void)h.dispatcher.tick(t);
    }
    EXPECT_TRUE(!h.dispatcher.should_feed_twdt());
    h.hw.usb_mounted = false;
    (void)h.dispatcher.tick(25050);
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
    EXPECT_EQ(h.mouse.buttons_state(), 0);
    EXPECT_TRUE(!h.watchdog.is_active());
}

void test_usb_suspend_does_not_escalate_to_reset_and_wakes_once() {
    TestHarness h(10000, 5000);

    // 场景 1：挂起状态下发生释放失败 -> 持续重试但不升级停喂 TWDT，且单次挂起周期只尝试一次 remote_wakeup
    h.hw.now_ms = 1000;
    h.hw.usb_suspended = true;
    h.hw.fail_mouse_send_at = -1;
    h.hw.fail_kbd_send_at = -1;
    (void)h.exec_json("{\"id\":1,\"cmd\":\"mouse_down\",\"btn\":\"left\"}");
    EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    EXPECT_EQ(h.hw.remote_wakeup_calls, 1);

    // 持续挂起 12 秒（远超 5000ms 升级阈值）：仍保持喂狗，remote_wakeup 不重复刷屏
    for (uint32_t t = 1200; t <= 13000; t += 200) {
        (void)h.dispatcher.tick(t);
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }
    EXPECT_EQ(h.hw.remote_wakeup_calls, 1);

    // 退出挂起但 HID 仍卡死：从唤醒时刻 t=13200 起重新计时，满 5000ms（t=18200）才停喂 TWDT
    h.hw.usb_suspended = false;
    for (uint32_t t = 13200; t < 18200; t += 200) {
        (void)h.dispatcher.tick(t);
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }
    (void)h.dispatcher.tick(18200);
    EXPECT_TRUE(!h.dispatcher.should_feed_twdt());

    // 场景 2：已停喂 TWDT 后主机再次进入 suspend -> 立即恢复喂狗，并在新挂起周期允许再尝试一次 remote_wakeup
    h.hw.usb_suspended = true;
    (void)h.dispatcher.tick(18400);
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_EQ(h.hw.remote_wakeup_calls, 2);
}

void test_non_press_send_failure_does_not_trigger_reset() {
    // 无疑似按下态时，普通 move / scroll 失败绝不触发 pending_release_retry 或停喂 TWDT
    TestHarness h(10000, 5000);
    h.hw.fail_mouse_send_at = -1;
    for (uint32_t t = 1000; t <= 10000; t += 500) {
        h.hw.now_ms = t;
        auto doc = h.exec_json("{\"id\":1,\"cmd\":\"move\",\"x\":100,\"y\":200}");
        EXPECT_TRUE(!doc["ok"].as<bool>());
        (void)h.dispatcher.tick(t);
        EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }
}

void test_stuck_escalation_and_retry_timer_32bit_wraparound() {
    // 32 位 millis() 严格回绕测试（针对存活计时器与 200ms 重试节拍）：
    // t0 = 0xFFFFF800, stuck_ms = 5000 (0x1388) -> 到期点回绕至 0x00000B88。
    // 若存活计时器误写成 current_ms >= release_stuck_since_ms_ + hid_stuck_reset_ms_，
    // 则在回绕前第 3 次失败（0xFFFFF990 >= 0x00000B88）就会立刻误判停喂 TWDT。
    TestHarness h(10000, 5000);
    h.hw.fail_mouse_send_at = -1;
    h.hw.fail_kbd_send_at = -1;

    constexpr uint32_t kStart = 0xFFFFF800U;
    h.hw.now_ms = kStart;
    auto doc = h.exec_json("{\"id\":1,\"cmd\":\"mouse_down\",\"btn\":\"left\"}");
    EXPECT_TRUE(!doc["ok"].as<bool>());
    EXPECT_TRUE(h.dispatcher.is_release_retry_pending());
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_EQ(h.dispatcher.consecutive_release_failures(), 1u);

    // 推进到 0xFFFFFF08（9 拍 * 200ms = 1800ms，累计失败 > 3 次，仍在回绕前），必须保持喂狗
    uint32_t t = kStart;
    for (uint32_t step = 0; step < 9; ++step) {
        t = static_cast<uint32_t>(t + kReleaseRetryIntervalMs);
        (void)h.dispatcher.tick(t);
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }
    // 再推进 200ms 至 0xFFFFFFD0（已过 2000ms，回绕前最后一拍）
    t = static_cast<uint32_t>(t + kReleaseRetryIntervalMs);  // 0xFFFFFFD0 (elapsed = 2000ms)
    (void)h.dispatcher.tick(t);
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_TRUE(h.dispatcher.consecutive_release_failures() >= kHidReleaseStuckMinFailures);

    // 验证 200ms 重试节拍跨越 0xFFFFFFFF 时不提前触发（0xFFFFFFD0 + 200 = 0x00000098）
    const int calls_before_wrap = h.hw.mouse_send_calls;
    (void)h.dispatcher.tick(0xFFFFFFFFU);  // +47ms
    (void)h.dispatcher.tick(0x00000000U);  // +48ms
    (void)h.dispatcher.tick(0x00000097U);  // +199ms
    EXPECT_EQ(h.hw.mouse_send_calls, calls_before_wrap);
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());

    // 到达 +200ms（0x00000098，已过 2200ms < 5000ms）：触发一次重试，但仍不得停喂 TWDT
    t = static_cast<uint32_t>(t + kReleaseRetryIntervalMs);  // 0x00000098
    (void)h.dispatcher.tick(t);
    EXPECT_EQ(h.hw.mouse_send_calls, calls_before_wrap + 1);
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());

    // 继续按 200ms 推进至 4800ms（0x00000AC0），仍不得停喂 TWDT
    for (uint32_t elapsed = 2400; elapsed <= 4800; elapsed += kReleaseRetryIntervalMs) {
        t = static_cast<uint32_t>(kStart + elapsed);
        (void)h.dispatcher.tick(t);
        EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    }

    // 4999ms（0x00000B87，距上次重试 199ms）：仍不得停喂
    (void)h.dispatcher.tick(static_cast<uint32_t>(kStart + 4999U));
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());

    // 精确满 5000ms（0x00000B88，距上次重试 200ms）：触发停喂 TWDT
    (void)h.dispatcher.tick(static_cast<uint32_t>(kStart + 5000U));
    EXPECT_TRUE(!h.dispatcher.should_feed_twdt());

    // 跨回绕后恢复 HID 发送：下一拍释放成功并立刻恢复喂狗
    h.hw.fail_mouse_send_at = 0;
    h.hw.fail_kbd_send_at = 0;
    (void)h.dispatcher.tick(static_cast<uint32_t>(kStart + 5200U));
    EXPECT_TRUE(h.dispatcher.should_feed_twdt());
    EXPECT_TRUE(!h.dispatcher.is_release_retry_pending());
    EXPECT_EQ(h.mouse.buttons_state(), 0);
    EXPECT_TRUE(!h.watchdog.is_active());
}

}  // namespace

int main() {
    test_keymap_all_80_standard_keys();
    test_printable_ascii_all_95_chars();
    test_hid_descriptors_and_device_behavior();
    test_jsonl_line_buffer_framing_and_overflow();
    test_dispatcher_all_9_commands_success_paths();
    test_dispatcher_failure_paths_and_error_codes();
    test_mouse_and_keyboard_conservative_failure_recovery();
    test_hold_watchdog_renewal_and_strict_wraparound();
    test_release_retry_pending_blocks_interleaving_and_twdt_escalation_is_recoverable();
    test_usb_suspend_does_not_escalate_to_reset_and_wakes_once();
    test_non_press_send_failure_does_not_trigger_reset();
    test_stuck_escalation_and_retry_timer_32bit_wraparound();

    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL FIRMWARE HOST TESTS PASSED\n");
    return 0;
}
