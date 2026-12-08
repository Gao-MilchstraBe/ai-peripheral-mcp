/**
 * 宿主机 JSONL stdio 固件桩（复现 firmware/src 真实协议分发与行缓冲），
 * 供 firmware/test/verify_py_cpp_wire.py 与 Python SerialTransport 做双端线级互通验证。
 */

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "hid_abs_mouse.h"
#include "hid_keyboard.h"
#include "hold_watchdog.h"
#include "protocol_handler.h"

using namespace ai_peripheral;

namespace {

struct SimState {
    bool usb_mounted = true;
    bool usb_suspended = false;
    uint32_t now_ms = 5000;
    uint64_t uptime_ms = 5000;
};

bool sim_send_mouse(const HidAbsMouseReport&, void*) { return true; }
bool sim_send_kbd(const HidKeyboardReport&, void*) { return true; }
void sim_delay(uint32_t, void*) {}
bool sim_mounted(void* ctx) { return static_cast<SimState*>(ctx)->usb_mounted; }
bool sim_suspended(void* ctx) { return static_cast<SimState*>(ctx)->usb_suspended; }
bool sim_wakeup(void*) { return true; }
uint64_t sim_uptime(void* ctx) { return static_cast<SimState*>(ctx)->uptime_ms; }
uint32_t sim_now(void* ctx) { return static_cast<SimState*>(ctx)->now_ms; }

}  // namespace

int main(int argc, char** argv) {
    SimState state;
    if (argc > 1 && std::strcmp(argv[1], "--unmounted") == 0) {
        state.usb_mounted = false;
    }

    HidAbsMouse mouse(&sim_send_mouse, &sim_delay, &state);
    HidKeyboard kbd(&sim_send_kbd, &sim_delay, &state);
    HoldWatchdog wdt(kMouseHoldWatchdogMs);
    SystemHooks hooks{
        &sim_mounted,
        &sim_suspended,
        &sim_wakeup,
        &sim_uptime,
        &sim_now,
        "0.1.0",
        &state};
    CommandDispatcher dispatcher(mouse, kbd, wdt, hooks);
    JsonlLineBuffer line_buf;

    int ch = 0;
    while ((ch = std::getchar()) != EOF) {
        const auto res = line_buf.feed_byte(static_cast<uint8_t>(ch));
        if (res == JsonlLineBuffer::FeedResult::kNeedMore) {
            continue;
        }
        char out[kMaxJsonLineBytes + 1] = {};
        size_t n = 0;
        if (res == JsonlLineBuffer::FeedResult::kLineOverflow) {
            n = dispatcher.format_framing_error("JSONL line exceeds 512 byte limit", out, sizeof(out));
        } else if (res == JsonlLineBuffer::FeedResult::kLineMalformed) {
            n = dispatcher.format_framing_error("Malformed JSONL framing", out, sizeof(out));
        } else {
            n = dispatcher.handle_line(line_buf.line_data(), line_buf.line_length(), out, sizeof(out));
        }
        std::fwrite(out, 1, n, stdout);
        std::fflush(stdout);
        state.now_ms += 10;
        state.uptime_ms += 10;
        (void)dispatcher.tick(state.now_ms);
    }
    return 0;
}
