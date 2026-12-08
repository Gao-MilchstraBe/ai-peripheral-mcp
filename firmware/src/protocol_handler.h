#pragma once

#include <cstddef>
#include <cstdint>

#include "hid_abs_mouse.h"
#include "hid_keyboard.h"
#include "hold_watchdog.h"

namespace ai_peripheral {

// JSONL 单行最大长度（含末尾 '\n'，详见docs/design-v0.1.md 第 4.1 节）
constexpr size_t kMaxJsonLineBytes = 512;

// 滚轮合法范围（第 4.2 节）
constexpr int32_t kScrollDeltaMin = -127;
constexpr int32_t kScrollDeltaMax = 127;

// 释放失败后的后台重试节拍与存活升级阈值（均为占位值，待硬件到货后上板实测标定）：
// - 仅在 USB 已挂载、未挂起（!tud_suspended()）且存在疑似按下态/pending_release_retry 时才允许计时升级；
// - 超过 kHidReleaseStuckResetMs 且连续失败 >= kHidReleaseStuckMinFailures 后停止喂 TWDT，
//   由硬件 TWDT 复位重枚举作为最后兜底；停止喂狗非单向闩锁，倒计时期间若释放成功/拔线/挂起即立刻恢复喂狗。
// - 停喂判定随 kReleaseRetryIntervalMs（200ms）重试节拍推进，实际触发时间最多可能晚约 199ms。
constexpr uint32_t kReleaseRetryIntervalMs = 200;
constexpr uint32_t kHidReleaseStuckResetMs = 5000;
constexpr uint32_t kHidReleaseStuckMinFailures = 3;

/**
 * 串口 JSONL 行缓冲器：
 * - 单行总字节数（含末尾 '\n'）上限 512 字节；
 * - 兼容剥离紧邻 '\n' 前的单个 '\r'，正文中出现孤立 '\r' 或 NUL('\0') 标记为非法帧；
 * - 超长行自动丢弃剩余字节直到 '\n'，并上报一次 overflowed=true 事件以回执 INVALID_JSON。
 */
class JsonlLineBuffer {
public:
    enum class FeedResult : uint8_t {
        kNeedMore = 0,
        kLineReady = 1,
        kLineOverflow = 2,
        kLineMalformed = 3,
    };

    void reset() {
        len_ = 0;
        overflow_ = false;
        malformed_ = false;
    }

    FeedResult feed_byte(uint8_t byte) {
        if (byte == '\n') {
            if (overflow_) {
                reset();
                return FeedResult::kLineOverflow;
            }
            if (malformed_) {
                reset();
                return FeedResult::kLineMalformed;
            }
            // 剥离紧邻 '\n' 前的单个 '\r'（CRLF 兼容）
            if (len_ > 0 && buf_[len_ - 1] == '\r') {
                --len_;
            }
            // 检查正文中是否仍夹带 '\r'
            for (size_t i = 0; i < len_; ++i) {
                if (buf_[i] == '\r') {
                    reset();
                    return FeedResult::kLineMalformed;
                }
            }
            buf_[len_] = '\0';
            last_len_ = len_;
            len_ = 0;
            return FeedResult::kLineReady;
        }

        if (overflow_) {
            return FeedResult::kNeedMore;
        }

        // 正文中出现 NUL 字节按非法帧处理，但仍继续吃到 '\n' 避免错位
        if (byte == '\0') {
            malformed_ = true;
            return FeedResult::kNeedMore;
        }

        // kMaxJsonLineBytes 包含末尾 '\n'，故 '\n' 之前最多容纳 kMaxJsonLineBytes - 1 字节
        if (len_ >= kMaxJsonLineBytes - 1) {
            overflow_ = true;
            len_ = 0;
            return FeedResult::kNeedMore;
        }

        buf_[len_++] = static_cast<char>(byte);
        return FeedResult::kNeedMore;
    }

    const char* line_data() const { return buf_; }
    size_t line_length() const { return last_len_; }

private:
    char buf_[kMaxJsonLineBytes] = {};
    size_t len_ = 0;
    size_t last_len_ = 0;
    bool overflow_ = false;
    bool malformed_ = false;
};

/**
 * 固件运行时依赖钩子（用于解耦 ESP32 硬件时钟/USB 状态与宿主机单元测试）。
 */
struct SystemHooks {
    bool (*is_usb_mounted)(void* ctx) = nullptr;
    bool (*is_usb_suspended)(void* ctx) = nullptr;
    bool (*request_remote_wakeup)(void* ctx) = nullptr;
    uint64_t (*uptime_ms)(void* ctx) = nullptr;
    uint32_t (*now_ms)(void* ctx) = nullptr;
    const char* fw_version = "0.1.0";
    void* ctx = nullptr;

    constexpr SystemHooks() = default;
    constexpr SystemHooks(
        bool (*mounted_fn)(void*),
        bool (*suspended_fn)(void*),
        bool (*wakeup_fn)(void*),
        uint64_t (*uptime_fn)(void*),
        uint32_t (*now_fn)(void*),
        const char* fw,
        void* user_ctx)
        : is_usb_mounted(mounted_fn),
          is_usb_suspended(suspended_fn),
          request_remote_wakeup(wakeup_fn),
          uptime_ms(uptime_fn),
          now_ms(now_fn),
          fw_version(fw),
          ctx(user_ctx) {}
};

/**
 * JSONL 指令解析、9 条命令分发、错误回执、软件看门狗与释放恢复/存活升级状态机。
 */
class CommandDispatcher {
public:
    CommandDispatcher(
        HidAbsMouse& mouse,
        HidKeyboard& keyboard,
        HoldWatchdog& hold_watchdog,
        const SystemHooks& hooks,
        uint32_t hid_stuck_reset_ms = kHidReleaseStuckResetMs);

    /**
     * 处理一条已收齐的 JSONL 行，并将单行 JSONL 回执（以 '\n' 结尾）写入 out_buf。
     * 返回写入的字节数（不含末尾 '\0'）。
     */
    size_t handle_line(
        const char* line,
        size_t len,
        char* out_buf,
        size_t out_cap);

    /**
     * 构造超长/非法控制字节导致的 INVALID_JSON 回执。
     */
    size_t format_framing_error(
        const char* message,
        char* out_buf,
        size_t out_cap) const;

    /**
     * 主循环周期推进：
     * 1. 检测 USB 拔线时清空本地按下态、撤防看门狗并恢复 TWDT 喂狗；
     * 2. 检测 USB suspend 时暂停卡死升级计时并保持 TWDT 喂狗（绝不因目标机休眠误复位）；
     * 3. 若处于 pending_release_retry，按 kReleaseRetryIntervalMs 持续重试全释放（含 TWDT 倒计时期间）；
     * 4. 软件看门狗超时后触发全释放，若释放失败则保持启防并进入后台重试与存活升级链。
     * 返回本次 tick 是否触发了软件看门狗到期事件。
     */
    bool tick(uint32_t current_ms);

    /**
     * 尝试释放全部键鼠：
     * - USB 未挂载时清理本地按下态与恢复态、撤防看门狗并返回 true；
     * - USB 已挂载时同时发送键盘与鼠标全释放报告，两者均成功才清状态撤防并返回 true；
     *   任一失败则保守保留按下态并进入 pending_release_retry，返回 false。
     */
    bool attempt_release_all(uint32_t current_ms);

    bool is_release_retry_pending() const { return pending_release_retry_; }
    bool should_feed_twdt() const { return !twdt_feed_inhibited_; }
    uint32_t watchdog_timeout_count() const { return watchdog_timeout_count_; }
    uint32_t consecutive_release_failures() const { return consecutive_release_failures_; }

private:
    bool is_usb_mounted() const;
    bool is_usb_suspended() const;
    bool request_remote_wakeup() const;
    uint64_t uptime_ms() const;
    uint32_t now_ms() const;

    void clear_recovery_and_stuck_state();
    void note_release_failure(uint32_t current_ms);

    size_t write_ok(
        bool has_id,
        int64_t req_id,
        char* out_buf,
        size_t out_cap) const;

    size_t write_ping_ok(
        bool has_id,
        int64_t req_id,
        char* out_buf,
        size_t out_cap) const;

    size_t write_error(
        bool has_id,
        int64_t req_id,
        const char* err_code,
        const char* msg,
        char* out_buf,
        size_t out_cap) const;

    HidAbsMouse& mouse_;
    HidKeyboard& keyboard_;
    HoldWatchdog& hold_watchdog_;
    SystemHooks hooks_;
    uint32_t hid_stuck_reset_ms_;

    bool prev_usb_mounted_ = false;
    bool prev_usb_suspended_ = false;

    bool pending_release_retry_ = false;
    uint32_t last_release_retry_ms_ = 0;

    bool release_stuck_timer_active_ = false;
    uint32_t release_stuck_since_ms_ = 0;
    uint32_t consecutive_release_failures_ = 0;
    bool twdt_feed_inhibited_ = false;
    bool remote_wakeup_attempted_in_suspend_ = false;

    uint32_t watchdog_timeout_count_ = 0;
};

}  // namespace ai_peripheral
