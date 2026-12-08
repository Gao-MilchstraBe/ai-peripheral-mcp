#pragma once

#include <cstdint>

namespace ai_peripheral {

// 占位值：默认 10s，仅约束跨指令持续按下态（mouse_down），
// 硬件到货后须按docs/design-v0.1.md 4.1 节对照单次合法最长拖拽耗时实测标定，
// 不得按键盘连发延迟缩短。
constexpr uint32_t kMouseHoldWatchdogMs = 10000;

/**
 * 固件按下态软件看门狗（无符号时间差实现，天然免疫 32 位 millis() 回绕）。
 *
 * 续期约束（第 4.1 节）：
 * - 仅在 mouse_down 启动/续期；
 * - 仅对仍属于同一按下姿态的指令续期（拖拽中的 move、对应键的 mouse_up）；
 * - release_all 或所有按键抬起时撤防（disarm）；
 * - ping / type / hotkey / click / scroll / 非法指令绝不得调用续期。
 */
class HoldWatchdog {
public:
    explicit HoldWatchdog(uint32_t timeout_ms = kMouseHoldWatchdogMs)
        : timeout_ms_(timeout_ms == 0 ? kMouseHoldWatchdogMs : timeout_ms) {}

    void arm_or_renew(uint32_t now_ms) {
        active_ = true;
        last_renew_ms_ = now_ms;
    }

    void renew_if_active(uint32_t now_ms) {
        if (active_) {
            last_renew_ms_ = now_ms;
        }
    }

    void disarm() {
        active_ = false;
        last_renew_ms_ = 0;
    }

    bool is_active() const { return active_; }
    uint32_t timeout_ms() const { return timeout_ms_; }
    uint32_t last_renew_ms() const { return last_renew_ms_; }

    uint32_t elapsed_ms(uint32_t now_ms) const {
        if (!active_) {
            return 0;
        }
        return static_cast<uint32_t>(now_ms - last_renew_ms_);
    }

    bool is_expired(uint32_t now_ms) const {
        if (!active_) {
            return false;
        }
        return static_cast<uint32_t>(now_ms - last_renew_ms_) >= timeout_ms_;
    }

private:
    uint32_t timeout_ms_;
    bool active_ = false;
    uint32_t last_renew_ms_ = 0;
};

}  // namespace ai_peripheral
