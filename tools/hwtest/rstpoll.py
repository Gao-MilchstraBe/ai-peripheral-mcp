#!/usr/bin/env python3
"""第 6 阶段子项 6：RST 裸重枚举参考 — 连续 ping 取时间线。

在项目根目录执行:
  mcp_server/.venv/bin/python tools/hwtest/rstpoll.py --secs 90 --interval 0.2

输出: 每次 ping 的 相对时刻 / 往返耗时 / uptime_ms / usb_mounted，
      并在结束时汇总: 超时窗口、uptime 前后值、重枚举断档时长。
"""
from __future__ import annotations

import argparse
import json
import time

import serial

DEFAULT_PORT = "/dev/ttyACM0"
BAUD = 115200


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--secs", type=float, default=90.0)
    ap.add_argument("--interval", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=0.45)
    ns = ap.parse_args()

    ser = serial.Serial(ns.port, BAUD, timeout=0.05)
    t0 = time.monotonic()
    next_id = 1
    rows = []  # (t, ok, rtt, uptime, mounted)
    last_print = 0.0
    print(f"# poll start {time.strftime('%H:%M:%S')} secs={ns.secs} interval={ns.interval}")

    while True:
        t = time.monotonic() - t0
        if t > ns.secs:
            break
        rid = next_id
        next_id += 1
        payload = {"id": rid, "cmd": "ping"}
        line = (json.dumps(payload) + "\n").encode()
        try:
            ser.reset_input_buffer()
            ser.write(line)
        except serial.SerialException as e:
            rows.append((t, False, float("nan"), None, None))
            print(f"{t:8.3f}  SERIAL_ERR {e}")
            time.sleep(ns.interval)
            continue
        ta = time.monotonic()
        reply = None
        deadline = ta + ns.timeout
        while time.monotonic() < deadline:
            try:
                raw = ser.readline()
            except serial.SerialException:
                break
            if not raw:
                continue
            try:
                obj = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            if obj.get("id") == rid:
                reply = obj
                break
        rtt = time.monotonic() - ta
        if reply is None:
            rows.append((t, False, rtt, None, None))
            print(f"{t:8.3f}  NO_REPLY rtt={rtt:.3f}")
        else:
            ok = bool(reply.get("ok", True))
            up = reply.get("uptime_ms")
            mounted = reply.get("usb_mounted")
            rows.append((t, ok, rtt, up, mounted))
            # 每 1 秒打一行，另打印每一行（90 秒 = 约 450 行，可接受）
            print(f"{t:8.3f}  ok={int(ok)} rtt={rtt:.3f} uptime_ms={up} mounted={mounted}")
        # 对齐到下一个 interval
        sleep = ns.interval - (time.monotonic() - t0 - t)
        if sleep > 0:
            time.sleep(sleep)

    ser.close()

    # ---- 汇总 ----
    print("\n# ---- summary ----")
    ok_rows = [r for r in rows if r[1] and r[3] is not None]
    bad_rows = [r for r in rows if not r[1] or r[3] is None]
    print(f"total={len(rows)} ok={len(ok_rows)} bad={len(bad_rows)}")

    # 断档: 连续失败段
    start = None
    gaps = []
    for r in rows:
        if r[3] is None:
            if start is None:
                start = r
            end = r
        else:
            if start is not None:
                gaps.append((start, end))
                start = None
    if start is not None:
        gaps.append((start, end))
    for s, e in gaps:
        print(f"GAP {s[0]:.3f}s -> {e[0]:.3f}s  (~{e[0]-s[0]+ns.interval:.2f}s no reply)")

    # uptime 回退检测（复位标志）
    prev = None
    for r in ok_rows:
        if prev is not None and r[3] < prev[3] - 1000:
            print(f"UPTIME RESET at {r[0]:.3f}s: {prev[3]} -> {r[3]} (t_prev={prev[0]:.3f})")
        prev = r
    if ok_rows:
        first = ok_rows[0]
        last = ok_rows[-1]
        print(f"first ok t={first[0]:.3f} uptime={first[3]}")
        print(f"last  ok t={last[0]:.3f} uptime={last[3]}")
    # mounted 变化
    prevm = None
    for r in rows:
        if r[4] is not None:
            if prevm is not None and r[4] != prevm:
                print(f"MOUNTED change at {r[0]:.3f}s: {prevm} -> {r[4]}")
            prevm = r[4]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
