#!/usr/bin/env python3
"""第 6 阶段专用手动测试助手：直接串口 + 采集卡连续帧计时，不经过 MCP 层。

用途：
- holdwatch：mouse_down 后完全停喂，连续采帧记录目标机画面变化（用选区是否还在
  跟随测试用鼠标来判断「松开时刻」）；可选在第 N 秒发一次 ping（测「无关指令不续期」）。
- storm：mouse_down 后每 interval 秒发一次同姿态 move（测「拖拽中 move 续期」），到点 release。
- type / hotkey / move / down / up / release / ping：单条指令 + 墙钟耗时。

用法（项目根目录，解释器用 mcp_server 的 venv）：
  mcp_server/.venv/bin/python tools/hwtest/p6.py ping
  mcp_server/.venv/bin/python tools/hwtest/p6.py holdwatch 300 80 --secs 11.5
  mcp_server/.venv/bin/python tools/hwtest/p6.py holdwatch 300 80 --secs 13 --ping-at 5
  mcp_server/.venv/bin/python tools/hwtest/p6.py storm 20 80 --secs 16
  mcp_server/.venv/bin/python tools/hwtest/p6.py type "abc123"
  mcp_server/.venv/bin/python tools/hwtest/p6.py hotkey ctrl,c

坐标参数用屏幕像素（默认 1920x1080），内部换算为固件要求的 0..32767。
本脚本只做测试观测，不改固件与 MCP 代码。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import serial

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "frames"
DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_CAM = 4
BAUD = 115200
SCREEN_W = 1920
SCREEN_H = 1080
HID_MAX = 32767


def px_to_hid(px: int, total: int) -> int:
    if total <= 1:
        return 0
    return max(0, min(HID_MAX, int(round(px * HID_MAX / (total - 1)))))


class Link:
    def __init__(self, port: str, timeout: float = 3.0):
        self.ser = serial.Serial(port, BAUD, timeout=0.2)
        self.timeout = timeout
        self.next_id = 1

    def close(self) -> None:
        self.ser.close()

    def send(self, payload: dict) -> dict:
        rid = self.next_id
        self.next_id += 1
        payload = {"id": rid, **payload}
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode()
        self.ser.reset_input_buffer()
        self.ser.write(line)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            try:
                reply = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            if reply.get("id") == rid:
                return reply
        return {"id": rid, "ok": False, "err": "NO_REPLY", "sent": payload}


# ---------- 采集帧：蓝选区变化检测（用于判断目标机是否还认为左键按住） ----------

def blue_mask(frame: np.ndarray) -> np.ndarray:
    """Windows 选中高亮（默认 #0078D7 类蓝）的粗检测。BGR 顺序。"""
    b, g, r = frame[:, :, 0].astype(np.int16), frame[:, :, 1].astype(np.int16), frame[:, :, 2].astype(np.int16)
    return (b > 140) & (r < 110) & (b - r > 60) & (b - g > 40) & (g > 60)


class Recorder:
    """连续采帧，记录蓝选区掩码的变化事件（时间戳 + 变化像素数 + bbox）。"""

    def __init__(self, cam: int, t0: float, log_path: Path, mode: str = "blue"):
        self.cam = cam
        self.t0 = t0
        self.log_path = log_path
        self.mode = mode
        self.events: list[tuple[float, float, tuple[int, int, int, int] | None]] = []
        self.frames = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._cap = None
        self._opened = threading.Event()

    def start(self) -> None:
        self.thread.start()
        self._opened.wait(5)

    def rebase(self, t0: float) -> None:
        """把计时零点移到此刻，并丢弃此前的事件（采集卡初始化期间的噪声）。"""
        self.t0 = t0
        self.events.clear()

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.cam, cv2.CAP_V4L2)
        self._cap = cap
        if not cap.isOpened():
            print("[rec] 无法打开采集卡", file=sys.stderr)
            self._opened.set()
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN_H)
        for _ in range(5):
            cap.grab()
        self._opened.set()
        prev_mask = None
        prev_gray = None
        saved = 0
        while not self.stop.is_set():
            if not cap.grab():
                time.sleep(0.005)
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            t = time.monotonic() - self.t0
            self.frames += 1
            events = []
            if self.mode == "blue":
                mask = blue_mask(frame)
                if prev_mask is not None:
                    d = mask ^ prev_mask
                    cnt = int(d.sum())
                    if cnt >= 30:
                        ys, xs = np.nonzero(d)
                        events.append((round(t, 3), float(cnt), (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
                prev_mask = mask
            else:  # scene：整屏灰度变化（例如最小化窗口）
                small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    d = cv2.absdiff(gray, prev_gray)
                    ch = d > 25
                    ratio = float(ch.mean())
                    if ratio > 0.002:
                        ys, xs = np.nonzero(ch)
                        bbox = (int(xs.min()) * 4, int(ys.min()) * 4, int(xs.max()) * 4, int(ys.max()) * 4)
                        events.append((round(t, 3), round(ratio, 4), bbox))
                prev_gray = gray
            if events:
                self.events.extend(events)
                if saved < 10:
                    FRAMES.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(FRAMES / f"p6_ev_{self.mode}_t{t:.2f}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                    saved += 1
        cap.release()

    def stop_and_report(self) -> None:
        self.stop.set()
        self.thread.join(3)
        if self.frames:
            print(f"[rec] 帧数={self.frames}")
        if self.events:
            print(f"[rec] {self.mode} 事件 {len(self.events)} 次：首次 t={self.events[0][0]}s，最后一次 t={self.events[-1][0]}s")
            for t, metric, bbox in self.events[-8:]:
                print(f"[rec]   t={t:>7.3f}s metric={metric} bbox={bbox}")
            gaps = []
            for i in range(1, len(self.events)):
                gaps.append((self.events[i][0] - self.events[i - 1][0], self.events[i - 1][0], self.events[i][0]))
            if gaps:
                g, a, b = max(gaps)
                print(f"[rec] 最大静默间隔 {g:.3f}s（{a:.3f}s → {b:.3f}s）")
        else:
            print("[rec] 未检测到蓝选区变化（选区检测可能不适用本场景或未产生选区）")
        try:
            with self.log_path.open("w") as f:
                for t, cnt, bbox in self.events:
                    f.write(f"{t},{cnt},{bbox}\n")
        except OSError as e:
            print(f"[rec] 写日志失败: {e}")


def cmd_holdwatch(link: Link, ns) -> int:
    px, py = int(ns.args[0]), int(ns.args[1])
    secs = float(ns.secs)
    ping_at = ns.ping_at
    probe_at = ns.probe_at
    FRAMES.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    t0 = time.monotonic()
    mv = link.send({"cmd": "move", "x": px_to_hid(px, SCREEN_W), "y": px_to_hid(py, SCREEN_H)})
    print(f"t={time.monotonic()-t0:6.3f} move px({px},{py}) -> {json.dumps(mv, ensure_ascii=False)}")
    time.sleep(0.2)
    rec = Recorder(ns.cam, time.monotonic(), FRAMES / f"p6_hold_{stamp}.csv", mode=ns.mode)
    rec.start()
    t0 = time.monotonic()  # 采集卡就绪后，以 mouse_down 发起点为计时零点
    rec.rebase(t0)
    r = link.send({"cmd": "mouse_down", "btn": "left"})
    print(f"t={time.monotonic()-t0:6.3f} mouse_down -> {json.dumps(r, ensure_ascii=False)}")
    if not r.get("ok"):
        print("mouse_down 失败，测试中止（不重发）")
        return 1
    sent_ping = sent_probe = sent_type = False
    while True:
        el = time.monotonic() - t0
        if ping_at is not None and not sent_ping and el >= ping_at:
            pr = link.send({"cmd": "ping"})
            sent_ping = True
            print(f"t={el:6.3f} ping -> {json.dumps(pr, ensure_ascii=False)}（不得续期看门狗）")
        if ns.type_at is not None and not sent_type and el >= ns.type_at:
            tr = link.send({"cmd": "type", "text": ns.type_text})
            sent_type = True
            print(f"t={el:6.3f} type({ns.type_text!r}) -> {json.dumps(tr, ensure_ascii=False)}（不得续期看门狗）")
        if probe_at is not None and not sent_probe and el >= probe_at:
            qx, qy = int(ns.probe_at[0]), int(ns.probe_at[1])
            mr = link.send({"cmd": "move", "x": px_to_hid(qx, SCREEN_W), "y": px_to_hid(qy, SCREEN_H)})
            sent_probe = True
            print(f"t={el:6.3f} probe move px({qx},{qy}) -> {json.dumps(mr, ensure_ascii=False)}")
        if el >= secs:
            break
        time.sleep(0.02)
    rr = link.send({"cmd": "release_all"})
    print(f"t={time.monotonic()-t0:6.3f} 收尾 release_all -> {json.dumps(rr, ensure_ascii=False)}")
    pr = link.send({"cmd": "ping"})
    print(f"t={time.monotonic()-t0:6.3f} 收尾 ping -> {json.dumps(pr, ensure_ascii=False)}")
    time.sleep(0.3)
    rec.stop_and_report()
    print("判定提示：选区最后一次变化之后即不再跟随 = 看门狗松开时刻。")
    return 0


def cmd_storm(link: Link, ns) -> int:
    px, py = int(ns.args[0]), int(ns.args[1])
    secs = float(ns.secs)
    interval = float(ns.interval)
    path = [(200, 80), (500, 80), (500, 110), (800, 140), (800, 170), (1000, 200)]
    t0 = time.monotonic()
    mv = link.send({"cmd": "move", "x": px_to_hid(px, SCREEN_W), "y": px_to_hid(py, SCREEN_H)})
    print(f"t={time.monotonic()-t0:6.3f} move px({px},{py}) -> {json.dumps(mv, ensure_ascii=False)}")
    time.sleep(0.15)
    FRAMES.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rec = Recorder(ns.cam, time.monotonic(), FRAMES / f"p6_storm_{stamp}.csv", mode=ns.mode)
    rec.start()
    t0 = time.monotonic()
    rec.rebase(t0)
    r = link.send({"cmd": "mouse_down", "btn": "left"})
    print(f"t={time.monotonic()-t0:6.3f} mouse_down -> {json.dumps(r, ensure_ascii=False)}")
    if not r.get("ok"):
        print("mouse_down 失败，测试中止（不重发）")
        return 1
    i = 0
    while True:
        el = time.monotonic() - t0
        if el >= secs:
            break
        qx, qy = path[i % len(path)]
        mr = link.send({"cmd": "move", "x": px_to_hid(qx, SCREEN_W), "y": px_to_hid(qy, SCREEN_H)})
        print(f"t={time.monotonic()-t0:6.3f} move px({qx},{qy}) -> {json.dumps(mr, ensure_ascii=False)}")
        i += 1
        time.sleep(interval)
    rr = link.send({"cmd": "release_all"})
    print(f"t={time.monotonic()-t0:6.3f} 收尾 release_all -> {json.dumps(rr, ensure_ascii=False)}")
    pr = link.send({"cmd": "ping"})
    print(f"t={time.monotonic()-t0:6.3f} 收尾 ping -> {json.dumps(pr, ensure_ascii=False)}")
    time.sleep(0.3)
    rec.stop_and_report()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--cam", type=int, default=DEFAULT_CAM)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--secs", type=float, default=12.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--ping-at", type=float, default=None)
    ap.add_argument("--probe-at", nargs=2, type=int, default=None)
    ap.add_argument("--mode", choices=["blue", "scene"], default="blue")
    ap.add_argument("--type-at", type=float, default=None)
    ap.add_argument("--type-text", default="s6 ping probe")
    ns = ap.parse_args()

    global SCREEN_W, SCREEN_H
    if "x" in ns.size:
        w, h = ns.size.lower().split("x", 1)
        SCREEN_W, SCREEN_H = int(w), int(h)

    cmd = ns.cmd
    link = None if cmd == "help" else Link(ns.port)
    try:
        if cmd == "ping":
            print(json.dumps(link.send({"cmd": "ping"}), ensure_ascii=False))
        elif cmd == "down":
            btn = ns.args[0] if ns.args else "left"
            print(json.dumps(link.send({"cmd": "mouse_down", "btn": btn}), ensure_ascii=False))
        elif cmd == "up":
            btn = ns.args[0] if ns.args else "left"
            print(json.dumps(link.send({"cmd": "mouse_up", "btn": btn}), ensure_ascii=False))
        elif cmd == "move":
            px, py = int(ns.args[0]), int(ns.args[1])
            t = time.monotonic()
            r = link.send({"cmd": "move", "x": px_to_hid(px, SCREEN_W), "y": px_to_hid(py, SCREEN_H)})
            print(f"{time.monotonic()-t:.3f}s {json.dumps(r, ensure_ascii=False)} px({px},{py})")
        elif cmd == "release":
            print(json.dumps(link.send({"cmd": "release_all"}), ensure_ascii=False))
        elif cmd == "scroll":
            delta = int(ns.args[0]) if ns.args else -1
            t = time.monotonic()
            r = link.send({"cmd": "scroll", "delta": delta})
            print(f"{time.monotonic()-t:.3f}s {json.dumps(r, ensure_ascii=False)} delta={delta}")
        elif cmd == "type":
            text = ns.args[0] if ns.args else ""
            t = time.monotonic()
            r = link.send({"cmd": "type", "text": text}, )
            print(f"{time.monotonic()-t:.3f}s {json.dumps(r, ensure_ascii=False)} len={len(text)}")
        elif cmd == "hotkey":
            keys = ns.args[0].split(",") if ns.args else []
            t = time.monotonic()
            r = link.send({"cmd": "hotkey", "keys": keys})
            print(f"{time.monotonic()-t:.3f}s {json.dumps(r, ensure_ascii=False)} keys={keys}")
        elif cmd == "holdwatch":
            if len(ns.args) < 2:
                raise SystemExit("用法: holdwatch X Y [--secs 11.5] [--ping-at 5] [--probe-at X Y]")
            return cmd_holdwatch(link, ns)
        elif cmd == "storm":
            if len(ns.args) < 2:
                raise SystemExit("用法: storm X Y [--secs 16] [--interval 2]")
            return cmd_storm(link, ns)
        else:
            raise SystemExit(f"未知命令: {cmd}")
    finally:
        if link is not None:
            link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
