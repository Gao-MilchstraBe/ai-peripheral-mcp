#!/usr/bin/env python3
"""第 5 阶段第 3 子项 V1–V4 手动复测助手（直接串口 + 采集卡，不经过 MCP 层）。

用法（在项目根目录执行，解释器用 mcp_server 的 venv）:
  mcp_server/.venv/bin/python tools/hwtest/vtest.py ping
  mcp_server/.venv/bin/python tools/hwtest/vtest.py move 200 500
  mcp_server/.venv/bin/python tools/hwtest/vtest.py down
  mcp_server/.venv/bin/python tools/hwtest/vtest.py up
  mcp_server/.venv/bin/python tools/hwtest/vtest.py click 700 900
  mcp_server/.venv/bin/python tools/hwtest/vtest.py release
  mcp_server/.venv/bin/python tools/hwtest/vtest.py shot v1_f1
  mcp_server/.venv/bin/python tools/hwtest/vtest.py diff v1_f1 v1_f2
  mcp_server/.venv/bin/python tools/hwtest/vtest.py hold  # 只发 move 探针组合

坐标参数一律用屏幕像素（默认 1920x1080），脚本内部换算成固件要求的 0..32767。
"""
from __future__ import annotations

import argparse
import json
import sys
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
    """屏幕像素 -> HID 绝对坐标（0..32767），按 (total-1) 映射满量程。"""
    if total <= 1:
        return 0
    v = round(px * HID_MAX / (total - 1))
    return max(0, min(HID_MAX, int(v)))


def hid_to_px(v: int, total: int) -> int:
    return round(v * (total - 1) / HID_MAX)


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


def grab_frame(cam: int, warmup: int = 5) -> np.ndarray:
    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"无法打开采集卡 /dev/video{cam}")
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN_H)
        for _ in range(warmup):
            cap.grab()
            time.sleep(0.05)
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            raise SystemExit("采集卡取帧失败")
        return frame
    finally:
        cap.release()


def save_shot(cam: int) -> Path:
    FRAMES.mkdir(parents=True, exist_ok=True)
    frame = grab_frame(cam)
    name = time.strftime("%Y%m%d_%H%M%S")
    path = FRAMES / f"{name}.jpg"
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"frame={frame.shape[1]}x{frame.shape[0]} saved={path}")
    return path


def find_shot(name: str) -> Path:
    """支持完整文件名或不带后缀的名字。"""
    if (FRAMES / name).exists():
        return FRAMES / name
    p = FRAMES / f"{name}.jpg"
    if p.exists():
        return p
    matches = sorted(FRAMES.glob(f"*{name}*.jpg"))
    if not matches:
        raise SystemExit(f"找不到帧: {name}（目录 {FRAMES}）")
    return matches[-1]


def diff_shots(a: str, b: str, thresh: int = 30) -> None:
    ia = cv2.imread(str(find_shot(a)))
    ib = cv2.imread(str(find_shot(b)))
    if ia is None or ib is None:
        raise SystemExit("读图失败")
    if ia.shape != ib.shape:
        print(f"尺寸不同: {ia.shape} vs {ib.shape}（采集卡可能重新协商）")
        ib = cv2.resize(ib, (ia.shape[1], ia.shape[0]))
    d = cv2.absdiff(ia, ib).max(axis=2)
    changed = d > thresh
    ratio = float(changed.mean())
    print(f"changed_ratio={ratio:.6f} ({int(changed.sum())} px) max_delta={int(d.max())}")
    if changed.any():
        ys, xs = np.nonzero(changed)
        print(f"bbox x[{xs.min()}..{xs.max()}] y[{ys.min()}..{ys.max()}]")
    else:
        print("bbox none（画面完全一致）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--cam", type=int, default=DEFAULT_CAM)
    ap.add_argument("--size", default="1920x1080", help="目标机分辨率，如 1920x1080")
    ns = ap.parse_args()

    global SCREEN_W, SCREEN_H
    if "x" in ns.size:
        w, h = ns.size.lower().split("x", 1)
        SCREEN_W, SCREEN_H = int(w), int(h)

    cmd = ns.cmd
    if cmd == "shot":
        save_shot(ns.cam)
        return 0
    if cmd == "diff":
        if len(ns.args) != 2:
            raise SystemExit("用法: diff NAME1 NAME2")
        diff_shots(ns.args[0], ns.args[1])
        return 0

    link = Link(ns.port)
    try:
        if cmd == "ping":
            print(json.dumps(link.send({"cmd": "ping"}), ensure_ascii=False))
        elif cmd == "move":
            px, py = int(ns.args[0]), int(ns.args[1])
            r = link.send({"cmd": "move", "x": px_to_hid(px, SCREEN_W), "y": px_to_hid(py, SCREEN_H)})
            print(json.dumps(r, ensure_ascii=False), f"(px {px},{py})")
        elif cmd == "down":
            btn = ns.args[0] if ns.args else "left"
            print(json.dumps(link.send({"cmd": "mouse_down", "btn": btn}), ensure_ascii=False))
        elif cmd == "up":
            btn = ns.args[0] if ns.args else "left"
            print(json.dumps(link.send({"cmd": "mouse_up", "btn": btn}), ensure_ascii=False))
        elif cmd == "click":
            px, py = int(ns.args[0]), int(ns.args[1])
            btn = ns.args[2] if len(ns.args) > 2 else "left"
            r = link.send({"cmd": "click", "x": px_to_hid(px, SCREEN_W), "y": px_to_hid(py, SCREEN_H), "btn": btn, "clicks": 1})
            print(json.dumps(r, ensure_ascii=False), f"(px {px},{py})")
        elif cmd == "release":
            print(json.dumps(link.send({"cmd": "release_all"}), ensure_ascii=False))
        elif cmd == "hold":
            # 纯 move 探针组合（不带任何按键），用于判断拖拽捕获是否残留
            for px, py in [(200, 500), (700, 90), (900, 300)]:
                r = link.send({"cmd": "move", "x": px_to_hid(px, SCREEN_W), "y": px_to_hid(py, SCREEN_H)})
                print(f"move px({px},{py}) -> {json.dumps(r, ensure_ascii=False)}")
                time.sleep(0.4)
        else:
            raise SystemExit(f"未知命令: {cmd}")
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
