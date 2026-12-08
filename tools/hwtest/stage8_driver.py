#!/usr/bin/env python3
"""第 8 阶段测试驱动：一次服务会话内按步骤调用 MCP 工具并落盘取证。

用法：
  # 落点标定：依次 move 到 9 个归一化目标点与 4 个角，每步取 region 原帧 PNG
  mcp_server/.venv/bin/python tools/hwtest/stage8_driver.py calib --outdir /tmp/s8/calib

  # 单张全屏截图（受 PERIPHERAL_FULL_SCREENSHOT_WIDTH 控制输出宽度）
  PERIPHERAL_FULL_SCREENSHOT_WIDTH=1920 ... stage8_driver.py shot --outdir /tmp/s8/shot1920

  # 按 JSON 步骤执行任意工具序列，每步可保存截图
  ... stage8_driver.py run --outdir /tmp/s8/run --spec steps.json

steps.json 示例：
  [{"tool": "device_status"},
   {"tool": "screenshot", "save": "before.jpg"},
   {"tool": "mouse_click", "args": {"x": 500, "y": 500}},
   {"tool": "screenshot", "args": {"region": [400, 400, 600, 600]}, "save": "after.png"}]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import signal
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "mcp_server"

CALIB_POINTS = [
    (100, 100), (500, 100), (900, 100),
    (100, 500), (500, 500), (900, 500),
    (100, 900), (500, 900), (900, 900),
]
# 角点取 0.5% 内缩：exact (0,0)/(1000,1000) 时箭头本体全部在屏幕外，看不到光标；
# 内缩 5 个单位仍属「四角可达」，且可量到光标。
CORNERS = [(5, 5), (995, 5), (5, 995), (995, 995)]


def _texts(res) -> list[str]:
    out = []
    for item in res.content or []:
        text = getattr(item, "text", None)
        out.append(text if text else f"<{type(item).__name__}>")
    return out


def _image_bytes(res) -> bytes | None:
    for item in res.content or []:
        data = getattr(item, "data", None)
        if data:
            return base64.b64decode(data)
    return None


class Driver:
    def __init__(self, outdir: Path, index: str):
        self.outdir = outdir
        self.index = index
        self.jsonl = None
        self.session = None

    def _env(self) -> dict:
        env = os.environ.copy()
        env.update({
            "PERIPHERAL_MODE": "real",
            "PERIPHERAL_SERIAL_PORT": "/dev/ttyACM0",
            "PERIPHERAL_CAPTURE_INDEX": self.index,
            "PERIPHERAL_LOG_FILE": str(self.outdir / "server.log"),
        })
        return env

    async def call(self, name: str, args: dict | None = None, save: str | None = None) -> dict:
        t = time.monotonic()
        res = await self.session.call_tool(name, args or {})
        dt = time.monotonic() - t
        img = _image_bytes(res)
        rec = {
            "t": round(t - self.t0, 3),
            "wall": time.strftime("%H:%M:%S"),
            "tool": name,
            "args": args or {},
            "wall_s": round(dt, 4),
            "is_error": bool(getattr(res, "isError", False)),
            "texts": _texts(res),
            "image_bytes": len(img) if img else 0,
            "sha16": hashlib.sha256(img).hexdigest()[:16] if img else None,
        }
        if img and save:
            (self.outdir / save).write_bytes(img)
            rec["saved"] = save
        self.jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.jsonl.flush()
        return rec

    async def run_steps(self, steps: list[dict]):
        async with stdio_client(StdioServerParameters(
            command=str(SERVER_DIR / ".venv/bin/ai-peripheral-mcp"),
            args=[], env=self._env(), cwd=str(SERVER_DIR),
        )) as (read, write):
            async with ClientSession(read, write) as session:
                self.session = session
                await session.initialize()
                self.t0 = time.monotonic()
                for st in steps:
                    rec = await self.call(st["tool"], st.get("args"), st.get("save"))
                    if st.get("sleep"):
                        await asyncio.sleep(float(st["sleep"]))
                    if rec["is_error"]:
                        print("ERROR", st, rec["texts"])
                # 优雅关停：关闭 stdio → 服务收到 EOF → lifespan 清理
                self.t_close = time.monotonic()

    async def run(self, steps: list[dict]) -> int:
        self.outdir.mkdir(parents=True, exist_ok=True)
        (self.outdir / "frames").mkdir(exist_ok=True)
        self.jsonl = (self.outdir / "cap.jsonl").open("a", encoding="utf-8")
        t0 = time.monotonic()
        await self.run_steps(steps)
        print(f"done in {time.monotonic() - t0:.2f}s, out={self.outdir}")
        return 0


def calib_steps() -> list[dict]:
    steps: list[dict] = [{"tool": "device_status"},
                         {"tool": "screenshot", "save": "full_before.jpg"}]
    for (x, y) in CALIB_POINTS:
        steps.append({"tool": "mouse_move", "args": {"x": x, "y": y}, "sleep": 0.2})
        steps.append({
            "tool": "screenshot",
            "args": {"region": [max(0, x - 60), max(0, y - 60), min(1000, x + 60), min(1000, y + 60)]},
            "save": f"pt_{x}_{y}.png",
        })
    for (x, y) in CORNERS:
        steps.append({"tool": "mouse_move", "args": {"x": x, "y": y}, "sleep": 0.2})
        steps.append({
            "tool": "screenshot",
            "args": {"region": [max(0, x - 60), max(0, y - 60), min(1000, x + 60), min(1000, y + 60)]},
            "save": f"corner_{x}_{y}.png",
        })
    steps.append({"tool": "screenshot", "save": "full_after.jpg"})
    return steps


async def amain() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calib", "shot", "run"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--index", default="4")
    ap.add_argument("--spec")
    args = ap.parse_args()

    steps: list[dict]
    if args.mode == "calib":
        steps = calib_steps()
    elif args.mode == "shot":
        steps = [{"tool": "device_status"}, {"tool": "screenshot", "save": "shot.jpg"}]
    else:
        steps = json.loads(Path(args.spec).read_text(encoding="utf-8"))

    d = Driver(Path(args.outdir), args.index)
    return await d.run(steps)


def main() -> None:
    # 允许外部 SIGTERM 优雅中断：交给 stdio 上下文关闭
    signal.signal(signal.SIGINT, signal.default_int_handler)
    raise SystemExit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
