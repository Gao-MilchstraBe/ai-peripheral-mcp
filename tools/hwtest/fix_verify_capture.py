#!/usr/bin/env python3
"""缺陷修复真机验收：采集卡 V4L2 后端 / 分辨率 / FOURCC 协商。

对应评审通过的 6 步验收（第 5 阶段第 7 子项测出的两项缺陷）：
  1) 默认配置启动真实服务：device_status 应报 1920x1080 且 detail 含
     fourcc_config=MJPG / fourcc_readback=...；
  2) 全屏 screenshot：source=1920x1080，默认最大宽 1920 且只缩小不放大，
     源宽不超上限时直出（1920x1080）；
  3) region=[0,0,500,500]：1920x1080 下闭区间端点 +1 → 961x541；
  4) 重启服务（重开采集句柄）再验一次，确认协商仍成立；
  5) 环境变量切 YUYV 重启：detail 报 fourcc_config=YUYV；
  6) 超时文案另行用 v7_acktimeout.py 复测。

本脚本只读画面、不点鼠标、不按键（除服务启动/退出自身的 release_all）。

用法（项目根目录）：
  mcp_server/.venv/bin/python tools/hwtest/fix_verify_capture.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "mcp_server"
OUT = Path("/tmp/fix_verify")


def _texts(res) -> list[str]:
    out = []
    for item in res.content or []:
        text = getattr(item, "text", None)
        if text:
            out.append(text)
        else:
            out.append(f"<{type(item).__name__}>")
    return out


async def run_once(tag: str, extra_env: dict[str, str]) -> dict:
    log = OUT / f"{tag}.log"
    env = os.environ.copy()
    env.update(
        {
            "PERIPHERAL_MODE": "real",
            "PERIPHERAL_SERIAL_PORT": "/dev/ttyACM0",
            "PERIPHERAL_CAPTURE_INDEX": "4",
            "PERIPHERAL_LOG_FILE": str(log),
            **extra_env,
        }
    )
    params = StdioServerParameters(
        command=str(SERVER_DIR / ".venv/bin/ai-peripheral-mcp"),
        args=[],
        env=env,
        cwd=str(SERVER_DIR),
    )
    result: dict = {"tag": tag, "log": str(log)}
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            res = await session.call_tool("device_status", {})
            result["device_status_raw"] = _texts(res)

            res = await session.call_tool("screenshot", {})
            result["screenshot_full"] = _texts(res)

            res = await session.call_tool(
                "screenshot", {"region": [0, 0, 500, 500]}
            )
            result["screenshot_region"] = _texts(res)
    return result


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    reports = []
    reports.append(asyncio.run(run_once("default_1", {})))
    reports.append(asyncio.run(run_once("default_2_restart", {})))
    reports.append(
        asyncio.run(run_once("yuyv", {"PERIPHERAL_CAPTURE_FOURCC": "YUYV"}))
    )
    out = OUT / "report.json"
    out.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for r in reports:
        print(f"===== {r['tag']} =====")
        for key in ("device_status_raw", "screenshot_full", "screenshot_region"):
            for t in r[key]:
                print(f"-- {key}: {t[:600]}")
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
