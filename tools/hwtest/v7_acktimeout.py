#!/usr/bin/env python3
"""第 5 阶段第 7 子项（回执失败观察）取证客户端。

用真实的 ai-peripheral-mcp 服务、真实串口，把单条指令超时压到几十毫秒，
再发一条固件侧处理时间超过该超时的指令（hotkey 按住约 25ms + 间隔，或更长序列），
制造「桥判超时、固件其实已经动了」的场景，用来观察：
  - 回执超时是否等于动作没发生（看目标机画面）；
  - 桥是否重发原动作（看 /tmp/v7.log 的 tool_call 次数）。

注意：type 不能用来造超时——桥上 type 的时限是 command_timeout_s + 每字符 0.04s，
远大于固件每字符 16ms；必须用不带字符数折算的指令（hotkey 等）。

用法（在项目根目录）：
  V7_TIMEOUT=0.02 mcp_server/.venv/bin/python tools/hwtest/v7_acktimeout.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "mcp_server"
LOG = Path("/tmp/v7.log")


def _payload(res) -> str:
    try:
        return res.content[0].text if res.content else ""
    except Exception:  # noqa: BLE001
        return ""


async def main() -> int:
    timeout_s = os.environ.get("V7_TIMEOUT", "0.02")
    env = os.environ.copy()
    env.update(
        {
            "PERIPHERAL_MODE": "real",
            "PERIPHERAL_SERIAL_PORT": "/dev/ttyACM0",
            "PERIPHERAL_CAPTURE_INDEX": "4",
            "PERIPHERAL_COMMAND_TIMEOUT_S": timeout_s,
            "PERIPHERAL_LOG_FILE": str(LOG),
        }
    )
    params = StdioServerParameters(
        command=str(SERVER_DIR / ".venv/bin/ai-peripheral-mcp"),
        args=[],
        env=env,
        cwd=str(SERVER_DIR),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print(f"[connected] command_timeout_s={timeout_s}s")

            print("[1] hotkey ['enter']  (固件侧约 35ms，客户端时限更短)")
            res = await session.call_tool("key_press", {"keys": ["enter"]})
            print("    is_error=", res.is_error, "payload=", _payload(res)[:400])

            await asyncio.sleep(1.2)

            print("[2] device_status")
            res = await session.call_tool("device_status", {})
            print("    is_error=", res.is_error, "payload=", _payload(res)[:300])

            print("[3] release_all")
            res = await session.call_tool("release_all", {})
            print("    is_error=", res.is_error, "payload=", _payload(res)[:300])
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
