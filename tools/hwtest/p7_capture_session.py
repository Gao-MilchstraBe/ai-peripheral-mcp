#!/usr/bin/env python3
"""第 7 阶段采集通路测试驱动（仅测试用，不改产品代码）。

一次服务会话内持续截图，落盘每帧与元数据，供拔 HDMI / 拔采集卡 USB
的时间线取证。服务进程与 MCP 会话在整个运行期间保持同一采集句柄，
因此可以验证同一 handle 下丢信与恢复行为。

用法：
  mcp_server/.venv/bin/python tools/hwtest/p7_capture_session.py \
      --index 4 --outdir /tmp/p7/run1 [--interval 0.5] [--max-seconds 600]

控制：在 outdir 下创建名为 stop 的文件即优雅退出；收到 SIGTERM 同样退出，
并记录关停耗时（含采集 close）。
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "mcp_server"


def _texts(res) -> list[str]:
    out = []
    for item in res.content or []:
        text = getattr(item, "text", None)
        if text:
            out.append(text)
        else:
            out.append(f"<{type(item).__name__}>")
    return out


def _image_bytes(res) -> bytes | None:
    for item in res.content or []:
        data = getattr(item, "data", None)
        if data:
            return base64.b64decode(data)
    return None


def _parse_meta(texts: list[str]) -> dict:
    """工具返回的文本里通常带一行 JSON 或 key=value 元数据，尽量原样保留。"""
    meta: dict = {"raw": texts}
    for t in texts:
        s = t.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                meta.update(json.loads(s))
            except Exception:
                pass
    return meta


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="4")
    ap.add_argument("--outdir", default="/tmp/p7/run")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--max-seconds", type=float, default=900.0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    frames = outdir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    stopfile = outdir / "stop"
    if stopfile.exists():
        stopfile.unlink()
    jsonl = (outdir / "cap.jsonl").open("a", encoding="utf-8")
    log = outdir / "server.log"

    env = os.environ.copy()
    env.update(
        {
            "PERIPHERAL_MODE": "real",
            "PERIPHERAL_SERIAL_PORT": "/dev/ttyACM0",
            "PERIPHERAL_CAPTURE_INDEX": str(args.index),
            "PERIPHERAL_LOG_FILE": str(log),
        }
    )
    params = StdioServerParameters(
        command=str(SERVER_DIR / ".venv/bin/ai-peripheral-mcp"),
        args=[],
        env=env,
        cwd=str(SERVER_DIR),
    )

    stopping = {"flag": False}

    def _sig(_signum, _frm):
        stopping["flag"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    t_open_start = time.monotonic()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            open_s = time.monotonic() - t_open_start

            t0 = time.monotonic()
            res = await session.call_tool("device_status", {})
            st_s = time.monotonic() - t0
            status_texts = _texts(res)
            rec = {
                "t": round(time.monotonic() - t0, 3),
                "wall": time.strftime("%H:%M:%S"),
                "kind": "startup_status",
                "open_s": round(open_s, 3),
                "status_wall_s": round(st_s, 4),
                "texts": status_texts,
            }
            jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jsonl.flush()

            i = 0
            max_status_s = st_s
            t_begin = time.monotonic()
            while not stopping["flag"]:
                if stopfile.exists():
                    break
                if time.monotonic() - t_begin > args.max_seconds:
                    break
                i += 1
                t = time.monotonic()
                err = None
                img = None
                meta = {}
                try:
                    res = await session.call_tool("screenshot", {})
                    img = _image_bytes(res)
                    meta = _parse_meta(_texts(res))
                    is_error = bool(getattr(res, "isError", False))
                except Exception as exc:  # noqa: BLE001
                    is_error = True
                    err = f"{type(exc).__name__}: {exc}"
                shot_s = time.monotonic() - t
                dig = hashlib.sha256(img).hexdigest()[:16] if img else None
                fname = None
                if img:
                    fname = f"{outdir.name}_{i:05d}_{dig}.png"
                    (frames / fname).write_bytes(img)
                rec = {
                    "t": round(t - t_begin, 3),
                    "wall": time.strftime("%H:%M:%S"),
                    "kind": "shot",
                    "i": i,
                    "shot_wall_s": round(shot_s, 4),
                    "is_error": is_error,
                    "err": err,
                    "sha16": dig,
                    "bytes": len(img) if img else 0,
                    "meta": meta,
                }
                jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jsonl.flush()

                if i % 4 == 0:
                    t = time.monotonic()
                    try:
                        res = await session.call_tool("device_status", {})
                        texts = _texts(res)
                    except Exception as exc:  # noqa: BLE001
                        texts = [f"{type(exc).__name__}: {exc}"]
                    stw = time.monotonic() - t
                    max_status_s = max(max_status_s, stw)
                    jsonl.write(
                        json.dumps(
                            {
                                "t": round(time.monotonic() - t_begin, 3),
                                "wall": time.strftime("%H:%M:%S"),
                                "kind": "status",
                                "i": i,
                                "status_wall_s": round(stw, 4),
                                "texts": texts,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    jsonl.flush()

                dt = args.interval - (time.monotonic() - t)
                if dt > 0:
                    await asyncio.sleep(dt)

            # 关停计时：离开 stdio 上下文会让服务进程收到 EOF 并 shutdown（含 capture.close）
            t_stop = time.monotonic()
            jsonl.write(
                json.dumps(
                    {
                        "kind": "begin_shutdown",
                        "max_status_wall_s": round(max_status_s, 4),
                    }
                )
                + "\n"
            )
            jsonl.flush()

    shutdown_s = time.monotonic() - t_stop
    with (outdir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "shots": i,
                "max_status_wall_s": round(max_status_s, 4),
                "shutdown_wall_s": round(shutdown_s, 4),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    jsonl.write(
        json.dumps({"kind": "end", "shutdown_wall_s": round(shutdown_s, 4)}) + "\n"
    )
    jsonl.close()
    print(f"done: shots={i} shutdown={shutdown_s:.3f}s out={outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
