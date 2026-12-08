"""Python SerialTransport <-> C++ 固件协议栈端到端线级互通验证脚本。"""

from __future__ import annotations

import subprocess
import sys

from ai_peripheral_mcp.protocol import ErrorCode, decode_jsonl
from ai_peripheral_mcp.transport.serial_tx import SerialTransport


class SubprocessSerialIO:
    def __init__(self, cmd: list[str]) -> None:
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self.is_open = True
        self.timeout: float | None = 3.0

    def write(self, data: bytes) -> int:
        assert self._proc.stdin is not None
        self._proc.stdin.write(data)
        return len(data)

    def flush(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.flush()

    def readline(self, size: int = -1) -> bytes:
        assert self._proc.stdout is not None
        if size is None or size < 0:
            return self._proc.stdout.readline()
        return self._proc.stdout.readline(size)

    def close(self) -> None:
        self.is_open = False
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=5)


def run_mounted_suite(sim_bin: str) -> None:
    io = SubprocessSerialIO([sim_bin])
    tx = SerialTransport("/dev/mock-cpp-fw", serial_io=io)
    try:
        tx.connect()

        st = tx.status()
        assert st.connected is True
        assert st.usb_mounted is True
        assert st.fw_version == "0.1.0"
        assert isinstance(st.uptime_ms, int) and st.uptime_ms >= 5000

        assert tx.send_command("move", {"x": 0, "y": 0}).ok is True
        assert tx.send_command("move", {"x": 16384, "y": 16384}).ok is True
        assert tx.send_command("move", {"x": 32767, "y": 32767}).ok is True
        assert tx.send_command("click", {"x": 1000, "y": 2000, "btn": "left", "clicks": 1}).ok is True
        assert tx.send_command("click", {"x": 1000, "y": 2000, "btn": "right", "clicks": 2}).ok is True
        assert tx.send_command("mouse_down", {"btn": "left"}).ok is True
        assert tx.send_command("move", {"x": 4000, "y": 5000}).ok is True
        assert tx.send_command("mouse_up", {"btn": "left"}).ok is True
        assert tx.send_command("scroll", {"delta": -5}).ok is True
        assert tx.send_command("type", {"text": "Hello World! 123"}).ok is True
        assert tx.send_command("hotkey", {"keys": ["ctrl", "shift", "f12"]}).ok is True
        assert tx.send_command("release_all").ok is True

        r_unknown = tx.send_command("no_such_cmd")
        assert r_unknown.ok is False and r_unknown.err == ErrorCode.UNKNOWN_CMD

        r_bad_arg = tx.send_command("move", {"x": 99999, "y": 0})
        assert r_bad_arg.ok is False and r_bad_arg.err == ErrorCode.INVALID_ARG

        r_bad_key = tx.send_command("hotkey", {"keys": ["CTRL", "c"]})
        assert r_bad_key.ok is False and r_bad_key.err == ErrorCode.INVALID_ARG

        r_bad_type = tx.send_command("type", {"text": "中文"})
        assert r_bad_type.ok is False and r_bad_type.err == ErrorCode.INVALID_ARG
    finally:
        tx.close()


def run_unmounted_suite(sim_bin: str) -> None:
    io = SubprocessSerialIO([sim_bin, "--unmounted"])
    tx = SerialTransport("/dev/mock-cpp-fw-unmounted", serial_io=io)
    try:
        tx.connect()
        st = tx.status()
        assert st.connected is True
        assert st.usb_mounted is False
        assert st.fw_version == "0.1.0"

        r_move = tx.send_command("move", {"x": 100, "y": 200})
        assert r_move.ok is False and r_move.err == ErrorCode.USB_NOT_MOUNTED

        io.write(b"x" * 600 + b"\n")
        io.flush()
        decoded = decode_jsonl(io.readline())
        assert decoded.ok is False and decoded.err == ErrorCode.INVALID_JSON and decoded.id is None

        assert tx.send_command("ping").ok is True
    finally:
        tx.close()


if __name__ == "__main__":
    sim_bin = sys.argv[1]
    run_mounted_suite(sim_bin)
    run_unmounted_suite(sim_bin)
    print("PYTHON <-> C++ FIRMWARE WIRE COMPATIBILITY PASSED")
