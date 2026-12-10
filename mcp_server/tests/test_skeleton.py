"""项目空壳阶段冒烟测试：确保包结构、协议常量与 9 个 MCP 工具声明可正常导入。"""

from ai_peripheral_mcp import __version__
from ai_peripheral_mcp.protocol import ErrorCode, VALID_KEYS
from ai_peripheral_mcp.server import (
    CORE_TOOL_NAMES,
    MAP_TOOL_NAMES,
    TOOL_NAMES,
    create_server,
)


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_protocol_constants_defined() -> None:
    assert ErrorCode.SERIAL_TIMEOUT == "SERIAL_TIMEOUT"
    assert {"ctrl", "shift", "alt", "meta", "enter", "f12", "a", "0"} <= VALID_KEYS


def test_server_registers_tools() -> None:
    server = create_server()
    assert server is not None
    assert len(CORE_TOOL_NAMES) == 9
    assert MAP_TOOL_NAMES == ("map_list", "map_get", "map_save", "map_run")
    assert len(TOOL_NAMES) == 17
