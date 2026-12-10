"""config 模块单元测试（对照docs/design-v0.1.md 第 3、4.1、5、6 节）。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import os
from pathlib import Path

import pytest

from ai_peripheral_mcp.config import (
    DEFAULT_FULL_SCREENSHOT_JPEG_SUBSAMPLING,
    DEFAULT_MAPS_DIR,
    ENV_FULL_SCREENSHOT_JPEG_SUBSAMPLING,
    ENV_MAPS_DIR,
    ENV_MAX_MAP_EDGES,
    JPEG_SUBSAMPLING_TO_PILLOW,
    MAX_RELEASE_ALL_RETRIES,
    VALID_JPEG_SUBSAMPLINGS,
    ConfigError,
    Settings,
    load_settings,
)


def test_default_settings_and_immutability() -> None:
    """验证未设置环境变量时的默认值（mock、115200、3.0s、重试上限 5 等）与配置对象不可变性。"""
    assert issubclass(ConfigError, ValueError)
    assert MAX_RELEASE_ALL_RETRIES == 5

    from_env = load_settings({})
    direct = Settings()
    assert from_env == direct
    assert from_env.mode == "mock"
    assert from_env.serial_port is None
    assert from_env.baud_rate == 115200
    assert from_env.command_timeout_s == 3.0
    assert type(from_env.command_timeout_s) is float
    assert from_env.release_all_retries == 2
    assert from_env.capture_device_index == 0
    assert from_env.capture_width == 1920
    assert from_env.capture_height == 1080
    assert from_env.capture_fourcc == "MJPG"
    assert from_env.full_screenshot_width == 1920
    assert from_env.full_screenshot_jpeg_quality == 80
    assert from_env.full_screenshot_jpeg_subsampling == "420"
    assert DEFAULT_FULL_SCREENSHOT_JPEG_SUBSAMPLING == "420"
    assert ENV_FULL_SCREENSHOT_JPEG_SUBSAMPLING == "PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"
    assert VALID_JPEG_SUBSAMPLINGS == frozenset({"420", "444"})
    assert JPEG_SUBSAMPLING_TO_PILLOW == {"420": 2, "444": 0}
    assert from_env.mock_image_path is None
    assert from_env.log_file == Path("logs/ai_peripheral_mcp.log")

    with pytest.raises(FrozenInstanceError):
        from_env.mode = "real"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        from_env.full_screenshot_jpeg_subsampling = "444"  # type: ignore[misc]


def test_load_settings_reads_os_environ_and_overrides_all_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 load_settings() 默认读取 os.environ 并正确解析全部环境变量覆盖项。"""
    for key in list(os.environ):
        if key.startswith("PERIPHERAL_"):
            monkeypatch.delenv(key, raising=False)

    assert load_settings() == Settings()

    monkeypatch.setenv("PERIPHERAL_MODE", "real")
    monkeypatch.setenv("PERIPHERAL_SERIAL_PORT", "  /dev/ttyUSB0  ")
    monkeypatch.setenv("PERIPHERAL_BAUD_RATE", "921600")
    monkeypatch.setenv("PERIPHERAL_COMMAND_TIMEOUT_S", "5.5")
    monkeypatch.setenv("PERIPHERAL_RELEASE_ALL_RETRIES", "5")
    monkeypatch.setenv("PERIPHERAL_CAPTURE_INDEX", "2")
    monkeypatch.setenv("PERIPHERAL_CAPTURE_WIDTH", "1280")
    monkeypatch.setenv("PERIPHERAL_CAPTURE_HEIGHT", "720")
    monkeypatch.setenv("PERIPHERAL_CAPTURE_FOURCC", "YUYV")
    monkeypatch.setenv("PERIPHERAL_FULL_SCREENSHOT_WIDTH", "1280")
    monkeypatch.setenv("PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY", "95")
    monkeypatch.setenv("PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING", "444")
    monkeypatch.setenv("PERIPHERAL_MOCK_IMAGE", "assets/mock_desktop.png")
    monkeypatch.setenv("PERIPHERAL_LOG_FILE", "/var/log/ai_peripheral/mcp.log")

    settings = load_settings()
    assert settings.mode == "real"
    assert settings.serial_port == "/dev/ttyUSB0"
    assert settings.baud_rate == 921600
    assert settings.command_timeout_s == 5.5
    assert settings.release_all_retries == 5
    assert settings.capture_device_index == 2
    assert settings.capture_width == 1280
    assert settings.capture_height == 720
    assert settings.capture_fourcc == "YUYV"
    assert settings.full_screenshot_width == 1280
    assert settings.full_screenshot_jpeg_quality == 95
    assert settings.full_screenshot_jpeg_subsampling == "444"
    assert settings.mock_image_path == Path("assets/mock_desktop.png")
    assert settings.log_file == Path("/var/log/ai_peripheral/mcp.log")

    # Windows 串口名与 mock 模式下保留已配置的串口路径均合法
    win_real = load_settings(
        {"PERIPHERAL_MODE": "real", "PERIPHERAL_SERIAL_PORT": "COM3"}
    )
    assert win_real.serial_port == "COM3"

    mock_with_port = load_settings(
        {"PERIPHERAL_MODE": "mock", "PERIPHERAL_SERIAL_PORT": "/dev/ttyACM0"}
    )
    assert mock_with_port.mode == "mock"
    assert mock_with_port.serial_port == "/dev/ttyACM0"


def test_empty_or_whitespace_non_mode_env_vars_fallback_to_defaults() -> None:
    """验证方案 B：MCP 客户端配置模板将非 PERIPHERAL_MODE 变量留成空串或纯空白时回退默认值。"""
    for blank in ("", "   ", "\t\n"):
        mock_settings = load_settings(
            {
                "PERIPHERAL_MODE": "mock",
                "PERIPHERAL_SERIAL_PORT": blank,
                "PERIPHERAL_BAUD_RATE": blank,
                "PERIPHERAL_COMMAND_TIMEOUT_S": blank,
                "PERIPHERAL_RELEASE_ALL_RETRIES": blank,
                "PERIPHERAL_CAPTURE_INDEX": blank,
                "PERIPHERAL_CAPTURE_WIDTH": blank,
                "PERIPHERAL_CAPTURE_HEIGHT": blank,
                "PERIPHERAL_CAPTURE_FOURCC": blank,
                "PERIPHERAL_FULL_SCREENSHOT_WIDTH": blank,
                "PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY": blank,
                "PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": blank,
                "PERIPHERAL_MOCK_IMAGE": blank,
                "PERIPHERAL_LOG_FILE": blank,
            }
        )
        assert mock_settings == Settings()

        real_settings = load_settings(
            {
                "PERIPHERAL_MODE": "real",
                "PERIPHERAL_SERIAL_PORT": "/dev/ttyUSB0",
                "PERIPHERAL_BAUD_RATE": blank,
                "PERIPHERAL_COMMAND_TIMEOUT_S": blank,
                "PERIPHERAL_RELEASE_ALL_RETRIES": blank,
                "PERIPHERAL_CAPTURE_INDEX": blank,
                "PERIPHERAL_CAPTURE_WIDTH": blank,
                "PERIPHERAL_CAPTURE_HEIGHT": blank,
                "PERIPHERAL_CAPTURE_FOURCC": blank,
                "PERIPHERAL_FULL_SCREENSHOT_WIDTH": blank,
                "PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY": blank,
                "PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": blank,
                "PERIPHERAL_MOCK_IMAGE": blank,
                "PERIPHERAL_LOG_FILE": blank,
            }
        )
        assert real_settings == Settings(mode="real", serial_port="/dev/ttyUSB0")


@pytest.mark.parametrize(
    "bad_mode",
    [
        "",
        "   ",
        "MOCK",
        "Real",
        "REAL",
        " mock",
        "mock ",
        "auto",
        "sim",
        "true",
        "1",
    ],
)
def test_mode_rejects_values_other_than_mock_or_real(bad_mode: str) -> None:
    """失败路径：PERIPHERAL_MODE 只接受小写 'mock' / 'real'，空串与其余值一律报 ConfigError。"""
    with pytest.raises(ConfigError, match="PERIPHERAL_MODE"):
        load_settings(
            {"PERIPHERAL_MODE": bad_mode, "PERIPHERAL_SERIAL_PORT": "/dev/ttyUSB0"}
        )

    with pytest.raises(ConfigError, match="PERIPHERAL_MODE"):
        Settings(mode=bad_mode, serial_port="/dev/ttyUSB0")  # type: ignore[arg-type]


@pytest.mark.parametrize("non_str_mode", [None, 123, True])
def test_mode_rejects_non_string_types(non_str_mode: object) -> None:
    """失败路径：非字符串 mode（含直接构造 Settings 或脏映射）必须报 ConfigError。"""
    with pytest.raises(ConfigError, match="PERIPHERAL_MODE"):
        Settings(mode=non_str_mode, serial_port="/dev/ttyUSB0")  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match="PERIPHERAL_MODE"):
        load_settings({"PERIPHERAL_MODE": non_str_mode})  # type: ignore[dict-item]


def test_real_mode_requires_serial_port_and_direct_settings_rejects_blank_ports() -> None:
    """失败路径：real 下缺失或空串串口必报错；直接构造 Settings 传空串串口必报错。"""
    with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
        load_settings({"PERIPHERAL_MODE": "real"})

    with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
        Settings(mode="real")

    # real 模式下环境变量为空串/纯空白时，先归一为 None，再触发缺失串口报错
    for blank_port in ("", "   ", "\t\n"):
        with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
            load_settings(
                {"PERIPHERAL_MODE": "real", "PERIPHERAL_SERIAL_PORT": blank_port}
            )
        # 直接构造 Settings(...) 传空白字符串在 mock 与 real 下均须报错
        with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
            Settings(mode="real", serial_port=blank_port)
        with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
            Settings(mode="mock", serial_port=blank_port)

    # 含 NUL 字节在任意模式与入口下均须报错
    for nul_port in ("\x00", "/dev/ttyUSB0\x00"):
        with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
            load_settings(
                {"PERIPHERAL_MODE": "mock", "PERIPHERAL_SERIAL_PORT": nul_port}
            )
        with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
            load_settings(
                {"PERIPHERAL_MODE": "real", "PERIPHERAL_SERIAL_PORT": nul_port}
            )
        with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
            Settings(mode="mock", serial_port=nul_port)

    with pytest.raises(ConfigError, match="PERIPHERAL_SERIAL_PORT"):
        Settings(mode="real", serial_port=123)  # type: ignore[arg-type]


def test_numeric_fields_boundaries_and_failures() -> None:
    """验证波特率、超时、采集卡索引、release_all 重试上限 (0..5)、截图尺寸/质量的边界与失败路径。"""
    edge_ok = load_settings(
        {
            "PERIPHERAL_BAUD_RATE": "9600",
            "PERIPHERAL_COMMAND_TIMEOUT_S": "3",
            "PERIPHERAL_RELEASE_ALL_RETRIES": "0",
            "PERIPHERAL_CAPTURE_INDEX": "0",
            "PERIPHERAL_FULL_SCREENSHOT_WIDTH": "1",
            "PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY": "1",
        }
    )
    assert edge_ok.baud_rate == 9600
    assert edge_ok.command_timeout_s == 3.0
    assert type(edge_ok.command_timeout_s) is float
    assert edge_ok.release_all_retries == 0
    assert edge_ok.capture_device_index == 0
    assert edge_ok.full_screenshot_width == 1
    assert edge_ok.full_screenshot_jpeg_quality == 1

    upper_ok = load_settings(
        {
            "PERIPHERAL_RELEASE_ALL_RETRIES": str(MAX_RELEASE_ALL_RETRIES),
            "PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY": "100",
        }
    )
    assert upper_ok.release_all_retries == 5
    assert upper_ok.full_screenshot_jpeg_quality == 100

    direct_int_timeout = Settings(command_timeout_s=5, release_all_retries=5)
    assert direct_int_timeout.command_timeout_s == 5.0
    assert type(direct_int_timeout.command_timeout_s) is float
    assert direct_int_timeout.release_all_retries == 5

    # 波特率失败路径
    for bad_baud_env in ("0", "-1", "-115200", "115200.0", "abc", "115_200", "１１５２００"):
        with pytest.raises(ConfigError, match="PERIPHERAL_BAUD_RATE"):
            load_settings({"PERIPHERAL_BAUD_RATE": bad_baud_env})
    for bad_baud_val in (0, -115200, True, False, 115200.0, "115200"):
        with pytest.raises(ConfigError, match="PERIPHERAL_BAUD_RATE"):
            Settings(baud_rate=bad_baud_val)  # type: ignore[arg-type]

    # 指令超时失败路径（含 0、负数、NaN、Infinity、布尔值）
    for bad_timeout_env in (
        "0",
        "0.0",
        "-0.0",
        "-1",
        "-0.5",
        "nan",
        "NaN",
        "inf",
        "-inf",
        "Infinity",
        "abc",
        "3_0",
        "３.０",
    ):
        with pytest.raises(ConfigError, match="PERIPHERAL_COMMAND_TIMEOUT_S"):
            load_settings({"PERIPHERAL_COMMAND_TIMEOUT_S": bad_timeout_env})
    for bad_timeout_val in (
        0,
        0.0,
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "3.0",
    ):
        with pytest.raises(ConfigError, match="PERIPHERAL_COMMAND_TIMEOUT_S"):
            Settings(command_timeout_s=bad_timeout_val)  # type: ignore[arg-type]

    # 采集卡索引失败路径
    for bad_cap_env in ("-1", "-2", "0.0", "video0", "1_0", "０"):
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_INDEX"):
            load_settings({"PERIPHERAL_CAPTURE_INDEX": bad_cap_env})
    for bad_cap_val in (-1, True, False, 0.0, "0"):
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_INDEX"):
            Settings(capture_device_index=bad_cap_val)  # type: ignore[arg-type]

    # release_all 重试次数失败路径（负数、超过上限 5、极大值 1000000000、浮点、布尔）
    for bad_retry_env in ("-1", "6", "10", "1000000000", "2.0", "abc", "1_0"):
        with pytest.raises(ConfigError, match="PERIPHERAL_RELEASE_ALL_RETRIES"):
            load_settings({"PERIPHERAL_RELEASE_ALL_RETRIES": bad_retry_env})
    for bad_retry_val in (-1, 6, 10, 1_000_000_000, True, 2.0, "2"):
        with pytest.raises(ConfigError, match="PERIPHERAL_RELEASE_ALL_RETRIES"):
            Settings(release_all_retries=bad_retry_val)  # type: ignore[arg-type]

    # 全屏截图宽度与 JPEG 质量失败路径
    for bad_width_env in ("0", "-1280", "1280.0", "abc"):
        with pytest.raises(ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_WIDTH"):
            load_settings({"PERIPHERAL_FULL_SCREENSHOT_WIDTH": bad_width_env})
    for bad_width_val in (0, -1, True, 1280.0, "1280"):
        with pytest.raises(ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_WIDTH"):
            Settings(full_screenshot_width=bad_width_val)  # type: ignore[arg-type]

    for bad_quality_env in ("0", "-10", "101", "80.5", "abc"):
        with pytest.raises(ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"):
            load_settings({"PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY": bad_quality_env})
    for bad_quality_val in (0, -1, 101, True, 80.0, "80"):
        with pytest.raises(ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY"):
            Settings(full_screenshot_jpeg_quality=bad_quality_val)  # type: ignore[arg-type]


def test_path_fields_validation_and_no_side_effects(tmp_path: Path) -> None:
    """失败路径与边界验证：拒绝目录指代/NUL/Path('')，且加载配置不产生文件系统或硬件副作用。"""
    for bad_path_env in (".", "..", "/", "logs/", "logs\\", "bad\x00.png", "\x00"):
        with pytest.raises(ConfigError, match="PERIPHERAL_MOCK_IMAGE"):
            load_settings({"PERIPHERAL_MOCK_IMAGE": bad_path_env})
        with pytest.raises(ConfigError, match="PERIPHERAL_LOG_FILE"):
            load_settings({"PERIPHERAL_LOG_FILE": bad_path_env})

    # 直接构造 Settings 传入 Path("") / Path("   ") 等仍须报错，防止退化为当前目录 "."
    for bad_path_obj in (Path(""), Path("   "), Path("."), Path(".."), Path("/"), Path("a\x00b.log")):
        with pytest.raises(ConfigError, match="PERIPHERAL_MOCK_IMAGE"):
            Settings(mock_image_path=bad_path_obj)
        with pytest.raises(ConfigError, match="PERIPHERAL_LOG_FILE"):
            Settings(log_file=bad_path_obj)

    with pytest.raises(ConfigError, match="PERIPHERAL_MOCK_IMAGE"):
        Settings(mock_image_path="not_a_path")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="PERIPHERAL_LOG_FILE"):
        Settings(log_file=None)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="PERIPHERAL_LOG_FILE"):
        Settings(log_file="not_a_path")  # type: ignore[arg-type]

    # 非法 env 容器或非字符串环境变量值
    with pytest.raises(ConfigError, match="Mapping"):
        load_settings("not_a_mapping")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="PERIPHERAL_BAUD_RATE"):
        load_settings({"PERIPHERAL_BAUD_RATE": 115200})  # type: ignore[dict-item]

    # 纯配置模块边界：不要求串口设备或底图存在，也不提前创建日志目录
    nonexistent_img = tmp_path / "missing_assets" / "desktop.png"
    nonexistent_log = tmp_path / "missing_logs" / "mcp.log"
    settings = load_settings(
        {
            "PERIPHERAL_MODE": "real",
            "PERIPHERAL_SERIAL_PORT": "/dev/nonexistent_tty_peripheral_99",
            "PERIPHERAL_MOCK_IMAGE": str(nonexistent_img),
            "PERIPHERAL_LOG_FILE": str(nonexistent_log),
        }
    )
    assert settings.serial_port == "/dev/nonexistent_tty_peripheral_99"
    assert settings.mock_image_path == nonexistent_img
    assert settings.log_file == nonexistent_log
    assert not nonexistent_img.parent.exists()
    assert not nonexistent_log.parent.exists()


def test_capture_negotiation_config_boundaries_and_failures() -> None:
    """验证 PERIPHERAL_CAPTURE_WIDTH/HEIGHT/FOURCC 合法值与严格拒绝非法值。"""
    ok = load_settings(
        {
            "PERIPHERAL_CAPTURE_WIDTH": "1",
            "PERIPHERAL_CAPTURE_HEIGHT": "1",
            "PERIPHERAL_CAPTURE_FOURCC": "  YUYV  ",
        }
    )
    assert (ok.capture_width, ok.capture_height, ok.capture_fourcc) == (1, 1, "YUYV")

    ok_alnum = load_settings({"PERIPHERAL_CAPTURE_FOURCC": "H264"})
    assert ok_alnum.capture_fourcc == "H264"

    for bad_dim_env in ("0", "-1920", "1920.0", "abc", "1_920", "１９２０"):
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_WIDTH"):
            load_settings({"PERIPHERAL_CAPTURE_WIDTH": bad_dim_env})
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_HEIGHT"):
            load_settings({"PERIPHERAL_CAPTURE_HEIGHT": bad_dim_env})

    for bad_dim_val in (0, -1, True, False, 1920.0, "1920"):
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_WIDTH"):
            Settings(capture_width=bad_dim_val)  # type: ignore[arg-type]
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_HEIGHT"):
            Settings(capture_height=bad_dim_val)  # type: ignore[arg-type]

    for bad_fourcc_env in ("mjpg", "Mjpg", "MJ", "MJPG2", "MJ P", "MJ_G", "MJPG\x00", "ＭＪＰＧ"):
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_FOURCC"):
            load_settings({"PERIPHERAL_CAPTURE_FOURCC": bad_fourcc_env})

    for bad_fourcc_val in ("", "   ", " MJPG", "mjpg", "MJ", "MJPG2", "MJ P", "MJ\x00G", None, 123, True):
        with pytest.raises(ConfigError, match="PERIPHERAL_CAPTURE_FOURCC"):
            Settings(capture_fourcc=bad_fourcc_val)  # type: ignore[arg-type]


def test_full_screenshot_jpeg_subsampling_config_and_positional_compat() -> None:
    """验证全屏 JPEG 色度采样配置（默认/trim/回退/负向矩阵）及 Settings 位置参数兼容。"""
    # 1. 保持既有 13 个位置参数兼容（新字段追加在 log_file 之后并取默认 "420"），第 14 个位置参数可传 "444"
    pos_13 = Settings(
        "mock",
        None,
        115200,
        3.0,
        2,
        0,
        1920,
        1080,
        "MJPG",
        1920,
        80,
        None,
        Path("logs/custom.log"),
    )
    assert pos_13.log_file == Path("logs/custom.log")
    assert pos_13.full_screenshot_jpeg_subsampling == "420"

    pos_14 = Settings(
        "mock",
        None,
        115200,
        3.0,
        2,
        0,
        1920,
        1080,
        "MJPG",
        1920,
        80,
        None,
        Path("logs/custom.log"),
        "444",
    )
    assert pos_14.full_screenshot_jpeg_subsampling == "444"

    # 2. 合法环境变量值、前后空白 trim 与空白回退默认 "420"
    assert (
        load_settings({"PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": "420"})
        .full_screenshot_jpeg_subsampling
        == "420"
    )
    assert (
        load_settings({"PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": "444"})
        .full_screenshot_jpeg_subsampling
        == "444"
    )
    assert (
        load_settings({"PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": "  444  "})
        .full_screenshot_jpeg_subsampling
        == "444"
    )
    for blank in ("", "   ", "\t\n"):
        assert (
            load_settings({"PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": blank})
            .full_screenshot_jpeg_subsampling
            == "420"
        )

    # 3. 负向矩阵：环境变量与直接构造 Settings 各自覆盖
    invalid_common: tuple[object, ...] = (
        "4:4:4",
        "4:2:0",
        "422",
        "0",
        "2",
        "yuv444",
        "YUV444",
        "444p",
        "auto",
        "AUTO",
        "True",
        "false",
        "４４４",
        "4_44",
        "444\x00",
        0,
        2,
        420,
        444,
        True,
        False,
        None,
    )
    for bad_val in invalid_common:
        with pytest.raises(
            ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"
        ):
            load_settings(
                {"PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING": bad_val}  # type: ignore[dict-item]
            )
        with pytest.raises(
            ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"
        ):
            Settings(full_screenshot_jpeg_subsampling=bad_val)  # type: ignore[arg-type]

    # 直接构造 Settings 不做 trim 或空白回退，前后空白与空串一律报错
    for bad_direct in (" 444", "444 ", "", "   ", "\t\n"):
        with pytest.raises(
            ConfigError, match="PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING"
        ):
            Settings(full_screenshot_jpeg_subsampling=bad_direct)  # type: ignore[arg-type]


def test_control_map_settings_defaults_env_and_validation() -> None:
    """Phase 2：maps_dir/max_map_edges 的默认值、trim、边界与失败路径。"""
    assert DEFAULT_MAPS_DIR == Path("maps")
    assert ENV_MAPS_DIR == "PERIPHERAL_MAPS_DIR"
    assert ENV_MAX_MAP_EDGES == "PERIPHERAL_MAX_MAP_EDGES"

    defaults = Settings()
    assert defaults.maps_dir == Path("maps")
    assert defaults.max_map_edges == 5

    overridden = load_settings(
        {
            "PERIPHERAL_MAPS_DIR": "  data/control_maps  ",
            "PERIPHERAL_MAX_MAP_EDGES": " 10 ",
        }
    )
    assert overridden.maps_dir == Path("data/control_maps")
    assert overridden.max_map_edges == 10

    for blank in ("", "   ", "\t\n"):
        fallback = load_settings(
            {
                "PERIPHERAL_MAPS_DIR": blank,
                "PERIPHERAL_MAX_MAP_EDGES": blank,
            }
        )
        assert fallback.maps_dir == Path("maps")
        assert fallback.max_map_edges == 5

    # maps_dir 拒绝裸 "."、空路径与 NUL；绝对路径与相对目录均合法。
    for bad_dir_env in (".", "bad\x00dir"):
        with pytest.raises(ConfigError, match="PERIPHERAL_MAPS_DIR"):
            load_settings({"PERIPHERAL_MAPS_DIR": bad_dir_env})
    for bad_dir_obj in (Path(""), Path("."), None):
        with pytest.raises(ConfigError, match="PERIPHERAL_MAPS_DIR"):
            Settings(maps_dir=bad_dir_obj)  # type: ignore[arg-type]
    assert Settings(maps_dir=Path("maps")).maps_dir == Path("maps")
    assert Settings(maps_dir=Path("/tmp/maps")).maps_dir == Path("/tmp/maps")

    # max_map_edges 只接受 1..10 的严格整数
    for bad_edges_env in ("0", "-1", "11", "5.0", "abc", "5_0", "１０"):
        with pytest.raises(ConfigError, match="PERIPHERAL_MAX_MAP_EDGES"):
            load_settings({"PERIPHERAL_MAX_MAP_EDGES": bad_edges_env})
    for bad_edges_val in (0, -1, 11, True, False, 5.0, "5", None):
        with pytest.raises(ConfigError, match="PERIPHERAL_MAX_MAP_EDGES"):
            Settings(max_map_edges=bad_edges_val)  # type: ignore[arg-type]

    # 新字段追加在既有字段之后，保持位置参数兼容。
    pos_all = Settings(
        "mock",
        None,
        115200,
        3.0,
        2,
        0,
        1920,
        1080,
        "MJPG",
        1920,
        80,
        None,
        Path("logs/custom.log"),
        "444",
        Path("data/custom_templates"),
        12,
        30.0,
        Path("data/custom_maps"),
        8,
    )
    assert pos_all.full_screenshot_jpeg_subsampling == "444"
    assert pos_all.templates_dir == Path("data/custom_templates")
    assert pos_all.max_sequence_steps == 12
    assert pos_all.max_sequence_duration_s == 30.0
    assert pos_all.maps_dir == Path("data/custom_maps")
    assert pos_all.max_map_edges == 8
