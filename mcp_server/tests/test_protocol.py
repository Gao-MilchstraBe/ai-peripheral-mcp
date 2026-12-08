"""protocol 模块单元测试（对照docs/design-v0.1.md 第 2 节与第 4 节）。"""

from __future__ import annotations

import pytest

from ai_peripheral_mcp.protocol import (
    CHAR_KEYS,
    CONTROL_KEYS,
    FUNCTION_KEYS,
    MAX_HOTKEY_KEYS,
    MAX_JSONL_BYTES,
    MAX_TYPE_CHUNK_LEN,
    MODIFIER_KEYS,
    VALID_KEYS,
    ErrorCode,
    ProtocolError,
    TransportError,
    TransportResponse,
    chunk_ascii_text,
    decode_jsonl,
    encode_jsonl,
    hid_to_pixel,
    norm_to_hid,
    norm_to_pixel,
    region_to_pixel_box,
    validate_hotkey,
    validate_region,
)


def test_norm_to_hid_boundaries() -> None:
    """验证 (0,0)->(0,0)、(500,500)->(16384,16384)、(1000,1000)->(32767,32767) 及越界 clamp。"""
    assert norm_to_hid(0, 0) == (0, 0)
    assert norm_to_hid(500, 500) == (16384, 16384)
    assert norm_to_hid(1000, 1000) == (32767, 32767)
    assert norm_to_hid(250, 750) == (8192, 24575)

    # 越界输入须先 clamp 到 0..1000
    assert norm_to_hid(-1, -500) == (0, 0)
    assert norm_to_hid(1001, 99999) == (32767, 32767)
    assert norm_to_hid(-100, 1500) == (0, 32767)
    assert norm_to_hid(2000, -10) == (32767, 0)


@pytest.mark.parametrize(
    ("bad_x", "bad_y"),
    [
        (True, 500),
        (500, False),
        (500.0, 500),
        (500, 12.5),
        ("500", 500),
        (None, 0),
    ],
)
def test_norm_to_hid_rejects_non_integers(bad_x: object, bad_y: object) -> None:
    """失败路径：非严格整数（含 bool / float / str / None）必须报 INVALID_ARG。"""
    with pytest.raises(ProtocolError) as exc_info:
        norm_to_hid(bad_x, bad_y)  # type: ignore[arg-type]
    assert exc_info.value.code == ErrorCode.INVALID_ARG


def test_validate_region_success_and_failures() -> None:
    """验证局部截图区域校验（成功路径与越界/反转/零面积/类型错误失败路径）。"""
    assert validate_region((0, 0, 1000, 1000)) == (0, 0, 1000, 1000)
    assert validate_region([120, 240, 640, 720]) == (120, 240, 640, 720)  # type: ignore[arg-type]

    invalid_regions: list[object] = [
        (-1, 0, 500, 500),
        (0, -1, 500, 500),
        (0, 0, 1001, 500),
        (0, 0, 500, 1001),
        (500, 100, 500, 300),  # x1 == x2
        (600, 100, 500, 300),  # x1 > x2
        (100, 300, 500, 300),  # y1 == y2
        (100, 400, 500, 300),  # y1 > y2
        (0, 0, 100),  # 长度不足
        (0, 0, 100, 100, 100),  # 长度超出
        "0,0,100,100",
        (True, 0, 100, 100),
        (0, 0, 100.0, 100),
    ]
    for bad_region in invalid_regions:
        with pytest.raises(ProtocolError) as exc_info:
            validate_region(bad_region)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG


def test_validate_hotkey_and_ascii_chunking() -> None:
    """验证标准键名白名单、最多 6 键、hotkey 与 type 边界区分、非 ASCII 报错及 >128 字符分片。"""
    # 1. 核对第 4.2 节标准键名全集（4 + 17 + 12 + 47 = 80 个键）
    assert len(MODIFIER_KEYS) == 4
    assert len(CONTROL_KEYS) == 17
    assert len(FUNCTION_KEYS) == 12
    assert len(CHAR_KEYS) == 47
    assert len(VALID_KEYS) == 80
    assert "f0" not in VALID_KEYS
    assert "f13" not in VALID_KEYS

    # 合法单键、组合键、边界符号键与最多 6 键上限
    input_keys = ["ctrl", "c"]
    validated = validate_hotkey(input_keys)
    assert validated == ["ctrl", "c"]
    assert validated is not input_keys  # 返回新列表，避免外部修改污染
    assert validate_hotkey(["meta", "`"]) == ["meta", "`"]
    assert validate_hotkey(["ctrl", "\\"]) == ["ctrl", "\\"]
    assert validate_hotkey(["space"]) == ["space"]
    six_keys = ["ctrl", "shift", "alt", "meta", "f12", "enter"]
    assert len(six_keys) == MAX_HOTKEY_KEYS
    assert validate_hotkey(six_keys) == six_keys

    # hotkey 失败路径：空数组、超 6 键、大写键名、未知键名、裸字符串误传
    invalid_hotkeys: list[object] = [
        [],
        ["ctrl", "shift", "alt", "meta", "a", "b", "c"],  # 7 键
        ["CTRL", "c"],  # 大写
        ["A"],  # 大写字符
        ["f13"],
        ["win"],
        ["return"],
        "ctrl",  # 严禁将裸字符串按序列拆成 ['c', 't', 'r', 'l']
        [123],
    ]
    for bad_keys in invalid_hotkeys:
        with pytest.raises(ProtocolError) as exc_info:
            validate_hotkey(bad_keys)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG

    # 2. 验证 hotkey 键名集合与 type 可打印 ASCII 集合严格区分、不混用
    # 例如空格字符 " "、感叹号 "!"、大写 "A" 在 type 中合法，但在 hotkey 中非法（hotkey 须用 "space" 等标准键名）
    for type_only_text in (" ", "!", "@", "?", "~", "A"):
        with pytest.raises(ProtocolError) as exc_info:
            validate_hotkey([type_only_text])
        assert exc_info.value.code == ErrorCode.INVALID_ARG
        assert chunk_ascii_text(type_only_text) == [type_only_text]

    # 3. 全部 95 个可打印 ASCII (0x20..0x7E) 均可通过校验
    all_printable = "".join(chr(code) for code in range(0x20, 0x7F))
    assert len(all_printable) == 95
    assert chunk_ascii_text(all_printable) == [all_printable]

    # 4. 128 字符边界与超长自动分片
    exact_128 = "a" * MAX_TYPE_CHUNK_LEN
    assert chunk_ascii_text(exact_128) == [exact_128]

    over_128 = "b" * (MAX_TYPE_CHUNK_LEN + 1)
    assert chunk_ascii_text(over_128) == ["b" * MAX_TYPE_CHUNK_LEN, "b"]

    long_text = "".join(chr(0x20 + (i % 95)) for i in range(300))
    chunks = chunk_ascii_text(long_text)
    assert [len(c) for c in chunks] == [128, 128, 44]
    assert "".join(chunks) == long_text

    # 极端 JSON 转义场景：128 个双引号分片编码为 JSONL 后仍远小于 512B
    worst_escape_chunk = chunk_ascii_text('"' * MAX_TYPE_CHUNK_LEN)[0]
    encoded_type_frame = encode_jsonl({"id": 999, "cmd": "type", "text": worst_escape_chunk})
    assert len(encoded_type_frame) <= MAX_JSONL_BYTES

    # 5. type 失败路径：中文、全角符号、Emoji、控制字符（\n/\r/\t/\x00/\x7f）、空串与非法 max_len
    for non_printable in ("hello 世界", "abc，def", "hi 🚀", "line1\nline2", "col1\tcol2", "a\rb", "a\x00b", "a\x7fb"):
        with pytest.raises(ProtocolError) as exc_info:
            chunk_ascii_text(non_printable)
        assert exc_info.value.code == ErrorCode.INVALID_ARG
        assert "HID" in exc_info.value.message

    with pytest.raises(ProtocolError) as exc_info:
        chunk_ascii_text("")
    assert exc_info.value.code == ErrorCode.INVALID_ARG

    for bad_max_len in (0, -5, True, "128"):
        with pytest.raises(ProtocolError) as exc_info:
            chunk_ascii_text("abc", max_len=bad_max_len)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG


def test_jsonl_frame_limit() -> None:
    """验证单行 JSONL 必须以 '\\n' 结尾且不超过 512 字节（含 UTF-8 多字节与边界校验）。"""
    frame = encode_jsonl({"id": 1, "cmd": "ping"})
    assert frame == b'{"id":1,"cmd":"ping"}\n'
    assert frame.endswith(b"\n")
    assert frame.count(b"\n") == 1

    # 精确卡在 512 字节上限：'{"a":"' (6B) + 503B + '"}\n' (3B) == 512B
    exact_512 = encode_jsonl({"a": "x" * 503})
    assert len(exact_512) == MAX_JSONL_BYTES
    assert exact_512.endswith(b"\n")

    # 513 字节必须报 INVALID_JSON
    with pytest.raises(ProtocolError) as exc_info:
        encode_jsonl({"a": "x" * 504})
    assert exc_info.value.code == ErrorCode.INVALID_JSON

    # UTF-8 多字节字符按实际字节数而非字符数校验上限（每个 '中' 占 3 字节，168 * 3 = 504B + 9B = 513B）
    with pytest.raises(ProtocolError) as exc_info:
        encode_jsonl({"a": "中" * 168})
    assert exc_info.value.code == ErrorCode.INVALID_JSON

    # 非法 payload 类型、非字符串键、NaN/Infinity 失败路径
    for bad_payload in (
        ["not", "a", "dict"],
        "raw_string",
        {1: "non_str_key"},
        {"id": 1, "val": float("nan")},
        {"id": 1, "val": float("inf")},
        {"id": 1, "obj": object()},
    ):
        with pytest.raises(ProtocolError) as exc_info:
            encode_jsonl(bad_payload)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_JSON


def test_decode_jsonl_responses_and_failures() -> None:
    """验证第 4.3 节固件回执解析（普通成功、ping 扩展字段、标准错误回执与各类畸形帧失败路径）。"""
    # 普通成功回执
    ok_resp = decode_jsonl(b'{"id":3,"ok":true}\n')
    assert ok_resp == TransportResponse(id=3, ok=True, err=None, msg=None, extra={})

    # ping 成功回执（兼容串口 \r\n 结尾）
    ping_resp = decode_jsonl(
        b'{"id":1,"ok":true,"usb_mounted":true,"uptime_ms":125430,"fw":"0.1.0"}\r\n'
    )
    assert ping_resp == TransportResponse(
        id=1,
        ok=True,
        err=None,
        msg=None,
        extra={"usb_mounted": True, "uptime_ms": 125430, "fw": "0.1.0"},
    )

    # 标准失败回执
    err_resp = decode_jsonl(
        b'{"id":3,"ok":false,"err":"USB_NOT_MOUNTED","msg":"HID device not mounted on target PC"}\n'
    )
    assert err_resp == TransportResponse(
        id=3,
        ok=False,
        err=ErrorCode.USB_NOT_MOUNTED,
        msg="HID device not mounted on target PC",
        extra={},
    )

    # 固件解析请求失败时 id 可能为 null 或缺失
    no_id_err = decode_jsonl(b'{"id":null,"ok":false,"err":"INVALID_JSON","msg":"line truncated"}\n')
    assert no_id_err.id is None
    assert no_id_err.ok is False
    assert no_id_err.err == ErrorCode.INVALID_JSON

    # 畸形帧与违反协议约束的失败路径
    malformed_lines: list[object] = [
        "not_bytes",
        b"",
        b"\n",
        b"   \r\n",
        b'{"id":1,"ok":true}',  # 合法 JSON 但缺少行尾 \n（如串口超时读到半截）
        b'{"id":1,"ok":true}\r',  # 仅有 \r 缺少 \n
        b"x" * (MAX_JSONL_BYTES - 1) + b"\n",  # 512B 但非 JSON
        b'{"id":1,"ok":true,"pad":"' + b"x" * 500 + b'"}\n',  # 超出 512B
        b'{"id":1,"ok":true}\n{"id":2,"ok":true}\n',  # 多行粘包
        b"\xff\xfe\xfd\n",  # 非法 UTF-8
        b'{"id":1,"ok":true\n',  # JSON 截断
        b"[1,2,3]\n",  # 非 JSON 对象
        b'{"id":1}\n',  # 缺少 ok
        b'{"id":1,"ok":1}\n',  # ok 非布尔值
        b'{"id":true,"ok":true}\n',  # id 为 bool
        b'{"id":"1","ok":true}\n',  # id 为 str
        b'{"id":1,"ok":false,"err":"NON_EXISTENT_CODE"}\n',  # 未知错误码
        b'{"id":1,"ok":true,"err":"INVALID_ARG"}\n',  # ok=true 却带 err
        b'{"id":1,"ok":false}\n',  # ok=false 缺少 err
        b'{"id":1,"ok":false,"err":"INVALID_ARG","msg":123}\n',  # msg 非字符串
        b'{"id":1,"ok":true,"uptime_ms":NaN}\n',  # 非标准 JSON 常量
    ]
    for bad_line in malformed_lines:
        with pytest.raises(ProtocolError) as exc_info:
            decode_jsonl(bad_line)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_JSON


def test_decode_jsonl_requires_trailing_lf_and_wire_byte_limit() -> None:
    """验证缺行尾 '\\n' 必须失败，且 512B 上限按含 '\\n' / '\\r\\n' 的原始线长计算。"""
    # 完整 JSON 但缺末尾 LF 必须拒绝，防止串口超时残帧被当成成功回执
    with pytest.raises(ProtocolError) as exc_info:
        decode_jsonl(b'{"id":1,"ok":true}')
    assert exc_info.value.code == ErrorCode.INVALID_JSON

    with pytest.raises(ProtocolError) as exc_info:
        decode_jsonl(b'{"id":1,"ok":true}\r')
    assert exc_info.value.code == ErrorCode.INVALID_JSON

    # LF 结尾：前缀 '{"id":1,"ok":true,"m":"' (23B) + 486B + '"}\n' (3B) == 512B 恰好通过
    lf_512 = b'{"id":1,"ok":true,"m":"' + (b"x" * 486) + b'"}\n'
    assert len(lf_512) == MAX_JSONL_BYTES
    assert decode_jsonl(lf_512).ok is True

    # CRLF 结尾：前缀 (23B) + 485B + '"}\r\n' (4B) == 512B 恰好通过
    crlf_512 = b'{"id":1,"ok":true,"m":"' + (b"x" * 485) + b'"}\r\n'
    assert len(crlf_512) == MAX_JSONL_BYTES
    assert decode_jsonl(crlf_512).ok is True

    # 同样 486B 正文换成 CRLF 后原始线长变为 513B，必须按超限拒绝
    crlf_513 = b'{"id":1,"ok":true,"m":"' + (b"x" * 486) + b'"}\r\n'
    assert len(crlf_513) == MAX_JSONL_BYTES + 1
    with pytest.raises(ProtocolError) as exc_info:
        decode_jsonl(crlf_513)
    assert exc_info.value.code == ErrorCode.INVALID_JSON

    # 解码侧 UTF-8 多字节计数：162 个 '中' 占 486B + 固定 26B == 512B 恰好通过；163 个占 515B 必须拒绝
    utf8_512 = ('{"id":1,"ok":true,"m":"' + ("中" * 162) + '"}\n').encode("utf-8")
    assert len(utf8_512) == MAX_JSONL_BYTES
    assert decode_jsonl(utf8_512).extra["m"] == "中" * 162

    utf8_515 = ('{"id":1,"ok":true,"m":"' + ("中" * 163) + '"}\n').encode("utf-8")
    assert len(utf8_515) > MAX_JSONL_BYTES
    with pytest.raises(ProtocolError) as exc_info:
        decode_jsonl(utf8_515)
    assert exc_info.value.code == ErrorCode.INVALID_JSON


def test_error_codes_and_transport_error_fields() -> None:
    """验证第 4.3 节全部 6 个标准错误码及 TransportError 异常元数据保存。"""
    assert {code.value for code in ErrorCode} == {
        "INVALID_JSON",
        "UNKNOWN_CMD",
        "INVALID_ARG",
        "USB_NOT_MOUNTED",
        "SERIAL_TIMEOUT",
        "SERIAL_DISCONNECTED",
    }

    tx_err = TransportError(
        ErrorCode.SERIAL_TIMEOUT,
        "serial timed out",
        may_have_taken_effect=True,
        release_all_attempted=True,
        release_all_succeeded=False,
    )
    assert tx_err.code == ErrorCode.SERIAL_TIMEOUT
    assert tx_err.may_have_taken_effect is True
    assert tx_err.release_all_attempted is True
    assert tx_err.release_all_succeeded is False


def test_pixel_mapping_and_region_box_consistency() -> None:
    """验证 hid_to_pixel / norm_to_pixel / region_to_pixel_box 统一公式在全坐标与多分辨率下零偏差。"""
    # 1. 基准极值与中心点校验（含 (0,0,1000,1000) 整帧等价性）
    assert hid_to_pixel(0, 0, 1920, 1080) == (0, 0)
    assert hid_to_pixel(32767, 32767, 1920, 1080) == (1919, 1079)
    assert norm_to_pixel(0, 0, 1920, 1080) == (0, 0)
    assert norm_to_pixel(1000, 1000, 1920, 1080) == (1919, 1079)
    assert region_to_pixel_box((0, 0, 1000, 1000), 1920, 1080) == (0, 0, 1920, 1080)
    assert region_to_pixel_box((0, 0, 1000, 1000), 1, 1) == (0, 0, 1, 1)

    # 2. 针对复审指出的 1920x1080 n=525 临界点，以及多分辨率全量 0..999 扫描
    assert norm_to_pixel(525, 525, 1920, 1080)[0] == 1007
    box_525 = region_to_pixel_box((525, 525, 526, 526), 1920, 1080)
    assert box_525[0] == 1007

    for width, height in ((1, 1), (640, 480), (1280, 720), (1920, 1080), (2560, 1600), (3840, 2160)):
        for n in range(1000):
            px_start, py_start = norm_to_pixel(n, n, width, height)
            px_end, py_end = norm_to_pixel(n + 1, n + 1, width, height)
            left, top, right, bottom = region_to_pixel_box(
                (n, n, n + 1, n + 1), width, height
            )
            assert 0 <= left < right <= width
            assert 0 <= top < bottom <= height
            # 点击左/上边界 n 必须精确落在裁剪框起点 (left, top)
            assert (px_start, py_start) == (left, top)
            # 点击右/下边界 n+1 必须精确落在裁剪框最末像素 (right - 1, bottom - 1)
            assert (px_end, py_end) == (right - 1, bottom - 1)

    # 3. 失败路径：非法宽高、越界/布尔 HID 坐标与非法 region 均须报 INVALID_ARG
    for bad_w, bad_h in ((0, 1080), (1920, 0), (-1, 100), (True, 100), (100, False), (100.0, 100)):
        with pytest.raises(ProtocolError) as exc_info:
            hid_to_pixel(0, 0, bad_w, bad_h)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG
        with pytest.raises(ProtocolError) as exc_info:
            norm_to_pixel(0, 0, bad_w, bad_h)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG
        with pytest.raises(ProtocolError) as exc_info:
            region_to_pixel_box((0, 0, 100, 100), bad_w, bad_h)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG

    for bad_hx, bad_hy in ((-1, 0), (0, -1), (32768, 0), (0, 32768), (True, 0), (0, 1.5)):
        with pytest.raises(ProtocolError) as exc_info:
            hid_to_pixel(bad_hx, bad_hy, 1920, 1080)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_ARG
