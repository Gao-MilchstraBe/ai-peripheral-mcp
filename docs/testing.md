# 测试与验证

本文件说明项目的测试分层、复现命令、v0.1 实测摘要，以及哪些结论仍然缺失。设计真源见 [design-v0.1.md](./design-v0.1.md)，逐阶段原始记录见 [hardware-test-log.md](./hardware-test-log.md)。

---

## 测试分层

| 层 | 覆盖内容 | 是否需要硬件 | 入口 |
| :--- | :--- | :--- | :--- |
| Python 单元测试 | 配置校验、协议换算、ASCII/键名校验、错误码、分片、Mock 端到端、真驱动桩 | 否 | `mcp_server/tests/` |
| 固件宿主机单测 | keymap、HID 报告、JSONL 缓冲、9 指令成功/失败路径、软件看门狗、时钟回绕、TWDT 停喂升级链 | 否 | `firmware/test/test_firmware.cpp` |
| Python ↔ C++ 线格式互通 | 真实 `SerialTransport` 对固件协议栈 stdio 桩，验证 JSONL 双端兼容 | 否 | `firmware/test/verify_py_cpp_wire.py` |
| 硬件测试 | 采集卡、串口、目标机 HID、落点、清晰度、粘键恢复、供电路径 | 是 | `tools/hwtest/` |
| CI | 上述无硬件测试 + PlatformIO 固件编译 | 否 | `.github/workflows/ci.yml` |

---

## Python 测试

```bash
cd mcp_server
uv sync --frozen
uv run pytest -q
```

v0.1 基线：**148 passed**；Phase 2 PR1（配置、锚点编解码、`MapStore`/编译器）后：**178 passed**；Phase 2 PR2（节点判定、等待与可逆显式边执行器）后：**212 passed**；Phase 2 PR3（MCP 四地图工具暴露、`maps_io_lock`、日志脱敏与 FastMCP `Client` Mock E2E，`tests/test_control_map_tools.py`）后：**228 passed**（原有 212 个用例保持全绿，工具数 13 → 17 且原有 13 个工具顺序与签名零改动）。

Phase 2 PR3 无硬件覆盖层（`mcp_server/tests/test_control_map_tools.py`）：

- 工具发现数量（17）与顺序断言、原有 13 个工具输入参数契约冻结、`PERIPHERAL_MAPS_DIR` 哨兵解析；
- `map_save(dry_run=True)` 零写入、`base_map_id` 继承与覆写、不可变新 ID（`MAP_ALREADY_EXISTS`）、分辨率校验；
- `map_list` 轻量结构/锚点存在性列表与截断上限（`truncated`）、`map_get` 完整校验 vs 仅结构校验（不读 PNG）与只读单帧节点检测（`matched`/`unknown`/`ambiguous`/`resolution_mismatch`，不取 `hid_exec_lock`、0 HID）；
- `map_run` 可逆 2 边全链路 Mock E2E（成功 0 B 图像）、起点不匹配、不可逆边静态拒绝（`IRREVERSIBLE_GATE_BLOCKED`，0 HID、无诊断图）、运行失败诊断图策略、`release_all` 急停代次打断；
- `maps_io_lock` 并发写/读串行化，以及地图工具参数/结果/异常日志白名单脱敏与绝对存储路径脱敏（`<maps_root>`）；
- `PERIPHERAL_MAX_MAP_EDGES` 只限制单次 `map_run` 路径长度、不限制图资产总边数（分支图可保存，超长路径 0 HID 拒绝）；
- 非领域异常（采集 readiness、快照加载、保存、执行器）均落在地图工具结构化错误边界内；执行阶段未知异常保守标记 `may_have_taken_effect=true`；
- 执行器在已派发业务 HID 后抛 `ControlMapError` / `ProtocolError` / `TransportError` 时进入执行阶段模板（保留原错误码、`business_commands_sent` 按实际派发计数、best-effort `release_all` 并回填实际结果、默认附诊断图）；传输层已尝试释放时沿用其 `release_all_attempted/succeeded`，不重复补发；`TransportError(may_have_taken_effect=False)` 的写前失败不误报步骤/顶层生效；执行器静态校验阶段（0 派发）仍返回 precheck/0 HID。

单文件或单用例：

```bash
uv run pytest -q tests/test_mock_e2e.py
uv run pytest -q tests/test_protocol.py -k coordinate
```

要求：

- Python ≥ 3.11。
- OpenCV 在无显示环境需要 `libGL` / `libglib` 运行库；CI 在 Ubuntu 上安装 `libgl1 libglib2.0-0`。
- 测试不访问真实串口或采集卡；真驱动路径用桩/替身覆盖。

---

## 固件宿主机单测

需要 `g++`（C++17）和 ArduinoJson 7.2.0 头文件。头文件可从 ArduinoJson 官方仓库获取：

```bash
mkdir -p /tmp/arduinojson
curl -fsSL https://github.com/bblanchon/ArduinoJson/archive/refs/tags/v7.2.0.tar.gz \
  | tar -xz -C /tmp/arduinojson --strip-components=1
```

编译并运行：

```bash
cd /path/to/ai-peripheral-mcp
g++ -std=c++17 -O2 \
  -I firmware/src \
  -I /tmp/arduinojson/src \
  firmware/test/test_firmware.cpp \
  firmware/src/hid_abs_mouse.cpp \
  firmware/src/hid_keyboard.cpp \
  firmware/src/protocol_handler.cpp \
  -o /tmp/test_firmware

/tmp/test_firmware
# ALL FIRMWARE HOST TESTS PASSED
```

### Python ↔ C++ 线格式互通

先编译固件协议栈 stdio 桩：

```bash
g++ -std=c++17 -O2 \
  -I firmware/src \
  -I /tmp/arduinojson/src \
  firmware/test/fw_stdio_sim.cpp \
  firmware/src/hid_abs_mouse.cpp \
  firmware/src/hid_keyboard.cpp \
  firmware/src/protocol_handler.cpp \
  -o /tmp/fw_stdio_sim
```

再从 `mcp_server` 目录运行验证脚本：

```bash
cd mcp_server
uv sync --frozen
uv run python ../firmware/test/verify_py_cpp_wire.py /tmp/fw_stdio_sim
# PYTHON <-> C++ FIRMWARE WIRE COMPATIBILITY PASSED
```

---

## 硬件测试

硬件测试脚本在 [tools/hwtest/](../tools/hwtest/)，脚本清单与安全边界见 [tools/hwtest/README.md](../tools/hwtest/README.md)。逐阶段方法、判据与原始记录见 [hardware-test-log.md](./hardware-test-log.md)。

运行硬件测试前必须满足：

- 目标机是可丢弃机器；
- 已关闭自动睡眠与 USB 选择性挂起；
- 串口用 `/dev/serial/by-id/...` 稳定名；
- 同一串口没有第二个进程占用；
- 操作者清楚每个脚本会移动鼠标、按键或拖拽。

> 硬件脚本只用于测试，不是产品代码。部分脚本直接开串口、绕过 MCP 层，运行前先读脚本头部的用法与安全说明。

---

## v0.1 实测摘要

**范围：Linux 控制机 + Windows 目标机。** 其他控制机/目标机组合未验证。

| 项目 | 结果 | 判据 / 备注 |
| :--- | :--- | :--- |
| 9 个 MCP 工具全链路 | 一次会话全部生效，回执与画面一致 | 通过 |
| 落点精度 | 13 个标定点（9 网格 + 四角 0.5% 内缩），光标尖端 vs 下达坐标最大 **2.2 px**；vs 红十字中心最大 2.5 px | ≤4 px，通过 |
| 启动 / 退出补释放 | 日志齐全，退出无粘键 | 通过 |
| 采集通路 | 1920×1080 / MJPG 协商成功，无陈旧帧、无挂死 | 通过 |
| 自动化测试 | 178 passed | 通过 |
| 串口防复位 / 独占 | POSIX A1 打开方式；非 root 第二进程 `EBUSY`；`uptime_ms` 单调 | 通过（Linux） |
| 软件看门狗 | 裸按停喂约 10.0s 释放；无关指令不续期；拖拽 `move` 续期 | 通过；TWDT 本体未测 |
| 供电路径 | OTG 续电存活；未观测到整板掉电 | 部分通过；无表计 |
| 清晰度 | 全屏 1920 q80：12px 17/20（第 8 阶段）、2026-12-08 holdout 18/20；10px 全屏 12/20，region 10px 17/20 | 12px 边缘；10px 全屏未达标 |

### 清晰度与 YUYV / 4:4:4 对照

2026-12-08 补做 7 配置 × 2 套种子（tuning / holdout，各 11 个样本）的盲测，读图模型 DeepSeek V4.1 Flash，采集源 1920×1080。结论：

- **4:4:4 对 4:2:0 无可复现收益**；
- **YUYV 全屏 10px 在 tuning / holdout 均更低**，12px 方向不一致；
- **`region` 仍是唯一稳定收益**（同一 MJPG q80 420，全屏 vs region：tuning +5/+8、holdout +1/+5）。

产品默认保持 **MJPG + q80 + 4:2:0**。完整表格、口径与限制见 [yuyv-results.md](../tools/hwtest/yuyv-results.md) 和 [yuyv-method.md](../tools/hwtest/yuyv-method.md)。

---

## 控制地图 Phase 2 真机验收（2026-12-10）

在 Linux 控制机 + Arch Linux（KDE Plasma 6 / `kwin_wayland`）目标机、`1920×1080` / MJPG 上完成第一轮真机验收；方法、原始数据与限制见 [hardware-test-log.md](./hardware-test-log.md) 的「v0.2 Phase 2 PR3 控制地图真机验收」：

- **V1**：5 个地图连续保存（4 → 11 个锚点），完整性 `full/ok`，5 个状态节点识别全部准确，`map_save` 墙钟 0.19–0.20 s。
- **V2**：完整 5 状态地图的 2 边可逆路径 **10/10**，median **1847 ms**、0 B 图像；lean 地图 **10/10**，median 1487 ms。
- **V3**：负向 **5/5** `IRREVERSIBLE_GATE_BLOCKED`、0 HID、0 图像；**正向不可逆执行按 PR2/PR3 边界未实现，未验证**，不能写成 V3 全部通过。
- **V4**：分辨率不匹配、起点漂移、错误节点三类各 **3/3**。默认 `max_frame_age_s=1.0` 下锚点应带 `search_region`；无搜索区的全帧匹配地图在超时诊断时可能因匹配耗时超过年龄上限返回 `STALE_MATCH_FRAME`（安全失败，非 `WRONG_NODE_REACHED`）；带搜索区时 3/3 正常返回 `WRONG_NODE_REACHED`。
- **V5**：并发 `release_all` **3/3 `CANCELLED`**、后续边 0 派发、日志敏感串 0 次、无粘键。

未覆盖：Windows / macOS 目标机、其他分辨率与缩放、真实业务应用、V3 正向。以上为当前证据边界，不据此宣称「V1–V5 全部通过」。

对应的 v0.2 计划见 [roadmap.md](./roadmap.md)。

---

## 未覆盖 / 待验证

以下项目在 v0.1 **没有足够证据**，不要对外写成已通过：

- TWDT 本体 5s 复位（仅有裸 RST 参考）；
- 「释放卡住升级」5s；
- 双供电倒灌电流 / 残压（无表计）；
- Linux 目标机；
- Windows / macOS 控制机的串口与采集路径；
- BIOS / 登录界面；
- 中文输入；
- 睡眠唤醒后的自动重枚举；
- 产品目标模型下的清晰度验收。

---

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) 运行：

- **Python**：Python 3.11 / 3.12 / 3.13 矩阵，`uv sync --frozen`，`uv run pytest -q`；
- **Firmware host**：下载 ArduinoJson 7.2.0，编译并运行宿主机单测与线格式互通；
- **PlatformIO**：仅在推送到 `main` 时编译固件（缓存 PlatformIO 包与 `libdeps`）。

CI 不连接真实硬件，因此不能替代 `tools/hwtest/` 的实机验证。
