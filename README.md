# ai-peripheral-mcp

[简体中文](./README.md) | [English](./README.en.md)

让 AI 通过 **USB 视频采集卡「看」目标机屏幕**，通过 **ESP32-S3 原生 USB HID「动」目标机键鼠**，并封装成 [MCP](https://modelcontextprotocol.io/)（Model Context Protocol）服务的本地控机方案。

[![CI](https://github.com/Gao-MilchstraBe/ai-peripheral-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Gao-MilchstraBe/ai-peripheral-mcp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](./mcp_server/pyproject.toml)

> **状态：v0.1 基线 + Phase 2 控制地图（已合并到 main）。** v0.1 的 9 工具链路在 **Linux 控制机 + Windows 目标机**实测；Phase 2 的 17 工具与控制地图在 **Linux 控制机 + Arch Linux / KDE Wayland 目标机**实测。未验证项在[已知限制](#已知限制)中逐条列出；本项目不把占位值或未测项写成「已验证」。

---

## 为什么做这个

- **目标机不用装任何软件。** ESP32-S3 在目标机看来就是一套普通 USB 键鼠，免驱；画面走 HDMI/DP → UVC 采集卡，不依赖目标机网络或远程桌面服务。
- **绝对坐标，指哪打哪。** 固件使用 USB HID 绝对坐标指针（`0..32767`），MCP 对外统一为 `0..1000` 归一化坐标，绕开目标机 DPI、显示缩放和鼠标加速曲线。
- **Mock 先行，没有硬件也能联调。** MCP 服务默认 `mock` 模式，采集端返回合成桌面，传输端返回模拟回执；完整工具链和测试可以先跑通。
- **AI 原生接口。** FastMCP stdio 服务，17 个工具覆盖截图、移动、点击、拖拽、滚轮、输入、组合键、状态与紧急释放，以及受控模板、条件等待、线性微宏和控制地图，可直接接入任意 MCP 客户端。

### 与常见远程控机方案的边界

| 方案 | 目标机装软件 | 看 BIOS / 登录界面 | 网络依赖 | AI 原生接口 | 额外硬件 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| VNC / RDP | 是 | 通常不能 | 是 | 需自行封装 | 无 | 依赖目标机系统内服务 |
| PiKVM | 否 | 能 | 是 | Web / API | 采集卡 + 控制板，通常含 ATX | 功能完整，成本和部署更重 |
| **本项目** | **否** | **理论可行，未实测** | **否**（控制机本地 USB） | **MCP stdio** | UVC 采集卡 + ESP32-S3 | 轻量、可 Mock，只做「画面 + 键鼠」 |

本项目**不提供** Web UI、ATX 电源控制、音频、文件传输或剪贴板同步；它只解决一件事：让 AI 看见画面并操作键鼠。

---

## 架构

```mermaid
flowchart LR
    AI["MCP client / AI agent"] <-->|"MCP (stdio)"| Bridge["Python bridge<br/>FastMCP"]
    Bridge -->|"JSONL over UART"| ESP["ESP32-S3 firmware"]
    ESP -->|"USB HID<br/>absolute mouse + keyboard"| Target["Target machine"]
    Target -->|"HDMI / DP"| Capture["UVC capture card"]
    Capture -->|"USB video"| Bridge
```

- **AI / MCP 客户端**：负责看图决策，调用 MCP 工具。
- **Python 桥**：采集卡抓帧、JPEG/PNG 输出、坐标换算、串口 JSONL、控制地图资产与执行、异常补释放与日志。
- **ESP32-S3 固件**：解析 JSONL，执行绝对鼠标 / 键盘 HID 动作；保留按下态和看门狗所需的最小状态。

协议、错误码、坐标与看门狗语义以 [docs/design-v0.1.md](./docs/design-v0.1.md) 为准。

---

## 硬件与接线

| 角色 | 设备 | 说明 |
| :--- | :--- | :--- |
| 控制机 | Linux 主机 | 插采集卡 + 串口，运行本 MCP 服务；Windows 控制机路径未实测 |
| 视频采集 | UVC 采集卡（HDMI / DP → USB） | 目标机画面输出接采集卡输入 |
| 控制板 | ESP32-S3 N16R8 | 固件在 `firmware/`，PlatformIO 工程 |
| 目标机 | 被控电脑（如 Windows 桌面） | OTG 口接它的 USB，出现一套 HID 键鼠 |

**板子两个 USB-C 口不能插反**（以板载丝印为准）：

- **`com` 口**（CH343 / CP2102 串口）→ 接**控制机**，用于烧录与 JSONL 控制，枚举为 `/dev/ttyACM*` 或 `COM*`。
- **`usb` 口**（原生 USB / OTG，GPIO 19/20）→ 接**目标机**，枚举为 HID 键盘 + 绝对鼠标（VID:PID `303a:1001`）。

**供电禁忌**：

- 禁止在 USB 供电的同时再从 5V 引脚外接电源；注意防倒灌。
- 不要把 OTG 口接到控制机当串口用。
- 调试固件时先关闭所有串口监视器（`pio device monitor` 等），一个串口只能被一个进程占用。

---

## 快速开始

### 0. 前置条件

- 控制机：Linux（v0.1 实测环境），Python ≥ 3.11，[uv](https://docs.astral.sh/uv/)，PlatformIO Core（`uv tool install platformio`）。
- 目标机：Windows（v0.1 基线实测）或 Arch Linux / KDE Wayland（Phase 2 控制地图实测）；建议 **US-QWERTY 键盘布局、关闭中文输入法、关闭 CapsLock**；单屏输出或同分辨率镜像（不开扩展屏）。
- 目标机选型：能承受「乱输入、粘键、看门狗复位」的机器。**禁止用于单位电脑或任何不容许误操作的机器。**

### 1. 先跑 Mock（不需要任何硬件）

```bash
cd mcp_server
uv sync --frozen
uv run pytest -q          # 228 passed
uv run ai-peripheral-mcp  # 默认 PERIPHERAL_MODE=mock，不会真控机
```

`ai-peripheral-mcp` 是 stdio MCP 服务，启动后会等待客户端连接；下一步把它注册到 MCP 客户端即可。

### 2. 烧录固件

```bash
cd firmware
pio run                 # 编译（espressif32@6.12.0 + Arduino-ESP32 2.0.17，版本已钉死）
pio run -t upload       # 烧录（com 口接控制机）
```

烧录完成后**关闭所有串口监视器**再启动 MCP 服务。服务已内建 POSIX A1 打开方式（开前 DTR/RTS 置高、清 HUPCL、TIOCEXCL），不要自己裸开串口或在外部脚本里手写 `dtr=False; rts=False`——实测可能触发板子复位。

原始 JSONL 回执（发 `{"id":1,"cmd":"ping"}`）形如：

```json
{"id":1,"ok":true,"usb_mounted":true,"uptime_ms":125430,"fw":"0.1.0"}
```

固件回执字段名是 **`fw`**；经 MCP 后由 `device_status` 映射为 `transport.fw_version`。**若 `usb_mounted=false`，先检查 OTG 是否插好，不要继续发键鼠指令。**

### 3. 启动真实模式

```bash
cd mcp_server
PERIPHERAL_MODE=real \
PERIPHERAL_SERIAL_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_XXXX-if00 \
PERIPHERAL_CAPTURE_INDEX=4 \
uv run ai-peripheral-mcp
```

- 串口请用 `/dev/serial/by-id/...` 稳定名，不要用会漂移的 `/dev/ttyACM0`。
- 采集卡索引用 `v4l2-ctl --list-devices` 查。
- 串口权限：把用户加入发行版对应组（Arch 为 `uucp`），或配置 udev ACL。
- 控制地图库默认是服务目录下的 `maps/`；建议用 `PERIPHERAL_MAPS_DIR` 指向固定绝对路径。

### 4. 接入 MCP 客户端

以 stdio 方式接入（通用 MCP 客户端格式），把路径和串口换成你的：

```json
{
  "mcpServers": {
    "ai-peripheral": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/absolute/path/to/ai-peripheral-mcp/mcp_server",
        "ai-peripheral-mcp"
      ],
      "env": {
        "PERIPHERAL_MODE": "real",
        "PERIPHERAL_SERIAL_PORT": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_XXXX-if00",
        "PERIPHERAL_CAPTURE_INDEX": "4"
      }
    }
  }
}
```

**不带 `env` 就是 Mock 模式**，后续验证会全部「成功」但目标机毫无动静。注册后先确认环境变量确实传给了服务进程。

### 5. 首次验证

按顺序让 AI 做四件事：

1. `device_status` → 确认 `ready: true`、`capture.frame_width/height`、`transport.usb_mounted: true`。
2. 全屏 `screenshot` → 应看到目标机桌面；元数据 `source=` 应与上一步 `capture` 读回一致，`output` 宽为 `min(source 宽, 配置上限)`，配置上限默认 1920。
3. `mouse_move(500, 500)` → 光标应出现在屏幕正中。
4. `type_text` 发一段短 ASCII（如 `abc123`）→ 在目标机记事本里**目视逐字核对**；字符不对先查键盘布局、中文输入法和 CapsLock。

四项都正常，再读[安全边界](#安全边界先读)与 [docs/operations.md](./docs/operations.md) 后开始正式使用。

---

## 工具一览（17 个）

坐标统一使用 **归一化 `0..1000`**：`(0,0)` 左上角，`(1000,1000)` 右下角；服务端换算成 HID 绝对坐标 `0..32767`。越界自动 clamp。

### 基础控制与视觉（13 个）

| 工具 | 参数 | 行为 |
| :--- | :--- | :--- |
| `screenshot` | `region: [x1,y1,x2,y2]`（可选，`0..1000`，需 `x1<x2, y1<y2`） | 不传时返回全屏 JPEG（最大宽 1920、**只缩小不放大**、质量 80）；传 `region` 时从**采集卡当前原帧**无损裁剪 PNG，不受全屏宽度限制。返回图片 + 元数据文本（`mode / timestamp / source / output / coord_space`）；小字工作流见 [docs/operations.md](./docs/operations.md) |
| `mouse_move` | `x, y` | 移动光标（悬停展开菜单用） |
| `mouse_click` | `x, y, button="left"\|"right"\|"middle", clicks=1\|2` | 移动并单击 / 双击 |
| `mouse_drag` | `x1, y1, x2, y2, button="left"\|"right"` | 按住 → 线性步进 → 释放；中途失败会补释放且**不自动重发拖拽** |
| `mouse_scroll` | `delta`（`-127..127`，正上负下），`x, y`（可选，须成对） | 可选先移动再滚轮 |
| `type_text` | `text`（**仅可打印 ASCII**，0x20–0x7E） | 超过 128 字符自动分片；含中文、`\n`、`\t` 等直接报错且不发键 |
| `key_press` | `keys: [..]`（≤6 个标准键名，小写） | 组合键，如 `["ctrl","c"]`、`["meta","r"]`、`["enter"]` |
| `device_status` | 无 | 采集 / 串口 / `usb_mounted` / 固件版本 / `uptime_ms` |
| `release_all` | 无 | 紧急释放所有键；**成功只代表固件按当时挂载状态完成清理，不证明目标机已释放** |
| `capture_template` | `template_id, region, overwrite=False` | 从当前原帧无损裁剪并保存受控模板；纯色 / 低方差区域会被拒绝。 |
| `locate_template` | `template_id, search_region=None, threshold, ambiguity_margin` | 只读匹配模板，返回 `found` / `not_found` / `ambiguous` 与归一化坐标。 |
| `wait_for_condition` | `mode, region, search_region, template_id, timeout_ms, poll_ms, ...` | 本地等待 `screen_stable` / `region_changed` / `template_present` / `template_absent`，不产生模型往返。 |
| `run_sequence` | `steps, max_duration_s, expected_resolution, max_frame_age_s, include_screenshot_on_failure` | 有界线性微宏；失败即停，绝不自动重发。 |

可用键名：`alt` `backspace` `capslock` `ctrl` `delete` `down` `end` `enter` `esc` `f1`–`f12` `home` `insert` `left` `meta` `pagedown` `pageup` `printscreen` `right` `shift` `space` `tab` `up`，以及字符键 `a`–`z`、`0`–`9`、`-` `=` `[` `]` `\` `;` `'` `,` `.` `/` `` ` ``。

### 控制地图（4 个）

| 工具 | 参数 | 行为 |
| :--- | :--- | :--- |
| `map_list` | `include_invalid=True` | 列出地图库；`valid` 只代表轻量结构与锚点存在性检查，完整校验用 `map_get`。 |
| `map_get` | `map_id, check_integrity=True, detect_current_node=False` | 读取地图与完整性状态；`detect_current_node` 以只读单帧识别当前节点，不取 HID 锁、0 HID。 |
| `map_save` | `map_id, title, anchors, nodes, edges, source_width/height, description, app_name, base_map_id, dry_run=False` | 原子发布不可变地图；支持 `base_map_id` 锚点继承与单帧 `capture_region` 裁剪；`dry_run=True` 零写入。 |
| `map_run` | `map_id, edges, params, allow_irreversible, confirm_irreversible_edges, confirm_map_revision, max_duration_s, max_frame_age_s, include_screenshot_on_failure` | 按显式边序列执行；共享截止时间、帧守卫、急停代次、失败诊断图；路径含不可逆边时静态拒绝、0 HID。 |

## 控制地图（Phase 2）

控制地图把“页面状态 + 允许的路线”保存为可复用资产，适合让 AI 少看图、少往返地执行固定流程。

- **资产**：`<PERIPHERAL_MAPS_DIR>/<map_id>/map.json` + `anchors/*.png`；新 ID 不可变，改版用 `base_map_id` 继承锚点。
- **状态**：节点用 `all_of` / `none_of` 锚点判断；`none_of` 可排除弹窗等干扰。
- **路线**：边声明 `from_node` / `to_node` / `steps` / `post_check`；`map_run` 只接受显式边序列，不自动寻路。
- **安全**：路径中只要有一条不可逆边（`edge.irreversible` 或目标节点 `irreversible`），整个路径在派发前静态返回 `IRREVERSIBLE_GATE_BLOCKED`、0 HID。不可逆边必须是单步 `locate_and_click`，且不允许文本参数；PR2/PR3 不执行不可逆边，即使传入 `allow_irreversible=true` 与精确确认也会被拒绝。
- **成本**：成功执行只返回结构化结果，不回传截图；失败按策略附诊断图。
- **性能**：锚点尽量给 `search_region`。全帧匹配在 1080p 复杂地图上可能超过默认 `max_frame_age_s=1.0`，导致超时诊断返回 `STALE_MATCH_FRAME`（安全失败）；此时优先缩小搜索区，或显式增大该参数。

最小调用示例：

```text
map_get(map_id="demo", check_integrity=True, detect_current_node=True)
map_run(map_id="demo", edges=["fill_order_code", "open_confirm_dialog"], params={"order_code": "ORD-3001"})
```

建图与验收细节见 [docs/design-control-map-phase2.md](./docs/design-control-map-phase2.md) 与 [docs/hardware-test-log.md](./docs/hardware-test-log.md)。

---

## 配置（环境变量）

| 变量 | 默认 | 说明 |
| :--- | :--- | :--- |
| `PERIPHERAL_MODE` | `mock` | `mock` / `real`。**不设就是 mock，不会真控机** |
| `PERIPHERAL_SERIAL_PORT` | 无 | `real` 模式必填；建议 `/dev/serial/by-id/...` |
| `PERIPHERAL_BAUD_RATE` | `115200` | 串口波特率；升 921600 仅附录实验，未作为门槛 |
| `PERIPHERAL_COMMAND_TIMEOUT_S` | `3.0` | 单条指令超时（秒） |
| `PERIPHERAL_RELEASE_ALL_RETRIES` | `2` | 异常补发 `release_all` 重试次数（0..5） |
| `PERIPHERAL_CAPTURE_INDEX` | `0` | 采集卡设备索引 |
| `PERIPHERAL_CAPTURE_WIDTH` | `1920` | 请求采集宽（只是请求值，读回为准） |
| `PERIPHERAL_CAPTURE_HEIGHT` | `1080` | 请求采集高 |
| `PERIPHERAL_CAPTURE_FOURCC` | `MJPG` | 请求像素格式；当前采集卡的实测起点，非通用最优。2026-12-08 对照未测到 `YUYV` 的清晰度收益（全屏 10px 反而更低），详见 [tools/hwtest/yuyv-results.md](./tools/hwtest/yuyv-results.md) |
| `PERIPHERAL_FULL_SCREENSHOT_WIDTH` | `1920` | 全屏截图**最大宽上限**（只缩小不放大） |
| `PERIPHERAL_FULL_SCREENSHOT_JPEG_QUALITY` | `80` | 全屏 JPEG 质量（1..100） |
| `PERIPHERAL_FULL_SCREENSHOT_JPEG_SUBSAMPLING` | `420` | 全屏 JPEG 色度采样（`420`=4:2:0，`444`=4:4:4 实验开关）；2026-12-08 真机对照未测到可复现收益，保持默认 `420` |
| `PERIPHERAL_MOCK_IMAGE` | 无 | Mock 模式自定义背景图路径 |
| `PERIPHERAL_TEMPLATES_DIR` | `templates` | 受控模板目录（`capture_template` / `locate_template`） |
| `PERIPHERAL_MAX_SEQUENCE_STEPS` | `20` | 单次 `run_sequence` 最大步数 |
| `PERIPHERAL_MAX_SEQUENCE_DURATION_S` | `20.0` | 单次 `run_sequence` 最大时长（秒） |
| `PERIPHERAL_MAPS_DIR` | `maps` | 控制地图库根目录（相对服务工作目录，建议用绝对路径） |
| `PERIPHERAL_MAX_MAP_EDGES` | `5` | 单次 `map_run` 显式路径最大边数（1..10），不限制地图总边数 |
| `PERIPHERAL_LOG_FILE` | 见下 | 日志文件路径 |

非法值（如 `PERIPHERAL_CAPTURE_FOURCC=abcd`、`PERIPHERAL_FULL_SCREENSHOT_WIDTH=0`、浮点/布尔字符串）在启动时直接报 `ConfigError`，不会带着错误配置跑。

**日志**：默认写到用户状态目录，不在仓库里、也不碰 `stdout`（避免污染 MCP 协议流）：

- Linux：`~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log`（设置了绝对路径的 `XDG_STATE_HOME` 则为 `$XDG_STATE_HOME/ai-peripheral-mcp/logs/...`）
- macOS：`~/Library/Application Support/ai-peripheral-mcp/logs/...`
- Windows：`%LOCALAPPDATA%\ai-peripheral-mcp\logs\...`

---

## 安全边界（先读）

1. **只用于可承受误操作的目标机。** 本项目会真实移动鼠标、按键、拖拽，甚至在看门狗超时后让板子复位重枚举。禁止接单位电脑或生产机。
2. **固定目标机的分辨率与显示缩放。** 归一化 `0..1000` → HID `0..32767` → 物理像素的换算链本身不依赖 DPI；会出问题的是把**逻辑像素当物理像素**去估算窗口几何和落点。换分辨率、缩放或窗口布局后按采集画面重新标定（判据 ≤4 px）。
3. **关闭目标机自动睡眠与 USB 选择性挂起。** 实测 Windows 从睡眠唤醒后不会自动重新枚举 OTG HID，必须**物理重插 OTG** 才能恢复（v0.1 不做后台自动重枚举）。运行中若 `device_status` 报 `usb_mounted=false`，立即停止 HID 操作。
4. **`release_all` 成功 ≠ 目标机已清键。** 它只确认固件按当时挂载状态做了本地清理并/或发出了释放报告。按住左键拔插 OTG 后，Windows 会保留拖拽捕获；真实无线鼠标在同样场景也不会自动释放，这是 HID 设备行为，**标记不修复（won't fix）**。受控恢复流程见 [docs/operations.md](./docs/operations.md)。
5. **中文不能输入；小字请用紧凑 `region`。** `type_text` 只接受可打印 ASCII（0x20–0x7E）；中文、全角符号、`\n`、`\t` 会被明确拒绝且**不发任何键**。需要换行请用 `key_press(["enter"])`。全屏 10px 小字未达验收线，精确读字请用 `screenshot(region=...)` 取原帧裁剪并做二次确认。
6. **控制地图只执行可逆边。** 路径中只要有一条不可逆边（边或目标节点标了 `irreversible`），整条路径在按第一个键之前就被拒绝；当前版本不执行不可逆动作。
7. **地图新 ID 不可变。** `map_save` 不会覆盖已有地图；改版请用 `base_map_id` 生成新 ID，旧地图保留。

完整 12 条操作注意事项、受控恢复流程与小字工作流见 [docs/operations.md](./docs/operations.md)。

---

## 验证结果

### v0.1 基线（Linux 控制机 + Windows 目标机）

> 9 个基础工具一次会话全链路。详细方法与复现命令见 [docs/testing.md](./docs/testing.md)。

| 项目 | 结果 |
| :--- | :--- |
| 9 个 MCP 工具全链路 | 一次会话全部生效，回执与画面一致 |
| 落点精度 | 13 个标定点（9 网格 + 四角内缩），光标尖端 vs 下达坐标最大 **2.2 px**（判据 ≤4 px） |
| 启动 / 退出补释放 | 日志齐全，退出无粘键 |
| 采集通路 | 1920×1080 / MJPG 协商成功，无陈旧帧、无挂死 |
| 自动化测试 | 当前 main：`uv run pytest` **228 passed**（v0.1 基线为 148） |
| 清晰度 | 2026-12-08 用 DeepSeek V4.1 Flash 复测：全屏 q80 420 在 holdout 12px 18/20、10px 12/20（严格）；region 10px 17/20。10px 全屏仍不达标；4:4:4 / YUYV 未测到可复现收益 |

### Phase 2 控制地图（Linux 控制机 + Arch Linux / KDE Wayland 目标机）

> 2026-12-10 真机验收，17 工具，1920×1080 / MJPG。原始记录见 [docs/hardware-test-log.md](./docs/hardware-test-log.md)。

| 项目 | 结果 |
| :--- | :--- |
| 资产保存 / 加载（V1） | 5 个地图连续保存（4 → 11 锚点），完整性 `full/ok`，5 个状态识别准确；`map_save` 0.19–0.20 s |
| 可逆 2 边（V2） | 完整 5 状态地图 **10/10**，median **1847 ms**、0 B 图像；lean 地图 10/10，median 1487 ms |
| 不可逆门禁（V3） | 负向 **5/5** `IRREVERSIBLE_GATE_BLOCKED`、0 HID；**正向不可逆执行未实现、未验证** |
| 漂移 / 错节点（V4） | 分辨率不匹配 3/3、起点漂移 3/3、错误节点 3/3；锚点带 `search_region` 时默认参数下 3/3 `WRONG_NODE_REACHED` |
| 急停 / 脱敏 / 粘键（V5） | 并发 `release_all` 3/3 `CANCELLED`、后续边 0 派发、日志敏感串 0 次、无粘键 |

**结论口径**：本 README 不把占位值或未测项写成「已验证」。对外集成前请先阅读[已知限制](#已知限制)与 [docs/operations.md](./docs/operations.md)。

---

## 已知限制

| 项 | 现状 | 计划 |
| :--- | :--- | :--- |
| TWDT 本体 5s 复位 | 占位值；仅裸 RST 参考（复位后 280–430 ms 恢复应答） | v0.2 固件加故障注入钩子后实测 |
| 「释放卡住升级」5s | 本轮未测到（无法安全构造故障现场） | 同上 |
| 双供电倒灌电流 / 残压 | 无表计，仅有「无倒灌迹象」的目视结论 | 借万用表量电流/电压 |
| Linux 目标机 | Phase 2 已在 Arch Linux / KDE Wayland 上验证控制地图；其他发行版 / 桌面未测 | 按需补测其他 Linux 目标机 |
| Windows 控制机 | 串口与 DirectShow/MSMF 采集路径未测 | 视需要补测 |
| 控制地图不可逆执行 | 路径含不可逆边时静态拒绝、0 HID；正向执行未实现 | 后续独立 PR 做不可逆执行 + 强确认 |
| 控制地图自动寻路 / 覆盖 / 删除 | 仅显式边序列；地图新 ID 不可变；无 `map_delete` / `overwrite` / `target_node` | 按需评估 |
| 控制地图跨分辨率 | 地图绑定 `source_width × source_height`；跨分辨率模板迁移未实现 | 需要时补 |
| 真实业务应用 | 只在 5 状态静态测试页验证，未在真实业务系统上验证 | 先选可丢弃环境补测 |
| 清晰度验收 | 默认 q80 的绝对分随读图模型与页面变化；10px 全屏仍不达标，region 可达标；4:4:4 与 YUYV 未测到可复现收益 | 用产品目标模型复测同一套种子 |
| 中文输入 | 非 ASCII 直接拒发 | v0.2 中文输入增强 |
| 睡眠唤醒自动重枚举 | 需物理重插 OTG | 评估后台自动恢复 |
| BIOS / 登录界面 | HID 与采集理论上可用，但未实测 | 需要时补测 |

**明确不修复（won't fix）**：按住左键拔插 OTG 后目标机保留拖拽捕获。真实无线鼠标在同样场景也不会自动释放，判定与真实 HID 设备行为一致，**不列入 v0.2 修复计划**；使用上仍须遵守受控恢复流程。

更完整的 v0.2 待办与非目标见 [docs/roadmap.md](./docs/roadmap.md)。

---

## 平台矩阵

| 控制机 \ 目标机 | Windows | Linux | macOS |
| :--- | :--- | :--- | :--- |
| **Linux** | ✅ v0.1 实测 | ✅ Phase 2 实测（Arch / KDE Wayland） | ❌ 未测 |
| **Windows** | ❌ 未测 | ❌ 未测 | ❌ 未测 |
| **macOS** | ❌ 未测 | ❌ 未测 | ❌ 未测 |

「未测」不是「不支持」；它表示当前没有足够证据。Phase 2 的 Linux 目标机结论仅覆盖 Arch Linux / KDE Wayland。欢迎按 [CONTRIBUTING.md](./CONTRIBUTING.md) 提交补测结果。

---

## 仓库结构

```text
.
├── README.md / README.en.md
├── LICENSE / NOTICE
├── CONTRIBUTING.md / SECURITY.md
├── docs/
│   ├── design-v0.1.md          # 设计真源：协议、错误码、坐标、看门狗、验收基线
│   ├── design-control-map-phase2.md # Phase 2 控制地图设计与验收规格
│   ├── hardware-test-log.md    # 0–8 阶段与 Phase 2 真机验收记录
│   ├── testing.md              # 测试分层、复现命令与验证摘要
│   ├── operations.md           # 12 条操作注意事项、受控恢复与小字工作流
│   └── roadmap.md              # v0.2 待办与非目标
├── firmware/                   # ESP32-S3 N16R8 固件（PlatformIO）
│   ├── platformio.ini
│   ├── src/                    # main / protocol_handler / hid_abs_mouse / hid_keyboard / hold_watchdog / keymap
│   └── test/                   # 固件宿主机单测与 Python↔C++ 线格式校验
├── mcp_server/                 # Python MCP 服务（uv + FastMCP）
│   ├── src/ai_peripheral_mcp/
│   │   ├── config.py           # 环境变量解析与校验
│   │   ├── protocol.py         # 坐标换算、ASCII/键名校验、错误码、分片
│   │   ├── control_map.py      # 控制地图 Schema、资产库、节点判定与执行器
│   │   ├── sequence.py         # 线性微宏、步数/时长/字符预算校验
│   │   ├── vision.py           # 模板匹配、图像差异与模板编解码
│   │   ├── server.py           # FastMCP stdio 入口、17 个工具、操作日志中间件
│   │   ├── capture/            # 采集抽象 + OpenCV 真驱动 + Mock
│   │   └── transport/          # 串口抽象 + PySerial 真驱动 + Mock
│   └── tests/                  # 单测、Mock 端到端、控制地图工具与真驱动桩测试
└── tools/hwtest/               # 硬件测试脚本（仅测试用，不改产品代码）
```

---

## 开发与测试

```bash
cd mcp_server
uv sync --frozen
uv run pytest -q                  # 228 passed
uv run pytest -q tests/test_mock_e2e.py   # 单文件
```

固件宿主机单测、Python↔C++ 线格式互通、CI 命令与硬件复现步骤见 [docs/testing.md](./docs/testing.md)。

- 协议、错误码、坐标语义以 [docs/design-v0.1.md](./docs/design-v0.1.md) 为准，改代码前先读对应章节。
- 固件与 Python 侧的线格式有交叉校验：`firmware/test/verify_py_cpp_wire.py`。
- 新增工具或改参数名后，同步设计文档第 5 节与本 README 的工具表。

---

## 贡献

欢迎 Issue 和 Pull Request。提交前请阅读 [CONTRIBUTING.md](./CONTRIBUTING.md)；涉及硬件行为的改动，请在 PR 中写明目标机、控制机、采集卡与复现步骤。

安全问题请不要开公开 Issue，按 [SECURITY.md](./SECURITY.md) 私下报告。

## 许可证

[Apache-2.0](./LICENSE)。第三方组件许可见 [NOTICE](./NOTICE)。
