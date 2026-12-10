# 控制地图 Phase 2 设计方案：控制地图资产库与按需执行（Proposal）

> **状态**：设计提案（待评审拍板，未实现代码）  
> **基准仓库**：`ai-peripheral-mcp`（分支 `main`，基于 Phase 1 commit `6d239bf`、`9c1074d`）  
> **上游依据**：[design-control-map.md](./design-control-map.md)、[design-v0.1.md](./design-v0.1.md)、[operations.md](./operations.md)、[testing.md](./testing.md)、[roadmap.md](./roadmap.md)、[hardware-test-log.md](./hardware-test-log.md)  
> **信息口径**：全文明确区分 **【已实测】**（经真机验证记录在案）、**【设计假设】**（基于架构约束的合理推导）与 **【待验证】**（需在 Mock/真机验收阶段实测确认），不编造未验证的硬件能力，不使用「100% 安全/准确」等不可证伪表述。

---

## 1. 背景与 Phase 1 可复用能力

### 1.1 现状与已实测基线

Phase 1 已合并并在 Linux 控制机 + Arch Linux（KDE Plasma 6 / `kwin_wayland`，`1920×1080` MJPG）目标机完成真机验收（见 [hardware-test-log.md](./hardware-test-log.md)「v0.2 Phase 1 控制地图与 Arch Linux 目标机补测（2026-12-09）」）：

- **【已实测】13 个既有 MCP 工具**：9 个核心工具（`CORE_TOOL_NAMES`）+ 4 个 Phase 1 视觉与微宏工具（`capture_template` / `locate_template` / `wait_for_condition` / `run_sequence`）。
- **【已实测】采集与视觉参数标定**：
  - `click` 回执至 UVC 采集变更帧到达耗时 `130.1–144.1 ms`（均值 `136.0 ms`）→ `DEFAULT_VERIFY_SETTLE_MS = 150`；
  - `park_cursor` 移出悬停区：`0–40 ms` 20/20 读到 `:hover` 旧帧，`60–180 ms` 25/25 恢复干净帧 → `DEFAULT_PARK_SETTLE_MS = 80`；
  - `DEFAULT_MATCH_THRESHOLD = 0.85`、`DEFAULT_AMBIGUITY_MARGIN = 0.05`、`DEFAULT_PIXEL_DIFF_THRESHOLD = 12` 与实测区分度吻合（有效命中 `0.9524–1.0000`，缺失控件 `≤ 0.7447`，重复按钮主次峰差 `0.0476 < 0.05` 准确判 `ambiguous`）；
  - 9 步 `run_sequence` 端到端闭环 3/3 通过，耗时 `2702–2771 ms`，成功路径 `0 B` 图像回传；
  - Chrome Wayland 下 `click` 后 `0 ms` 紧邻 `move` 移出按钮出现 `5/5` 丢点击，间隔 `≥ 30 ms` 或绑定 `verify` 后 `5/5` 命中（编排边步骤时需留意）。

### 1.2 Phase 1 直接可复用的模块与安全契约

| 模块 | 可复用能力 | Phase 2 复用原则 |
| :--- | :--- | :--- |
| `vision.py` | `TemplateStore`（路径穿越/符号链接拦截、字节/像素上限、低方差纯色拦截）、`match_template`（`found`/`not_found`/`ambiguous`）、`validate_template_id`、`validate_template_bgr`、`VisionResolutionError` | **直接复用**，每个地图的 `anchors/` 直接实例化私有 `TemplateStore` |
| `sequence.py` | `validate_sequence_steps`、`execute_sequence`、`run_wait_for_condition`、`parse_wait_spec`、`SEQUENCE_ACTIONS` 白名单、严格 `0..1000` 坐标校验、单调截止时间、`HARD_MAX_HID_COMMANDS=60`、`HARD_MAX_TOTAL_CHARS=2048`、`DEFAULT_VERIFY_SETTLE_MS=150` | **直接复用**，地图边的动作步骤不另起炉灶复制执行器 |
| `capture/base.py` | `CapturedFrame(frame, session_gen, grab_seq, captured_monotonic)`、`frame_to_bgr_array` | **直接复用**，节点到达判定严格基于 `grab_seq` 帧新鲜度 |
| `protocol.py` | `ErrorCode`、`ProtocolError`、`TransportError`、`chunk_ascii_text`、`validate_hotkey`、`validate_region` | **直接复用**，不改串口 JSONL v0.1 协议与固件 |
| `server.py` | `hid_exec_lock`、`control_lock`、`active_cancel_event`、`_OperationLogMiddleware`、`_redact_logged_params`、`_best_effort_release_all`、`_capture_diagnostic_image`、`_default_user_state_dir` | **直接复用**，保持现有 13 个工具签名与语义零变更 |

### 1.3 Phase 1 遗留痛点（Phase 2 要解决什么）

Phase 1 已有模板与微宏，但仍缺**跨会话可复用的结构化 UI 资产层**：
1. Agent 每次新会话都要重新看图回忆控件在哪、哪些页面之间如何跳转、哪些按钮是危险提交动作；
2. 模板分散在 `templates_dir` 中，未与分辨率（`source_width × source_height`）绑定，也未与“当前处于哪个界面状态”绑定；
3. 缺少统一的“声明式状态图 + 不可逆门禁 + 按需有界执行”封装，上层每次都要手写冗长的 `run_sequence` JSON。

---

## 2. Phase 2 目标与非目标

### 2.1 目标（按 [design-control-map.md](./design-control-map.md) 第 4 节 P1）

1. **受控控制地图资产库**：落地基于受控根目录的地图持久化管理，`map.json` 元数据与私有 `anchors/*.png` 分离存储，强制绑定 `source_width × source_height`，具备路径/符号链接/大小/完整性防护。
2. **4 个最小闭环 MCP 工具**：落地 `map_list`、`map_get`、`map_save`、`map_run`，使 MCP 总工具数由 13 增至 17（现有 13 个工具签名与行为零改动）。
3. **声明式有向状态图 + 按需有界执行**：支持调用方显式指定边序列（主模式）或基于当前单帧做一次无环静态最短路径规划（便捷模式），在单调截止时间、编排级 HID 锁和可取消护栏内执行。
4. **不可逆节点/边显式门禁**：默认阻断任何不可逆路径，要求调用方显式授权并精确确认目标不可逆边 ID，且在派发首个 HID 前全量拦断，避免半执行。
5. **无缝复用 Phase 1 安全语义**：严格坐标 `0..1000`、白名单动作、绝不自动重发、`stop_on_error` 强制、`may_have_taken_effect` 保守判定、`release_all` 兜底与日志脱敏。

### 2.2 非目标（明确不纳入 Phase 2）

- **不做 P2（KVM 透传录制）**：不引入控制机本地键鼠监听/转发录制器，不自动从人工操作反推地图。
- **不做 P3（自愈与回归基准）**：不做失败后自动微调锚点 ROI、自动切替代路径、自动重采样锚点或跨分辨率自动缩放模板。
- **不在 MCP 服务端内建长生命周期业务状态机**：不支持地图内条件分支（`if/else`）、循环（`for/while`）、脚本/表达式求值或跨工具调用的会话态确认 token；循环、业务数据读取与分支决策继续归上层 Agent/脚本。
- **不改固件与串口协议**：继续沿用 JSONL v0.1 与 9 条固件指令；P2 不开放 `mouse_down` / `mouse_drag` 进地图动作白名单。
- **不引入公网/远程共享库或任意本地路径读写**：地图与锚点仅限受控根目录与受控模板库来源。
- **不新增 `map_delete` / `map_validate` 工具**：见第 6.1 节论证。

---

## 3. 术语与典型使用流程

### 3.1 核心术语

- **Control Map（控制地图）**：面向特定目标应用与固定采集分辨率（`source_width × source_height`）的声明式有向 UI 状态图资产，由 `map.json` 与私有 `anchors/*.png` 组成。
- **Anchor（锚点）**：地图私有的视觉特征图像（无损 PNG）及其默认搜索 ROI 与匹配阈值参数，用于判定界面状态或定位可点击控件。
- **Node（UI 状态节点）**：可由一组锚点在单帧内判定的界面状态（例如 `order_form`、`confirm_dialog`、`order_submitted`）。
- **Edge（有向转移边）**：定义从 `from_node` 经由一条有界 Phase 1 白名单动作序列到达 `to_node` 的确定性交互路径（允许 `from_node == to_node` 的自环边）。
- **Irreversible Gate（不可逆门禁）**：对标注 `irreversible=true` 的边或进入 `irreversible=true` 节点的边实施的派发前显式授权阻断机制。

### 3.2 典型 Agent 使用流程

```text
[阶段 A：探索与建图（首次或重锚定）]
1. Agent 调用 device_status + screenshot，确认采集实际分辨率（如 1920x1080）与目标界面。
2. Agent 调用 map_list，确认是否已有对应应用与分辨率的地图。
3. （若无）Agent 用 Phase 1 capture_template 采样并经 locate_template 复核关键控件模板，
   或直接规划 region，随后调用 map_save(map_id="erp_order_1080p", ..., dry_run=True) 预检。
4. 预检通过后调用 map_save(..., dry_run=False) 落盘地图与私有 anchors/*.png。

[阶段 B：常规按需执行（零 VLM 识图往返）]
5. 新会话开始时，Agent 调用 map_list -> map_get(map_id="erp_order_1080p", detect_current_node=True)
   获取图结构及当前所处节点（如 order_form）。
6. Agent 调用 map_run(
       map_id="erp_order_1080p",
       edges=["fill_order", "open_confirm"],
       params={"order_code": "ORD-2026-0042"}
   ) —— 仅执行可逆前缀，在 confirm_dialog 停下，0 字节截图回传。

[阶段 C：不可逆门禁与人工/策略确认]
7. 若 Agent 直接请求包含不可逆边 submit_order 的路径且未显式授权：
   map_run 在 0 HID 派发前返回 ok=false, status="blocked", error_code="IRREVERSIBLE_GATE_BLOCKED",
   并给出 blocked_edges=["submit_order"] 与 safe_prefix_edges=["fill_order", "open_confirm"]。
8. Agent 确认已停在 confirm_dialog（按需 screenshot 二次核对）并获人工/上层策略批准后，
   显式调用：
   map_run(
       map_id="erp_order_1080p",
       edges=["submit_order"],
       allow_irreversible=True,
       confirm_irreversible_edges=["submit_order"]
   ) 完成终态提交。

[阶段 D：漂移或异常时退回视觉接管]
9. 若发生 RESOLUTION_MISMATCH / START_NODE_MISMATCH / WRONG_NODE_REACHED / SERIAL_TIMEOUT：
   map_run 立即中止、绝不自动重发，返回结构化诊断与现场截图；
   Agent 按 operations.md 检查画面状态，必要时人工介入或重新建图/重锚定。
```

---

## 4. 数据模型与 JSON Schema v1

### 4.1 明确设计决策：轻量声明式有向 UI 状态图

**推荐方案**：控制地图建模为**「静态有向 UI 状态图（Anchors + Nodes + Edges）」**，而非散落的纯动作宏集合。

- **理由**：
  1. 多个操作共享同一组界面状态与锚点，图结构天然表达「操作前必须在哪个界面（`from_node`）」与「操作后应到达哪个界面（`to_node`）」；
  2. 节点与边均可声明 `irreversible`，能清晰表达「进入某终态不可逆」与「执行某自环动作不可逆」两类业务风险；
  3. 图内**零脚本、零表达式、零循环、零分支**，彻底避免任意代码执行，保持与 Phase 1 `run_sequence` 的确定性边界一致。

### 4.2 实体定义与约束

| 实体 | 关键字段 | 约束规则 |
| :--- | :--- | :--- |
| **顶层 `ControlMap`** | `schema_version` (`1`), `map_id`, `title`, `description`, `app_name`, `source_width`, `source_height`, `created_at`, `updated_at`, `anchors`, `nodes`, `edges` | `schema_version` 严格为整数 `1`；`source_width/height` 严格正整数；`map_id` 符合单段安全标识符 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`（禁止 `/` 与 `..`）；顶层不允许未知字段 |
| **`Anchor`** | `anchor_id` (map 键), `file` (`anchors/<anchor_id>.png`), `size_px` (`[w, h]`), `sha256` (64 位小写 hex), `search_region` (可选 `[x1,y1,x2,y2]`), `threshold` (默认 `0.85`), `ambiguity_margin` (默认 `0.05`), `description` | `anchor_id` 单段安全标识符；每张地图最多 `64` 个锚点；`file` 必须严格等于 `f"anchors/{anchor_id}.png"`；`size_px` 须 `>= 4x4` 且不超过 `source_width × source_height` |
| **`Node`** | `node_id` (map 键), `title`, `description`, `irreversible` (默认 `false`), `anchors` (`{"all_of": [...], "none_of": [...]}`) | 每张地图最多 `64` 个节点；`all_of` 非空（`1..8` 个锚点引用），`none_of` 可选（`0..8` 个），且 `all_of` 与 `none_of` 无交集；所有锚点引用支持字符串 `anchor_id` 或覆写对象 `{"anchor_id": "...", "search_region": ..., "threshold": ..., "ambiguity_margin": ...}` |
| **`Edge`** | `edge_id` (map 键), `from_node`, `to_node`, `description`, `irreversible` (默认 `false`), `params_schema` (可选), `steps` (非空列表), `post_check` (可选) | 每张地图最多 `128` 条边；`from_node` / `to_node` 必须引用已定义节点；`steps` 仅允许 Phase 1 `SEQUENCE_ACTIONS` 白名单（见下方约束）；`post_check` 控制到达 `to_node` 的等待参数（默认 `timeout_ms=3000`, `poll_ms=80`, `settle_delay_ms=150`） |

#### 边内 `steps` 与受控文本参数槽（`text_param`）规则

1. **动作白名单严格等同 Phase 1 `SEQUENCE_ACTIONS`**：`move` / `click` / `scroll` / `type` / `key_press` / `sleep` / `wait_for_condition` / `locate_and_click`（禁止 `mouse_down` / `mouse_up` / `mouse_drag` / 任意命令）。
2. **模板引用统一使用 `anchor_id`**：在地图 `steps` 中的 `locate_and_click`、`wait_for_condition`（`template_present`/`template_absent`）及 `step.verify` 中，统一使用 `anchor_id` 引用本地图 `anchors` 中已声明的锚点（**禁止**填 `template_id` 越权访问全局模板库或任意路径）。若省略 `search_region` / `threshold` / `ambiguity_margin`，自动继承该 `anchor` 的默认值。
3. **受控文本槽位（防注入）**：
   - `edge.params_schema` 仅允许声明 `{"type": "ascii", "max_len": 1..1024, "required": bool}` 的纯 ASCII 文本参数；
   - 仅 `action == "type"` 步骤允许使用 `text_param: "<param_name>"`（与字面量 `text` 严格互斥）；
   - **禁止**在坐标、键名、`anchor_id`、动作名、休眠时长中使用参数槽，**禁止**任何字符串插值或表达式求值；运行期实参继续走 `protocol.chunk_ascii_text` 严格校验（可打印 ASCII `0x20..0x7E`，拒绝中文与控制字符）。
4. **【已实测】Wayland 编排提醒**：在校验或文档中提示，若某边内 `click` / `locate_and_click` 紧邻无 `verify` 的 `move`，在 Wayland 目标机上存在 `0 ms` 间隔丢点击风险（实测需 `≥ 30 ms` `sleep` 或绑定 `verify`）。

### 4.3 `map.json` Schema v1 完整示例

```json
{
  "schema_version": 1,
  "map_id": "erp_order_1080p",
  "title": "ERP 订单录入与提交（1080p）",
  "description": "适用于 Arch Linux Chromium kiosk 1920x1080 下的订单录入页",
  "app_name": "erp_web",
  "source_width": 1920,
  "source_height": 1080,
  "created_at": "2026-12-10T03:00:00+00:00",
  "updated_at": "2026-12-10T03:00:00+00:00",
  "anchors": {
    "form_header": {
      "file": "anchors/form_header.png",
      "size_px": [260, 48],
      "sha256": "a3f5c8e1d9b2047a6c11e2f90b34c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6",
      "search_region": [20, 10, 420, 120],
      "threshold": 0.85,
      "ambiguity_margin": 0.05,
      "description": "订单录入页标题栏"
    },
    "btn_open_confirm": {
      "file": "anchors/btn_open_confirm.png",
      "size_px": [201, 57],
      "sha256": "b123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "search_region": [60, 420, 320, 560],
      "threshold": 0.85,
      "ambiguity_margin": 0.05,
      "description": "打开确认弹窗按钮"
    },
    "modal_confirm_ok": {
      "file": "anchors/modal_confirm_ok.png",
      "size_px": [203, 59],
      "sha256": "c987654321fedcba9876543210fedcba9876543210fedcba9876543210fedcba",
      "search_region": [300, 350, 700, 700],
      "threshold": 0.85,
      "ambiguity_margin": 0.05,
      "description": "二次确认弹窗的最终提交按钮"
    },
    "badge_submitted": {
      "file": "anchors/badge_submitted.png",
      "size_px": [220, 44],
      "sha256": "d0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde",
      "search_region": [200, 120, 800, 350],
      "threshold": 0.85,
      "ambiguity_margin": 0.05,
      "description": "订单已提交成功徽标"
    }
  },
  "nodes": {
    "order_form": {
      "title": "订单编辑页",
      "description": "未弹出确认框的订单表单界面",
      "irreversible": false,
      "anchors": {
        "all_of": ["form_header", "btn_open_confirm"],
        "none_of": ["modal_confirm_ok"]
      }
    },
    "confirm_dialog": {
      "title": "提交二次确认弹窗",
      "description": "已打开最终提交确认框，尚未提交",
      "irreversible": false,
      "anchors": {
        "all_of": ["modal_confirm_ok"]
      }
    },
    "order_submitted": {
      "title": "订单已提交终态",
      "description": "订单已写入后台，不可撤回",
      "irreversible": true,
      "anchors": {
        "all_of": ["badge_submitted"],
        "none_of": ["modal_confirm_ok"]
      }
    }
  },
  "edges": {
    "fill_and_open_confirm": {
      "from_node": "order_form",
      "to_node": "confirm_dialog",
      "description": "填写订单编号并打开二次确认弹窗",
      "irreversible": false,
      "params_schema": {
        "order_code": {
          "type": "ascii",
          "max_len": 64,
          "required": true
        }
      },
      "steps": [
        { "action": "click", "x": 240, "y": 280 },
        { "action": "key_press", "keys": ["ctrl", "a"] },
        { "action": "type", "text_param": "order_code" },
        {
          "action": "locate_and_click",
          "anchor_id": "btn_open_confirm",
          "park_cursor": [950, 950],
          "park_settle_ms": 80,
          "verify": {
            "mode": "template_present",
            "anchor_id": "modal_confirm_ok",
            "settle_delay_ms": 150,
            "timeout_ms": 3000
          }
        }
      ],
      "post_check": {
        "timeout_ms": 3000,
        "poll_ms": 80,
        "settle_delay_ms": 150
      }
    },
    "submit_order": {
      "from_node": "confirm_dialog",
      "to_node": "order_submitted",
      "description": "点击确认弹窗提交订单（不可逆）",
      "irreversible": true,
      "steps": [
        {
          "action": "locate_and_click",
          "anchor_id": "modal_confirm_ok",
          "park_cursor": [950, 950],
          "park_settle_ms": 80,
          "verify": {
            "mode": "template_absent",
            "anchor_id": "modal_confirm_ok",
            "settle_delay_ms": 150,
            "timeout_ms": 3000
          }
        }
      ],
      "post_check": {
        "timeout_ms": 5000,
        "poll_ms": 80,
        "settle_delay_ms": 150
      }
    }
  }
}
```

---

## 5. 存储布局、安全与一致性

### 5.1 锚点与 Phase 1 模板库的关系

**明确决策**：**地图锚点不直接共享 Phase 1 全局 `templates_dir` 的 `template_id`，而是以每个地图独立的 `anchors/` 子目录快照自包含存储；底层复用 `TemplateStore` 的校验与读写实现。**

- **理由**：
  1. 落实 [design-control-map.md](./design-control-map.md) 第 4 节 P1「JSON 元数据与 `anchors/*.png` 分离存储并绑定 `source_width x source_height`」；
  2. 避免用户在全局 `templates_dir` 中执行 `capture_template(..., overwrite=True)` 时意外污染已验收的控制地图；
  3. 每个地图目录自包含，便于手工备份、评审、迁移或归档，且完全不改变 Phase 1 `capture_template`/`locate_template`/`run_sequence` 的行为。

### 5.2 目录布局与配置项

新增配置（追加在 `Settings` dataclass 末位，保持位置参数兼容）：
- `maps_dir: Path = DEFAULT_MAPS_DIR`（默认哨兵 `Path("maps")`，环境变量 `PERIPHERAL_MAPS_DIR`）；解析规则与 `templates_dir` 完全一致：未显式自定义时锚定到用户状态目录（Linux 默认 `~/.local/state/ai-peripheral-mcp/maps`），显式设置时展开 `~` 并按绝对/CWD 解析。
- `max_map_edges: int = DEFAULT_MAX_MAP_EDGES`（默认 `5`，硬上限 `HARD_MAX_MAP_EDGES = 10`，环境变量 `PERIPHERAL_MAX_MAP_EDGES`）。

磁盘布局：
```text
<maps_root>/
├── <map_id>/
│   ├── map.json                 # UTF-8 规范化 JSON（allow_nan=False，上限 512 KiB）
│   └── anchors/
│       ├── <anchor_id_1>.png    # 无损 PNG（经 TemplateStore 同款守卫，单文件 <= 4 MiB）
│       └── <anchor_id_2>.png
└── .staging-<map_id>-<pid>-<uuid>/   # 写入期临时目录，成功落位或异常后清理
```

### 5.3 安全边界（沿用并扩展 `TemplateStore` 防护）

1. **标识符与路径防护**：`map_id`、`anchor_id`、`node_id`、`edge_id` 均强制匹配单段正则 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`（禁止 `/`、`\`、`:`、`..`、NUL 字节、前导点 `.` 与首尾空白）。
2. **符号链接逃逸拦截**：读写前逐段检查 `<maps_root>`、`<map_id>`、`map.json`、`anchors/` 与 `<anchor_id>.png` 均不得为符号链接，且 `Path.resolve().is_relative_to(maps_root_resolved)` 必须成立。
3. **资源上限**：
   - `MAX_MAP_JSON_BYTES = 512 * 1024`（512 KiB，防超大 JSON 内存拒绝服务）；
   - 单锚点 PNG 沿用 `TemplateStore` 上限（`4 MiB`、`1920 × 1080` 像素、`MIN_TEMPLATE_SIDE_PX = 4`、`MIN_TEMPLATE_STD = 2.0`）；
   - 单地图锚点总数 `<= 64`、节点总数 `<= 64`、边总数 `<= 128`、总目录锚点字节上限 `64 MiB`。
4. **受控锚点来源（禁止任意本地路径与任意 base64 注入）**：
   `map_save` 中每个锚点必须显式声明 `source`（或更新已有地图时省略以复用）：
   - `{"kind": "template", "template_id": "<phase1_template_id>"}`：从全局 `TemplateStore` 受控读取并拷贝进地图私有 `anchors/`；
   - `{"kind": "capture_region", "region": [x1, y1, x2, y2]}`：从本次 `map_save` 抓取的**同一最新原帧**无损裁剪并经 `validate_template_bgr` 校验后保存（保证单次保存的所有新裁剪锚点分辨率一致）；
   - `{"kind": "existing"}`：仅在 `overwrite=True` 更新已有地图、**且 `source_width × source_height` 与旧地图完全一致**时允许沿用旧锚点；若新保存的分辨率发生变化，硬拒 `existing`（返回 `ANCHOR_RESOLUTION_STALE`），迫使调用方重新采样。

### 5.4 一致性与原子性设计（含 POSIX 边界说明）

- **单文件与目录更新策略**（全部在 `maps_io_lock` 内串行执行）：
  1. **读取时强校验**：`MapStore.load_map()` 解析 `map.json`（`parse_constant` 拒绝 `NaN`/`Infinity`）后，校验每个锚点对应的 `anchors/<anchor_id>.png` 存在、非符号链接、经 `TemplateStore.load_template` 解码通过、宽高等于 `size_px`、文件字节哈希等于 `sha256`；任一不符返回 `ANCHOR_MISSING` / `ANCHOR_INTEGRITY_ERROR` / `MAP_CORRUPTED`，绝不带着损坏锚点执行 HID。
  2. **新建地图（`overwrite=False`）**：先在 `<maps_root>/.staging-<map_id>-<pid>-<uuid>/` 写全所有 `anchors/*.png` 与 `map.json` 并 `fsync`，全部通过自检后执行一次 `os.rename(staging_dir, target_dir)` 原子落位；中途失败则 `shutil.rmtree(staging_dir)` 零残留。
  3. **覆写已有地图（`overwrite=True`）**：
     - 若**仅元数据变更**（全部锚点 `kind="existing"` 且无增删）：写 `map.json.<pid>.<uuid>.tmp` → `fsync` → `os.replace(tmp, map.json)`，单 syscall 原子提交；
     - 若**涉及锚点增删改**：因 POSIX `os.replace` 无法单 syscall 替换非空目录（跨平台不依赖 Linux 专属 `renameat2(RENAME_EXCHANGE)`），在 `maps_io_lock` 内执行全量 staging 构造与校验 → 将旧 `<map_id>` 移至 `.backup-<map_id>-<uuid>` → `os.rename(staging_dir, target_dir)` → 删除 `.backup-...`；若 `os.rename` 失败则立刻将 `.backup-...` 移回原位。
     - **【设计假设 / 能力边界】**：进程内并发由 `maps_io_lock` 彻底避免脏读；若进程恰好在 `backup -> rename` 的微秒窗口遭遇宿主机掉电或 `SIGKILL`，可能残留 `.backup-<map_id>-*`，不宣称“100% 崩溃事务原子”，但在读路径忽略 `.staging-*`/`.backup-*` 且不损坏备份数据以便人工恢复。

### 5.5 分辨率绑定与漂移拒绝 / 重锚定流程

- **明确决策：执行期分辨率不匹配一律硬拒绝（Fail-Closed），不提供静默忽略或自动缩放模板开关。**
- **依据**：`0..1000` 归一化坐标虽跨分辨率等比，但 `cv2.TM_CCOEFF_NORMED` 对像素尺寸与缩放重采样高度敏感；[operations.md](./operations.md) 红线第 2 条亦规定换分辨率/缩放后必须重新标定。
- **执行期双层检查**：
  1. 入口检查：`map_run` 持 `hid_exec_lock` 后、发任何 HID 前抓取最新帧，校验 `(frame_w, frame_h) == (map.source_width, map.source_height)`；不符则 `0` 步拒绝，返回 `error_code="RESOLUTION_MISMATCH"`（携带 `expected_resolution`、`actual_resolution`）。
  2. 过程检查：复用 `execute_sequence(..., expected_resolution=(map.source_width, map.source_height))` 与 `wait_for_node_state` 的帧尺寸守卫，执行途中分辨率突变立刻中止并返回 `error_code="RESOLUTION_CHANGED"`。
- **重锚定流程（Re-anchoring）**：
  1. 收到 `RESOLUTION_MISMATCH` 后，先通过 `device_status` + `screenshot` 排查是目标机/采集卡异常漂移（应恢复原分辨率）还是环境永久切换；
  2. 若为环境永久切换：优先另存为新分辨率 `map_id`（如 `erp_order_720p`），或在原 `map_id` 上调用 `map_save(..., overwrite=True, source_width=new_w, source_height=new_h)` 并对所有锚点使用 `capture_region` / 新 `template` 重新采样（此时旧 `existing` 锚点会被 `ANCHOR_RESOLUTION_STALE` 自动拦截，杜绝错配）。

---

## 6. MCP 工具 API 设计

### 6.1 工具面决策：仅新增 4 个 P1 核心工具

新增 **`map_list`、`map_get`、`map_save`、`map_run`**（总工具数 `13 -> 17`），**不新增 `map_delete` 与 `map_validate`**：
- `map_validate` 的离线校验能力已由 `map_save(..., dry_run=True)`（写入前全量校验）与 `map_get(..., check_integrity=True)`（落盘资产完整性校验）完整覆盖，无需多暴露工具；
- `map_delete` 属破坏性资产清理，与 Phase 1 未暴露 `delete_template` 的保守策略一致，降低误删风险，留待后续资产治理阶段评估（见第 13 节待确认项）。

### 6.2 `map_list`

- **签名**：
  ```python
  @mcp.tool()
  def map_list(include_invalid: bool = True) -> dict[str, Any]: ...
  ```
- **行为**：在 `maps_io_lock` 内扫描 `<maps_root>` 下所有正式子目录（忽略 `.staging-*` / `.backup-*`），逐个读取 `map.json` 并做轻量结构/锚点存在性摘要，单张地图损坏不影响其余地图列出。
- **返回示例**：
  ```json
  {
    "ok": true,
    "maps_count": 1,
    "maps": [
      {
        "map_id": "erp_order_1080p",
        "title": "ERP 订单录入与提交（1080p）",
        "app_name": "erp_web",
        "source_width": 1920,
        "source_height": 1080,
        "anchor_count": 4,
        "node_count": 3,
        "edge_count": 2,
        "irreversible_edge_count": 1,
        "updated_at": "2026-12-10T03:00:00+00:00",
        "valid": true,
        "error_code": null,
        "error": null
      }
    ]
  }
  ```

### 6.3 `map_get`

- **签名**：
  ```python
  @mcp.tool()
  def map_get(
      map_id: str,
      check_integrity: bool = True,
      detect_current_node: bool = False,
  ) -> dict[str, Any]: ...
  ```
- **参数说明**：
  - `map_id`：受控地图 ID；
  - `check_integrity`（默认 `True`）：校验 `map.json` 合法性及所有 `anchors/*.png` 存在性、像素尺寸、`sha256`；
  - `detect_current_node`（默认 `False`）：纯只读便捷能力；为 `True` 时先校验当前采集帧分辨率是否匹配，再对当前单帧执行一次无副作用全节点锚点匹配，返回 `current_state`（含 `resolution_match`、`status`: `"matched"|"unknown"|"ambiguous"|"resolution_mismatch"`、`matched_nodes`、`node_scores`、`frame_meta`）。不持有 `hid_exec_lock`，不发任何 HID。
- **返回结构**：`{"ok": True, "map": { ...完整 map.json（不含 PNG base64）... }, "integrity": {"checked": True, "ok": True}, "current_state": ...（仅 detect_current_node=True 时返回）}`。
- **错误**：`INVALID_ARG`（非法 `map_id`/参数类型）、`MAP_NOT_FOUND`、`MAP_CORRUPTED`、`ANCHOR_MISSING`、`ANCHOR_INTEGRITY_ERROR`。

### 6.4 `map_save`

- **签名**：
  ```python
  @mcp.tool()
  def map_save(
      map_id: str,
      title: str,
      anchors: dict[str, dict[str, Any]],
      nodes: dict[str, dict[str, Any]],
      edges: dict[str, dict[str, Any]],
      source_width: int | None = None,
      source_height: int | None = None,
      description: str = "",
      app_name: str = "",
      overwrite: bool = False,
      dry_run: bool = False,
  ) -> dict[str, Any]: ...
  ```
- **参数说明**：
  - `source_width` / `source_height`：若存在 `kind="capture_region"` 锚点，可省略以自动取当前采集帧宽高；若同时显式传入则必须与当前采集帧一致，否则报 `RESOLUTION_MISMATCH`。若无 `capture_region` 锚点则必须显式提供正整数宽高。
  - `anchors[anchor_id]`：`{"source": {"kind": "template"|"capture_region"|"existing", ...}, "search_region": ..., "threshold": ..., "ambiguity_margin": ..., "description": ...}`。
  - `overwrite`（默认 `False`）：目标 `map_id` 已存在且 `overwrite=False` 时报 `MAP_ALREADY_EXISTS`。
  - `dry_run`（默认 `False`）：为 `True` 时执行全套 schema、图引用、动作白名单（复用 `validate_sequence_steps` 校验每条边）、锚点来源/方差/像素上限校验，返回校验摘要与预计锚点尺寸，**不写入任何磁盘文件**。
- **返回结构**：
  ```json
  {
    "ok": true,
    "dry_run": false,
    "map_id": "erp_order_1080p",
    "schema_version": 1,
    "source_width": 1920,
    "source_height": 1080,
    "anchor_count": 4,
    "node_count": 3,
    "edge_count": 2,
    "irreversible_edges": ["submit_order"],
    "updated_at": "2026-12-10T03:00:00+00:00"
  }
  ```

### 6.5 `map_run`

- **签名**：
  ```python
  @mcp.tool()
  def map_run(
      map_id: str,
      edges: list[str] | None = None,
      target_node: str | None = None,
      start_node: str | None = None,
      params: dict[str, str] | None = None,
      allow_irreversible: bool = False,
      confirm_irreversible_edges: list[str] | None = None,
      verify_start_node: bool = True,
      max_duration_s: float | None = None,
      max_frame_age_s: float = DEFAULT_MAX_FRAME_AGE_S,
      include_screenshot_on_failure: bool = True,
  ) -> Any: ...
  ```
- **参数互斥与校验规则**：
  - `edges` 与 `target_node` **严格二选一（互斥且必填其一）**：
    - `edges` 模式（推荐主模式）：显式有序边 ID 列表，长度 `1 .. resolved_settings.max_map_edges`；要求相邻边首尾相连（`edges[i].to_node == edges[i+1].from_node`）；若同时传 `start_node` 则必须等于 `edges[0].from_node`。
    - `target_node` 模式（便捷短导航模式）：服务端在入口校验当前状态（若传 `start_node` 则仅验证当前是否处于 `start_node`；否则对当前单帧识别唯一节点），再在静态图上做一次无环最短路径 BFS 到 `target_node`。
  - `verify_start_node`（默认 `True`）：执行前确认当前屏幕匹配起点节点锚点。**特别约束**：当路径含不可逆边时，强制要求校验起点（即使传 `verify_start_node=False` 也直接报 `INVALID_ARG` 拒绝，防止盲点不可逆按钮）。
  - `allow_irreversible`（默认 `False`）与 `confirm_irreversible_edges`（默认 `None`）：见第 7.3 节门禁规则。
  - `max_duration_s`：受 `resolved_settings.max_sequence_duration_s`（默认 `20.0s`，硬上限 `60.0s`）封顶。
- **返回结构**：
  - 成功时返回纯 JSON（`ok=True`, `status="completed"`, `0 B` 图像回传）；
  - 失败时返回结构化 JSON（详见第 10 节），当 `include_screenshot_on_failure=True` 且属于运行期/视觉/传输失败时，沿用 `run_sequence` 以 `ToolResult(content=[TextContent, ImageContent], structured_content=payload)` 附带一张现场诊断图（静态参数错误或门禁预拦截可不抓图或按配置控制，推荐静态 `precheck`/`gate` 不抓图以降低延迟）。

---

## 7. `map_run` 执行语义

### 7.1 状态判定规则（单帧原子评估）

节点状态判定函数 `evaluate_node_state(frame_bgr, node, loaded_anchors)` 对**同一帧**执行所有锚点匹配：
1. 依次对 `node.anchors.all_of` 中所有锚点调用 `vision.match_template`：
   - 全部返回 `status == "found"` → `all_of` 通过；
   - 任一返回 `"ambiguous"` → 记录歧义详情，节点判定不通过；
   - 任一返回 `"not_found"` → 节点判定不通过。
2. 依次对 `node.anchors.none_of` 中所有锚点调用 `vision.match_template`：
   - 全部返回 `status == "not_found"` → `none_of` 通过；
   - 任一返回 `"found"` 或 `"ambiguous"`（保守判定：无法确认排除锚点不在场）→ 节点判定不通过。
3. **当前节点识别**（仅用于 `target_node` 未指定 `start_node` 时，以及 `map_get(detect_current_node=True)` / `WRONG_NODE_REACHED` 诊断）：
   - 对地图内全部节点在同一帧执行 `evaluate_node_state`：
     - 唯一命中 1 个节点 → 判定为当前节点；
     - 命中 0 个节点 → `CURRENT_NODE_UNKNOWN`（附带各节点最低 `all_of` 分数摘要）；
     - 命中 `>= 2` 个节点 → `CURRENT_NODE_AMBIGUOUS`（列出全部冲突节点，绝不猜测，提示作者补充 `none_of` 或收紧 `search_region`）。

### 7.2 路径选择边界（无状态机、无动态重规划）

- **`edges` 模式**：直接采用调用方边序列，支持自环边（如翻页/重置），校验链式连通性与边界上限。
- **`target_node` 模式**：
  - 仅在入口执行**一次**确定性无环 BFS：
    - 若当前节点 `S == target_node`：立即返回 `ok=True, status="completed", already_at_target=True, completed_edges=0, total_edges=0`（0 HID 发送）；
    - 若存在多条等长最短路径：按路径边 ID 元组字典序（优先避开不可逆边：仅在存在纯可逆最短路径时优先选择纯可逆路径；若等长最短可逆路径仍有多条，按字典序确定性选取并在结果中通过 `planned_edges` 明示）；
    - 若无可达路径 → `NO_PATH_FOUND`；
    - 若最短路径边数超过 `resolved_settings.max_map_edges` → `PATH_TOO_LONG`；
    - **绝不**在执行某条边失败后重新寻路或切换备选边（无隐式重试/循环）。
- **硬性规模上限（预校验阶段全路径合计拦截）**：
  - 边数：`1 .. resolved_settings.max_map_edges`（默认 `5`，硬上限 `10`）；
  - 展开动作总步数：`<= resolved_settings.max_sequence_steps`（默认 `20`，硬上限 `100`）；
  - 展开 HID 指令总数：`<= HARD_MAX_HID_COMMANDS`（`60`）；
  - 展开输入 ASCII 总字符数：`<= HARD_MAX_TOTAL_CHARS`（`2048`）；
  - 端到端总时长：`<= min(max_duration_s, resolved_settings.max_sequence_duration_s)`（默认 `20.0s`，硬上限 `60.0s`）。

### 7.3 不可逆门禁规则（零半执行）

1. **不可逆判定**：边 `e` 为不可逆 ⇔ `e.irreversible is True or map.nodes[e.to_node].irreversible is True`。
2. **终边约束**：单次 `map_run` 计划路径中，**最多允许 1 条不可逆边，且必须位于路径最后一条**；若中间出现不可逆边或存在 `>= 2` 条不可逆边，派发前直接拒绝并返回 `IRREVERSIBLE_NOT_TERMINAL`（`0` HID 派发）。
3. **显式双因子确认**：若路径末边为不可逆边 `e_irrev`：
   - 必须同时满足 `allow_irreversible is True` 且 `confirm_irreversible_edges == [e_irrev.edge_id]`（且 `verify_start_node is True`）；
   - 否则在**派发第 1 条边任何 HID 之前**直接阻断，返回 `ok=False`, `status="blocked"`, `error_code="IRREVERSIBLE_GATE_BLOCKED"`, `may_have_taken_effect=False`，并附带 `blocked_edges` 与 `safe_prefix_edges`（可直接用于先跑可逆前缀）。
4. **不可逆边派发前复检**：即使前序可逆边刚验证完 `to_node`，进入不可逆终边前若距上次验证帧年龄 `> max_frame_age_s` 或 `completed_edges == 0`，必须抓取最新帧再次确认处于 `e_irrev.from_node` 后才派发 HID。

### 7.4 执行主流程伪代码

```text
function map_run(req):
  t_queued = monotonic()
  1. [无锁参数校验] 校验 map_id, edges/target_node 互斥, allow_irreversible 类型, max_duration_s, max_frame_age_s
  2. [持 maps_io_lock] loaded_map = map_store.load_map_with_anchors(map_id)  # 含 sha256 与像素尺寸校验
     [释放 maps_io_lock]
  3. [预校验 edges 模式静态项] 若传入 edges：检查连通性、max_edges、参数槽绑定、编译每条边 ValidatedStep、
     统计总步数/总 HID 数/总字符数、执行不可逆终边与门禁校验（未授权直接 0-HID 返回 IRREVERSIBLE_GATE_BLOCKED）
  4. [持 hid_exec_lock]
     [持 control_lock] 注册 active_cancel_event = cancel_event
     deadline = t_queued + effective_max_duration
     try:
       4.1 检查取消与剩余预算；若后续计划含 HID 且已确定，先检 usb_mounted
       4.2 抓最新帧 f0，硬校验 (f0.w, f0.h) == (loaded_map.source_width, loaded_map.source_height)
           -> 不符直接返回 RESOLUTION_MISMATCH (may_have_taken_effect=False)
       4.3 若为 target_node 模式：
           - 若传 start_node：用 f0 验证 evaluate_node_state(f0, start_node) -> 不符报 START_NODE_MISMATCH
           - 否则：detect_current_node(f0, loaded_map) -> 0 个报 CURRENT_NODE_UNKNOWN，>=2 报 CURRENT_NODE_AMBIGUOUS
           - 若当前节点 == target_node -> 返回 ok=True, already_at_target=True
           - 跑一次静态 BFS -> 编译 plan、校验总预算与不可逆门禁（未授权 0-HID 返回 IRREVERSIBLE_GATE_BLOCKED）
       4.4 若为 edges 模式且 verify_start_node=True：
           - 用 f0 验证 evaluate_node_state(f0, plan.edges[0].from_node) -> 不符报 START_NODE_MISMATCH
       4.5 若计划含任何 HID 动作：检查 transport.status() 确认 connected & usb_mounted=True
       4.6 顺序执行每条边 (i, compiled_edge) in enumerate(plan.edges):
           a. 检查 cancel_event 与剩余预算 (deadline - monotonic() > _CLEANUP_RESERVE_S)
           b. 若 compiled_edge.is_irreversible 且 (i > 0 且 last_frame 超龄)：
              重抓帧校验 evaluate_node_state(fresh_frame, compiled_edge.from_node)
           c. 记录 pre_edge_frame = capture.get_latest_frame_meta()
           d. 调用 Phase 1 execute_sequence(
                  compiled_edge.validated_steps,
                  capture=capture, transport=transport,
                  command_timeout_s=settings.command_timeout_s,
                  max_duration_s=effective_max_duration,
                  expected_resolution=(loaded_map.source_width, loaded_map.source_height),
                  max_frame_age_s=max_frame_age_s,
                  stop_event=cancel_event,
                  release_all_fn=...,
                  started_monotonic=t_queued,   # 共享同一单调截止时间！
              )
           e. 若 edge_outcome.ok is False：
              汇总 completed_steps += edge_outcome.completed_steps，
              may_have_taken_effect = (completed_edges > 0 or edge_outcome.completed_steps > 0 or edge_outcome.may_have_taken_effect)，
              立即中止并返回失败（不重发、不切备选边）
           f. 调用 wait_for_node_state(
                  capture, target_node=compiled_edge.to_node,
                  loaded_anchors=loaded_map.anchors,
                  expected_resolution=(loaded_map.source_width, loaded_map.source_height),
                  require_newer_than_seq=(pre_edge_frame.session_gen, pre_edge_frame.grab_seq),
                  post_check=compiled_edge.post_check,
                  deadline_monotonic=deadline - _CLEANUP_RESERVE_S,
                  stop_event=cancel_event,
              )
           g. 若到达验证失败：
              - 若 timeout：对最后诊断帧跑一次 detect_current_node，若唯一命中非目标节点 X -> error_code="WRONG_NODE_REACHED", observed_node=X；否则 error_code="NODE_TRANSITION_FAILED"
              - 立即中止，may_have_taken_effect=True（该边 HID 已派发）
           h. completed_edges += 1; completed_steps += edge_outcome.completed_steps; final_node = compiled_edge.to_node
       4.7 返回 ok=True, status="completed", final_node=final_node, edge_results=...
     finally:
       [持 control_lock] 清理 active_cancel_event
     [释放 hid_exec_lock]
  5. 若 ok=False 且 include_screenshot_on_failure=True 且非静态 precheck/gate 拦截：
     附带诊断截图 ImageContent 返回 ToolResult
```

---

## 8. 与 Phase 1 的复用关系及最小内部抽象

### 8.1 为什么采用「按边编译 + 复用 `execute_sequence`」而非「整条路径拍平为单条 `run_sequence`」

- **拍平的缺陷**：
  1. 节点判定支持多个 `all_of` 与 `none_of` 锚点在同一帧原子评估，而 Phase 1 `wait_for_condition` 仅单模板判定；
  2. 拍平后丢失边边界，难以精确报告 `failed_edge_id` / `failed_edge_index` / `failure_phase` 与 `WRONG_NODE_REACHED`；
- **按边编译 + 复用 `execute_sequence` 的优势**：
  1. 每条边的动作步骤直接翻译为 Phase 1 步骤字典（`anchor_id` → 地图私有 `TemplateStore` 的 `template_id`、`text_param` → `text`），**100% 复用 `validate_sequence_steps`** 做白名单、严格坐标、按键名、ASCII 分片、模板加载校验；
  2. 每条边的 HID 执行 **100% 复用 `execute_sequence`**，并传入同一个 `started_monotonic=t_queued` 与 `max_duration_s=effective_max_duration`，天然共享同一单调截止时间、取消事件、`park_cursor`、步后 `verify`、`TransportError` 防重发与 `release_all_best_effort`；
  3. 仅在边与边之间加入一个极薄的 `wait_for_node_state`（约 80 行代码，复用 `vision.match_template` + `grab_seq` 新鲜度 + `_sleep_interruptibly`）。

### 8.2 最小内部抽象清单

| 文件 | 变更类型 | 内容与职责 |
| :--- | :--- | :--- |
| `mcp_server/src/ai_peripheral_mcp/control_map.py` | **新增模块** | 1. 数据模型：`AnchorSpec` / `NodeAnchorRef` / `NodeSpec` / `EdgeSpec` / `ControlMap` / `LoadedMap` / `MapRunOutcome`；<br>2. `MapStore`：受控 `<maps_root>` 读写、私有 `TemplateStore(map_dir / "anchors")`、`sha256` 校验、staging 落位与目录安全；<br>3. 校验与规划：`validate_control_map`、`plan_map_run`（静态 BFS + 不可逆门禁 + 按边调用 `validate_sequence_steps`）；<br>4. 状态评估与执行：`evaluate_node_state`、`detect_current_node`、`wait_for_node_state`、`execute_map_run`。 |
| `mcp_server/src/ai_peripheral_mcp/sequence.py` | **极小扩展**（向后兼容） | 新增内部辅助 `count_validated_steps_budget(steps) -> tuple[int, int]`（或由 `validate_sequence_steps` 复用同一计算，返回 `(hid_cmds, total_chars)` 供多边合计限额），并将 `_sleep_interruptibly`、`_CLEANUP_RESERVE_S` 供同包复用；**不改变 `validate_sequence_steps` / `execute_sequence` 现有外部行为**。 |
| `mcp_server/src/ai_peripheral_mcp/config.py` | **极小扩展**（向后兼容） | `Settings` 末位追加 `maps_dir: Path = DEFAULT_MAPS_DIR` 与 `max_map_edges: int = DEFAULT_MAX_MAP_EDGES`，新增对应环境变量 `PERIPHERAL_MAPS_DIR` / `PERIPHERAL_MAX_MAP_EDGES` 校验。 |
| `mcp_server/src/ai_peripheral_mcp/server.py` | **增量注册** | 新增 `_resolve_maps_dir`、`maps_io_lock`、`MapStore` 初始化、注册 `map_list`/`map_get`/`map_save`/`map_run`、扩展 `_redact_logged_params` 与 `_summarize_tool_result`、更新 `TOOL_NAMES`（`CORE_TOOL_NAMES` 与原有 13 工具零改动）。 |

---

## 9. 并发、日志、脱敏、生命周期

### 9.1 锁模型与防死锁约定

| 锁 | 作用域 | 持有期间禁止事项 |
| :--- | :--- | :--- |
| `maps_io_lock`（新增） | 保护 `<maps_root>` 磁盘扫描、读取快照、`map_save` staging/切换 | 禁止抓帧（`capture_region` 须在加锁前抓帧到内存）、禁止做 OpenCV 匹配、禁止获取 `hid_exec_lock` |
| `hid_exec_lock`（复用） | 保护单步 HID、`run_sequence`、`map_run` 执行段 | 禁止获取 `maps_io_lock`；视觉轮询等待期间不持有底层串口锁（锁分离） |
| `control_lock`（复用，叶锁） | 保护 `active_cancel_event` 读写 | 严禁嵌套其他任何锁或阻塞 I/O |

**无死锁证明**：`maps_io_lock` 与 `hid_exec_lock` 永远**分段串行获取、永不嵌套**（`map_run` 先取放 `maps_io_lock` 加载内存快照，再取 `hid_exec_lock`）；`control_lock` 恒为最内层叶锁。

### 9.2 取消与急停衔接

- `map_run` 在持有 `hid_exec_lock` 期间，以与 `run_sequence` 完全相同的模式通过 `control_lock` 注册 `active_cancel_event`；
- 外部并发调用 `release_all` 时，立即置位 `active_cancel_event`，随后等待 `hid_exec_lock` 释放再执行 `release_all_best_effort()`；
- `map_run` 在边间、步间、`type` 分片间、以及 `wait_for_node_state` 每次轮询与 `_sleep_interruptibly` 休眠中感知取消，立即中止且绝不派发后续 HID。

### 9.3 日志准确性与脱敏规则

扩展 `_OperationLogMiddleware` 下的 `_redact_logged_params` 与 `_summarize_tool_result`：

1. **`map_run` 入参脱敏**：
   - `params` 字典内所有值替换为 `"<redacted len=N>"`（保留键名，杜绝密码/订单敏感数据落盘）；
   - 保留 `map_id`、`edges`、`target_node`、`start_node`、`allow_irreversible`、`confirm_irreversible_edges`、`max_duration_s` 供审计。
2. **`map_save` 入参脱敏与防膨胀**：
   - 不将整份 `edges`/`nodes`/`anchors` 原样写入单行日志，而是记录结构化摘要（`map_id`、`source_width`、`source_height`、`anchor_count`、`node_count`、`edge_count`、`overwrite`、`dry_run`），同时若记录校验错误详情也不回显 `type.text` 原文。
3. **`map_get` 返回值脱敏与防膨胀**：
   - `_summarize_tool_result` 识别 `map_get` 结果，在日志中仅落盘摘要（`ok`、`map_id`、`node_count`、`edge_count`、`integrity`、`current_state.status`），**严禁把地图 JSON 内嵌的 `type.text` 明文随 `map_get` 返回值写入操作日志**。
4. **失败级别**：沿用 Phase 1 约定，凡 `structured_content["ok"] is False`（含 `status="blocked"`），日志均准确记录 `ok=False`、`error_code` 与 `logging.WARNING` 级别。

### 9.4 生命周期

- 启动/退出仍复用既有 `server_startup` / `release_all_best_effort` / `server_shutdown` 流程，无新增后台守护线程。
- 服务启动阶段（若 `<maps_root>` 已存在），在 `maps_io_lock` 下仅尽力清理上一进程异常退出遗留的 `.staging-*` 临时目录（不触碰任何正式地图目录及 `.backup-*` 目录）。

---

## 10. 失败语义与错误码汇总

### 10.1 `map_run` 失败返回统一结构（兼容 Phase 1 `SequenceOutcome`）

```json
{
  "ok": false,
  "status": "verify_failed",
  "run_id": "a1b2c3d4e5f6",
  "map_id": "erp_order_1080p",
  "planned_edges": ["fill_and_open_confirm"],
  "completed_edges": 0,
  "total_edges": 1,
  "completed_steps": 4,
  "total_steps": 4,
  "elapsed_ms": 3412.6,
  "start_node": "order_form",
  "final_node": null,
  "failed_edge_index": 0,
  "failed_edge_id": "fill_and_open_confirm",
  "failed_step_index": null,
  "failure_phase": "post_edge_node_check",
  "may_have_taken_effect": true,
  "failed_step_may_have_taken_effect": true,
  "error_code": "WRONG_NODE_REACHED",
  "message": "Edge 'fill_and_open_confirm' finished steps but did not reach 'confirm_dialog'; screen uniquely matches node 'validation_error_dialog'. Do not auto-retry; inspect screenshot first.",
  "release_all_attempted": false,
  "release_all_succeeded": null,
  "diagnostics": {
    "expected_node": "confirm_dialog",
    "observed_node": "validation_error_dialog",
    "target_anchor_scores": {
      "modal_confirm_ok": { "status": "not_found", "score": 0.4123 }
    }
  },
  "edge_results": [ ... ],
  "frame_meta": {
    "session_gen": 1,
    "grab_seq": 428,
    "captured_monotonic": 12345.678901
  }
}
```

### 10.2 `may_have_taken_effect` 保守判定规则

- `failure_phase in {"precheck", "gate", "start_node_check"}`：**恒为 `False`**（0 HID 已发送）。
- 只要 `completed_edges > 0`，或当前边 `edge_outcome.completed_steps > 0`，或 `edge_outcome.may_have_taken_effect is True`，或已进入 `post_edge_node_check`：**恒为 `True`**。
- 发生传输层异常（`SERIAL_TIMEOUT` / `SERIAL_DISCONNECTED` / `USB_NOT_MOUNTED`）时，复用 Phase 1 规则立即中止、绝不自动重发，并由编排层在 `not exc.release_all_attempted` 时补发一次 `release_all_best_effort()`；若 `release_all` 本身失败，设置 `release_all_attempted=True, release_all_succeeded=False` 并在 `message` 附带 `_RELEASE_ALL_UNCONFIRMED_GUIDANCE`（提醒 `release_all` 失败或成功均不证明目标机已清键，须按 [operations.md](./operations.md) 受控恢复流程处理）。

### 10.3 Phase 2 完整错误码汇总表

| 错误码 | 适用工具 | `status`（`map_run`） | `may_have_taken_effect` | 含义与处置指引 |
| :--- | :--- | :--- | :--- | :--- |
| `INVALID_ARG` | 全部 | 抛 `ProtocolError` 或 `error` | `False` | 非法 ID、未知字段、坐标越界、非 ASCII、超步数/超字符上限、互斥参数错误 |
| `MAP_NOT_FOUND` | `map_get` / `map_run` | `error` | `False` | `map_id` 目录或 `map.json` 不存在 |
| `MAP_ALREADY_EXISTS` | `map_save` | — | — | `overwrite=False` 且地图已存在 |
| `MAP_CORRUPTED` | `map_list` / `map_get` / `map_run` | `error` | `False` | `map.json` 语法损坏、schema 版本不支持、引用断裂或超字节上限 |
| `ANCHOR_MISSING` | `map_get` / `map_save` / `map_run` | `error` | `False` | 引用的 `anchors/<anchor_id>.png` 缺失或全局来源模板缺失 |
| `ANCHOR_INTEGRITY_ERROR` | `map_get` / `map_run` | `error` | `False` | 锚点 PNG `sha256`、像素尺寸与 `map.json` 不一致，或解码/低方差校验失败 |
| `ANCHOR_RESOLUTION_STALE` | `map_save` | — | — | 覆写地图更改了 `source_width/height` 却试图沿用 `kind="existing"` 旧锚点 |
| `RESOLUTION_MISMATCH` | `map_save` / `map_run` | `error` | `False` | 当前采集帧宽高与地图 `source_width × source_height` 不一致（硬拒绝） |
| `RESOLUTION_CHANGED` | `map_run` | `error` | 视阶段保守为 `True`/`False` | 执行中途采集分辨率突变 |
| `START_NODE_MISMATCH` | `map_run` | `verify_failed` | `False` | 当前画面不满足起点节点锚点条件（含锚点缺失或歧义） |
| `CURRENT_NODE_UNKNOWN` | `map_run` | `verify_failed` | `False` | `target_node` 模式下当前帧未匹配地图内任何节点 |
| `CURRENT_NODE_AMBIGUOUS` | `map_run` | `verify_failed` | `False` | `target_node` 模式下当前帧同时匹配 `>= 2` 个节点 |
| `NO_PATH_FOUND` | `map_run` | `error` | `False` | `target_node` 模式静态图无可达路径 |
| `PATH_TOO_LONG` | `map_run` | `error` | `False` | 显式边数或最短路径边数超过 `max_map_edges` |
| `IRREVERSIBLE_GATE_BLOCKED` | `map_run` | `blocked` | `False` | 路径含不可逆边/终态节点，但未显式传入 `allow_irreversible=True` 与精确 `confirm_irreversible_edges` |
| `IRREVERSIBLE_NOT_TERMINAL` | `map_run` | `blocked` | `False` | 单次路径包含多条不可逆边，或不可逆边不在路径末位 |
| `NODE_TRANSITION_FAILED` | `map_run` | `verify_failed` | `True` | 边动作执行完毕，但在 `post_check` 超时内未检测到 `to_node` 锚点 |
| `WRONG_NODE_REACHED` | `map_run` | `verify_failed` | `True` | 边动作执行完毕未达 `to_node`，且当前帧唯一命中地图内另一已知节点（见 `diagnostics.observed_node`） |
| `TEMPLATE_NOT_FOUND` / `TEMPLATE_AMBIGUOUS` / `WAIT_TIMEOUT` / `STALE_MATCH_FRAME` / `CAPTURE_ERROR` / `SEQUENCE_TIMEOUT` / `CANCELLED` | `map_run` | 沿用 Phase 1 | 按 Phase 1 规则 | 透传 Phase 1 执行器与视觉等待错误码 |
| `USB_NOT_MOUNTED` / `SERIAL_TIMEOUT` / `SERIAL_DISCONNECTED` | `map_run` | `error` | 入口检查前 `False`，派发后保守 `True` | 透传传输层错误码，立即中止绝不重发并补发 `release_all` |

---

## 11. 测试计划与可量化验收判据

严格区分 **Mock 可验证项（CI 自动化）** 与 **必须上板真机验证项（`PERIPHERAL_MODE=real`）**。

### 11.1 Mock / 无硬件自动化测试清单（CI 必过，100% 确定性）

| 分层 | 覆盖用例 | 判据 |
| :--- | :--- | :--- |
| **配置单测** | `PERIPHERAL_MAPS_DIR` 默认哨兵/显式相对/绝对路径解析；`PERIPHERAL_MAX_MAP_EDGES` 边界 `1..10` 与非法值 `0`/`11`/`bool` 拒绝 | 全部抛出 `ConfigError` 或准确解析 |
| **存储与安全单测** | `map_id`/`anchor_id`/`node_id`/`edge_id` 非法字符、`..`、`/`、前导 `.`、NUL 拦截；目录/文件符号链接逃逸拦截；`map.json` 超 512 KiB / `NaN` / 未知字段拒绝；单锚点超字节/超像素/低方差纯色拒绝；`sha256` 篡改与像素尺寸漂移检测；`overwrite=False` 拒覆盖；`overwrite=True` 更改分辨率拒 `existing` 锚点；孤儿 PNG 自动清理；`dry_run=True` 零文件写入 | 全部拦截且错误码精确匹配，磁盘无残留 `.staging-*` |
| **图校验与规划单测** | 断裂 `from_node`/`to_node`/`anchor_id` 引用拒绝；`all_of` 为空或与 `none_of` 重叠拒绝；`mouse_down`/`mouse_drag`/越界坐标/非 ASCII 拒绝；`text_param` 缺必填/超 `max_len`/含中文拒绝；多边合计超 `max_sequence_steps` / `HARD_MAX_HID_COMMANDS` / `HARD_MAX_TOTAL_CHARS` 拒绝；BFS 最短路径（0 步已到达、可逆优先、多等长确定性、无路径 `NO_PATH_FOUND`、超 `max_map_edges`） | 全部精确断言 |
| **不可逆门禁单测** | `node.irreversible=True` 触发、`edge.irreversible=True` 触发；默认 `allow_irreversible=False` 拦截并返回 `safe_prefix_edges`；`confirm_irreversible_edges` 缺失/多传/错传拦截；非终边或双不可逆边报 `IRREVERSIBLE_NOT_TERMINAL`；不可逆边禁止 `verify_start_node=False`；**以上全部场景断言 `len(tx.sent_frames) == 0` 且 `may_have_taken_effect is False`** | 零 HID 泄露 |
| **Mock 端到端测试**（FastMCP `Client` + `SequenceStubCapture` + `MockTransport`） | 1. `capture_template` + `map_save`（混合 `template`/`capture_region`/`existing`）+ `map_list` + `map_get(detect_current_node=True)` 往返；<br>2. 2–3 边串联 `map_run`（`edges` 与 `target_node` 双模式 + `text_param` 注入）成功且返回 0 图像；<br>3. 分辨率不匹配（`1920x1080` 地图跑 `640x480` 帧）0 HID 拒绝，执行中途分辨率突变 `RESOLUTION_CHANGED` 中止；<br>4. 起点不匹配 `START_NODE_MISMATCH`、当前节点未知/歧义、中途到达错误节点 `WRONG_NODE_REACHED`（附诊断图）、目标节点超时 `NODE_TRANSITION_FAILED`；<br>5. 故障注入：第 2 条边第 2 步 `SERIAL_TIMEOUT` / `USB_NOT_MOUNTED`（验证绝不重发、补 `release_all`、`may_have_taken_effect=True`）；`release_all` 本身失败时 `release_all_succeeded=False`；<br>6. 并发与取消：运行中 `release_all` 立即打断并返回 `CANCELLED`、后续边 0 派发；`max_duration_s` 到期中止；并发 `mouse_click` 排队等待 `hid_exec_lock`；<br>7. 日志脱敏：核对日志文件不含 `params` 明文与 `map_save`/`map_get` 内的 `type.text` 明文，`ok=False` 准确记录为 `WARNING` | 全部用例全绿，原有 Phase 1 与 v0.1 全部测试无回归 |

### 11.2 必须上板真机验收清单与可量化判据（【待验证】）

**前置环境**：可丢弃目标机（Arch Linux KDE Wayland 或 Windows），`PERIPHERAL_MODE=real`，关闭自动睡眠/锁屏，扩展现有 `phase23.html` 构造具备 4 个确定视觉状态（`order_form`、`confirm_dialog`、`validation_error_dialog`、`order_submitted`）的本地静态测试页。

| 验收项 | 样本量与操作方法 | 判定方式 | 可量化通过判据 |
| :--- | :--- | :--- | :--- |
| **V1 资产保存/加载往返** | 连续 5 次混合 `template` + `capture_region` 执行 `map_save`（含覆写），随后 `map_list` + `map_get(check_integrity=True, detect_current_node=True)` | 核对返回值、`anchors/*.png` 文件、`sha256` 与实际页面节点 | 5/5 完整性通过；当前节点识别 5/5 准确；单次 `map_save`（4–6 锚点）中位耗时 `≤ 500 ms` |
| **V2 可逆多边 `map_run` 成功率与耗时** | 连续 10 轮执行 2 边可逆路径（`order_form -> fill_and_open_confirm -> confirm_dialog`，含 `text_param` 动态订单号 + `park_cursor=80ms` + `settle=150ms`），每轮结束重置回表单 | 人工/DOM 对照确认表单文本逐字一致、已停在确认弹窗且未误提交 | 成功率 `≥ 9/10`（目标 `10/10`）；任何失败必须准确中止且 0 误提交；中位端到端耗时 `≤ 3.5 s`；成功轮次图像回传 `0 B` |
| **V3 不可逆门禁防误发** | 5 轮负向测试（默认拒绝、缺 `confirm_irreversible_edges`、错边 ID、非终边不可逆、禁止 `verify_start_node=False`）+ 5 轮正向授权执行 `submit_order` | 检查目标测试页 DOM `submit_count` 增量与 `map_run` 返回码 | 负向 5/5 阻断且 `submit_count` 增量 `= 0`；正向 5/5 准确提交且无重复提交（每次增量严格 `= 1`） |
| **V4 漂移与错误节点拦截** | 3 种漂移各 3 轮：① 改采集卡/窗口布局导致锚点偏移；② 故意留空必填项使点击进入 `validation_error_dialog`；③ 用另一分辨率（如 `1280×720`）地图尝试在 `1920×1080` 采集流执行 | 核对错误码、`may_have_taken_effect`、诊断图与 DOM 副作用 | 分辨率不匹配 3/3 零 HID 报 `RESOLUTION_MISMATCH`；起点漂移 3/3 零 HID 报 `START_NODE_MISMATCH`；错误弹窗 3/3 准确报 `WRONG_NODE_REACHED`（`observed_node="validation_error_dialog"`）并附诊断图 |
| **V5 急停取消、脱敏与无粘键** | 3 轮在多边 `map_run` 休眠/等待期间并发调用 `release_all`；全轮结束后核查本地操作日志与目标机按键态 | 检查目标机键盘/鼠标无粘键、后续边未执行、日志逐行正则检索敏感测试串 | 3/3 返回 `CANCELLED` 且后续边 0 派发；退出 `release_all_best_effort` 全部 `ok=true`；日志中敏感测试串出现次数 `= 0` |

> **说明**：真机验收记录须按 [hardware-test-log.md](./hardware-test-log.md) 规范如实登记环境、耗时与异常，未上板项不得写成已验证。

---

## 12. 实施切片（3 个独立可评审 PR）

| PR | 范围与目标 | 改动 / 新增文件 | 对应测试 | 主要风险与控制 |
| :--- | :--- | :--- | :--- | :--- |
| **PR 1：配置扩展 + 控制地图数据模型与安全资产库** | 落地 `maps_dir` / `max_map_edges` 配置、`ControlMap` Schema v1 数据类、静态校验器、`MapStore`（私有 `TemplateStore`、`sha256`、staging 落位、分辨率变更拒 `existing` 锚点） | 修改：`config.py`<br>新增：`control_map.py`（存储与校验部分）、`tests/test_control_map_store.py` | 配置校验、路径/符号链接安全、Schema v1、完整性篡改、staging 原子性、`dry_run` 全覆盖 | 风险：覆写目录时跨平台重命名边界；控制：严测 `overwrite` 失败回滚分支与 `.staging-*` 清理 |
| **PR 2：节点判定、静态 BFS、不可逆门禁与按边执行器** | 落地 `evaluate_node_state` / `detect_current_node` / `wait_for_node_state`、`plan_map_run`（BFS + 门禁 + 预算统计）、`execute_map_run`（按边编译并复用 `execute_sequence`） | 修改：`sequence.py`（极小预算辅助导出）、`control_map.py`（规划与执行部分）<br>新增：`tests/test_control_map_exec.py` | 节点 `all_of`/`none_of`、歧义、BFS 边界、不可逆门禁全排列、故障注入（超时/断挂载/取消/错节点/释放失败） | 风险：多边共享单调截止时间与 `may_have_taken_effect` 汇总遗漏；控制：单测注入虚拟 `clock` 与多边中段故障断言 |
| **PR 3：MCP 工具暴露、锁集成、脱敏日志、Mock E2E 与文档/真机验收** | 在 `server.py` 注册 `map_list`/`map_get`/`map_save`/`map_run`、`maps_io_lock`、`active_cancel_event` 衔接、`_redact_logged_params`/`_summarize_tool_result` 脱敏；更新设计/测试文档并执行上板验收 | 修改：`server.py`、`docs/design-control-map.md`、`docs/testing.md`、`docs/hardware-test-log.md`<br>新增：`tests/test_control_map_e2e.py` | FastMCP `Client` 全链路 Mock E2E、并发锁互斥、日志脱敏核查；上板执行第 11.2 节 V1–V5 | 风险：`map_get` 返回地图内容时日志泄漏 `type.text`；控制：E2E 显式断言日志文件不含测试明文串 |

---

## 13. 风险、待确认问题与推荐决策

### 13.1 主要技术与操作风险

1. **视觉同分辨率漂移（DPI/字体渲染/主题/弹窗遮挡）**：即使 `source_width × source_height` 一致，系统主题或浏览器缩放变动仍会导致锚点失配。本设计以 Fail-Closed 拦截并附诊断图交回 Agent，不在 Phase 2 自动降阈值或盲点。
2. **Wayland 连续点击竞态（【已实测】）**：若作者在边内把 `click` 与 `move` 紧邻且不加 `verify` / `sleep`，可能触发丢点击；`post_check` 会将其拦截为 `NODE_TRANSITION_FAILED`，并在文档与示例模板中建议点击后绑定 `verify` 或 `≥ 30 ms` 间隔。
3. **非幂等不可逆边中途超时**：即使通过门禁授权执行 `submit_order`，若点击后发生 `SERIAL_TIMEOUT` 或 `NODE_TRANSITION_FAILED`，目标机可能已经提交订单；返回恒设 `may_have_taken_effect=True` 且严禁自动重发，交由上层先截图核查。
4. **POSIX 目录覆写窗口**：涉及锚点变更的 `overwrite=True` 在极端 `SIGKILL`/断电下可能残留 `.backup-*`；读路径保证隔离与安全，不造成静默数据损坏。

### 13.2 待用户拍板的 3 个关键决策（含推荐）

| # | 待确认点 | 备选方案 | 推荐决策与理由 |
| :--- | :--- | :--- | :--- |
| **Q1** | **`map_run` 是否支持 `target_node` 便捷静态寻路模式？** | A. 仅支持调用方显式传 `edges`；<br>B. 主推 `edges`，同时支持 `target_node`（仅入口单帧识别 + 一次无环静态 BFS，执行中不重规划） | **推荐 B**：兼顾确定性（`edges`）与 Agent 按需导航的易用性（`target_node`），同时严守「无循环、无分支、无中途重规划」架构红线。若希望 Phase 2 实现再收紧一档，也可先选 A，接口向后兼容预留 `target_node`。 |
| **Q2** | **是否支持边内受控 ASCII 文本参数槽 `text_param`？** | A. 仅支持字面量 `text`，动态输入由上层拆成多轮工具调用；<br>B. 支持仅限 `type` 动作的 `text_param`（1 对 1 绑定纯 ASCII 参数并强制日志脱敏） | **推荐 B**：不引入表达式或坐标注入，零代码执行风险，却能让同一条填表边复用于不同业务数据，是“控制地图按需执行”真正提效的关键。 |
| **Q3** | **工具面是否保持严格 4 工具（不加 `map_delete`）？** | A. 仅新增 `map_list`/`map_get`/`map_save`/`map_run`（4 个，`map_save(dry_run=True)` 覆盖校验）；<br>B. 额外增加 `map_delete`（5 个） | **推荐 A**：与 Phase 1 不暴露 `delete_template` 的安全基线一致，防止 Agent 误删已标定地图资产；废弃地图可通过 `overwrite=True` 更新或在控制机侧人工清理。 |
