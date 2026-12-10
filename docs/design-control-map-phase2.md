# 控制地图 Phase 2 设计与实施规格（v2，评审收敛版）

> **状态**：已按 [design-control-map-phase2-review.md](./design-control-map-phase2-review.md) 收敛，作为 Phase 2 实现与验收的唯一规格。  
> **历史材料**：[design-control-map-phase2-proposal.md](./design-control-map-phase2-proposal.md)（Gemini 4 Neon 初稿）与 [design-control-map-phase2-review.md](./design-control-map-phase2-review.md)（GPT 6.2 Sol 评审）保留作决策记录，与本文冲突处以本文为准。  
> **上游依据**：[design-control-map.md](./design-control-map.md)、[design-v0.1.md](./design-v0.1.md)、[operations.md](./operations.md)、[testing.md](./testing.md)。  
> **信息口径**：区分【已实测】【设计决策】【待验证】，不把未上板项写成已保证能力。

---

## 1. 已拍板范围

| 决策 | 结论 |
| :--- | :--- |
| `map_run` 路径 | **首版只接受调用方显式传入的有序 `edges`**；不提供 `target_node` 自动寻路、不做中途重规划。 |
| 地图版本 | **新地图 ID 即不可变版本**；不提供 `overwrite`。增量建图/重锚定通过 `base_map_id` 生成新 ID。 |
| 锚点来源 | 首版只接受**本次保存时从当前采集帧 `capture_region` 裁剪**，或从 `base_map_id` 继承；不接受全局 `template_id` 导入。 |
| 动态文本 | 保留仅用于 `type` 动作的必填非空 ASCII 参数槽 `text_param`；保存时按 `max_len` 最坏值预检，执行时按实参跨边合计预算。 |
| 工具面 | 只新增 `map_list` / `map_get` / `map_save` / `map_run` 四个工具；不加 `map_delete`。 |
| 不可逆门禁 | 不可逆边最多一条且必须是路径末边；必须同时提供 `allow_irreversible=True`、精确 `confirm_irreversible_edges` 与 `confirm_map_revision`。 |
| 起点校验 | `map_run` **始终**校验起点节点；不提供关闭开关。 |
| 不可逆边形态 | 受限为**恰好一个 `locate_and_click` 步骤**（可带 `park_cursor` 与动作后 `verify`）；等待/准备动作放在前一条边。 |

非目标：P2 KVM 录制、P3 自愈、地图内分支/循环/脚本、固件与串口协议改动、跨分辨率模板自动缩放、公网共享库。

---

## 2. 评审 P0 的落地方式

| P0 | 落地要求 |
| :--- | :--- |
| 锚点快照一致性 | `MapStore` 一次读取每个锚点字节，**同一份字节**完成 `sha256`、解码、尺寸/方差校验，并构建 `MapSnapshot`；后续节点判定与整条路径编译都只使用该快照，不再回盘读取。保存/`dry_run` 同样先构建候选快照再校验。 |
| 分辨率守卫 | 地图执行在**所有用于判定或派发的检查点**校验帧尺寸：入口、起点、每条边入口、动作前基线、每次 HID 派发前、步内等待/验证、边后节点等待、错误节点诊断。入口不符报 `RESOLUTION_MISMATCH`，入口通过后统一报 `RESOLUTION_CHANGED`。保障限定为「检查点发现漂移后停止」，采样间隔内的变化以真机实测边界为准。 |
| 不可逆门禁证据 | 地图不可变 + `revision` 绑定；`allow_irreversible` 使用严格布尔校验（拒绝 `"yes"`/`1`）；不可逆边用**同一匹配帧**核对来源节点与目标点击点，且限制为单次 `locate_and_click`。 |
| 急停 | 引入从预检开始可见的**急停代次**；`release_all` 推进代次，地图在 I/O/规划检查点与取得 HID 锁后复检，取消后不再派发业务命令。 |
| 部分生效 | 执行器按**实际已发送的业务命令**记录 `may_have_taken_effect`；纯观察/清理不误报，`move` 后取消等已发送子命令不误报为 `False`。 |

---

## 3. 数据模型（Schema v1）

### 3.1 顶层

```json
{
  "schema_version": 1,
  "map_id": "erp_order_1080p_v1",
  "title": "ERP 订单录入与提交（1080p）",
  "description": "",
  "app_name": "erp_web",
  "source_width": 1920,
  "source_height": 1080,
  "created_at": "2026-12-10T03:00:00+00:00",
  "updated_at": "2026-12-10T03:00:00+00:00",
  "revision": "<64 位小写 sha256>",
  "anchors": { "...": "..." },
  "nodes": { "...": "..." },
  "edges": { "...": "..." }
}
```

- `schema_version` 严格整数 `1`；未知字段、重复 JSON 键、`NaN`/`Infinity` 一律拒绝。
- `map_id` / `anchor_id` / `node_id` / `edge_id` 均匹配 `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`；`anchor_id` 额外拒绝大小写不敏感的 `.png` 后缀。
- `source_width` / `source_height` 严格正整数；地图最多 64 个锚点、64 个节点、128 条边；`map.json` 上限 512 KiB。
- `revision` = 对去掉 `revision` 字段后的规范化 JSON（键排序、紧凑分隔、`ensure_ascii=False`、拒绝非有限数）计算 SHA-256。不可变地图仍校验 revision，用于发现外部篡改。

### 3.2 Anchor

```json
{
  "file": "anchors/form_header.png",
  "size_px": [260, 48],
  "sha256": "<文件字节 sha256>",
  "search_region": [20, 10, 420, 120],
  "threshold": 0.85,
  "ambiguity_margin": 0.05,
  "description": "订单录入页标题栏"
}
```

- `file` 必须严格等于 `anchors/<anchor_id>.png`。
- `sha256` 计算的是**最终写入磁盘的 PNG 文件字节**；加载时先验哈希再解码。
- `size_px` 必须等于解码后宽高；单锚点 PNG ≤ 4 MiB、像素 ≤ 1920×1080、最短边 ≥ 4、灰度标准差 ≥ 2.0。
- `search_region` 可省略；存在时按 `source_width × source_height` 换算像素 ROI，且 ROI 必须不小于模板尺寸。
- `threshold ∈ (0, 1]`，`ambiguity_margin ∈ [0, 1]`。

### 3.3 Node

```json
{
  "title": "订单编辑页",
  "description": "",
  "irreversible": false,
  "anchors": {
    "all_of": ["form_header", {"anchor_id": "btn_open_confirm", "search_region": [60, 420, 320, 560]}],
    "none_of": ["modal_confirm_ok"]
  }
}
```

- `all_of` 必须 1–8 个引用；`none_of` 0–8 个；各列表内不得重复，两列表不得引用同一 `anchor_id`。
- 锚点引用可以是字符串，或覆写 `search_region` / `threshold` / `ambiguity_margin` 的对象；覆写值参与 ROI/范围校验。
- 节点判定在**同一帧**上原子执行：`all_of` 全部 `found`，`none_of` 全部 `not_found`；任一 `ambiguous` 都视为不通过。
- 当前节点识别：唯一命中才接受；0 个报 `CURRENT_NODE_UNKNOWN`，≥2 个报 `CURRENT_NODE_AMBIGUOUS`，绝不猜测。

### 3.4 Edge

```json
{
  "from_node": "order_form",
  "to_node": "confirm_dialog",
  "description": "",
  "irreversible": false,
  "params_schema": {
    "order_code": {"type": "ascii", "max_len": 64, "required": true}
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
  "post_check": {"timeout_ms": 3000, "poll_ms": 80, "settle_delay_ms": 150}
}
```

- `from_node` / `to_node` 必须引用已定义节点；步骤动作严格等于 Phase 1 `SEQUENCE_ACTIONS` 白名单（`move` / `click` / `scroll` / `type` / `key_press` / `sleep` / `wait_for_condition` / `locate_and_click`），不开放 `mouse_down` / `mouse_up` / `mouse_drag`。
- 步骤中禁止 `template_id`；模板模式与 `locate_and_click` 一律使用 `anchor_id`，编译时映射到地图私有锚点。
- `text_param` 只允许出现在 `type` 步骤，与字面量 `text` 互斥；`params_schema` 只允许 `{"type": "ascii", "max_len": 1..1024, "required": bool}`，每个声明参数必须至少被引用一次。首版只支持 `required: true`（可省略，默认 true）；可选参数留待后续版本。
- `post_check` 为边后节点等待参数，缺省 `timeout_ms=3000`、`poll_ms=80`、`settle_delay_ms=150`。
- 若 `edge.irreversible` 或 `nodes[to_node].irreversible`：`steps` 必须恰好是一个 `locate_and_click`（可带 `park_cursor` 与 `verify`），`params_schema` 必须为空。

---

## 4. 存储、安全与不可变版本

### 4.1 布局

```text
<maps_root>/
└── <map_id>/
    ├── map.json
    └── anchors/
        └── <anchor_id>.png
```

- 默认 `maps_dir` 哨兵 `Path("maps")` 锚定到用户状态目录（Linux `~/.local/state/ai-peripheral-mcp/maps`），显式设置时按 `PERIPHERAL_MAPS_DIR` 规则解析。
- **只创建新 ID**：`map_save` 遇到已存在的 `<map_id>` 报 `MAP_ALREADY_EXISTS`，不覆写。
- 增量建图：`map_save(base_map_id=<immutable id>)` 从基图继承被引用的锚点，新增锚点仍从当前帧裁剪；新地图获得新 ID。基图与候选图的 `source_width × source_height` 必须一致，否则 `RESOLUTION_MISMATCH`。
- `map_save` 的正式写入使用 `<root>/.staging-<map_id>-<pid>-<uuid>/`，全部锚点与 `map.json` 写完后一次 `os.rename(staging, target)` 发布；失败清理 staging。读路径忽略 `.staging-*` 与隐藏目录；**不做启动期按前缀盲扫清理**，避免误删另一进程的活跃 staging。
- 并发：同一进程内用 `maps_io_lock` 串行化；不同进程共享同一 `maps_root` 时，使用新 ID + 已存在即拒绝作为第一层保护，不承诺跨进程事务。

### 4.2 快照

`MapSnapshot` 包含：

- `control_map`：已解析并校验的 `ControlMap`；
- `anchors: dict[anchor_id, LoadedTemplate]`：从最终 PNG 字节解码的 BGR 图；
- `anchor_png_bytes: dict[anchor_id, bytes]`：最终字节，用于 `base_map_id` 继承。

`MapSnapshot.load_template(anchor_id)` 实现与 `TemplateStore.load_template` 相同的鸭子接口，供 `validate_sequence_steps` / `parse_wait_spec` 直接使用。这样校验、编译、执行共用同一份内存快照，不回盘。

### 4.3 加载完整性

`MapStore.load_snapshot(map_id)`：

1. 校验 `<maps_root>`、`<map_id>`、`anchors/`、锚点文件均非符号链接且解析后位于根内；
2. 读 `map.json`（≤ 512 KiB），拒绝重复键与非有限数；
3. 校验 Schema、图引用、动作白名单、门禁形态与预算；
4. 重算 `revision` 并比对；
5. 逐个锚点读字节 → 验 `sha256` → 限字节/像素 → 解码 → 验方差与 `size_px`；
6. 返回快照。

任一步失败返回结构化错误码（`MAP_CORRUPTED` / `ANCHOR_MISSING` / `ANCHOR_INTEGRITY_ERROR`），绝不带着损坏锚点执行 HID。

---

## 5. MCP 工具 API

### 5.1 `map_list`

```python
def map_list(include_invalid: bool = True) -> dict[str, Any]
```

- 扫描 `maps_root` 下的正式地图目录，忽略 `.staging-*` 与隐藏目录；单张损坏不影响其余列出。
- 返回 `maps_count` 与摘要：`map_id`、`title`、`app_name`、`source_width/height`、锚点/节点/边数量、`irreversible_edge_count`、`updated_at`、`revision`、`valid`、`error_code`。
- `valid` 仅表示轻量结构与锚点存在性检查；完整校验由 `map_get(check_integrity=True)` 给出。

### 5.2 `map_get`

```python
def map_get(
    map_id: str,
    check_integrity: bool = True,
    detect_current_node: bool = False,
) -> dict[str, Any]
```

- 返回完整地图 JSON（不含 PNG base64）、`revision` 与完整性结果。
- `detect_current_node=True`：只读，不持 `hid_exec_lock`、不发 HID；先校验当前帧尺寸与地图一致，再对同一帧做一次全节点判定，返回 `current_state`（`matched` / `unknown` / `ambiguous` / `resolution_mismatch`）、`matched_nodes`、`node_scores`、`frame_meta`。
- 错误：`INVALID_ARG`、`MAP_NOT_FOUND`、`MAP_CORRUPTED`、`ANCHOR_MISSING`、`ANCHOR_INTEGRITY_ERROR`。

### 5.3 `map_save`

```python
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
    base_map_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]
```

- `anchors[anchor_id]` 的 `source` 只允许：
  - `{"kind": "capture_region", "region": [x1,y1,x2,y2]}`：从本次保存抓取的**同一最新原帧**裁剪；
  - 省略 `source`：仅当 `base_map_id` 中存在同名锚点时继承其 PNG；可同时覆写 `search_region` / `threshold` / `ambiguity_margin` / `description`。
- `source_width/height`：存在新裁剪锚点时可由服务端以当前帧推断；显式传入时必与当前帧一致。仅继承基图锚点时必须与基图一致；无基图且无新裁剪时必须显式提供。
- `base_map_id`：不可变基图 ID；新图继承被引用的锚点。基图与候选图分辨率不一致报 `RESOLUTION_MISMATCH`。
- 任何新图（包括覆写基图锚点）都必须声明 `source.kind="capture_region"`；`MapStore` 用声明的归一化区域校验裁剪尺寸，拒绝“只有图像、无法追溯来源”的锚点。
- `dry_run=True`：执行与正式保存相同的编码、哈希、快照、图校验、逐边编译与预算检查，但**不创建 `maps_root`、staging 或任何临时文件**。
- 返回 `map_id`、`revision`、`schema_version`、`source_width/height`、各类计数、`irreversible_edges`、`updated_at`。
- 错误：`MAP_ALREADY_EXISTS`、`ANCHOR_MISSING`、`ANCHOR_INTEGRITY_ERROR`、`RESOLUTION_MISMATCH`、`MAP_CORRUPTED`、`INVALID_ARG`。

### 5.4 `map_run`

```python
def map_run(
    map_id: str,
    edges: list[str],
    params: dict[str, str] | None = None,
    allow_irreversible: StrictBool = False,
    confirm_irreversible_edges: list[str] | None = None,
    confirm_map_revision: str | None = None,
    max_duration_s: float | None = None,
    max_frame_age_s: float = DEFAULT_MAX_FRAME_AGE_S,
    include_screenshot_on_failure: bool = True,
) -> Any
```

- `edges` 必填、非空、有序；相邻边必须首尾相连；边数 ≤ `max_map_edges`（默认 5，硬上限 10）。
- 起点节点 = `edges[0].from_node`，**始终**用新鲜帧校验；当前节点识别必须唯一，歧义或未知即拒绝。
- 不提供 `target_node` / `start_node` / `verify_start_node` 开关。
- 不可逆门禁见 §6.3。
- 预算：跨边合计展开步数 ≤ `max_sequence_steps`、HID 指令 ≤ 60、ASCII ≤ 2048、端到端时长 ≤ `min(max_duration_s, max_sequence_duration_s)`。
- 成功返回纯 JSON（0 B 图像）；失败返回结构化 JSON，必要时附诊断图。

---

## 6. `map_run` 执行语义

### 6.1 路径与状态

1. 加载 `MapSnapshot`（完整性校验通过）后释放 `maps_io_lock`。
2. 预校验：边连通性、边数、参数槽绑定、逐边编译、跨边预算、不可逆终边与门禁形态。全部在任何业务 HID 前完成。
3. 取急停代次，取得 `hid_exec_lock`，注册 `active_cancel_event`，在同一 `control_lock` 内复检代次。
4. 取新鲜帧 `f0`：尺寸必须等于地图尺寸且年龄 ≤ `max_frame_age_s`；否则 `RESOLUTION_MISMATCH` / `STALE_MATCH_FRAME`，0 HID。
5. 用 `f0` 校验起点节点；不匹配报 `START_NODE_MISMATCH`，0 HID。
6. 顺序执行每条边；每条边编译后的 `ValidatedStep` 直接交给 `execute_sequence`，共享同一 `started_monotonic` 与总截止时间。
7. 每条边执行完毕后，以**最后一条业务命令完成后的新采集帧**为基线等待 `to_node`；要求 `(session_gen, grab_seq)` 推进、最小 settle 与帧年龄合格。
8. 任一步失败立即中止，不重发、不切备选边、不重新规划。

### 6.2 不可逆门禁

- 不可逆边判定：`edge.irreversible is True or nodes[edge.to_node].irreversible is True`。
- 单次路径最多 1 条不可逆边且必须为最后一条；否则 `IRREVERSIBLE_NOT_TERMINAL`，0 HID。
- 末边不可逆时，必须同时满足：
  - `allow_irreversible is True`（严格布尔，字符串/数字拒绝）；
  - `confirm_irreversible_edges == [edge_id]`；
  - `confirm_map_revision == snapshot.revision`；
  - 起点已用新鲜帧校验。
- 任一不满足：`IRREVERSIBLE_GATE_BLOCKED` / `MAP_REVISION_MISMATCH`，0 HID，返回 `blocked_edges` 与 `safe_prefix_edges`。
- 不可逆边执行前，用**同一匹配帧**核对 `from_node` 与目标点击点；"零半执行" 只承诺静态拒绝时业务 HID 为零；一旦点击已派发，失败按 `may_have_taken_effect=True` 处理。
- `safe_prefix_edges` 仅作参考，调用方另发请求时重新校验。

### 6.3 分辨率守卫

- 入口：`RESOLUTION_MISMATCH`（0 HID）。
- 入口通过后：每条边入口、动作前基线、每次 HID 派发前、步内等待/验证、边后节点等待与错误节点诊断均校验帧尺寸；不符报 `RESOLUTION_CHANGED`，停止后续派发。
- 单次 OpenCV 匹配不可中断；保障边界为「检查点发现漂移后停止」，采样间隔内的变化以真机实测为准。

### 6.4 急停

- `release_all` 在 `control_lock` 下推进急停代次并置位活动取消事件。
- 地图在加载、规划、等锁、取得锁后、每步派发前、等待轮询中复检代次/事件；已进入传输的在途命令由有界等待与释放收尾。

### 6.5 部分生效

- 执行器按实际 `send_command` 记录 `business_commands_sent`；`ping`、`release_all` 清理、写前拒绝不计入。
- `may_have_taken_effect` = 任一已发送业务命令，或传输错误可能已生效，或已进入动作后验证；纯观察/等待超时为 `False`。
- `completed_steps` 含后验失败边中已完成的动作步骤；`completed_edges` 只计通过节点校验的边。
- `failed_edge_index` 为路径下标（0 起）；`failed_step_index` 为边内下标，边前/边后失败时为 `null`。

---

## 7. 复用与内部抽象

| 抽象 | 位置 | 说明 |
| :--- | :--- | :--- |
| `TemplateProvider` | `vision.py` | `load_template(template_id) -> LoadedTemplate` 协议；`TemplateStore` 与 `MapSnapshot` 都实现。 |
| `encode_template_png` / `decode_template_bytes` | `vision.py` | 与 `TemplateStore` 共用尺寸、字节、方差守卫；地图锚点编码/解码复用。 |
| `count_validated_steps_budget` | `sequence.py` | 从 `ValidatedStep` 统计 `(steps, hid_cmds, chars)`，供地图跨边合计；与 `validate_sequence_steps` 共用同一规则。 |
| `MapStore` / `MapSnapshot` | `control_map.py` | 不可变资产库、完整性校验、base 继承、快照。 |
| `compile_edge` | `control_map.py` | `anchor_id` → 快照模板、`text_param` → `text`（保存用 `max_len` 占位，运行用实参），调用 `validate_sequence_steps`。 |
| `execute_map_run` | `control_map.py` | PR2：显式路径执行、节点判定、门禁、帧守卫、急停代次、效果聚合。 |

`execute_sequence` 可在调用方已持有 `hid_exec_lock` 时直接调用；地图执行不重复加锁。`MapSnapshot` 只作为模板提供者，不改变 Phase 1 工具的签名与语义。

---

## 8. 错误码

| 错误码 | 工具 | 含义 |
| :--- | :--- | :--- |
| `INVALID_ARG` | 全部 | 非法 ID、未知字段、坐标越界、非 ASCII、预算超限、互斥参数错误 |
| `MAP_NOT_FOUND` | `map_get` / `map_run` | 地图目录或 `map.json` 不存在 |
| `MAP_ALREADY_EXISTS` | `map_save` | 目标 `map_id` 已存在（首版不覆写） |
| `MAP_CORRUPTED` | 全部读 | JSON 损坏、schema 不支持、revision 不符、引用断裂、超字节上限 |
| `ANCHOR_MISSING` | `map_get` / `map_save` / `map_run` | 引用的锚点不存在或基图中不存在 |
| `ANCHOR_INTEGRITY_ERROR` | `map_get` / `map_run` | `sha256`、像素尺寸或解码/方差校验失败 |
| `RESOLUTION_MISMATCH` | `map_save` / `map_run` | 入口帧/基图/候选图分辨率不一致 |
| `RESOLUTION_CHANGED` | `map_run` | 入口通过后执行途中分辨率变化 |
| `STALE_MATCH_FRAME` | `map_run` | 用于起点/节点/点击判定的帧超过年龄上限 |
| `START_NODE_MISMATCH` | `map_run` | 当前画面不满足起点节点条件 |
| `CURRENT_NODE_UNKNOWN` / `CURRENT_NODE_AMBIGUOUS` | `map_get` / `map_run` | 当前节点无法唯一识别 |
| `IRREVERSIBLE_GATE_BLOCKED` | `map_run` | 不可逆路径缺少授权/精确边 ID/起点校验 |
| `IRREVERSIBLE_NOT_TERMINAL` | `map_run` | 多条不可逆边或不可逆边不在末位 |
| `MAP_REVISION_MISMATCH` | `map_run` | `confirm_map_revision` 与已加载快照不一致 |
| `NODE_TRANSITION_FAILED` | `map_run` | 边动作完成但未在 `post_check` 内到达 `to_node` |
| `WRONG_NODE_REACHED` | `map_run` | 未达 `to_node`，但唯一命中了另一已知节点 |
| Phase 1 错误码 | `map_run` | `TEMPLATE_NOT_FOUND` / `TEMPLATE_AMBIGUOUS` / `WAIT_TIMEOUT` / `SEQUENCE_TIMEOUT` / `CANCELLED` / `USB_NOT_MOUNTED` / `SERIAL_TIMEOUT` / `SERIAL_DISCONNECTED` 等透传 |

---

## 9. 测试与验收

### 9.1 PR1（资产库 + 编译）

- 配置：`PERIPHERAL_MAPS_DIR` / `PERIPHERAL_MAX_MAP_EDGES` 默认、显式、非法值。
- Schema：未知字段、重复键、NaN、ID 规则、`.png` 锚点、引用完整性、`all_of`/`none_of` 约束。
- 锚点：`capture_region` 编码往返、`sha256`、尺寸/方差、ROI 适配、篡改检测。
- 不可变版本：同 ID 拒绝、`base_map_id` 继承/覆写元数据/分辨率不一致。
- 编译：`anchor_id` 映射、`text_param` 占位与实参、跨边预算、不可逆边形态。
- `dry_run` 零写入；路径/符号链接逃逸；完整性错误。
- 原有 Phase 1 测试全绿。

### 9.2 PR2（执行器）

- Mock：显式边成功、起点不匹配、未知/歧义节点、边后错节点、分辨率中途变化、急停、传输故障、`may_have_taken_effect` 聚合、共享截止时间。
- 真机（待验证）：2 边可逆路径 10 轮成功率与耗时；不可逆门禁负向 5 轮零 HID、正向 5 轮准确提交；漂移/错节点 3 类各 3 轮；急停与无粘键；日志脱敏。

### 9.3 PR3（MCP 暴露）

- FastMCP `Client` 全链路 Mock E2E；锁互斥；日志脱敏；工具数量/顺序断言；上板 V1–V5。

---

## 10. 实施切片

| PR | 范围 |
| :--- | :--- |
| PR1 | 配置扩展；`vision.py` 的模板编解码/提供者协议；`sequence.py` 预算辅助；`control_map.py` 的 Schema、`MapSnapshot`、`MapStore`、编译器；`tests/test_control_map_store.py`。 |
| PR2 | `evaluate_node_state`、`wait_for_node_state`、`execute_map_run`、不可逆门禁、帧守卫、急停代次、效果聚合；`tests/test_control_map_exec.py`。 |
| PR3 | `map_list` / `map_get` / `map_save` / `map_run` 注册、`maps_io_lock`、日志脱敏、Mock E2E、文档与真机验收。（PR3 已实现 Mock 端到端；真机 V1–V5 待验证） |

---

## 11. 延后项

- `target_node` 自动寻路与可逆优先策略；
- `overwrite` / 原地版本更新（首版以新 ID 替代）；
- 全局模板导入与跨分辨率模板迁移（需 PNG 来源分辨率元数据）；
- `map_delete` 与资产回收；
- 可选参数、默认值、边级参数命名空间；
- 自动重锚定/自愈与回归基准。
