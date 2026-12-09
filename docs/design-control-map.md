# 控制地图（Control Map）设计与 Phase 1 规格（v0.2 演进）

> 本文档在 [design-v0.1.md](./design-v0.1.md)、[operations.md](./operations.md) 与 [roadmap.md](./roadmap.md) 基础上，定义“本地低延迟视觉原语 + 受护栏短序列 + 控制地图资产库”的分阶段落地规格。

---

## 1. 架构定位与职责边界

采用**两层解耦体系**：

1. **MCP 服务层（`ai-peripheral-mcp`）：负责“视觉原语 + 受护栏短序列 + 地图资产读写”**
   - 保持 stdio 工具调用的短时、确定、可取消语义，不在 MCP 服务端内建长生命周期业务循环状态机。
   - 暴露本地 OpenCV 视觉检测/定位原语与有界线性执行器 `run_sequence`，减少“每一步都全屏截图 → 大模型推理”的往返开销。
2. **上层执行体（AI Agent 或 AI 生成的独立 Python 业务脚本）：负责“业务流程编排”**
   - 循环、分支判断、外部业务参数（Excel/CSV/API）、长流程状态与人工确认门禁由上层控制。
   - **设备所有权约束**：因 Linux 下 `SerialTransport` 使用 `TIOCEXCL` 独占串口（见 [operations.md](./operations.md)），独立 Python 自动化脚本**必须通过 MCP stdio 客户端拉起并独占一条 MCP 服务会话**，不得绕过 MCP 并发另开串口或采集卡；当前 Agent 若正持有真机，须先结束原会话。

---

## 2. Phase 1（P0）核心安全与行为契约

### 2.1 进程内双层互斥与急停
- **编排级 HID 执行权（`_hid_exec_lock`）**：覆盖 `run_sequence` 以及现有 `mouse_move` / `mouse_click` / `mouse_drag` / `mouse_scroll` / `type_text` / `key_press`。确保在“模板定位 → 点击”或“多步序列”执行期间，不会被并发工具调用插队。
- **锁分离**：视觉等待（`wait_for_condition`、步间休眠与轮询取帧）期间**不得持有底层串口收发锁**；仅在实际发送串口命令时进入传输层锁。
- **紧急停止（`_emergency_stop_event`）**：外部调用 `release_all` 时先置位急停标志，使正在执行的 `run_sequence` 在下一个安全检查点立即停止派发后续 HID 指令，并在在途串口命令退出后执行释放清理；`release_all` 自身成功仍只代表固件态清理，不证明目标机已释放拖拽捕获。

### 2.2 禁止重发、部分生效与失败返回
- **`stop_on_error` 恒为强制**：`run_sequence` 内部不提供“忽略错误继续执行”开关。
- **严格禁止自动重发**：复用 [transport/base.py](../mcp_server/src/ai_peripheral_mcp/transport/base.py) 与 [design-v0.1.md](./design-v0.1.md) §4.1 约定；任何一步发生 `TransportError`（含 `SERIAL_TIMEOUT`、`SERIAL_DISCONNECTED`、`USB_NOT_MOUNTED`）立即中止整条序列。
- **部分生效保守判定**：固件返回的 `USB_NOT_MOUNTED` 既可能发生在执行前拒发，也可能发生在 HID 发送途中；`run_sequence` 遇到 `USB_NOT_MOUNTED`、`SERIAL_TIMEOUT` 或分片文本部分成功时，保守标记 `may_have_taken_effect=True`，并由编排层在 `not exc.release_all_attempted` 时补发一次 `release_all_best_effort()`。
- **结构化失败结果**：`run_sequence` 以结构化 JSON（可选附带当前截图 `ImageContent`）返回：
  - `ok`: `False`
  - `status`: `"error"` | `"timeout"` | `"cancelled"` | `"verify_failed"`
  - `run_id`: 本次执行唯一 ID
  - `failed_step_index`: 失败步骤下标
  - `completed_steps`: 已确认完成的步骤数
  - `may_have_taken_effect`: 失败步骤是否可能已部分生效
  - `error_code` / `message`
  - `release_all_attempted` / `release_all_succeeded`
  - `frame_meta`: 诊断帧元数据（`session_gen`、`grab_seq`、`captured_monotonic`、`source`）

### 2.3 端到端单调截止时间（Deadline）与 P0 边界
- `run_sequence` 使用 `time.monotonic()` 统一约束排队等锁、挂载检查、HID 派发、休眠、抓帧与视觉验证的总预算（`max_duration_s` 受服务端配置上限封顶），并为清理与返回预留余量。
- 每次派发底层 HID 命令或 `type_text` 分片前检查剩余预算与急停/取消标志；剩余预算不足时停止派发。
- **P0 排除跨步长按**：`run_sequence` 在 P0 白名单中**不开放 `mouse_down` / `mouse_up` / `mouse_drag`**，避免跨步长按与固件 10s 按下态软件看门狗叠加复杂性。
- **严格坐标校验**：`run_sequence` 内所有归一化坐标必须严格在 `0..1000` 范围内，**越界直接报错拒绝**，不沿用单步工具的静默 clamp 行为，防止误点屏幕边缘。

### 2.4 采集帧新鲜度与视觉防误判
- **帧新鲜度元数据（`CapturedFrame`）**：`ScreenCapture` 新增 `get_latest_frame_meta()`，在同一次 I/O 同步边界内返回 `(frame, session_gen, grab_seq, captured_monotonic)`；原有 `get_latest_frame()` 保持兼容。
- **动作后基线与新帧判定**：
  - `wait_for_condition` 的 `region_changed` 独立调用时以进入等待后的首个有效帧为基线；
  - `run_sequence` 中某步动作绑定 `verify` 时，基线必须在**动作派发前**按同一 ROI 采样，动作后必须等待 **`grab_seq` 更新** 且经过最小静默等待 `settle_delay_ms` 后再判定，避免将动作前的缓冲旧帧误判为动作结果。
  - `screen_stable` 必须按**不同 `grab_seq` 的有效采样帧**计数，同时满足最少帧数与持续稳定时长。
- **OpenCV 模板匹配硬性守卫**：
  - 使用受控目录 `templates_dir` 下的 `template_id`（严格校验字符集与 `Path.resolve()` 前缀，拦截 `..` 与符号链接逃逸，限制文件字节数与解码像素数），不接受任意本地文件系统路径。
  - 调用 `cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)` 前，拒绝尺寸大于搜索 ROI 的模板与低方差/纯色常量模板（防止响应图全 `1.0` 误命中）。
  - 过滤非有限分值，在主峰值邻域做非极大抑制后检查次佳独立峰值，明确区分 `found`、`not_found`、`ambiguous`。
- **帧变化与断流语义**：`region_changed` 结合单像素差阈值（过滤 MJPG 轻度压缩噪点）与变化像素占比阈值；采集断流或取帧失败时，`template_absent` 不得返回“已消失”，必须返回不可判断错误。

### 2.5 日志准确性与脱敏
- 修复 [server.py](../mcp_server/src/ai_peripheral_mcp/server.py) `_OperationLogMiddleware`：除异常路径外，若返回结构化内容包含 `ok=False`，日志同样记录 `ok=False` 与 `error_code`；对 `type_text` 与 `run_sequence` 内嵌 `type` 步的文本内容记录长度摘要而非明文落盘。

---

## 3. Phase 1 新增 MCP 工具清单

| 工具 | 核心职责 | 说明 |
| :--- | :--- | :--- |
| `capture_template` | 从当前原帧无损裁剪 `region` 并保存为受控 `template_id` | 先做尺寸/方差校验，防止录成纯色无效模板 |
| `locate_template` | 在全屏或 `search_region` 内匹配 `template_id` | 只读，返回 `found`/`not_found`/`ambiguous`、全局 `0..1000` 坐标、像素框与分数 |
| `wait_for_condition` | 轮询 `screen_stable` / `region_changed` / `template_present` / `template_absent` | 仅统计新 `grab_seq` 帧，超时/断流结构化返回并按需附带局部截图 |
| `run_sequence` | 执行有界线性微宏（`move`/`click`/`scroll`/`type`/`key_press`/`sleep`/`wait_for_condition`/`locate_and_click`） | 全程预校验、单调截止时间、`stop_on_error` 强制中止、失败附带诊断包 |

---

## 4. 后续演进路线（P1–P3）

- **P1（控制地图资产库）**：基于 Phase 1 执行器落地 `map_list` / `map_get` / `map_save` / `map_run`；JSON 元数据与 `anchors/*.png` 分离存储并绑定 `source_width x source_height`，不可逆节点显式门禁。
- **P2（控制机侧 KVM 透传录制）**：独立于 MCP stdio 之外的控制机本地录制工具，通过 `SerialTransport` 转发用户键鼠并同步采集操作前后帧与 `template_id` 候选。
- **P3（自愈与回归基准）**：基于运行诊断包修正锚点 ROI、记录替代路径，并以端到端耗时、VLM 调用次数与任务成功率为指标进行基准验收。
