# YUYV / MJPG 对照实验操作说明

> 仅用于测试评估，不修改产品默认配置（仍保持 MJPG + Q80 + 4:2:0）。

## 1. 安全边界与红线

1. **只读采样，不调 HID**：`yuyv_matrix_capture.py` 内置代码级工具白名单，仅允许调用 `device_status` 与 `screenshot`，拒绝所有 `mouse_*` / `type_text` / `key_press` / `release_all` 调用。（注：`real` 模式下服务端 lifespan 启停自动补发 `release_all`，以及 `device_status` 的串口 `ping`，均属服务端既有健康/安全机制，不属于本脚本主动操作目标机。）
2. **常规采集严禁拔插采集卡 USB**：当前实验主机上热拔插采集卡曾导致 xHCI 整条 USB 总线掉线；**常规对比采集全过程严禁插拔采集卡 USB**。拔线异常专项另行安排独立演练。
3. **禁止硬编码串口**：`real` 模式必须显式传入 `--serial-port` 或提前设置 `PERIPHERAL_SERIAL_PORT`，两者皆无时脚本非零退出。
4. **真机与 Mock 严格隔离**：`mock` 模式不伪造 grabs/FPS/协商读回，记录中标记 `hardware_eligible=false`、`fps_applicable=false`、`negotiation_applicable=false`，分析器拒绝将其纳入硬件 A/B 报告。

---

## 2. 前置条件与两套独立种子页面（调参 / 留出分开）

使用既有脚本 `tools/hwtest/stage8_pages_gen.py` 生成**两套独立随机种子**的清晰度测试页，严禁复用同一批页面同时调参与验证：

```bash
# 调参集（tuning）
python3 tools/hwtest/stage8_pages_gen.py --outdir /tmp/yuyv_pages/tuning --seed 20261208

# 留出集（holdout，独立种子）
python3 tools/hwtest/stage8_pages_gen.py --outdir /tmp/yuyv_pages/holdout --seed 20261219
```

每个目录生成 `text.html` 与 `text_ground_truth.json`。

### 每个 split 开测前操作者必核事项

在目标机浏览器打开对应 split 的 `text.html` 后、执行采集前，操作者必须逐项核实，再通过 `--confirm-page` 显式确认（脚本同时将 `truth_sha256` 绑定写入 `records.jsonl` / `manifest.json` / `blind_key.json`）：

1. 目标机输出分辨率为 `1920×1080`，浏览器已进入 **F11 全屏**；
2. 浏览器页面缩放严格为 **100%**，未选中文字、无弹窗/输入法/鼠标遮挡；
3. 确认 12px 块（20 行）与 10px 块（20 行）均完整落入对应裁剪框内（默认 `--region-12 0,0,450,405`、`--region-10 0,405,450,720`，如字体渲染偏移可通过这两个参数微调，实际坐标会记录落盘）；
4. 确认当前打开的 `text.html` 与 `--truth` 指定的 `text_ground_truth.json` 属于同一批种子（`tuning` 与 `holdout` 绝不混用）。

---

## 3. 默认采集矩阵与输出结构

脚本按顺序为每个配置**单独启停一个 `ai-peripheral-mcp` stdio 子进程**（上一子进程确认退出后再经 `--cooldown-s` 启动下一项），默认 7 项全屏配置：

| `case_id` | FOURCC | JPEG 质量 | 色度采样 | 附带 region PNG |
| --- | --- | --- | --- | --- |
| `mjpg_q80_420` | `MJPG` | 80 | `420` (Pillow `2`) | 是（`s12` + `s10`） |
| `mjpg_q80_444` | `MJPG` | 80 | `444` (Pillow `0`) | 否 |
| `mjpg_q95_420` | `MJPG` | 95 | `420` (Pillow `2`) | 否 |
| `mjpg_q85_444` | `MJPG` | 85 | `444` (Pillow `0`) | 否 |
| `mjpg_q90_444` | `MJPG` | 90 | `444` (Pillow `0`) | 否 |
| `yuyv_q80_444` | `YUYV` | 80 | `444` (Pillow `0`) | 是（同一组 `s12` + `s10`） |
| `yuyv_q90_444` | `YUYV` | 90 | `444` (Pillow `0`) | 否 |

全通过时每轮有效盲包共 **11 张图：7 张全屏 JPEG + 4 张 region PNG**。

主要输出文件（位于**独占的新建或空 `--outdir`**；启动任何子进程前会以 `0700` 创建/收紧目录并通过 `O_CREAT|O_EXCL` 原子创建 `0600` 锁文件 `.yuyv_matrix_capture.lock` 取得独占所有权，若目录非空、已含旧产物或已被并发调用持锁，脚本直接报错并**非零退出**，绝不启动子进程或覆盖旧记录/旧图片）：
- `records.jsonl`：逐项 JSONL 样本记录（每行单条样本，含 FOURCC 读回、协商告警、落盘原始 JPEG 字节采样头、`grab_count_start/end`、`measured_grab_fps`、`device_status_wall_s`、`health_faults`、`status`、`truth_sha256`、`page_confirm`、`subprocess_pid`、`subprocess_cleanup` 等；**单条记录不含 `pack_id` 或 `planned_comparisons`**；按 `0600` 创建，尊重系统 `umask` 且不得更宽）。注：`frame_timestamp_iso` 为服务端取帧转 RGB 后的**主机时间**，并非设备帧时间。
- `manifest.json`：本轮汇总清单（含轮次级 `pack_id`、本轮计划对照清单 `planned_comparisons`、计划样本清单 `planned_samples`、全部工具调用审计与汇总记录；按 `0600` 创建，不得更宽）。
- `raw/`（目录 `0700`）：原始命名存证图（每张原图按 `0600` 落盘，阻断非所有者遍历或按字节内容匹配还原盲图）；`logs/`（目录 `0700`）：每项独立 MCP 服务日志（启动前预建为 `0600` 并在退出后二次收紧至不宽于 `0600`）。
- `blind_pack/`：仅收录 `status == "ok"` 的有效样本，默认每轮使用独立加密随机化洗牌，并为每个样本生成**每轮独立加密随机的匿名 ID**（如 `img_a3f9c10e7b2d.jpg` / `img_8d1e4b2a90cf.png`，不再使用固定 `img_0001` 序列，防止跨轮复制转写行只换表头；可选 `--blind-seed` 仅控制洗牌顺序且复现信息仅存私有侧）。`blind_pack/blind_index.json` 仅含 `pack_id`（无配置含义的唯一盲包标识）、`split` 与每张图的匿名 ID、文件名、待读块（`s12`/`s10`）与宽高，**不含任何洗牌种子或配置字段**。
- `blind_key.json`：私有映射表（放在 `blind_pack/` 之外，按仅所有者可读写 `0600` 权限创建，尊重 `umask` 且不得更宽），记录 `pack_id`、私有洗牌种子、本轮 `planned_samples` / `planned_comparisons` 及匿名 ID 与配置/真值/FPS/字节的唯一对应关系。
- `.yuyv_matrix_capture.lock`：目录独占原子锁文件（`0600`），启动前经 `O_CREAT|O_EXCL` 创建并被复用检测识别，阻止并发或重复写入同一 `--outdir`。

整体健康与降级/故障处理：
- **两次 `device_status` 均校验整体健康**：不仅检查 `capture.ready`，同时要求顶层 `ready=true`、`transport.connected=true` 与 `transport.usb_mounted=true`。任一观测整体不健康时记录故障侧详情（`health_faults` 与 `error`），明确串口断开或 `usb_mounted=false` 时立即停止后续项，绝不产出有效 FPS 或盲样；
- FOURCC 读回不符、出现 `negotiation_mismatch`/`negotiation_error`、分辨率/编码/采样与配置不符 → `degraded_mismatch`，不进盲包；
- `measured_grab_fps < --min-fps` → `degraded_low_fps`；缺 grabs / 计数回退 / 间隔非正 → `fps_invalid`；均不进盲包；
- 明确超时（包括真实驱动包装在外层 `no live frame` 中的 `Timed out ... stalled or disconnected`）、节点消失（`No such` / `ENODEV`）、断开、崩溃、初始化或退出截止时间超时 → `failed_disconnected`，保留原始错误文本，按 `SIGTERM → 有界等待 → SIGKILL → 回收` 终止并回收当前子进程（仅作用于本会话派生的子进程/进程组，记录 `subprocess_pid` 与 `subprocess_cleanup`，确保返回前无残留存活 PID），并**立即停止后续硬件项**，已完成记录保持可读。

---

## 4. 命令示例

### 4.1 Mock 冒烟（无硬件，`--probe-s 0` 跳过探测）

```bash
mcp_server/.venv/bin/python tools/hwtest/yuyv_matrix_capture.py \
  --mode mock \
  --truth /tmp/yuyv_pages/tuning/text_ground_truth.json \
  --split tuning \
  --outdir /tmp/yuyv_exp/mock_smoke \
  --probe-s 0 \
  --cooldown-s 0
```

### 4.2 真机采集（`tuning` 与 `holdout` 分开执行，各自使用全新输出目录，默认独立随机洗牌）

```bash
# 1) tuning 集（先确认浏览器已打开 tuning/text.html 且满足全部核查项）
mcp_server/.venv/bin/python tools/hwtest/yuyv_matrix_capture.py \
  --mode real \
  --serial-port /dev/ttyUSB0 \
  --index 4 \
  --truth /tmp/yuyv_pages/tuning/text_ground_truth.json \
  --split tuning \
  --outdir /tmp/yuyv_exp/real_tuning_run1 \
  --probe-s 2.0 \
  --min-fps 5.0 \
  --confirm-page

# 2) holdout 集（切到 holdout/text.html 并重新核查后执行；严禁复用旧目录）
mcp_server/.venv/bin/python tools/hwtest/yuyv_matrix_capture.py \
  --mode real \
  --serial-port /dev/ttyUSB0 \
  --index 4 \
  --truth /tmp/yuyv_pages/holdout/text_ground_truth.json \
  --split holdout \
  --outdir /tmp/yuyv_exp/real_holdout_run1 \
  --probe-s 2.0 \
  --min-fps 5.0 \
  --confirm-page
```

---

## 5. 匿名盲测读图协议与评分

### 5.1 盲测协议（严格执行）
1. 仅向读图模型提供 `blind_pack/` 下的图片与 `blind_pack/blind_index.json`；**严禁在读图阶段读取或暴露 `blind_key.json`、`records.jsonl`、`manifest.json` 或 `text_ground_truth.json`**。
2. **每张图使用独立全新上下文**（禁止多图同会话互相参考或记忆行文），按 `blind_index.json` 的随机顺序逐张输入。
3. 所有图片使用**完全相同的提示词**，要求按行原样逐字转写指定 block（全屏图读 `s12` 与 `s10` 各 20 行；region 图只读 `blind_index.json` 中声明的对应单个 block）。

### 5.2 转写 JSON 格式

转写文件**必须**原样携带对应 `blind_pack/blind_index.json` 中的 `pack_id`，以将该批转写绑定到本次采集轮次，防止 `tuning` / `holdout` 或不同轮次同 ID 串用：

```json
{
  "pack_id": "pack_0123456789abcdef01234567",
  "model_name": "your-vlm-model-id",
  "transcriptions": [
    {
      "blind_id": "img_a3f9c10e7b2d",
      "s12": ["01 ...", "02 ...", "... (共 20 行)"],
      "s10": ["01 ...", "02 ...", "... (共 20 行)"]
    },
    {
      "blind_id": "img_8d1e4b2a90cf",
      "s12": ["01 ...", "02 ...", "... (共 20 行)"]
    }
  ]
}
```

### 5.3 逐字评分与受控配对分析

对 `tuning` 与 `holdout` **分别**执行分析（严禁跨 split / 混 seed / 跨轮复用转写）：

```bash
mcp_server/.venv/bin/python tools/hwtest/yuyv_matrix_analyze.py \
  --transcriptions /tmp/yuyv_exp/real_tuning_run1/transcriptions.json \
  --blind-key /tmp/yuyv_exp/real_tuning_run1/blind_key.json \
  --blind-index /tmp/yuyv_exp/real_tuning_run1/blind_pack/blind_index.json \
  --truth /tmp/yuyv_pages/tuning/text_ground_truth.json \
  --model-name your-vlm-model-id \
  --out /tmp/yuyv_exp/real_tuning_run1/analysis_report.json
```

> `--blind-index` 可省略：未显式传入时，分析器自动定位 `--blind-key` 同目录下的 `blind_pack/blind_index.json`；若公开索引缺失或校验不通过，直接非零退出且不写报告。

评分与配对口径：
- **严格逐字整行判定**：单行内错字/漏字/大小写/空格不符均仅扣该 1 行，按字号统计 20 行中整行完全正确的条数。

> 2026-12-08 实测补充：读图模型可能吞掉空格与半角标点，严格整行分会被格式规范化放大。该轮另算了“内容字符”诊断口径（NFKC 后去空白与常见标点，保留字母/数字/汉字/下划线/连字符），仅用于判断字符识别差异；分析器默认仍只输出严格分。详见 [yuyv-results.md](./yuyv-results.md)。
- **三方轮次绑定与每轮独立匿名 ID**：强制读取公开 `blind_pack/blind_index.json`，核对 **公开索引、私有 `blind_key.json`、转写 `transcriptions.json` 三方 `pack_id` 完全一致**，且转写中每个 `blind_id` 均存在于公开索引、块布局（`s12`/`s10`）完全一致。由于每轮匿名 ID 均独立随机生成，跨轮复制旧转写行并仅替换新 `pack_id` 表头同样会被拒绝。
- **由本轮计划决定配对完整性，子集显式标注 `not_planned`**：分析器按 `blind_key.json` 记录的本轮 `planned_comparisons`（全屏 FOURCC、色度采样、质量档位、region FOURCC）逐一检查计划内对照的两侧/全点是否齐全——**计划内缺任一侧**（例如默认全矩阵缺少 `yuyv_q90_444`、或子集计划内丢了任一侧）立即报错并非零退出，绝不产出残缺 A/B 结论；**从未列入本轮计划的默认对照**（如 `--cases mjpg_q80_420,mjpg_q80_444` 子集或 6 项子集）不报误判错误，而在报告 `not_planned` 字段与摘要文本中显式列为 `not_planned`（既不误报，也不假装已比较）。跨多变量组合单列在 `invalid_combinations`，不作 A/B 对比。
- 任何缺公开索引、三方 `pack_id` 不符、块布局不符、重复 ID、计划内缺配对一侧、缺转写、混 seed、跨 split、混入降级或 Mock 样本均会报错并以非零退出码拒绝产出 A/B 结论。

---

## 6. 结论适用边界

实验报告结论严格限定于本次实测所记录的：
- **读图模型**（`--model-name`）
- **画面源分辨率**（`source`，如 `1920x1080`）
- **当前目标机渲染链路 + 当前采集卡/USB 主机链路**

不可脱离上述条件直接外推到其他模型、其他分辨率或不同采集卡硬件。

## 7. 本轮结果（2026-12-08）

完整表格、两种评分口径与限制见 [yuyv-results.md](./yuyv-results.md)。摘要：

- **4:4:4 无可复现收益**：holdout 上 q80 的 4:4:4 vs 4:2:0 为 s12 0、s10 +1 行；tuning 为 −6/−1。
- **YUYV 无收益，全屏 10px 一致更差**：tuning q80/q90 为 −4/−6 行，holdout 为 −5/−5 行（内容字符口径）。
- **region 仍是唯一稳定收益**：同一 MJPG q80 420，全屏 vs region，tuning +5/+8、holdout +1/+5（s12/s10）。
- **质量档位无单调收益**：保持 q80；产品默认保持 MJPG + q80 + 4:2:0。

严格逐字分受读图模型吞空格/标点影响明显（例如 holdout 的 MJPG region s10 严格 2/20、内容 17/20），因此配置比较以内容字符口径为主；严格分仍由分析器默认输出。
