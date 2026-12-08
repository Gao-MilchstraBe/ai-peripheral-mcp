# 操作与安全说明

> 适用范围：v0.1（Linux 控制机 + Windows 目标机实测）。协议与错误码以 [design-v0.1.md](./design-v0.1.md) 为准；实测记录见 [hardware-test-log.md](./hardware-test-log.md)。

本文件把「能安全用起来」所需的边界集中在一处。README 只列红线，这里是完整版。

---

## 五条红线

1. **只接可丢弃的目标机。** 本项目会真实移动鼠标、按键、拖拽，甚至在看门狗超时后让板子复位重枚举。禁止接单位电脑、生产机或任何不容许误操作的机器。
2. **固定分辨率与显示缩放。** 换分辨率、缩放、窗口布局或多屏配置后，必须按采集画面重新标定落点（判据 ≤4 px）。
3. **关闭目标机自动睡眠与 USB 选择性挂起。** 目标机睡眠唤醒后不会自动重新枚举 OTG HID，必须物理重插；运行中 `usb_mounted=false` 时立即停止 HID 操作。
4. **`release_all` 成功 ≠ 目标机已清键。** 按住左键拔插 OTG 后，目标机可能保留拖拽捕获；不要重发原拖拽，按[受控恢复流程](#受控恢复流程)处理。
5. **中文不能输入；小字用 `region`；占位值不是规格。** `type_text` 只接受可打印 ASCII；全屏 10px 小字未达验收线；TWDT 本体时限、倒灌电流等未测项不得写成已保证行为。

---

## 12 条注意事项

### 1. 目标机选型

只用于可承受误操作的目标机。项目会真实移动鼠标、按键、拖拽，甚至在看门狗超时后让板子复位重枚举。禁止接单位电脑或生产机。

### 2. 固定目标机的分辨率与显示缩放

归一化 `0..1000` → HID `0..32767` → 物理像素的换算链本身不依赖 DPI，比例不变；会出问题的是把**逻辑像素当物理像素**去估算窗口几何和落点。

v0.1 测试环境曾确认目标机为 3840×2160 物理 / 200% 缩放（逻辑 1920×1080），采集源为 1920×1080；换算按物理像素成立。换分辨率、缩放或窗口布局后，按采集画面重新标定（判据 ≤4 px）。

### 3. 关闭目标机自动睡眠与 USB 选择性挂起

实测 Windows 从睡眠唤醒后不会自动重新枚举 OTG HID，必须**物理重插 OTG** 才能恢复（v0.1 不做后台自动重枚举）。部署前关闭目标机自动睡眠与 USB 选择性挂起；运行中若 `device_status` 报 `usb_mounted=false`，立即停止 HID 操作。

睡眠或唤醒期间采集卡可能仍有画面，**不得以画面是否黑屏判断挂载状态**。

### 4. `usb_mounted=false` 时立即停止 HID 操作

物理重插后先 `device_status` + `screenshot`，再按受控恢复流程点一次解卡：

- 确认目标机身份、前台窗口、当前画面和这次点击的副作用；
- 选一个可接受该副作用的落点，显式调用一次 `mouse_click`；
- 点击后用截图和无按键的跨文本区域移动探针复核；
- 无法判断副作用就停下来交人工。

**不要重发原拖拽**（`USB_NOT_MOUNTED` 期间重发会造成不可预期动作），也不要指望 `release_all` 帮你解卡。

### 5. `release_all` 成功 ≠ 目标机已清键

`release_all` 只确认固件按当时挂载状态做了本地清理并/或发出了释放报告。已实测：按住左键拔插 OTG 后，Windows 会保留拖拽捕获。2026-12-07 用真实无线鼠标复测同场景，按住左键时拔出鼠标同样不会自动释放，判定为真实 HID 设备行为，**标记不修复（won't fix）**；受控恢复流程仍须遵守。

### 6. 中文不能输入

`type_text` 只接受可打印 ASCII（0x20–0x7E）；中文、全角符号、`\n`、`\t` 会被明确拒绝且**不发任何键**。需要换行请用 `key_press(["enter"])`；中文输入属 v0.2。

### 7. 小字请用紧凑 `region`

全屏默认 1920 q80 在 12px 文本上实测 17/20，**未达 18/20 验收线**；10px 在四种读取方式下都不达标（最好为 `region` 15/20）。需要精确读字、核对数字或点小控件时，用 `screenshot(region=...)` 框住目标并留足上下文拿原帧无损裁剪，按元数据里的 `output=` 核实服务端实际输出尺寸（必要时缩小框）并做二次确认；指针工具仍用全局 `0..1000` 坐标，额外调用会增加一次往返成本。

不同读取模型与客户端预处理各异，**没有某个固定的屏宽比例能保证免缩放**（`output=` 也仅反映服务端输出尺寸，不代表客户端/模型端不会二次缩放）。

2026-12-08 用 DeepSeek V4.1 Flash 复测：全屏 q80 420 在 holdout 为 12px 18/20、10px 12/20（严格），region 10px 17/20（内容字符口径）；4:4:4 与 YUYV 未测到可复现收益，详见 [yuyv-results.md](../tools/hwtest/yuyv-results.md)。

### 8. 清晰度结论依赖读图模型

第 8 阶段是控制机侧视觉模型（其预处理会把长边缩到约 1568px）实测的；换模型结果可能变化，正式验收须用目标模型跑同一套种子。

### 9. 采集格式是「请求」不是「保证」

服务端按 MJPG → 1920 → 1080 顺序请求，读回不符会降级并打 `WARNING`，`device_status.capture.detail` 里能看到 `fourcc_config` / `fourcc_readback`。清晰度结论只对 `screenshot` 元数据里实际的 `source=` 成立。

### 10. 一个串口只能被一个服务占用

第二个进程打开会报设备忙；服务已内建 POSIX A1 打开方式（开前 DTR/RTS 置高、关 HUPCL、TIOCEXCL），**不要自己裸开串口或在外部脚本里手写 `dtr=False; rts=False`**——实测会触发板子复位。

调试固件时先关闭 `pio device monitor` 等所有串口监视器。串口联调统一走 `device_status`，不要在外部脚本里另开串口。

### 11. 粘键兜底是尽力而为

服务在启动、退出、串口重连后以及键鼠操作失败时会补发 `release_all`；固件侧有软件看门狗（约束跨指令 `mouse_down`）与芯片 TWDT。但 TWDT 本体 5s 与「释放卡住升级 5s」仍是占位值，未经故障注入验证。

### 12. 别把占位值当规格

[hardware-test-log.md](./hardware-test-log.md) 中标注「本轮未测到 / 待确认」的项（TWDT 本体时限、倒灌电流等）不得在集成方案里写成已保证的行为。

---

## 受控恢复流程

适用于「HID 可能仍处于按下态」或「目标机可能保留拖拽捕获」的场景，尤其是按住鼠标键期间拔断过 OTG / UART。

1. **停止继续发 HID 指令。** 先 `device_status`，确认 `transport.usb_mounted` 与固件版本；若 `usb_mounted=false`，物理重插 OTG，等挂载恢复。
2. **取最新画面。** 调用 `screenshot`，确认目标机身份、前台窗口、当前画面和可能的副作用。
3. **选择可接受的落点。** 选一个即使发生一次点击也不会造成不可逆后果的位置；无法判断时停止，交人工处理。
4. **只点一次。** 显式调用一次 `mouse_click`，不要重发原拖拽，也不要循环点击。
5. **复核。** 再 `screenshot`，并用无按键的跨文本区域 `mouse_move` 探针确认没有选区继续延长或拖拽捕获。
6. **失败即停。** 如果仍无法判断或现象异常，停止操作，物理断开目标机或人工接管。

`release_all` 可以在流程前清理固件本地状态，但它的成功**不证明**目标机已释放；不要把 `release_all` 当作解卡手段。

---

## 小字读取工作流

1. 用 `screenshot(region=[x1,y1,x2,y2])` 框住目标文字/控件，四周留足上下文，避免裁掉半个字。
2. 看返回元数据里的 `output=宽×高`，确认服务端实际输出尺寸；如果仍然太大，缩小 region 再取一次。
3. 对关键数字、路径、错误码做二次确认（重新取一次或换一个区域交叉核对）。
4. 指针工具仍使用全局 `0..1000` 坐标；`region` 只影响截图，不改变坐标空间。
5. 不要把全屏 1920 q80 当作小字验收依据；10px 全屏在 v0.1 未达标，`region` 原帧裁剪才是稳定路径。

更多对照数据与实验口径见 [yuyv-method.md](../tools/hwtest/yuyv-method.md) 与 [yuyv-results.md](../tools/hwtest/yuyv-results.md)。

---

## 日志与排障

默认日志路径（不在仓库内，也不写 `stdout`）：

- Linux：`~/.local/state/ai-peripheral-mcp/logs/ai_peripheral_mcp.log`（`XDG_STATE_HOME` 为绝对路径时为 `$XDG_STATE_HOME/ai-peripheral-mcp/logs/...`）
- macOS：`~/Library/Application Support/ai-peripheral-mcp/logs/...`
- Windows：`%LOCALAPPDATA%\ai-peripheral-mcp\logs\...`

常见检查顺序：

1. `device_status`：`ready`、`capture.frame_width/height`、`transport.usb_mounted`、`transport.fw_version`。
2. `screenshot`：`source=` 是否与 `device_status` 的采集读回一致；`output=` 是否符合预期。
3. 日志：启动/退出是否有 `server_startup`、`release_all_best_effort`（`phase=startup/shutdown`）、`server_shutdown`。
4. 串口：是否被第二个进程占用；是否用了 `/dev/serial/by-id/...` 稳定名；权限组是否正确。
5. 采集：`v4l2-ctl --list-devices` 确认索引；`device_status.capture.detail` 看 `fourcc_config` / `fourcc_readback`。

---

## 相关文档

- [design-v0.1.md](./design-v0.1.md)：协议、错误码、坐标、看门狗、验收基线
- [hardware-test-log.md](./hardware-test-log.md)：0–8 阶段实测记录与回写对照表
- [testing.md](./testing.md)：测试分层、复现命令与 v0.1 验证摘要
- [roadmap.md](./roadmap.md)：v0.2 待办与非目标
