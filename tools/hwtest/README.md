# 硬件测试脚本

本目录只放**测试用**脚本，不是产品代码。它们用于 v0.1 的实机验证、缺陷复现与对照实验；产品逻辑在 `mcp_server/` 与 `firmware/`。

> **安全边界：** 这些脚本会真实移动鼠标、按键、拖拽，部分脚本直接打开串口、绕过 MCP 层。只在不含重要数据、可承受误操作的目标机上运行。运行前先读脚本头部说明。

---

## 环境

从仓库根目录运行，解释器使用 `mcp_server` 的虚拟环境：

```bash
cd mcp_server
uv sync --frozen
cd ..
```

脚本头部统一写作：

```bash
mcp_server/.venv/bin/python tools/hwtest/<script>.py ...
```

采集帧、截图、报告等输出建议放在 `/tmp/` 下；`tools/hwtest/frames/` 已被 `.gitignore` 排除，不要提交任何真机画面。

---

## 脚本清单

| 脚本 | 用途 | 是否产生 HID 动作 | 备注 |
| :--- | :--- | :--- | :--- |
| `fix_verify_capture.py` | 采集卡 V4L2 后端 / 分辨率 / FOURCC 协商的 6 步真机验收 | 否（仅服务启动/退出的 `release_all`） | 只读画面；用法见脚本头部 |
| `p6.py` | 第 6 阶段手动测试助手：看门狗、密集指令、单条指令墙钟 | 是 | 直接串口，不经过 MCP；支持 `holdwatch` / `storm` / `type` / `hotkey` 等子命令 |
| `p7_capture_session.py` | 第 7 阶段采集通路测试：一次会话内持续截图，取证拔 HDMI / 拔采集卡的时间线 | 否 | 输出到 `--outdir`；创建 `stop` 文件可优雅退出 |
| `rstpoll.py` | 第 6 阶段 RST 裸重枚举参考：连续 `ping` 取时间线 | 否 | 直接串口；默认 `/dev/ttyACM0`，用 `--port` 覆盖 |
| `stage8_pages_gen.py` | 生成第 8 阶段落点标定页与清晰度测试页 | 否 | 固定随机种子，可重复生成 HTML + ground truth |
| `stage8_driver.py` | 第 8 阶段测试驱动：一次服务会话内按步骤调用 MCP 工具并落盘 | 是（取决于 steps） | `calib` / `shot` / `run` 子命令；steps 可含点击 |
| `stage8_analyze.py` | 落点分析：在 region 原帧 PNG 中找红十字中心与光标尖端 | 否 | 输出每点误差（原生 1920×1080 像素） |
| `v7_acktimeout.py` | 第 5 阶段回执超时取证：制造「桥判超时、固件已动作」的场景 | 是 | 用真实服务与串口；观察是否重发 |
| `vtest.py` | 第 5 阶段第 3 子项 V1–V4 手动复测助手 | 是 | 直接串口；`ping` / `move` / `down` / `up` / `click` / `shot` / `diff` / `hold` |
| `yuyv_matrix_capture.py` | YUYV / MJPG 与全屏 JPEG 质量、色度采样对照实验采集 | 否 | 客户端白名单仅 `device_status` / `screenshot`，代码级拒绝 HID 工具 |
| `yuyv_matrix_analyze.py` | 上述实验的匿名盲测逐字评分与受控配对分析 | 否 | 读取转写 JSON 与盲测 key，输出统计结果 |

---

## 结果文档

- [yuyv-method.md](./yuyv-method.md)：YUYV / 4:4:4 对照实验的方法、盲测流程与口径。
- [yuyv-results.md](./yuyv-results.md)：2026-12-08 真机对照结果与限制。

逐阶段完整记录、判据与回写对照表在 [docs/hardware-test-log.md](../../docs/hardware-test-log.md)。

---

## 运行前检查

1. 目标机是可丢弃机器，且已关闭自动睡眠 / USB 选择性挂起。
2. 串口使用 `/dev/serial/by-id/...` 稳定名；同一串口没有第二个进程占用。
3. 采集卡索引与脚本参数一致（`v4l2-ctl --list-devices`）。
4. 清楚脚本是否会点击/拖拽/输入；会的话，先把目标机前台窗口切到安全位置。
5. 输出目录在 `/tmp/` 下，不要把真机截图或包含个人信息的画面提交到仓库。
