# 控制地图 Phase 2 独立设计评审

## 总评与结论

**APPROVE_WITH_CHANGES**。四工具资产闭环符合 Phase 1 的 P1 路线，但实现前必须明确同一份资产快照的校验与执行契约，并补齐分辨率、不可逆派发、急停和部分生效的守卫。

评审基准为主分支 `1c133cb`。提案行号引用当前未跟踪稿。用现有执行器、Mock 传输和内存帧复核了分辨率变化、移动后取消和慢状态探测，并用内存 FastMCP 工具复核了布尔类型转换。真机验收属于 Phase 2 实施工作。上游产品范围与恢复契约见 [design-control-map.md §4](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map.md:76)、[design-v0.1.md §4.1](/home/g/Projects/ai-peripheral-mcp-public/docs/design-v0.1.md:94)、[operations.md 88–99](/home/g/Projects/ai-peripheral-mcp-public/docs/operations.md:88)。

## 阻断级问题（P0）

### P0-1　锚点校验和编译必须使用同一份内存快照

- **【位置】** 提案 §5.4、§6.4、§7.4 第 2–3 步、§8.1–8.2。
- **【问题】** 执行流程先验哈希并放开 `maps_io_lock`，随后调用依赖磁盘读取的 Phase 1 校验器。保存预检同样要求校验器加载尚未落盘的 `capture_region` 锚点。
- **【证据】** `validate_sequence_steps` 对 `locate_and_click` 直接调用 `load_template`，`wait_for_condition` 和 `verify` 经 `parse_wait_spec` 走同一读取接口。现有加载器每次重新读取和解码文件。提案在加载与编译之间明确释放存储锁。[提案 335、437、537–540、607](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:531) · [sequence.py 440–454](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:440) · [sequence.py 965–976](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:965) · [vision.py 486–547](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:486)
- **【失败场景】** A 调用加载旧地图并校验锚点，B 覆写相同锚点 ID，A 的节点判定仍用旧图，边却按新图定位点击。新地图的 `dry_run` 若直接复用磁盘加载器，则缺文件或被迫写临时锚点。
- **【建议修改】** 给校验器一个只读模板加载接口，现有 `TemplateStore` 继续作为 Phase 1 默认实现。地图以受控方式一次读取每个锚点，由同一份字节计算哈希、解码和核对尺寸，再把内存索引交给节点判定与整条路径的所有编译调用。保存和预检共用候选快照，候选图在内存完成编码、限额和校验，正式保存才落盘。编译层对 `locate_and_click`、模板模式等待和嵌套 `verify` 映射 `anchor_id`，先拒绝原始 `template_id` 与未声明引用，再继承匹配参数。等待的 `region` 和 `search_region` 先归一化为同一覆盖项，因为 Phase 1 拒绝同时传两者。按测试屏障暂停在加载与编译之间，覆写同名锚点，断言整个旧调用使用同一快照。

### P0-2　入口尺寸探测无法兑现边内分辨率守卫

- **【位置】** 提案 §5.5、§7.4 第 4.2、4.6b–f 步。
- **【问题】** `expected_resolution` 只覆盖每次调用的入口和定位点击匹配帧。固定坐标、一般 HID、等待和步后验证有空档。终边重抓和边前基线也缺少明确的同帧尺寸守卫。
- **【证据】** 执行器在 1205–1230 探测入口，1220 附近返回 `RESOLUTION_MISMATCH`。固定坐标直接下发。定位点击在匹配之后才检查实际帧尺寸，`park_cursor` 可以更早发出；模板等待不带地图预期尺寸，差分分支只比较两张输入帧。用 Mock 把帧宽在 `sleep` 回调中由 40 改为 80，同一个边的固定坐标 `click` 仍发出，执行器返回成功。[提案 344–348、545–583](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:342) · [sequence.py 1205–1230](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1205) · [sequence.py 1299–1346](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1299) · [sequence.py 1408–1502](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1408) · [sequence.py 672–722](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:672) · [sequence.py 1598–1612](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1598)
- **【失败场景】** 边首帧符合地图尺寸，休眠时目标窗体随分辨率重新布局，随后固定坐标点到另一控件。模板 `verify` 在不同尺寸上仍可能命中，之后一条 HID 继续执行。
- **【建议修改】** 定义一个显式启用的地图帧守卫，覆盖 `map_get` 的检测、入口与起点、终边复检、动作前基线、步内等待及验证、边后等待和错误节点诊断。所有用于判定的帧先对尺寸再匹配。直接派发与复合动作的后续命令也要定义可观察的检查点，尺寸不符时停止之后的派发。入口用 `RESOLUTION_MISMATCH`，入口通过后统一用 `RESOLUTION_CHANGED`，包括第二条边的入口探测。把保障限定为“在检查点发现漂移后停止”，采样间隔内的变化需要实测边界。用第 2 边入口、休眠后固定坐标、`park_cursor` 前、模板缺席验证和节点轮询五个独立故障点验收。

### P0-3　不可逆门禁缺少版本绑定和派发时有效的状态证据

- **【位置】** 提案 §3.2、§6.5、§7.1、§7.3、§7.4 第 4.2–4.6 步。
- **【问题】** 路径的静态授权可在首条业务 HID 前完成。普通布尔注解允许框架把非布尔输入转成真值。当前条款还允许用旧帧或重叠节点作为实际派发依据，并用可覆写地图上的同名边 ID 表示此前确认的动作。§7.3 要求首边即终边时重新取帧，§7.4 的 `i > 0` 恰好跳过该情形。
- **【证据】** 指定起点的模式只验证一个节点，首帧无年龄检查。终边以边入口或上次验证帧为准，可接着执行任意白名单步骤。现有年龄检查只靠近 `locate_and_click` 的点击。真实 OpenCV 在 `retrieve()` 后写入 `captured_monotonic`，重复读取同一 `grab_seq` 可获得新时间戳；后台成功 `grab` 才增加序号。保存 API 允许替换同 ID 内容。用仓库现有 FastMCP 版本注册同样的布尔签名，实测 `allow_irreversible="yes"` 与 `verify_start_node=1` 到函数体后都是 `True`。[提案 473–483、489–503、522–559](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:473) · [提案 334–340](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:334) · [sequence.py 1545–1578](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1545) · [opencv_cap.py 625–645](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/capture/opencv_cap.py:625) · [opencv_cap.py 902–925](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/capture/opencv_cap.py:902)
- **【失败场景】** 上层确认旧版 `submit_order` 后，同地图 ID 被保存成另一动作，随后相同确认字段通过。另一个场景是详情页与覆盖其上的弹窗同时命中，指定详情页使其固定坐标动作点到弹窗按钮。终边先休眠再点也能让边入口帧在实际点击前失效。
- **【建议修改】** 把“零半执行”限定为静态拒绝时业务 HID 为零。整条路径编译、连通性、预算、标注门禁、终边约束和精确确认都在任何业务动作前完成。MCP 输入层使用严格布尔校验，测试字符串和数字都不能构成授权。显式边执行强制验证起点，观察命中多个节点时拒绝执行，终边用同一帧核对唯一来源节点和实际点击目标。首帧、边后验证和终边派发同时检查尺寸及新鲜度，使用真实 `grab` 时刻或等待操作开始后推进的 `(session_gen, grab_seq)`，匹配结束到派发前再校验时间预算及年龄。地图新鲜度上限由服务端限定，请求只能缩短该期限。首版可限制不可逆边为一条单击的 `locate_and_click`，将等待等准备动作放到前一条边，并使地图 ID 指向不可变内容。若保留覆写，`map_get` 返回内容修订值，执行不可逆边必须回传该值并与已加载快照核对。门禁信任作者对风险的标注，`allow_irreversible` 和边 ID 是同一调用方的两项声明，人工或策略授权由上层负责。终边实时复检失败时返回明确阶段并保留前缀副作用。`safe_prefix_edges` 只供调用方参考，每次另发的执行请求重新校验。

### P0-4　急停可漏掉已开始预检或刚取得执行锁的调用

- **【位置】** 提案 §7.4 第 1–4、4.6 步和 §9.1–9.2。
- **【问题】** `release_all` 只置位调用当下的活动事件。地图读盘、散列、解码、编译及等锁都在注册前，急停可以成功返回，旧请求随后继续。活动期内也有取帧后到派发前漏检的路径。
- **【证据】** `run_sequence` 当前也在拿到执行锁后才注册事件，`release_all` 在等待 HID 锁前读取一次事件。这是 Phase 1 已有窗口，Phase 2 增加了较长的资产预检区间。现有执行器在步首检查取消，随后可能抓取验证基线，接着直接下发固定坐标或动作；停泊移动同样在取帧后直接下发。原取消测试覆盖睡眠中的已注册序列。[提案 534–545、624–638](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:534) · [server.py 1050–1058](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:1050) · [server.py 1284–1316](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:1284) · [sequence.py 1232–1248](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1232) · [sequence.py 1408–1425](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1408) · [test_sequence_tools.py 405–438](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/tests/test_sequence_tools.py:405)
- **【失败场景】** 地图 A 在装载 PNG 时操作员急停，`release_all` 找不到事件并返回成功。A 完成预检后取得 HID 锁，照常开始输入。另一种情况是事件在取验证基线时已置位，但其后的坐标点击仍会发出。
- **【建议修改】** 给地图调用建立从预检开始可见的急停代次。`release_all` 在 `control_lock` 下推进代次并通知活动事件，地图在 IO/规划检查点复查，取得 HID 锁后在同一控制锁内核对代次并注册事件。逐条业务命令在最后一个阻塞点之后重查取消与截止时间，并定义何时算进入在途状态；已进入传输的命令由有界等待和释放收尾。保持叶锁内无阻塞 I/O。用屏障分别在地图装载、等锁、持锁注册前、取基线和边后轮询触发急停，断言取消后无后续业务帧。

### P0-5　部分生效必须按实际命令记录

- **【位置】** 提案 §7.4 第 4.6e–h 步、§10.1–10.3。
- **【问题】** “有完成边/步或进入后验即真”会误报纯观察边；反过来，首步发出子命令后失败，可能仍得到 `False`。终边复检失败也可能误落入恒为 `False` 的 `start_node_check`。
- **【证据】** 定位滚动先发 `move` 再查取消，停泊先发 `move` 再取帧、匹配，其后多条失败路径使用默认 `False`。用 Mock 在首步 `scroll(x,y)` 的移动命令触发取消，观察到命令为 `ping, move`，结果为 `cancelled`、`completed_steps=0`、`may_have_taken_effect=False`。提案例子把无失败步骤的边后失败标为 `failed_step_may_have_taken_effect=true`，伪代码在后验失败前也漏加该边已成功步骤。[提案 572–588](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:572) · [提案 664–733](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:664) · [sequence.py 1121–1157](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1121) · [sequence.py 1326–1359](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1326) · [sequence.py 1411–1519](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1411)
- **【失败场景】** 光标停车已触发悬停或移动了残留拖拽，模板随后未找到，调用方读到 `False` 可能误以为可以直接重跑。纯 `sleep` 加节点等待超时则会错误报告目标可能已被操作。
- **【建议修改】** 在通用派发点记录本步和本次地图是否有成功发送或传输无法确认的业务命令，覆盖停泊、定位滚动及文本分片。纯观察、`ping`、释放清理和已确认写前拒绝有独立语义。结束时聚合命令事实；复用执行器已经记录的释放结果，保留 Phase 1 无原命令重发和有限释放补偿。定义下标从 0 起，`failed_edge_index` 为路径下标，`failed_step_index` 为边内下标，边前/边后失败时步骤下标和步骤生效标志为 `null`。`completed_steps` 含后验失败边里所有已完成的动作步骤，`completed_edges` 只计通过节点校验的边。用同一组规则覆盖入口拒绝、仅观察超时、停泊后失败、部分输入、分辨率变化及取消。

## 应修问题（P1）

### P1-1　共用截止时间成立，端到端硬时限和逐边探测仍需定契约

- **【位置】** 提案 §5.5、§7.2、§7.4、§8.1–8.2。
- **【问题】** `execute_sequence` 可在调用者持有 `hid_exec_lock` 时直接调用。它未获取该锁，Phase 1 已采用此方式，释放回调也直接走传输层。传入同一 `started_monotonic` 和总时长确实共享截止时间，边结果的 `elapsed_ms` 因此是从整个请求起算。真正的问题是外层等锁、磁盘读取、状态探测、抓帧、OpenCV 匹配和清理各有阻塞边界。
- **【证据】** 提案 4.1、4.5 及执行器的每条 HID 边可重复探测挂载，每边 `expected_resolution` 又额外读一次帧。串口 `status()` 发真实 `ping`，默认超时和有限重连释放独立于地图预算，OpenCV `retrieve()` 也在自己的 I/O 锁内执行。用 Mock 虚拟时钟在 `ping` 中推进 1 秒，100 ms 序列返回 `SEQUENCE_TIMEOUT`，记录耗时 1000 ms，无点击。诊断截图在 Phase 1 退出 HID 锁后重新抓取。[提案 515–520、543–571](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:515) · [server.py 1291–1321](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:1291) · [sequence.py 1102–1117、1185–1230](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1185) · [serial_tx.py 331–350](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/transport/serial_tx.py:331) · [serial_tx.py 700–730](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/transport/serial_tx.py:700) · [opencv_cap.py 802–822、877–888](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/capture/opencv_cap.py:877)
- **【失败场景】** 5 边路径可在同一 HID 锁内反复 ping 并取帧，预算已尽才从阻塞调用返回；最后一个视觉判断也可能在截止后报告成功。
- **【建议修改】** 用同一绝对截止时间限制排队和可设超时的操作，给锁、状态探测、取帧与视觉处理明确预算与调用后检查。复用符合守卫的入口/边后帧，避免重复解码；挂载探测放在静态授权和起点通过之后，按明确检查点执行，剔除重复探测。文档区分“截止后停止新派发”与“工具调用返回耗时”，单独定义在途 I/O、清理和诊断的边界。描述逐边预算时，步数、HID 和字符是预检静态上限，等待和动作总时长是共享运行期上限。诊断优先编码判定时的最后一帧，另取现场截图时分别标注元数据。

### P1-2　文本槽和跨边预算缺少可实现的合并规则

- **【位置】** 提案 §4.2、§6.4–6.5、§7.2、§8.2。
- **【问题】** 保存阶段没有实参，`text_param` 无法直接进入序列校验器。参数扁平传入，却由边各自声明，缺省值、重名、未知和未使用参数均缺少确定规则。
- **【证据】** 现有 `type` 只收 `text`，严格非空可打印 ASCII，每 128 字符一帧。预算在校验过程中累计并丢弃，带坐标滚动 2 条命令、带停泊的定位点击 2 条。每条边分别通过不能证明全路径在限额内。[提案 134–142、437、515–520、615–618](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:134) · [sequence.py 119–142](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:119) · [sequence.py 908–946](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:908) · [sequence.py 1012–1061](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/sequence.py:1012) · [protocol.py 286–316](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/protocol.py:286)
- **【失败场景】** 两条边都使用 `code`，一条最多 16 字符，另一条最多 64 字符；单一实参无法表达两个业务值，调用方也无法预测选用的限制。用 1 字符占位做保存校验，还可能放过任何取到最大长度就超配额的单边。
- **【建议修改】** 首版只支持必填非空 ASCII 文本槽。限定参数名，引用必须有声明；同一路径同名参数明确共享同一值，声明不一致或传入未使用键则拒绝。保存阶段用长度等于 `max_len` 的安全 ASCII 占位逐次展开，每次出现都计字符和分片，并校验各边最坏值。运行时先绑定所有实参，再跨边合计实际展开的步数、命令数和字符数，全部通过后才执行。每次重复边和重复参数引用都计入预算。预算统计由现有校验器和地图使用同一份逻辑，避免复制规则；如保留可选参数，先明确缺参时的行为，避免隐式删步。

### P1-3　补齐 Schema v1、PNG 合同及模板来源证明

- **【位置】** 提案 §4.2–4.3、§5.1–5.5、§6.3–6.4、§7.1。
- **【问题】** 地图允许的某些 ID 与 `TemplateStore` 不兼容；节点和步骤的实际搜索区域缺少静态适配校验。全局模板读取只有裁剪图宽高，现方案无法验证它来自地图标注的原始分辨率。
- **【证据】** `TemplateStore` 支持受控的多段 ID，且明确拒绝末尾 `.png`（大小写不敏感），而地图单段正则允许 `button.png`。加载器按图像内容解码，未显式要求 PNG。已保存模板的原帧宽高出现在 `SavedTemplateInfo` 和工具响应中，`LoadedTemplate` 只有裁剪尺寸。匹配器收到模板大于实际 ROI 会抛异常；阈值是有限数 `(0,1]`，歧义边距是有限数 `[0,1]`。提案 §5.4 已明确 `sha256` 是 PNG 文件字节的哈希，并要求解码尺寸等于 `size_px`。[提案 125–141、318–351](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:318) · [vision.py 85–107](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:85) · [vision.py 165–199](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:165) · [vision.py 299–330](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:299) · [vision.py 439–447、510–547](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:510) · [server.py 1093–1119](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:1093)
- **【失败场景】** 地图各边分别依赖来自不同页面的锚点，作者把一个尺寸很小的 720p 裁剪模板导入 1080p 地图。整体分辨率检查通过，但模板失配；如果用作 `none_of`，还可能让排除条件意外通过。另一个反例是有效模板经节点覆写后大于 ROI，首次执行才报参数错。
- **【建议修改】** 文档附一份可执行的 v1 字段与默认值定义，明确各层必填、类型、未知字段、重复 JSON 键、非有限数、空图和输出时的时间字段。核对目录与 JSON `map_id` 一致。用 `anchor_id` 比较 `all_of` / `none_of`，拒绝各列表内重复以及两边交集；`none_of` 只接受在正确尺寸的有效帧上得到的明确缺席。对每处生效 ROI 用 `region_to_pixel_box` 按地图尺寸换算，再比较实际模板尺寸；明确等待参数范围，避免静默接受无法完成的 `settle_delay_ms`。单段锚点 ID 拒绝 `.png` 后缀，磁盘图像确认实际为 PNG。为新模板记录与同一 PNG 快照绑定的原始帧宽高（例如采集时写入 PNG 元数据），仅在来源可核对且相等时导入；旧模板仍可供 Phase 1 使用，地图导入要求重新采样。若保留 `existing`，只在覆写、旧锚点确实存在且分辨率相同的情况下复用，拒绝提交文件路径、伪造哈希或冲突来源。多页面锚点依次实测，`map_save` 可返回当前页面锚点的预览匹配结果；全地图的像素尺寸和静态校验可一次完成。未知 schema 版本只读报明确信息，有第二个版本时再提供迁移。[protocol.py 198–251](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/protocol.py:198)

### P1-4　存储锁、回滚和零写入契约的边界要落到实现

- **【位置】** 提案 §5.2–5.4、§6.2–6.4、§9.1、§9.4。
- **【问题】** 进程内锁能阻止同实例的脏读。默认用户目录可以被两个 stdio 进程共享，串口独占管不到 Mock 或不同设备会话。覆写的两次重命名有可见空窗，且启动清理可删除别的进程正在写的 staging。提案已承认崩溃空窗，还缺少运行期回滚失败、目录持久化和残留处理口径。
- **【证据】** 提案使用进程内 `maps_io_lock`，定义先迁出正式目录，再把 staging 移入，启动时按前缀清理。现有 `TemplateStore` 先解析根路径再保存，之后检查已解析路径的符号链接，无法识别原先就是链接的根，检查与打开也分离。现有操作日志中间件对工具调用持续落盘。[提案 303–340](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:303) · [提案 624–656](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:624) · [vision.py 429–484](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:429) · [server.py 349–365、484–499](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:484) · [operations.md 72–76](/home/g/Projects/ai-peripheral-mcp-public/docs/operations.md:72)
- **【失败场景】** B 启动读取共享根，清掉 A 的活跃 staging。A 在移动旧图后遇到目标被并发创建或文件句柄限制，第二次移动及回滚失败，已验收地图在正常列表消失。Windows 控制机还可能把 `Foo` / `foo` 视为同一路径，或拒绝保留名与尾随点形态。
- **【建议修改】** 首版优先仅创建新 ID，在共享根下保证原子无覆盖发布，或落实由所有写入者遵守的跨进程锁；关闭按前缀盲扫清理。若保留覆写，发布完整不可变版本并原子切换指针，或为两次目录移动提供明确的锁、恢复与失败返回。分别测每次 rename/replace 失败、两进程并发、进程退出后恢复。POSIX 若承诺掉电持久性，写数据后同步相关目录与父目录；Windows 先明确控制机支持范围，再使用该平台故障测试确认文件占用和重命名行为。以未解析路径先检查根、地图、锚点目录和最终文件，要求常规文件，明确路径别名策略和本机写入者的信任边界。若要防并发外部替换，使用目录句柄相对打开、拒绝跟随链接等平台能力。单段地图 ID 和多段模板源分别沿用各自校验，地图根限定为用户受控目录。读时执行 JSON、单图和聚合上限，加入解码后像素总量上限；64 张图的单张像素上限允许约 380 MiB BGR 常驻。将 `dry_run` 的承诺写为“零地图资产写入，连根目录、staging 和临时文件都不创建”，常规日志照常记录；预检在内存执行同一 PNG 编码与总字节检查，确保正式保存的大小验证一致。

### P1-5　日志脱敏覆盖异常、结构化结果及兼容入口

- **【位置】** 提案 §5.2、§8.2、§9.3、§11.1、§12。
- **【问题】** 只遮盖 `params` 和压缩 `map_get` 成功结果，仍会遗漏框架校验异常、结果内的自由文本和 TextContent 回退。配置字段追加兼容旧位置参数，工具注册仍须改既有工具数断言；显式 `PERIPHERAL_MAPS_DIR=maps` 的约定也需要专门实现。
- **【证据】** 日志在框架工具调用前取原始参数，异常路径直接记 `str(exc)`，结果摘要默认返回完整结构化数据或块文本，且当前函数不接收工具名。ASCII 校验异常含非法字符原文。现有模板目录按值判断是否为哨兵，显式值等于默认值无法区分；日志路径的 CLI 单独处理了这种情形。已有列表与 `TOOL_NAMES` 对比测试，另有 13 工具的硬编码断言。[提案 303–305、642–651、771–773](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:642) · [server.py 368–499](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:368) · [protocol.py 308–316](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/protocol.py:308) · [config.py 189–223、466–498](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/config.py:189) · [server.py 585–590、1529–1537](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/server.py:1529) · [test_server_tools_and_lifecycle.py 103–110](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/tests/test_server_tools_and_lifecycle.py:103) · [test_skeleton.py 17–21](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/tests/test_skeleton.py:17)
- **【失败场景】** 地图表单文本在参数摘要中被遮盖，校验却把敏感输入的一部分写进异常。嵌套错误或非结构化结果也可能二次进入日志。只增加工具注册就会使冒烟测试失败。
- **【建议修改】** 地图工具以工具名选择日志字段白名单，输入、结果和异常分别只记已验证标识符、长度/计数、状态、阶段和错误码；对损坏或类型不符的输入同样用固定摘要。日志测试覆盖成功、非法字符、错类型、结构化失败及图片附带的失败结果，核对日志和服务端错误输出。明确地图 JSON 与 `map_get` 本身会公开保存的字面量，运行实参只用于本次输入。末位追加配置，显式相对路径等于哨兵需要保留来源信息或者统一明文定义其规则。更新工具数量断言并锁住原有 13 个工具的发现顺序与输入契约。地图目录不可用时让地图工具给出明确错误，核心服务启动保持可用。

### P1-6　边后“新帧”与验收样例需要可重复的因果基线

- **【位置】** 提案 §6.3、§7.4 第 4.6c–g 步、§11.1–11.2。
- **【问题】** 用整条边之前的 `grab_seq` 作唯一门槛，允许最后一次动作之前已取得的帧被当作该边结果。提案的真机 V2 说两条边，却只展示一个边 ID 和一次状态转移；V3 的 `submit_count=0` 只证明未提交，无法证明此前无业务 HID。
- **【证据】** 轮询传的是 `pre_edge_frame`；新序号可以在多步边中途产生。Phase 1 测试桩每次读取默认重打时间戳，几个旧测试只比较序号或注入断流。已有生命周期测试明确观察到启动/关停的 `release_all`；Mock `status()` 也会记录 `ping`。[提案 560–588、744–761](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:560) · [test_sequence_tools.py 68–81、136–214](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/tests/test_sequence_tools.py:136) · [test_mock_e2e.py 669–681](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/tests/test_mock_e2e.py:669) · [mock_tx.py 582–595](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/transport/mock_tx.py:582)
- **【失败场景】** 自环边或 UI 中途短暂出现目标标志，最终动作又改变状态，旧帧仍可使边后验证成功。负向真机用例也可能已经填写表单却因没有提交而被判通过。
- **【建议修改】** 在边结束后以最后一条业务命令完成时刻和相应采集序号建立边后基线。观察边以全部步骤结束为界。要求同一采集会话的序号推进、最小 settle 和匹配时年龄合格；重启或断流单独报错，错误节点诊断用同一张合格的判定帧。定义 `map_get(check_integrity=False, detect_current_node=True)` 仍校验所用锚点，检测报告只对返回帧有效。Mock 桩支持明确注入采集时间、序号、断流和调用顺序，门禁断言比较该调用区间的业务命令增量（与 `ping`、生命周期释放分开）。真机先在仓库内提供可重复的静态页或生成方式，列实际两条边和独立的源/中间/目标节点，记录输入、点击、提交计数与目标机按键观察。V3 同查负向前缀输入/点击计数；V4 漂移用例明确把锚点移出 ROI 或更改分辨率；V5 区分无后续派发、固件释放和实际清键。500 ms、3.5 s 等阈值注明硬件、地图规模、热/冷起点与计时边界，作为待测目标。CI 负责确定性契约，真机验证 UVC、应用状态和真实 HID。[testing.md 7–15、97–109、159–167](/home/g/Projects/ai-peripheral-mcp-public/docs/testing.md:97) · [hardware-test-log.md 426–439](/home/g/Projects/ai-peripheral-mcp-public/docs/hardware-test-log.md:426)

## 建议与疑问（P2）

- **路径策略。** 提案只在等长最短路线中偏好可逆。同一起点可经一条不可逆边直达目标，也可经两条可逆边到达。默认请求会选直达再被拦。含非终不可逆边的最短路、同层遍历先标记 visited、或选中路径缺参数也可能遮住其他可执行路线。若后续支持自动规划，先限定可用边与静态门禁，默认在该图寻找最短可逆路，允许更长的可逆路线；在合法等长路线中按边 ID 元组定序。不可逆始终使用显式边路径。起点已等于目标可返回零步，但仍需要通过新鲜度与起点校验。互斥按字段提供性校验，`edges=[]` 一律非法。[提案 474–478、505–519](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:505)
- **规模依据疑问。** 一帧最坏可触发 64×16 次锚点匹配，且有覆写 ROI；共享截止时间无法中断单个 OpenCV 匹配。保留资源上限，对相同的锚点与匹配参数在同帧复用结果。若发布全节点扫描能力，需要在目标控制机上记录 1080p 小图与最大允许图的匹配次数、峰值内存、耗时，以及同时运行时对急停的影响。当前证据只覆盖 Phase 1 的单模板匹配，无法判断 64/128 的规模和延迟承诺是否共存。[提案 129–132、489–503](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:489) · [vision.py 309–365](/home/g/Projects/ai-peripheral-mcp-public/mcp_server/src/ai_peripheral_mcp/vision.py:309)
- **列表与兼容口径。** `map_list.valid` 当前只基于轻量检查，建议字段注明检查级别，完整性结论由 `map_get` 给出。采用稳定排序，并为可扫描地图数量和返回大小设限。禁止在 `map_list` 和 `map_get` 读取失败中泄出绝对存储路径。Windows 控制机仍待验证，Windows 目标机验收不能替代主机文件系统测试。[提案 363–412](/home/g/Projects/ai-peripheral-mcp-public/docs/design-control-map-phase2-proposal.md:363) · [testing.md 141–153](/home/g/Projects/ai-peripheral-mcp-public/docs/testing.md:141)

## 三个待拍板问题

| 问题 | 独立推荐 | 理由 |
| --- | --- | --- |
| `target_node` | 首版只接受显式 `edges`，工具签名暂不暴露 `target_node`。 | 调用方可从 `map_get` 预览路线并传精确边 ID。自动选路可以等可逆策略与性能数据稳定后再加。 |
| `text_param` | 保留仅在 `type` 使用的必填非空 ASCII 槽，延后可选槽、默认值和边级命名空间。 | 地图可复用于业务输入，并把文本和相邻步骤放在同一个锁保护与验证边界内。以 `max_len` 进行保存预检，执行前合计真实实参。 |
| `map_delete` | 首版维持四工具，废弃资产由操作者在控制机归档。 | 删除涉及误操作、运行中引用与回收契约，资产可复用和按需执行都可独立交付。 |

## 建议的最小 Phase 2 范围

1. 保留四工具、v1 格式、按地图分离的锚点快照、绑定采集尺寸和确定的 `all_of` / `none_of` 节点判定。以一次保存的新地图 ID 作为不可变版本，用带原始分辨率记录的模板跨页面建图，支持当次同一帧的 `capture_region` 补采。首版覆写与 `existing` 可延后，以新 ID 实现重锚定并避开双重命名和确认版本错配。
2. 只执行显式连通边列表，强制验证起点及每边到达状态，共用一把 HID 执行锁、一个取消范围和一个运行截止时间。不可逆边限制为经精确确认的最后一次定位单击。`map_get` 返回结构与完整性；需要预览时可保留只读单帧节点检测，执行仍独立复核实时状态。
3. 资源上限用于防止超量工作，首个验收地图只需一条两边可逆路径与一条独立授权的终边。自动寻路、跨分辨率迁移、完整覆写、可选参数和自动恢复都可随后迭代。三份 PR 可以保留为评审安排，但资产层先确定内存快照与编译接口，执行层先通过五项 P0 的 Mock 故障用例，再接 MCP 与真机验收。
