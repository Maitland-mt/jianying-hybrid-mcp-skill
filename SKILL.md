---
name: capcut-dual-engine-editor
display_name: 剪映双引擎剪辑助手
display_name_en: JianYing Dual-Engine Editor
version: 0.3.2
metadata:
  version: "0.3.2"
category: design-media
description: 面向 Windows 剪映专业版（Jianying Pro 11.9.1+，实测基线 12.1.0.15067）的合规双引擎剪映剪辑技能（MCP + 本地明文草稿）。支持口播粗剪、纯风景片、自动字幕、B-roll 叠轨、光流抖动与曝光检出、竖拍 rotation 矫正、采访响度均衡与 safe_gain_db 防削波；采用「本地 0 积分大脑 + 引擎 1 明文草稿首剪 + 引擎 2 @capcut/jianying-mcp@0.8.118 一行精修与 0 积分导出 + 4 道护栏」架构。
allowed-tools: Bash,Read,Write,Edit,Glob,Grep
---

# 剪映双引擎剪辑助手（v0.3.2）

> **使用前提**：**必须整仓拷贝**本仓库，所有命令均在 `SKILL.md` 所在目录（安装根目录）执行。
> **MCP 安全红线**：**严禁注册进宿主 MCP 配置，只能通过 `scripts/mcp_adapter/` 调用。**
> **强停顿红线**：除非用户首轮显式说“直接出稿/跳过确认”，展示任何确认卡后**必须立即结束本轮回复、停止一切工具调用**，严禁同轮调 `cli.py build`。**确认卡前严禁提前跑 `validate` 或多轮重绘切点自检图**；收到 `cli.py validate` 的 `STOP_IF_UNCONFIRMED` 时，若尚未确认须立即停步、严禁顺手追加响度或重渲染自检循环，若已明确确认且 validate 为 0 错误则直接进入 `cli.py build`、严禁重复要求确认。
> **前台极简化**：确认卡**严禁暴露** `clipping_warning`、`safe_gain_db`、B-roll 秒数档、轨道号或重录筛选规则等底层技术细节；仅在实际触发防削波降增益时，在最终交付提醒用 1 句大白话告知。
> **目标（模型主剪）**：依据用户简报与本地证据完成主选、入出点、顺序与构图，交付可顺看、保留原片拖动余量的首剪草稿。

---

## 一、开工体检与版本绊线
1. 开工前先执行 `python scripts/env_check.py --json`；若退出码为 `0` 且无本次所需可选依赖的 `WARN`，直接跳过 `skills/ENV_SETUP.md`（视觉光流选片需 `opencv`/`numpy`；授权走引擎 2 一行 CLI 精修前须确认 `package_lock` 与 `bridge` 均非 `WARN`/`ERROR`）；仅当缺失或报错时，按 `fix_guide` 读取 [`skills/ENV_SETUP.md`](skills/ENV_SETUP.md) 补齐并重跑体检。
2. **必做前置步（与 env_check.py 同级，严禁因顶层 SKILL.md 已加载而跳过）**：必须读取 [`skills/EDITING_RULES.md`](skills/EDITING_RULES.md) ＋ 按路由单读 1 份 `skills/presets/*.md`（默认 `short_news.md`），再进入选片与写计划。
3. **版本升级绊线**：实测基线为剪映 **`12.1.0.15067`**。偏离基线时先跑 `python tests/smoke_test.py` 做**代码逻辑自检（模拟数据）**，再用 1 条真实素材建稿进剪映肉眼复核。

---

## 二、只读勘察先行与确认状态机
**严禁看画面反推议程顺序，严禁开工盲问六项简报。** 拿到素材后先秒跑 `env_check.py` + `media.py probe-dir`（自动初始化 100% 骨架版 `clip_manifest.json` 并提取容器机型元数据 `camera_device_class`；大素材池 `>8` 条再跑 `overview` 快筛补全，0 积分只读）：
- **首轮信息不全** → 展示【开工卡】并立即停步；
- **首轮信息齐备** → 按形态硬分流跑只读分析（**纯文字通稿 / 纯静音画面严禁运行 `asr.py` 与 `loudness.py`**）后，直接发出一张唯一**【综合确认卡】**（上半区：口播/文案骨架、核心主题/主角、受访者顺序与选句；下半区：开场/画面搭配、片尾收尾与备选概况）并立即停步；用户一句话可同时修改口播和画面，默认回复“确认”直接生成完整剪映草稿；
- **轻量化可选口令**：“改完先再给我看一眼” / “先只建口播草稿（独立建画面稿可能消耗积分）”；收到明确确认且 validate 为 0 错误直接进入 `cli.py build`，严禁重复要求确认。
- **受访者称呼规则**：已有姓名直接用；未知时按“衣着特征+称呼”标注（如「黄色上衣阿姨（村民）」），综合确认卡统一沿用。
> **v0.3.2 标准工序**：全池建账（`media.py probe-dir` 自动初始化 100% 骨架版 `clip_manifest.json` ＋ 全量 `motion.py scan-dir` 增量缓存、默认 `--workers 2` 与 `--file-timeout-sec` 单文件超时保护）→ 写初稿 → `cli.py snap`（含 `--asr-report` / `--motion-report` / `--fill-backup` 输出新文件并自动写入独立 `backup_pool` 轨）→ 含采访跑 `loudness.py --plan` → 独立 `cli.py validate`（含空窗/闪脸非阻塞轻提醒）→ 独立 `cli.py build`。**严禁将 `cli.py validate` 与 `cli.py build` 串成同一条复合命令**（必须分步独立执行，读完 `validate` 告警再决定是否修边或建稿）。

### 两张极简确认卡正文

```text
请简要描述需要剪辑的视频内容（可顺带备注拍摄机位/场次记忆）

【开工卡】（回复"按默认"或直接改编号）
1. 题材预设与时长：默认 short_news（30–60s，可至 90s）｜可选 scenic（纯风景）/ default
2. 探测形态：共 X 条素材（含 Y 条人声采访 / 或无口播）→ 拟走[采访+画面] / [纯文字通稿] / [纯画面]
3. 开场与备选：默认活动主题画面开场（风景片默认大景开场）｜备选布局[默认开，可回"不要备选"]
4. 草稿保存位置：默认剪映草稿目录（如改过路径请直接贴出）

【综合确认卡：一次确认口播与画面】（回复"确认"立即生成完整剪映草稿，或一句话直接写口播/画面改动）
0. 核心主题/主角与开场顺序：<明确主角/主题，并亮明开场画面与段落推进顺序，如 亮相大景 → 动态行驶 → 露营生活>
1. 时长与顺序：预计约 XX 秒｜黄色上衣阿姨（村民）讲完 → 红色外套先生（游客）讲完（纯文案则列段落顺序）
2. 预计使用段落：
   [黄色上衣阿姨（村民），约 XX 秒]
   ① ……（Xs）  ② ……（Xs）
   （说明：总长 ≤90s 列逐句原话+秒数；>90s 长采访分段列摘要；不打印规则括号与重录行）
3. 开场与画面搭配：默认活动主题画面开场 ＋ 片尾留无字幕收尾（可回"开场直接露脸"或"不要片尾"）｜第 1 段配…… → 第 2 段配……
4. 备选素材：默认保留（同镜头备胎隐藏叠在上方 ＋ 其他备用排在片尾右侧）｜可回"不要备选"
5. 可选口令：默认回复“确认”一次出完整稿｜[改完先再给我看一眼] / [先只建口播草稿（独立建画面稿可能消耗积分）]
```

---

## 三、通用规范与预设路由（按需单读 1 份）
跨题材基本功、4 步选片漏斗、听觉节奏与备选布局见 [`skills/EDITING_RULES.md`](skills/EDITING_RULES.md)。每次只读取 **1 份**对应预设：

| 预设 / 槽位 | 路径 / 状态 | 适用范围 |
|---|---|---|
| `short_news`（默认） | [`skills/presets/short_news.md`](skills/presets/short_news.md) | 正式媒体短新闻 / 采访 + 画面 / 纯文字通稿配画面 |
| `scenic` | [`skills/presets/scenic.md`](skills/presets/scenic.md) | 纯风景片 / 花海空镜 / 航拍 + 地面分块混剪 |
| `default`（兜底） | [`skills/presets/default.md`](skills/presets/default.md) | 非短新闻/非风景通用短视频 |
| 活动快剪 | 预留槽位（待建） | 商业活动快剪（与正式短新闻分家） |
| 长访谈 | 预留槽位（待建） | 长采访 A+B-roll |
| Vlog | 预留槽位（待建） | 预留 |
| 探店打卡 | 预留槽位（待建） | 预留 |

---

## 四、双引擎分工与命令速查
| 层级 | 模块 | 积分 | 职责 |
|---|---|---|---|
| **本地大脑** | `scripts/brain/` | 0 | `ffprobe/ffmpeg` 探测、接触表/帧条、纯 CPU 光流扫抖动/曝光、离线 ASR 谷底吸附、响度 dB、人脸构图 |
| **引擎 1** | `scripts/plain_draft/` | 0 | 新建首剪草稿：不限素材数、众数帧率、动态铺满、轨/片段闭眼隐藏、`export_range`、dB 与静音、单轨字幕 |
| **引擎 2** | `scripts/mcp_adapter/` | 0～38 | 官方 MCP 精修与导出：零历史单轮批量调光（约 24 分）、明文 `handoff_map.json` 定位 `edit` 局部换镜/删改/顶部 `10%–20%` 避脸花字标题与 `append-broll`（`≤10` 条路线 1，`>10` 条拦截引导 0 积分路线 3）、0 积分静默导出（防抖因剪映 `12.1+` Agent `-100147` 平台限制维持拦截，提示剪映内手动开启） |

### 1. 本地大脑（`scripts/brain/`）
```powershell
python scripts/brain/media.py probe "<素材路径>" --out media_info.json
python scripts/brain/media.py probe-dir "<素材目录>" --out media_dir.json --output-index media_index.json   # 自动初始化 100% 骨架 clip_manifest.json
python scripts/brain/media.py overview "<素材目录>" "<总览输出目录>"   # >8 条快筛后落 clip_manifest.json，禁自写抽图脚本
python scripts/brain/motion.py scan-dir "<素材目录>" --skip-long-sec 180 --exclude "<采访原片>" --out motion_report.json   # 全量扫描，同项目增量缓存复用、默认 --workers 2 与 --file-timeout-sec 单文件超时保护；新项目建独立 scratch，禁逐条循环
python scripts/brain/loudness.py --plan edit_plan.json --target-lufs -14.5 --out loudness.json   # 方案A分段测算；单条整片仍可用 <素材> --interview
python scripts/brain/media.py sheet "<素材路径>" sheet.jpg --count 6 --columns 3; python scripts/brain/media.py strip "<素材路径>" strip.jpg --count 8
python scripts/brain/select.py "<素材目录或单文件>" --output select_report.json   # 运动加 --trait is_action
python scripts/brain/asr.py "<采访素材路径>" --model base --snap-silence --json   # 默认输出 stdout；可选 --out <path> 写 JSON、--out-dir <dir> 批量落盘；short_news 采访或粤语/方言直接 --model small --initial-prompt "<3–8个专有词>"，严禁试跑实测不可用的 --language yue
python scripts/brain/frame.py --media-index media_index.json --shots shots.json --canvas 1080x1920 --out framing.json
```

> **按形态硬分流**：纯文字通稿/纯静音**严禁跑 `asr.py`/`loudness.py`**；ASR 方案 1：`short_news` 采访与用户指明粤语/方言直接 `--model small --out-dir <dir> --initial-prompt "<3–8个专有词>"`，其他场景默认 `--model base`，若第 1 条出现明显方言或听译错乱立即早停切 `small`（不跑完全池再返工），**严禁试跑 `--language yue`**；大素材池（`>8` 条）先看 `overview` + `motion_report` 初筛，**严禁盲抽几十张全池单条接触表或凭记忆猜未生成的图片编号**，将单条抽图额度集中投给核心仪式候选、疑似标牌镜头与入围片；**含视频画面模式（含 `default.md`/`scenic.md`）均须新建独立 `scratch` 跑全量 `motion.py scan-dir`（增量缓存、默认 `--workers 2` 与 `--file-timeout-sec` 超时保护）并在 `validate`/`build` 传 `--motion-report`**，禁仅凭 `overview` 盲填起止点。A-roll 工序：定刀口→`cli.py snap` 修边/灌备选（`--fill-backup` 自动写入独立 `backup_pool` 轨）→`loudness.py --plan` 分段测算→回填 `safe_gain_db`→`validate`/`build` 传双报告。`frame.py` 仅特写/偏边/遮挡启用。Windows Bash 传正斜杠路径或目录（反斜杠易触发 UNC 通配符报错）。

### 2. 引擎 1：0 积分明文建稿（`scripts/plain_draft/`）
```powershell
python scripts/plain_draft/cli.py schema   # 写 edit_plan.json 前先跑，核对字段白名单（严禁翻阅 plan.py/snap.py 源码）
python scripts/plain_draft/cli.py validate edit_plan.json --motion-report motion_report.json --loudness-report loudness.json --json   # 激活非阻塞防呆（含空窗/闪脸轻提醒）；通过后停步等确认
python scripts/plain_draft/cli.py build edit_plan.json --motion-report motion_report.json --loudness-report loudness.json     # 默认草稿目录（支持 --draft-root），自动落盘明文 handoff_map.json
python scripts/plain_draft/cli.py snap edit_plan.json --out edit_plan_snapped.json --asr-report asr.json --motion-report motion_report.json --fill-backup --json   # 输出新文件，绝不覆盖原初稿
python scripts/plain_draft/cli.py register "<草稿目录路径>" --json  # 仅彻底退出剪映+托盘且经用户明确同意后显式执行
python scripts/plain_draft/cli.py inspect "<草稿目录路径>"           # 只读头字节 { 与 Timelines/，绝不解密
```

> **建稿纪律**：**禁止 Agent 自行加 `--no-verify`**；非默认 `--draft-root` 须先获确认。`cli.py validate` 与 `cli.py build` 严禁串成同一条复合命令（必须分步独立执行）。`validate` 在确认卡前严禁提前执行；回执含 `STOP_IF_UNCONFIRMED` 时尚未确认须立即停步、严禁顺手追加响度或重渲染自检循环，已确认且 0 错误则直进 `cli.py build`。`cli.py build` 严禁自动触碰 `root_meta_info.json`，绝不未经同意自动调用 `cli.py register`。

```json
{
  "schema_version": "1.0",
  "draft_name": "项目首剪示例",
  "canvas": { "width": 1080, "height": 1920, "ratio": "9:16" },
  "fps": 30,
  "export_range": { "start_sec": 0.0, "end_sec": 4.0 },
  "subtitles_visible": true,
  "video_tracks": [
    { "name": "主轨", "segments": [{ "path": "D:/path/to/clip_interview.mp4", "source_start_sec": 1.0, "source_duration_sec": 4.0, "target_start_sec": 0.0, "target_duration_sec": 4.0, "volume_db": 12.0, "mute": false, "auto_landscape_fill": true }] },
    { "name": "B-roll静音叠轨", "visible": false, "segments": [{ "path": "D:/path/to/clip_broll.mp4", "source_start_sec": 2.0, "source_duration_sec": 3.0, "target_start_sec": 1.0, "target_duration_sec": 3.0, "mute": true, "visible": false, "auto_landscape_fill": true }] }
  ],
  "subtitles": [{ "text": "可双击编辑的默认中文字幕", "target_start_sec": 0.2, "target_duration_sec": 3.5, "transform_y": -0.78 }]
}
```

> **响度与防削波**：优先填 `loudness.py` 的 `recommended_gain_db` 到 `volume_db`；若 `clipping_warning=true` 或真峰值余量不足，改填 `safe_gain_db`（`mute: true` 时自动归零；`subtitles[].transform_y` 默认 `-0.78`，预设可覆盖；结构条整轨设 `subtitles_visible: false`）。

### 3. 引擎 2：官方 `@capcut/jianying-mcp@0.8.118` 适配器（`scripts/mcp_adapter/`）

> **安全红线**：**严禁注册进宿主 MCP 配置，只能通过 `scripts/mcp_adapter/` 调用**（严禁在宿主 Agent 自己的 MCP 配置里直接注册 `@capcut/jianying-mcp`）。

- 授权前先确认 `package_lock` 与 `bridge` 均非 `WARN`/`ERROR`；主打**零历史单轮批量调光**（1–12 参数约 24 分、续聊约 38+ 分；剪映将「曝光」映射为「调节 → 光感 `light_sensation`」）；**密文稿原地续剪**：`cli.py build` 自动落盘明文 `handoff_map.json`，用 `scripts/mcp_adapter/cli.py edit --handoff-map handoff_map.json` 做局部换镜/删改/顶部 `10%–20%` 避脸花字标题，`append-broll` 在 `≤10` 条走路线 1、`>10` 条拦截引导 0 积分路线 3；防抖因剪映 `12.1+` Agent `-100147` 平台限制维持拦截，提示剪映内手动开启：

```powershell
python scripts/mcp_adapter/cli.py estimate --stabilize --adjust 3 --json
python scripts/mcp_adapter/cli.py polish --project-name "<草稿名>" --spec-json polish_spec.json --dry-run
python scripts/mcp_adapter/cli.py edit --handoff-map handoff_map.json --spec-json edit_spec.json --dry-run
python scripts/mcp_adapter/cli.py append-broll --handoff-map handoff_map.json --spec-json broll.json --dry-run
# 获用户明确同意扣分后，再附 --confirm 执行；0 积分静默导出用 export 子命令
```

```python
# 或以 SDK 方式调用（前提：已在对话中获用户明确同意本次操作）
from scripts.mcp_adapter import ConfirmationDecision, JianyingMcpClient, StdioMcpTransport, run_clip_stabilization

def on_confirm(req):
    return ConfirmationDecision(approved=(req.tool_name == "open_and_submit_task" and not req.is_project_switch), reason="用户已确认单素材防抖")

with JianyingMcpClient(StdioMcpTransport(), confirmation_handler=on_confirm) as client:
    res = run_clip_stabilization(client, project_id="<projectId>", clip_desc="主轨 12.0s～15.0s（demo.mp4）", poll=True)
```

---

## 五、老 A-roll 密文稿追加 B-roll 双路线与 4 道护栏
| 路线 | 条件 | 链路 | 成本 |
|---|---|---|---|
| **路线 1** | `≤10` 条、求省事 | 用户确认扣分 → `execute_broll_route_1()` 在上方新增静音 B-roll 轨（禁改前轨） | 约 50～80 积分 |
| **路线 3** | `>10` 条、极限省分 | 引擎 2 `export_video`（0 积分）导参考片 → `asr.py` 听时间码 → 引擎 1 产纯 B-roll 对齐新稿 → 剪映贴回老稿上方 | **全程 0 积分** |

- **护栏 ①**：`rotation=90/270` 宽高交换与真实 `has_audio` 由 `scripts/plain_draft/guards.py` 硬拦（`has_audio` 仅在 `draft_content.json`，`draft_meta_info.json` 无此字段）。
- **护栏 ②**：无覆盖、唯一后缀与进程检查由 `guards.py` 硬拦；`cli.py build` 严禁自动触碰 `root_meta_info.json`；仅在用户彻底退出剪映主程序及托盘并明确授权后，才允许通过独立子命令 `cli.py register` 经 5 道防写坏铁律安全追加登记。
- **护栏 ③**：路径/越界/重叠/hex 颜色/`subtitles[]` 白名单/`export_range` 由 `plan.py` 硬拦。
- **护栏 ④**：头字节 `{` 只检测不解密与防拒连双 JSON 一致性由 `guards.py`/`verifier.py` 硬拦。

---

## 六、引擎 2 中文导演单硬红线（3 条，逐字内嵌）
调用 `scripts.mcp_adapter.build_director_prompt()` 构造（`policy.py` 强检以下 3 条纯工程红线）：

> 1. 严禁自动添加任何段间转场；所有段间转场一律保持留空，由用户在剪映客户端中手动补加。
> 2. 严禁多轮抽帧复核与反复自检，一次性精准执行完工；严禁改动、删除或错位已有前轨片段。
> 3. 任一工具或片段执行报错时，立即中止该项并原样回报失败原因，严禁在同一任务内反复重试。

---

## 七、交付必发提醒
1. **回剪映客户端肉眼与试听复核**：**绝不轻信任何 AI 视觉自检结果**，重点检查方向/选框、拖动余量、字幕、音量、闭眼备胎与导出选区。
2. **正片待调光 / 需手动防抖清单（引擎 2 结构化引导）**：只列出**正片可见时间线内**（不含隐藏备胎与右侧备选池）的待调光或需手动防抖片段，精确到成片起止时间码与画面简称；若 0 条，明确写“正片无明显曝光异常”。已生成续剪定位图（`handoff_map.json`），如需原地调光、局部换镜/删改、加顶部避脸花字或补少量画面（`<= 10` 条），请保持该草稿在剪映中打开并直接告诉我修改要求（走引擎 2 会消耗剪映积分，执行前会先报预估积分并等你二次确认；画面防抖因平台限制需在剪映内手动开启）。
3. **暗片 / 抖片带图接力提示**：若存在**主体曝光偏差约 `±1 EV`**（或同场景跨镜跳差 `≥1 EV`），列「片段名 + 起止秒数 + 关键帧截图」询问授权跑 `scripts/mcp_adapter/cli.py polish` 单轮批量调光（约 24 分）；若命中**明显高频抖动**（`select.py` `unstable` 或 `motion.py` `needs_stabilize`），附 4–6 格帧条提示在剪映右侧面板手动开「防抖 → 推荐」，**不自行静默放过**。
4. **新草稿登记指引**：若剪映首页未自动刷出新草稿，先彻底退出剪映主程序及托盘，经你明确同意后可运行 `cli.py register` 安全登记进列表（**严禁未经用户同意自动调用 `cli.py register`**）。
5. **手动补加段间转场与 BGM / 配乐**：请手动补加段间转场，并按节奏手动添加 BGM / 配乐（*实际触发防削波时补 1 句*：部分受访者音量已保守调整以避免爆音，请在剪映内试听微调）。
