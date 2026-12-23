---
name: capcut-dual-engine-editor
display_name: 剪映双引擎剪辑助手
display_name_en: JianYing Dual-Engine Editor
version: 0.1.0
category: design-media
description: 面向 Windows 剪映专业版（Jianying Pro 11.9.1+，实测基线 12.0.0.15020）的合规双引擎剪映剪辑技能（MCP + 本地明文草稿）。支持口播粗剪、自动字幕、B-roll 叠轨、任意数量素材、60fps、手机竖拍 rotation 自动矫正、采访响度 dB 均衡与 safe_gain_db 防削波；采用「本地 0 积分大脑分析 + 引擎 1 纯自研 Python 标准库明文草稿首剪 + 引擎 2 官方 @capcut/jianying-mcp@0.8.118 精修与 0 积分导出 + 4 道工程护栏」架构。
allowed-tools: Bash,Read,Write,Edit,Glob,Grep
---

# 剪映双引擎剪辑助手（v0.1.0）

> **使用前提**：**必须整仓拷贝**本仓库（不要只拷 `skills/`），**所有命令均在 `SKILL.md` 所在目录（安装根目录）执行**。  
> **MCP 安全红线**：**严禁注册进宿主 MCP 配置，只能通过 `scripts/mcp_adapter/` 调用。**  
> **架构总纲**：本地 0 积分大脑分析 + 引擎 1 纯自研明文建新稿（0 积分）+ 引擎 2 官方 MCP 按需精修与 0 积分导出 + 4 道硬编码护栏。  
> **目标（模型主剪）**：依据用户简报与本地证据完成主选、入出点、顺序与构图，交付可顺看、保留原片拖动余量的首剪草稿。

---

## 一、开工体检与代码逻辑自检

1. 开工前先执行 `python scripts/env_check.py --json`；若退出码为 `0` 且无本次所需可选依赖的 `WARN`，直接跳过 `skills/ENV_SETUP.md` 进入分析剪辑；仅当退出码非 `0` 或缺少本次所需可选依赖时，再按 `fix_guide` 读取 [`skills/ENV_SETUP.md`](skills/ENV_SETUP.md) 对应条目补齐并重跑体检。
2. **版本升级绊线**：实测基线为剪映 **`12.0.0.15020`**。偏离基线时先跑 `python tests/smoke_test.py` 做**代码逻辑自检（模拟数据）**，再用 1 条真实素材建稿并进剪映客户端打开肉眼复核兼容性。

---

## 二、先问后干：简报与形态分流

### 1. 六项简报（缺项必问，严禁看画面反推议程）

1. **素材位置**：本地目录或已映射盘符（兼容 Windows 中文路径，免中转）；
2. **拍摄主题**：拍的人/事/活动；
3. **目标时长与画幅**：如 60s 9:16 竖屏或 2min 16:9 横屏；
4. **投放平台**：如抖音、视频号、B 站或内部演示；
5. **议程与结构**：关键环节顺序与表达重点；
6. **剪映草稿目录**：先确认剪映「全局设置 → 草稿位置」；非默认路径时，建稿命令必须传 `--draft-root "<用户草稿目录>"`。

### 2. 唯一必答形态问题：「有采访 / 口播 / 旁白吗？」

| 回答 | 形态 | 标准流程 |
|---|---|---|
| **有** | 双段式（A-roll 先行） | `asr.py` 转写 + `loudness.py` 测响度 → 排文交用户确认 → 引擎 1（0 积分）出 A-roll 首剪（拉齐音量 + 可编辑字幕）→ 剪映精修定稿 → 按路线 1/3 叠静音 B-roll |
| **没有** | 一段式（纯画面节奏） | `media.py` 建档与两级看图（接触表 → 帧条）+ `select.py` 打标 → 输出 `edit_plan.json` 并校验 → 引擎 1（0 积分）出首剪 → 肉眼验收 → 按需引擎 2 精修/导出 |

### 3. 职责边界

- **本地算法**：只给客观证据与技术标（不替模型删片）。
- **模型主剪**：定主选、入出点、顺序与构图；默认只铺一条可顺看的主带（仅用户要求比选或证据不足时增设 `backup` 备选轨）。
- **用户**：定议程与风格，并在剪映客户端做最终肉眼/试听验收。

> 选片心法、段长档位、题材标签与安全区细则见 [`skills/EDITING_RULES.md`](skills/EDITING_RULES.md)。

---

## 三、双引擎分工与命令速查

| 层级 | 模块 | 积分 | 职责 |
|---|---|---|---|
| **本地大脑** | `scripts/brain/` | 0 | 独立 `ffprobe/ffmpeg` 探测（`rotation=90/270` 交换、真实 `has_audio`）、接触表/帧条、废片打标、离线 ASR、响度 dB、按需人脸构图 |
| **引擎 1** | `scripts/plain_draft/` | 0 | 从零新建首剪草稿：不限素材数、60fps、原片余量、中文路径、横转竖 `3.16` 倍铺满或人脸构图、多轨静音 B-roll、音频 dB 与静音、可编辑字幕、防拒连一致性 |
| **引擎 2** | `scripts/mcp_adapter/` | 0～80 | 密文草稿按需精修与导出：单素材防抖、单素材「调节」调光、花字/轻滤镜、少量老稿叠轨、0 积分静默 `export_video` |

### 1. 本地大脑（`scripts/brain/`）

```powershell
python scripts/brain/media.py probe "<素材路径>" --out media_info.json
python scripts/brain/media.py sheet "<素材路径>" sheet.jpg --count 6 --columns 3
python scripts/brain/media.py strip "<素材路径>" strip.jpg --count 8
python scripts/brain/loudness.py "<素材路径>" --interview --target-lufs -14.0 --out loudness.json
python scripts/brain/loudness.py "<素材路径>" --non-interview --out loudness_broll.json
python scripts/brain/select.py "<素材目录或单文件>" --output select_report.json   # 运动题材加 --trait is_action
python scripts/brain/asr.py "<采访素材路径>" --model base --json
python scripts/brain/frame.py --media-index media_index.json --shots shots.json --canvas 1080x1920 --out framing.json
```

> `frame.py` 仅在横转竖特写、主体偏边、多机位统一景别或前景遮挡时启用。`media_index.json` 顶层用 `files` 或 `items` 列表（至少含 `id`、`path`、`width`、`height`、`rotation`，可直接基于 `media.py probe` 输出补 `id`）；`shots.json` 含 `shots` 列表（`id`、`media_id`、`start`、`end`、`scene`）：

```json
{ "files": [{ "id": "m1", "path": "D:/footage/interview.mp4", "width": 1920, "height": 1080, "rotation": 90 }] }
{ "shots": [{ "id": "s1", "media_id": "m1", "start": 1.0, "end": 5.0, "scene": "访谈开场" }] }
```

### 2. 引擎 1：0 积分明文建稿（`scripts/plain_draft/`）

严格两段式：`edit_plan.json` → 前置硬校验 → 唯一后缀写盘与写后交叉自检。

```powershell
python scripts/plain_draft/cli.py validate edit_plan.json
python scripts/plain_draft/cli.py build edit_plan.json                          # 默认草稿目录
python scripts/plain_draft/cli.py build edit_plan.json --draft-root "<自定义草稿目录>"
python scripts/plain_draft/cli.py inspect "<草稿目录路径>"                       # 只读头字节 { 与 Timelines/，绝不解密
```

> **建稿纪律**：**禁止 Agent 自行加 `--no-verify`**；非默认草稿目录先经用户确认再传 `--draft-root`。

`edit_plan.json`（v1.0）最小结构：

```json
{
  "schema_version": "1.0",
  "draft_name": "项目首剪示例",
  "canvas": { "width": 1080, "height": 1920, "ratio": "9:16" },
  "fps": 60,
  "video_tracks": [
    {
      "name": "主轨",
      "segments": [{
        "path": "D:/path/to/clip_interview.mp4",
        "source_start_sec": 1.0, "source_duration_sec": 4.0,
        "target_start_sec": 0.0, "target_duration_sec": 4.0,
        "volume_db": 12.0, "mute": false, "auto_landscape_fill": true
      }]
    },
    {
      "name": "B-roll静音叠轨",
      "segments": [{
        "path": "D:/path/to/clip_broll.mp4",
        "source_start_sec": 2.0, "source_duration_sec": 3.0,
        "target_start_sec": 1.0, "target_duration_sec": 3.0,
        "mute": true, "volume": 0.0, "auto_landscape_fill": true
      }]
    }
  ],
  "subtitles": [{ "text": "可双击编辑的默认中文字幕", "target_start_sec": 0.2, "target_duration_sec": 3.5, "transform_y": -0.62 }]
}
```

> **防削波规则**：填 `volume_db` 时，若 `loudness.py` 输出 `clipping_warning=true` 或真峰值余量不足，优先改取 `safe_gain_db` 写入 `volume_db`。

### 3. 引擎 2：官方 `@capcut/jianying-mcp@0.8.118` 适配器（`scripts/mcp_adapter/`）

> **安全红线**：**严禁注册进宿主 MCP 配置，只能通过 `scripts/mcp_adapter/` 调用**（严禁在宿主 Agent 自己的 MCP 配置里直接注册 `@capcut/jianying-mcp`，否则会绕过 `0.8.118` 版本锁、工具屏蔽、串行队列、导演单铁律与确认门禁）。

- 锁定 `kind="editor"`、`preserveWindowLayout=true`；硬屏蔽非剪辑与前端回调工具；
- 单连接保活、严格串行排队（批次缓冲 `2.0～3.0s`，默认 `2.5s`）、单批素材 `≤10`；续剪先 `get_agent_sessions(resumeBoundSession=true)`，遇 `project_switch_required` 必经人工确认；
- 任何耗积分写任务、切草稿或 `export_video`（`0` 积分）前，必须先用大白话说明对象、影响与预估积分并获用户同意。

```python
# 前提：已在对话中获用户明确同意本次操作
from scripts.mcp_adapter import ConfirmationDecision, JianyingMcpClient, StdioMcpTransport, run_clip_stabilization

approved_tools = {"open_and_submit_task"}  # 仅放行本次获批操作，绝不自动切稿
def on_confirm(req):
    ok = (req.tool_name in approved_tools) and (not req.is_project_switch)
    return ConfirmationDecision(approved=ok, reason="用户已确认本次单素材防抖")

with JianyingMcpClient(StdioMcpTransport(), confirmation_handler=on_confirm) as client:
    res = run_clip_stabilization(client, project_id="<projectId>", clip_desc="主轨 12.0s～15.0s（demo.mp4）", poll=True)
    print(res["task_result"]["status"], res["visual_verify_reminder"])
```

---

## 四、老 A-roll 密文稿追加 B-roll 双路线

草稿在剪映打开转密文后，用 `scripts.mcp_adapter.choose_broll_route()` 分流：

| 路线 | 条件 | 链路 | 成本 |
|---|---|---|---|
| **路线 1** | `≤10` 条、求省事 | 用户确认扣分 → `execute_broll_route_1()` 下发带 4 条铁律导演单，上方新增静音 B-roll 轨（禁改前轨） | 约 50～80 积分 |
| **路线 3** | `>10` 条、极限省分 | 引擎 2 `export_video`（0 积分）导参考片 → `asr.py` 听最新时间码 → 引擎 1 产纯 B-roll 对齐新稿 → 剪映 `Ctrl+A` 贴回老稿上方 | **全程 0 积分** |

---

## 五、4 道工程护栏与防拒连底线

1. **护栏 ① `rotation=90/270` 矫正**：独立 `ffprobe` 扫描全量流、排除 `attached_pic`；`±90°` 强制交换宽高并记真实 `has_audio`。
2. **护栏 ② 唯一后缀防覆盖 & 运行禁删改**：无强制覆盖参数，遇同名目录或 `Timelines/` 中止；不碰 `root_meta_info.json`；删移前须确认 `JianyingPro` 与 `JianyingProTray` 已退出。
3. **护栏 ③ 前置硬校验**：`edit_plan.json` 写盘前拦截路径缺失、越界、同轨重叠与非法参数；时间轴只引用原片绝对路径 + 时间码，禁预切片。
4. **护栏 ④ 只检测不解密 & 版本绊线**：识别明文/密文只读头字节 `{` 与 `Timelines/`；版本变化先跑 `tests/smoke_test.py`，再用真实素材复核。
5. **构图与防拒连**：保留举麦手臂/话筒/手持器材，只裁遮脸前景；引擎 1 确保 `draft_content.json` 与 `draft_meta_info.json` 的 `local_material_id`、`duration`、宽高与路径双向一致；`has_audio` 仅存在于 `draft_content.json`（`draft_meta_info.json` 无此字段）。

---

## 六、引擎 2 中文导演单模板（4 条铁律逐字内嵌）

调用 `scripts.mcp_adapter.build_director_prompt()` 构造（单条 `≤2999` 字符，跨批建议断上下文省分），必须逐字包含以下 4 条条款：

> 1. 严禁自动添加任何段间转场；所有段间转场一律保持留空，由用户在剪映客户端中手动补加。
> 2. 如涉及片头或标题花字，必须放在画面顶部 10%～20% 留白安全区，严禁遮挡人脸。
> 3. 如需调光调色，仅修改目标单素材右侧「调节」选项卡滑块，严禁新建滤镜轨或调节层。
> 4. 严禁多轮抽帧复核与反复自检，一次性精准执行完工；严禁改动、删除或错位已有前轨片段。

- **防抖**：`请对当前草稿主轨 <起>～<止> 片段（<文件名>）单独开启剪映内置「防抖」（默认档），不改动入出点与裁剪。<附 4 条条款>`
- **调光**：`请仅选中主轨 <起>～<止> 片段（<文件名>），直接改右侧「调节」滑块：光感 <v>、亮度 <v>、高光 <v>、阴影 <v>（-100～100）。<附 4 条条款>`
- **路线 1 叠轨**：`请在主轨上方新建独立静音视频轨（音量 0，保拖动余量），按精确时间码排入：<序号. 文件名 源起～源止s → 目标起～目标止s>；可选 0.0s～3.0s 顶部 10%～20% 安全区花字「<标题>」。<附 4 条条款>`

---

## 七、交付必发提醒

每次交付草稿或导出成片时，必须主动提醒用户三件事：

1. **回剪映客户端肉眼与试听复核**：**绝不轻信任何 AI 视觉自检结果**，重点检查竖屏方向/选框、拖动余量、字幕、dB 滑块与静音 B-roll 叠轨；
2. **手动补加段间转场**：转场默认留空（自动写入存在失效风险）；
3. **手动添加 BGM / 配乐**：首剪仅保留原声与均衡人声，请按节奏手动配乐。
