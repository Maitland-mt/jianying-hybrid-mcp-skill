# 剪映双引擎 AI 剪辑 Skill（jianying-hybrid-mcp-skill）

> **当前版本**：`v0.1.0`（首个公开测试版） ｜ **开源协议**：MIT  
> **实测基线**：Windows + 剪映专业版 `12.0.0.15020` + `@capcut/jianying-mcp@0.8.118`

面向 Windows 剪映专业版（`≥ 11.9.1`，实测基线 `12.0.0.15020`）的**合规双引擎混合 AI 剪辑 Skill**——当前聚焦短视频场景（如 30 秒～5 分钟的采访口播、知识分享、Vlog 等），用纯 Python 标准库 **0 积分明文新建首剪草稿**，再按需调用官方 **`@capcut/jianying-mcp`** 接力精修与 **0 积分静默导出**。

唯一 Agent 技能入口位于仓库根目录 **[`SKILL.md`](SKILL.md)**（适配 WorkBuddy / Claude Code / Codex / Antigravity 等支持 `SKILL.md` 的 AI 宿主；请整仓安装使用，不要只拷贝 `skills/` 子目录）。

> **非官方隶属免责声明**：本项目为社区独立开源工具，与字节跳动、剪映（JianYing）或 CapCut 官方无任何隶属、背书或合作关系。本仓库不分发 `@capcut/jianying-mcp` 官方包体，相关依赖由使用者通过 `npm ci` 自行从官方源还原；详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

---

## 为什么采用“双引擎混合架构”？

社区现有的剪映自动化方案大多面临“二选一”的取舍，本项目将两者的优势合规组合在一起：

| 维度 | 纯本地草稿派 | 纯官方 MCP 派 | **本项目（双引擎混合）** |
|---|---|---|---|
| **积分成本** | 0 积分 | 排轨按步计费<br>多轮易滚雪球 | **首剪 0 积分**，导出 **0 积分**<br>仅防抖/调光按需耗少量分 |
| **素材上限** | 无上限 | 单批最多 10 个<br>本地素材 | **首剪无上限**<br>老稿大量 B-roll 走路线 3 同样无上限 |
| **高阶能力** | 难触达防抖/调光<br>与静默导出 | 原生支持防抖<br>调光与导出 | **按需经官方 MCP 接力**<br>兼得高阶能力与低成本 |
| **开源合规** | 部分依赖第三方库<br>或 DLL 解密 | 官方合规 | **核心明文引擎 100% 纯标准库自研**<br>零逆向解密（大脑依赖见 `requirements.txt`） |

---

## 核心架构：本地大脑 + 双引擎 + 4 道工程护栏

| 模块与成本 | 核心职责 |
|---|---|
| **本地大脑**（0 积分）<br>`scripts/brain/` | 独立 `ffprobe`/`ffmpeg` 探测（`rotation=90/270` 显示宽高交换、真实 `has_audio`）、接触表/帧条、技术废片打标、离线 ASR（支持可选词级时间戳）、采访响度 dB 与 `safe_gain_db` 防削波、按需人脸构图 |
| **引擎 1：明文建稿**（0 积分）<br>`scripts/plain_draft/` | 纯 Python 标准库明文新建短视频首剪草稿：不限素材数、显式 `60fps`、保留原片左右拖动余量、横转竖铺满、多轨静音 B-roll 叠轨、音量平衡与可编辑字幕、双 JSON 防拒连一致性 |
| **引擎 2：官方 MCP**（按需）<br>`scripts/mcp_adapter/` | 官方 `@capcut/jianying-mcp@0.8.118` 受控适配器：草稿开稿转密文后的单素材防抖、单素材「调节」调光、少量老稿叠轨与 `0` 积分后台静默导出 |

**4 道硬编码工程护栏**：
1. **`rotation=90/270` 矫正**：排除 `attached_pic` 封面流，手机竖拍视频按旋转后显示宽高计算构图；
2. **唯一后缀防覆盖 & 运行禁删改**：彻底移除强制覆盖参数，遇同名目录或 `Timelines/` 中止，不碰 `root_meta_info.json`，剪映运行时拒绝删改草稿目录；
3. **计划契约前置硬校验**：通过标准 `edit_plan.json` 解耦上下游，写盘前硬拦截路径缺失、时间码越界、同轨重叠与超限 dB 增益；
4. **只检测不解密 & 版本绊线**：单条草稿明文/密文判定仅只读头字节 `{`（绝不解密）；剪映升级偏离实测基线 `12.0.0.15020` 时自动预警。

---

## 三种典型工作流

1. **从零新建首剪草稿（主力｜0 积分｜引擎 1）**
   素材经本地大脑分析后产出 `edit_plan.json`，由明文引擎一键生成任意素材数、带原片余量、响度防削波平齐与干净字幕的新草稿。如你的剪映改过草稿保存位置，建稿时传入 `--draft-root "<自定义草稿目录>"`。
2. **开稿后按需精修与静默导出（按需｜引擎 2）**
   在剪映打开草稿（自动转为密文态）并肉眼复核后，经 `scripts/mcp_adapter/` 按需调用官方 MCP 执行单素材防抖、单素材「调节」滑块调光（禁建滤镜层）或 `0` 积分后台静默导出成片。
3. **已有密文 A-roll 老稿追加 B-roll（双路线）**
   - **路线 1（少量 ≤ 10 条、求省事）**：经引擎 2 串行队列直接往老稿叠轨（按次计费，执行前须人工确认）；
   - **路线 3（大批量 B-roll、保原片余量且 0 积分）**：先用引擎 2 `0` 积分静默导出老 A-roll 供本地 ASR 听取最新口播时间码，再由引擎 1 生成纯 B-roll 时间轴对齐新稿，打开后 `Ctrl+A / C / V` 约 10 秒粘回老稿。

---

## 合规与安全边界

- **零灰色通道**：不使用 `vebun.exe`、`lyra-cli.exe`、`pyJianYingDraft` 或任何草稿解密方案；
- **严禁直挂宿主 MCP**：切勿将 `@capcut/jianying-mcp` 直接注册进宿主 Agent 自身的 MCP 配置，只能经 `scripts/mcp_adapter/` 调用（以保留 `0.8.118` 版本锁、屏蔽前端回调及 `install_jianying`、单连接保活、串行队列与 2.5 秒缓冲、导演单铁律与人工确认门禁）；
- **先确认后执行**：任何消耗剪映积分的写入任务、切换草稿或导出成片前，必须由用户明确确认；且禁止跳过写后自检（`--no-verify`）；
- **交付需人工复核**：为控制成片质量与积分成本，段间转场与 BGM 配乐默认留空，请在剪映客户端肉眼/试听复核后再手动补加；
- **适用场景边界**：当前聚焦短视频首剪与精修，暂不面向长片多机位精剪或自动卡点配乐。

---

## 环境前提

- **操作系统与软件**：Windows + 剪映专业版 `≥ 11.9.1`（实测基线 `12.0.0.15020`）；**macOS 与海外版 CapCut 桌面端暂未实测**；
- **Python**：`≥ 3.10`（核心引擎、环境体检、适配层与冒烟自检均为纯标准库；本地大脑可选依赖见 `requirements.txt`）；
- **Node.js**：`≥ 18.17.0`（仅用于引擎 2 内部托管运行锁死版本的 `@capcut/jianying-mcp@0.8.118`）；
- **独立版 FFmpeg**：独立版 `ffmpeg` / `ffprobe` 已加入全局 `PATH`（严禁硬编码剪映内置路径）。

---

## 快速开始与跨宿主安装

### 1. 获取并整仓安装

```powershell
git clone https://github.com/Maitland-mt/jianying-hybrid-mcp-skill.git
cd jianying-hybrid-mcp-skill
```

> **AI 宿主整仓导入**：将整个仓库目录（包含顶层 `SKILL.md`、`skills/`、`scripts/`、`tests/`、`package.json`、`requirements.txt`）完整放入你的 Agent 技能目录（如 WorkBuddy / Claude Code / Codex / Antigravity），所有命令均在 `SKILL.md` 所在的仓库根目录执行。

### 2. 一键只读体检与代码自检（全程 0 积分）

```powershell
# 1. 只读环境体检（0 积分、不强行拉起剪映窗口、不打印 token）
python scripts/env_check.py --json

# 2. 基于模拟数据的代码逻辑冒烟自检（预期 4/4 通过）
python tests/smoke_test.py
```

- 若 `env_check.py --json` 退出码为 `0` 且无本次所需可选依赖的 `WARN`，可直接跳过环境手册开始剪辑；
- 若出现缺项或报错，按返回的 `fix_guide` 锚点查阅唯一按需急救手册 [`skills/ENV_SETUP.md`](skills/ENV_SETUP.md)（按需补装独立版 FFmpeg、运行 `python -m pip install -r requirements.txt`、`npm ci` 或预热离线 ASR 模型）；
- **版本复核提醒**：`tests/smoke_test.py` 使用模拟数据，仅证明代码逻辑正常；若本机剪映版本升级并偏离实测基线 `12.0.0.15020`，仍需先用 1 条真实素材建测试稿并在剪映内打开复核。

剪辑审美、题材档位与字段契约详见 [`skills/EDITING_RULES.md`](skills/EDITING_RULES.md)；完整编排流程见 [`SKILL.md`](SKILL.md)。

---

## 仓库目录速览

| 路径 | 说明 |
|---|---|
| [`SKILL.md`](SKILL.md) | 唯一 Agent 技能总入口（必读） |
| [`skills/ENV_SETUP.md`](skills/ENV_SETUP.md) | 按需环境急救手册（与 `env_check.py` 的 5 个 `#锚点` 一一对应） |
| [`skills/EDITING_RULES.md`](skills/EDITING_RULES.md) | 剪辑审美规则与 `edit_plan.json` 字段契约 |
| `scripts/` | 本地大脑（`brain/`）、明文引擎（`plain_draft/`）、官方 MCP 适配器（`mcp_adapter/`）、体检（`env_check.py`）与打包脚本（`build_bundle.py`） |
| `tests/` | `smoke_test.py` 代码逻辑冒烟自检与离线单元测试套件 |
| [`CHANGELOG.md`](CHANGELOG.md) | 版本更新日志与已知边界 |
| [`LICENSE`](LICENSE) / [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | MIT 开源协议与第三方组件声明 |

---

## Roadmap（后续计划）

- **v0.2.0**：多风格剪辑预设（短新闻采访预设、按受访人聚块等）与建稿前「两步确认卡」交互流程；
- **性能与选片实验**：NAS 场景单遍顺序缓存测速、稳定器两头抖与长镜头滑窗切分实验；
- **跨平台验证**：征集与补充 macOS 及后续剪映大版本的实机兼容反馈。

---

## 构建说明

本项目由作者主导架构设计、核心取舍与真机验收；开发与文档阶段协作使用了 Gemini / DeepSeek / GLM / Claude。Skill 运行时仅依赖标准 `SKILL.md` 与本地脚本，**不绑定任何特定模型**。

---

## 开源协议与声明

- 协议：[`LICENSE`](LICENSE)（MIT License）
- 第三方组件与外部依赖说明：[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- 更新记录：[`CHANGELOG.md`](CHANGELOG.md)
