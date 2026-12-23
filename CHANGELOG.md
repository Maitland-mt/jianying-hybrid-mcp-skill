# Changelog

本项目遵循语义化版本规范，记录公开版本的实质性变更与已验证环境边界。

## [0.1.0] - 2026-12-23

首个公开测试版，整理自开源前内部瘦身基线。核心双引擎与本地大脑主链路已于 Windows + 剪映专业版 12.0.0.15020 + @capcut/jianying-mcp@0.8.118 完成实机验证；本版新增的 safe_gain_db、--word-timestamps、路线 3 _sec 统一与 env_check.py 精简已通过离线单元测试与逻辑冒烟自检。

### 新增与核心能力

- **统一根入口与渐进式文档路由**：以仓库根目录 [`SKILL.md`](SKILL.md) 作为唯一 Agent 技能入口；环境体检无阻塞时直接跳过 [`skills/ENV_SETUP.md`](skills/ENV_SETUP.md)，仅在报错或缺项时按 `fix_guide` 锚点按需查阅。
- **极速只读环境体检（`scripts/env_check.py`）**：精简至 `461` 行纯 Python 标准库，涵盖 `7` 项只读环境检测（`ffmpeg`、`package_lock`、`python`、`node`、`jianying_version`、`bridge`、`optional_python_deps`），通过 `5` 个 `#锚点`（`#ffmpeg`、`#python-deps`、`#package-lock`、`#jianying`、`#bridge`）一一映射至唯一按需急救手册 `skills/ENV_SETUP.md`。
- **引擎 1：0 积分明文建稿（`scripts/plain_draft/`）**：纯 Python 标准库净室自研，`edit_plan.json` 前置硬校验与写后交叉自检（禁止跳过 `--no-verify`），支持任意素材数、显式 `60fps`、原片拖动余量、横转竖铺满、多轨静音 B-roll 与双 JSON 一致性；单条草稿明文/密文检测（`cli.py inspect` / `guards.py`）仅只读头字节 `{` 与 `Timelines/`，绝不解密。
- **本地大脑（`scripts/brain/`）**：
  - `media.py`：独立 `ffprobe`/`ffmpeg` 探测（`rotation=90/270` 交换宽高并排除 `attached_pic` 封面流、真实 `has_audio`）、接触表与帧条；
  - `loudness.py`：响度测算并提供 `safe_gain_db` 防削波安全增益（配套 `clipping_warning` 提示）；
  - `asr.py`：离线语音转写支持默认关闭的可选词级时间戳导出（`--word-timestamps` / `word_timestamps: bool = False`），开启时导出 `{"word", "start_sec", "end_sec"}` 并隔离缓存键，默认关闭时保持 100% 向后兼容；
  - `select.py` 与 `frame.py`：技术废片打标与按需人脸构图辅助。
- **引擎 2：官方 MCP 受控适配器（`scripts/mcp_adapter/`）**：
  - `policy.py`：精确锁定 `@capcut/jianying-mcp@0.8.118`，将 `install_jianying` 与非剪辑/前端回调工具纳入硬屏蔽列表；内嵌 4 条逐字中文导演单铁律与人工确认门禁；
  - `workflows.py`：支持单素材防抖、单素材「调节」滑块调光、老密文稿双路线（路线 1 / 路线 3）追加 B-roll；路线 3 与 `BrollClipSpec` 统一使用 `_sec` 字段（`source_start_sec`、`source_duration_sec`、`target_start_sec`），显式拒绝旧 `_s` 键名。
- **开源合规与打包工具**：
  - 新增标准 MIT [`LICENSE`](LICENSE)、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与公开版 [`README.md`](README.md)；
  - 更新 `scripts/build_bundle.py` 项目标识与默认包名模板为 `jianying-hybrid-mcp-skill` 与 `0.1.0` / `v0.1.0`（默认 `jianying-hybrid-mcp-skill-v0.1.0-bundle.zip`）。

### 已知边界

- 实测平台为 **Windows + 剪映专业版 `12.0.0.15020`**；macOS 与海外版 CapCut 桌面端暂未实测。
- `tests/smoke_test.py` 使用模拟数据验证代码逻辑；当本机剪映版本偏离基线 `12.0.0.15020` 时，仍需用 1 条真实素材建稿并在剪映客户端打开肉眼复核。
- 段间转场与 BGM 配乐默认留空，请在剪映客户端复核后手动补加。
