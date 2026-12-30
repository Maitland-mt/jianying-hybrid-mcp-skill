# 按需环境急救手册（ENV_SETUP）

> **定位**：[`SKILL.md`](../SKILL.md) 唯一的按需环境排错手册（平时 0 Token；仅当 `python scripts/env_check.py --json` 退出码非 `0` 或缺少本次所需可选依赖时，按 `fix_guide` 锚点读取对应小节）。  
> **安全底线**：全程 0 剪映积分、不自动拉起剪映弹窗、不触碰正式草稿、绝不解密草稿、不打印 Bridge `token`。

---

## 基线与执行前提

- **已验证基线**：Windows；剪映专业版 `≥ 11.9.1`（实测基线 **`12.1.0.15067`**）；Python `≥ 3.10`（推荐 `3.12+`）；Node.js `≥ 18.17.0`；独立版 `FFmpeg` / `ffprobe`；精确锁 `@capcut/jianying-mcp@0.8.118`。（**macOS 暂未实测**。）
- **执行位置与入口**：必须整仓/整夹使用（不要只拷 `skills/`），所有命令在 `SKILL.md` 所在目录（安装根目录）执行；含中文或空格的路径统一加双引号；整仓克隆用于剪辑时忽略根目录的开发期协作文档（如有）。

---

<a id="ffmpeg"></a>
## 1. `#ffmpeg` — 独立版 FFmpeg / ffprobe

- 将独立构建版 `FFmpeg` / `ffprobe` 加入 Windows 全局 `PATH`，推荐：
  ```powershell
  winget install --id Gyan.FFmpeg -e --source winget
  ```
- **严禁硬编码剪映内置目录**（升级易失效）；`winget` 等方式装完后**必须彻底重启宿主客户端/终端**再重跑 `python scripts/env_check.py --json` 复检，确保 `ffmpeg -version` / `ffprobe -version` 命中独立版。
- 手动安装时解压至纯英文目录（如 `C:\ffmpeg`），将 `bin` 目录加入用户环境变量 `Path`。

<a id="python-deps"></a>
## 2. `#python-deps` — Python 运行时与可选依赖

- 先确认 `python --version` 为 `3.10+`，避开 Windows 微软商店空壳 `WindowsApps\python.exe`（若弹商店，请装官方 Python 或在“应用执行别名”中关闭占位开关）。
- `env_check.py`、`plain_draft/`、`mcp_adapter/`、`tests/smoke_test.py` 均为纯 Python 标准库，零依赖可跑。
- 仅在需要本地大脑增强功能（抽帧接触表、纯 CPU 光流分析、废片打标、离线 ASR、人脸构图）时补齐可选依赖，无需新增重型深度学习依赖，确保与体检使用**同一个 `python`**：
  ```powershell
  python -m pip install -r requirements.txt
  ```
- 4 个可选依赖：`numpy`、`Pillow`（`PIL`）、`faster-whisper`、`opencv`（`cv2`，用于纯 CPU 光流分析 `motion.py` 与按需人脸构图 `frame.py`）。缺失仅 `WARN`，不影响退出码 `0` 与引擎 1 明文建稿。

<a id="package-lock"></a>
## 3. `#package-lock` — Node.js 与官方 MCP 版本锁

- 确认 `node --version` `≥ 18.17.0`，核对根目录 `package.json` 精确锁定 `"@capcut/jianying-mcp": "0.8.118"`（禁止 `^`/`~` 浮动版本，禁止修改 `package-lock.json`）。
- 在安装根目录还原依赖（严禁无版本 `npm install`）：
  ```powershell
  npm ci
  ```
  （仅给内部脚本调用，切勿顺手注册进宿主 MCP）
- 使用 `scripts/mcp_adapter/cli.py` 一行精修或导出前，必须先完成 `npm ci` 确保 `package_lock` 状态为 `OK`。

<a id="jianying"></a>
## 4. `#jianying` — 剪映专业版版本与升级绊线

- 需剪映专业版 `≥ 11.9.1`，实测基线为 **`12.1.0.15067`**。
- 若体检触发“版本升级绊线”（`≥ 11.9.1` 但偏离 `12.1.0.15067`），属于 `WARN`、不影响退出码 `0`；请先跑冒烟自检，再用 **1 条真实素材**建稿并进剪映客户端肉眼复核兼容性。

<a id="bridge"></a>
## 5. `#bridge` — 本地 Bridge 只读状态

- 引擎 1（0 积分明文建稿）**不强制剪映在线**；仅引擎 2（含 `scripts/mcp_adapter/cli.py` 一行精修/导出）需要剪映专业版启动并登录在线（`bridge` 非 `WARN`/`ERROR`）。
- 体检脚本只读检查 `%TEMP%\infinite-canvas-native-bridge.json` 及对应进程状态，离线属正常 `INFO`/`WARN`；**绝不自动强行拉起剪映窗口，也绝不打印鉴权 `token`**。

---

## 冒烟自检与建稿参数

- **唯一冒烟命令**（模拟数据代码逻辑自检，预期 `4/4` 通过、退出码 `0`）：
  ```powershell
  python tests/smoke_test.py
  ```
- **建稿目录确认**：先确认剪映「全局设置 → 草稿位置」；若非默认路径，建稿必须显式传 `--draft-root "<你的剪映草稿目录>"`，且**严禁 Agent 自行加 `--no-verify`**。

## 按需可选项与环境边界

- **Whisper 离线转写（按需）**：首次运行 `scripts/brain/asr.py` 需联网下载权重（默认 `HF_ENDPOINT=https://hf-mirror.com`，可改环境变量切换源），建议提前预热：`python scripts/brain/asr.py --warmup`。
- **人脸构图参谋（按需）**：仅调用 `scripts/brain/frame.py` 时需自备 `models/yunet.onnx`（放 `<安装根目录>\models\yunet.onnx`，或通过 `--model "<路径>"` / 环境变量 `CAPCUT_YUNET_MODEL` 指定）。
- **常见边界项**：素材在 NAS / 映射盘时请先确认盘符在线与读写权限；全链路统一 `UTF-8` 编码，Windows 深层路径建议启用 `git config core.longpaths true`；若安全软件拦截 `ffmpeg`、Python 子进程或 MCP 脚本，请按提示放行白名单。

## 装完强制停步与换新窗口提醒

- 当 `python scripts/env_check.py --json` 退出码为 `0` 且 `python tests/smoke_test.py` 通过（`4/4`、退出码 `0`）后，**立即结束本轮回复、停止一切工具调用**（严禁顺手扫描素材或开剪），并原样向用户输出以下固定大白话收尾提醒：

> 环境已装好并通过基础自检。为避免刚才安装排查的长对话拖慢后续剪片或占满上下文，请**新建一个空白对话窗口**，再把素材文件夹路径和剪辑需求发给我即可直接开剪。
