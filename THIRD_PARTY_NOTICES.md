# 第三方组件与外部依赖声明（THIRD_PARTY_NOTICES）

本项目（`jianying-hybrid-mcp-skill`）采用 MIT 开源协议发布，核心编排、明文草稿引擎、本地体检与 MCP 安全适配层均为纯 Python 标准库净室自研代码。

以下外部软件包、二进制工具与模型权重**不包含在本仓库源码中**，也不随本项目再分发；其版权与许可协议归各自原作者或版权方所有，由使用者在本地按需自行安装或下载：

## 1. `@capcut/jianying-mcp`（锁定版本 `0.8.118`）

- 本仓库**仅在 `package.json`（及 `package-lock.json`）中声明依赖 `"@capcut/jianying-mcp": "0.8.118"`**，**不分发**官方包体、`node_modules/` 内容或任何剪映客户端二进制文件。
- 使用者如启用引擎 2（密文草稿按需精修与导出），请自行运行 `npm ci` 从官方 npm 源还原依赖，并遵守对应软件与平台的服务条款。
- 本项目为社区独立开源工具，与字节跳动、剪映（JianYing）或 CapCut 官方无任何隶属、背书或合作关系。

## 2. 独立版 `FFmpeg` / `ffprobe`

- 本项目通过全局 `PATH` 调用用户自行安装的独立版 `ffmpeg` 与 `ffprobe`（不内置、不分发二进制文件，亦不硬编码剪映内置路径）。
- 独立版 FFmpeg 请由使用者通过官方发行渠道或包管理器（如 Windows `winget`）自行安装，并遵守其自身许可证（LGPL / GPL 等，取决于所选构建版本）。

## 3. 可选 Python 依赖（`requirements.txt`）

- 核心建稿引擎、环境体检、适配层与冒烟测试仅依赖 Python 标准库。
- 本地大脑的进阶分析功能（如离线 ASR、图像分析、按需人脸构图）所依赖的第三方 Python 包（详见 `requirements.txt`）由使用者通过 `python -m pip install -r requirements.txt` 自行安装，并遵守各自开源协议。

## 4. 可选离线模型权重

- **人脸检测模型 `models/yunet.onnx`**：不随本仓库分发，仅在使用 `scripts/brain/frame.py` 按需启用人脸构图时由使用者自行下载放置。
- **Whisper 离线语音识别模型**：不随本仓库分发，由使用者在首次执行 `scripts/brain/asr.py --warmup` 或离线转写时通过对应模型源按需下载至本地缓存。
