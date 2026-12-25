#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分大脑工具链（P1-2）。

包含：
- _common：UTF-8 终端/JSON 公共设施与独立版 ffmpeg/ffprobe 解析；
- media：基于独立版 ffprobe/ffmpeg + Pillow 的素材建档（护栏 ①）、接触表与帧条；
- loudness：基于独立版 ffmpeg 单次扫描的采访响度偏差 dB 计算与非采访静音标记；
- select：纯技术废片体检（只打标不删片）；
- asr：基于 faster-whisper + opencc 的本地离线转写、口水词清洗与缓存复用；
- frame：按需可选人脸构图参谋（OpenCV YuNet，零整片拷贝 TEMP）。
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "_common",
    "media",
    "loudness",
    "select",
    "asr",
    "frame",
]
