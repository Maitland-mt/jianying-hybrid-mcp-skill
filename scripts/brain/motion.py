#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分光流与画质信号分析模块（V0.3-H1 第 2 次串行）。

职责：
- 纯 CPU 复用 numpy + opencv-python，不引入任何重型深度学习依赖；
- 全部视频解码走独立版全局 PATH ffmpeg stdout 管道（rawvideo / bgr24）流式逐帧读取，
  不把整片读入内存、不向 %TEMP% 拷贝整片，原生兼容 Windows 中文路径；
- 双采样率分析：
  * 低采样率 4fps / 宽 256px 稠密光流（Farneback）＋ 帧内统计：
    中心区 vs 边缘背景区相位分离虚拟子段、>=25s 长空镜自动拆分高光稳段、
    曝光 EV / 死白死黑 / 曝光骤变 / 过曝带、Log/HDR 跳过绝对 EV 判定、
    光流联动色温漂移、三信号联合遮挡打标（只打标绝不删原片）；
  * 高采样率 12fps / 宽 240px 稀疏角点追踪（goodFeaturesToTrack + LK）：
    去低频匀速趋势后测算 2-8Hz 高频抖动残差，区分 stable / moderate_shake / severe_blur_or_shake；
- 支持单条 analyze_video()、目录 analyze_dir()（同场相邻镜相对 EV 跳差 >=0.6 EV 标 relative_candidate）；
- CLI：scan <video> [--json] [--out FILE] / scan-dir <dir> [--json] [--out FILE]，UTF-8 无 BOM。
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

try:  # 延迟到使用处检查，便于离线单测模拟缺失依赖
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:  # 包内导入
    from ._common import (
        BrainError,
        decode_utf8,
        ensure_utf8_stdio,
        find_ffmpeg,
        find_ffprobe,
        run_command,
        write_json,
    )
except ImportError:  # 直接脚本运行
    from _common import (  # type: ignore
        BrainError,
        decode_utf8,
        ensure_utf8_stdio,
        find_ffmpeg,
        find_ffprobe,
        run_command,
        write_json,
    )

PathLike = Union[str, Path]

# ---------------------------------------------------------------- 默认参数

DENSE_FPS = 4.0
DENSE_WIDTH = 256
SPARSE_FPS = 12.0
SPARSE_WIDTH = 240

EXPOSURE_REFERENCE_LUMA = 118.0
EXPOSURE_EV_ABSOLUTE_THRESHOLD = 1.0
CLIPPED_WHITE_LUMA = 250.0
CLIPPED_BLACK_LUMA = 5.0
CLIPPED_WHITE_RATIO_LIMIT = 0.20
CLIPPED_BLACK_RATIO_LIMIT = 0.20
OVEREXPOSED_EV_LIMIT = 1.5
EXPOSURE_JUMP_EV = 0.7

RELATIVE_EV_THRESHOLD = 0.6

MOTION_STATIC_THRESHOLD = 0.35
MOTION_FAST_THRESHOLD = 2.5

WB_DRIFT_RATIO_THRESHOLD = 0.12
WB_SLOW_MOTION_MAX = 0.6

OCCLUSION_CENTER_MOTION_MIN = 1.5
OCCLUSION_CENTER_MOTION_RATIO = 1.3
OCCLUSION_CONTRAST_CHANGE = 0.35
OCCLUSION_LUMA_SHIFT = 20.0
OCCLUSION_MIN_SIGNALS = 2
OCCLUSION_MIN_DURATION_SEC = 0.6
OCCLUSION_MIN_CONSECUTIVE_FRAMES = 3

DEFAULT_SKIP_LONG_SEC = 180.0

MOTION_CACHE_SCHEMA_VERSION = "v0.3.1"
CACHE_DIR_ENV = "CAPCUT_MOTION_CACHE_DIR"
DEFAULT_CACHE_DIRNAME = ".capcut-skill"
DEFAULT_CACHE_SUBDIR = "motion_cache"
DEFAULT_WORKERS = 2
STDERR_CAPTURE_LIMIT = 64 * 1024

MOTION_MANIFEST_KEYS = (
    "stability",
    "stability_score",
    "needs_stabilize",
    "jitter_score",
    "exposure_ev",
    "exposure_alert",
    "backlit_underexposed",
    "relative_exposure_jump_ev",
    "occlusion_suspected",
    "occlusion_timestamps",
    "wb_drift_suspected",
    "skipped_long",
    "skipped_excluded",
    "skip_reason",
    "best_exposure_segment",
    "virtual_segments",
)

LONG_TAKE_MIN_DURATION = 25.0
LONG_TAKE_MAX_MOTION = 2.0
HIGHLIGHT_CHUNK_SECONDS = 8.0

JITTER_BAND_LOW = 2.0
JITTER_BAND_HIGH = 8.0
MODERATE_JITTER_THRESHOLD = 0.5
SEVERE_JITTER_THRESHOLD = 3.5
SPARSE_MAX_CORNERS = 100
SPARSE_QUALITY_LEVEL = 0.01
SPARSE_MIN_DISTANCE = 7.0
MIN_VALID_PAIR_RATIO = 0.30
MIN_TRACKED_POINTS = 4.0
SPARSE_BLUR_VAR_MIN = 20.0

# 纯相位稳段安全内缩与完整运镜判定
SAFE_EDGE_INSET_SEC = 0.28
SAFE_MIN_USABLE_SEC = 0.8
COMPLETE_MOTION_MIN_SAFE_SEC = 1.5
NON_PURE_PHASES = {"transition", "mixed_motion", "oscillating"}
MOTION_UNIFORM_CV_LIMIT = 0.6
MOTION_DIRECTION_COS_MIN = 0.5

# 方向一致性 / 反转抽动检测与 3 帧相位时序平滑
PHASE_SMOOTH_WINDOW = 3
OSCILLATING_MIN_MOTION = 0.25
OSCILLATING_LOW_CONSISTENCY = 0.35
OSCILLATING_CONSISTENCY_MAX = 0.5
OSCILLATING_MIN_REVERSALS = 2
OSCILLATING_MIN_DIRECTION_FRAMES = 4
OSCILLATING_SCORE_MULTIPLIER = 0.25
OSCILLATING_SCORE_CAP = 25.0
SEGMENT_JITTER_PENALTY_SCALE = 2.0

# 平滑单向揭示摇镜防误杀（速度归一化减罚 + 稀疏/稠密交叉验证）
SMOOTH_PAN_MIN_CONSISTENCY = 0.85
SMOOTH_PAN_MAX_REVERSALS = 1
SMOOTH_PAN_JITTER_ALLOWANCE_RATIO = 0.22
SMOOTH_PAN_JITTER_ALLOWANCE_CAP = 1.2
SMOOTH_PAN_FALSE_POSITIVE_JITTER_MAX = 1.8
SMOOTH_PAN_MIN_SEGMENT_SEC = 1.0
SMOOTH_PAN_MIN_TRAJECTORY_PX = 15.0
SMOOTH_PAN_STABILITY_FLOOR = 80.0

# 背光黑主体检测（仅作亮度可见性记录，不参与曝光/防抖判定）
FOREGROUND_ROI_HEIGHT_RATIO = 0.35
FOREGROUND_ROI_WIDTH_RATIO = 0.25
FOREGROUND_ROI_TOP_RATIO = 0.50
BACKLIT_FG_LUMA_MAX = 60.0
BACKLIT_FG_RATIO_MAX = 0.6
BACKLIT_LUMA_DIFF_MIN = 30.0
BACKLIT_TOP15_LUMA_MIN = 165.0
BACKLIT_KEY_MIN_DURATION = 0.75
BACKLIT_KEY_EXCLUDED_PHASES = {"transition", "mixed_motion", "oscillating"}
LUMA_SAMPLE_FPS = 1.0
LUMA_SAMPLE_WIDTH = 64

LOG_HDR_TRANSFERS = {
    "arib-std-b67",
    "smpte2084",
    "smpte428",
    "smpte428_1",
    "smpte428-1",
    "log",
    "log2",
    "log3",
    "s-log",
    "slog",
    "slog2",
    "slog3",
}

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts",
    ".mts", ".m2ts", ".wmv", ".mpg", ".mpeg", ".3gp",
}

__all__ = [
    "MotionError",
    "MotionTimeoutError",
    "DENSE_FPS",
    "DENSE_WIDTH",
    "SPARSE_FPS",
    "SPARSE_WIDTH",
    "parse_probe_payload",
    "probe_video",
    "iter_decoded_frames",
    "sample_luma_frames",
    "compute_exposure_ev",
    "classify_phase",
    "detect_occlusion",
    "compute_jitter_score",
    "classify_stability",
    "compute_stability_score",
    "summarize_dense",
    "analyze_dense_frames",
    "summarize_sparse",
    "analyze_sparse_frames",
    "analyze_video_frames",
    "apply_relative_exposure",
    "analyze_video",
    "analyze_dir",
    "merge_motion_into_manifest",
    "MOTION_CACHE_SCHEMA_VERSION",
    "CACHE_DIR_ENV",
    "DEFAULT_CACHE_DIRNAME",
    "DEFAULT_CACHE_SUBDIR",
    "DEFAULT_WORKERS",
    "main",
]


class MotionError(BrainError):
    """光流与画质信号分析失败。"""


class MotionTimeoutError(MotionError):
    """单文件解码超过超时预算被强制终止。"""

    def __init__(self, source: PathLike, timeout_sec: float) -> None:
        self.path = str(source)
        try:
            self.timeout_sec: Optional[float] = float(timeout_sec)
        except (TypeError, ValueError):
            self.timeout_sec = None
        seconds = f"{self.timeout_sec:g}" if self.timeout_sec is not None else "?"
        super().__init__(f"单文件解码超时（{seconds}s，文件 {self.path}）")


# ---------------------------------------------------------------- 基础工具


def _require_deps() -> None:
    """检查 numpy 与 opencv-python 依赖，缺失时给出环境手册锚点提示。"""
    missing: List[str] = []
    if np is None:
        missing.append("numpy")
    if cv2 is None:
        missing.append("opencv-python")
    if missing:
        raise MotionError(
            f"缺少 {' 与 '.join(missing)}，无法执行光流分析；"
            "请按 skills/ENV_SETUP.md#python-deps 安装 opencv-python 与 numpy 后重试。"
        )


def _round(value: Any, digits: int = 3) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(result):
        return 0.0
    return round(result, digits)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        result = float(text)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _to_int(value: Any) -> Optional[int]:
    number = _to_float(value)
    if number is None:
        return None
    return int(round(number))


# ---------------------------------------------------------------- 视频探测


def _normalize_rotation(value: Any) -> int:
    number = _to_float(value)
    if number is None:
        return 0
    return int(round(number)) % 360


def _extract_rotation(stream: Mapping[str, Any]) -> float:
    side_data_list = stream.get("side_data_list")
    if isinstance(side_data_list, list):
        for item in side_data_list:
            if isinstance(item, Mapping) and item.get("rotation") is not None:
                value = _to_float(item.get("rotation"))
                if value is not None:
                    return value
    tags = stream.get("tags")
    if isinstance(tags, Mapping):
        for key in ("rotate", "rotation"):
            if key in tags and tags.get(key) is not None:
                value = _to_float(tags.get(key))
                if value is not None:
                    return value
    return 0.0


def _parse_frame_rate(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in ("0/0", "N/A"):
        return None
    if "/" in text:
        numerator, _, denominator = text.partition("/")
        num = _to_float(numerator)
        den = _to_float(denominator)
        if num is None or den is None or den == 0:
            return None
        fps = num / den
    else:
        parsed = _to_float(text)
        if parsed is None:
            return None
        fps = parsed
    if fps <= 0 or not math.isfinite(fps):
        return None
    return round(fps, 3)


def _is_attached_pic(stream: Mapping[str, Any]) -> bool:
    disposition = stream.get("disposition")
    if isinstance(disposition, Mapping):
        flag = disposition.get("attached_pic", 0)
        try:
            if int(flag) == 1:
                return True
        except (TypeError, ValueError):
            if bool(flag):
                return True
    return False


def _is_log_or_hdr(color_transfer: Any) -> bool:
    text = str(color_transfer or "").strip().lower()
    if not text:
        return False
    if text in LOG_HDR_TRANSFERS:
        return True
    return ("log" in text) or ("hlg" in text)


def parse_probe_payload(payload: Mapping[str, Any], path: Optional[PathLike] = None) -> Dict[str, Any]:
    """解析 ffprobe JSON，输出显示宽高（含 rotation=90/270 交换）、时长、color_transfer。"""
    if not isinstance(payload, Mapping):
        raise MotionError("ffprobe 输出不是 JSON 对象")
    streams = payload.get("streams")
    if not isinstance(streams, list):
        streams = []
    fmt = payload.get("format")
    if not isinstance(fmt, Mapping):
        fmt = {}
    videos = [
        s for s in streams
        if isinstance(s, Mapping) and s.get("codec_type") == "video" and not _is_attached_pic(s)
    ]
    video = videos[0] if videos else {}

    coded_width = _to_int(video.get("width"))
    coded_height = _to_int(video.get("height"))
    rotation = _normalize_rotation(_extract_rotation(video)) if video else 0
    if coded_width and coded_height and rotation % 180 == 90:
        width, height = coded_height, coded_width
    else:
        width, height = coded_width, coded_height

    duration = _to_float(fmt.get("duration"))
    if duration is None and video:
        duration = _to_float(video.get("duration"))
    if duration is not None and duration <= 0:
        duration = None

    color_transfer = video.get("color_transfer")
    if not color_transfer:
        tags = video.get("tags")
        if isinstance(tags, Mapping):
            for key in ("color_transfer", "color_transfer_characteristics"):
                if tags.get(key):
                    color_transfer = tags.get(key)
                    break
    color_transfer_text = str(color_transfer).strip() if color_transfer else None
    if color_transfer_text in ("", "unknown", "N/A"):
        color_transfer_text = None

    fps = None
    if video:
        fps = _parse_frame_rate(video.get("avg_frame_rate"))
        if fps is None:
            fps = _parse_frame_rate(video.get("r_frame_rate"))

    return {
        "path": str(path) if path is not None else "",
        "width": width,
        "height": height,
        "coded_width": coded_width,
        "coded_height": coded_height,
        "rotation": rotation,
        "duration": duration,
        "fps": fps,
        "color_transfer": color_transfer_text,
        "is_log_or_hdr": bool(_is_log_or_hdr(color_transfer_text)),
    }


def probe_video(
    media_path: PathLike,
    *,
    ffprobe: Optional[str] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """调用独立版 ffprobe 读取宽高/旋转/时长/color_transfer。"""
    source = Path(media_path)
    if not source.is_file():
        raise MotionError(f"找不到视频文件：{source}")
    try:
        executable = ffprobe or find_ffprobe()
    except BrainError as exc:
        raise MotionError(str(exc)) from exc
    command = [
        executable,
        "-v", "error",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(source),
    ]
    try:
        proc = run_command(command, timeout=timeout)
    except Exception as exc:
        raise MotionError(f"调用 ffprobe 失败：{exc}") from exc
    if proc.returncode != 0:
        detail = decode_utf8(proc.stderr).strip()[:500]
        raise MotionError(f"ffprobe 探测失败（退出码 {proc.returncode}）：{detail}")
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MotionError(f"ffprobe 输出无法解析为 JSON：{exc}") from exc
    return parse_probe_payload(payload, path=source)


# ---------------------------------------------------------------- 流式解码


def _scaled_even_height(display_width: int, display_height: int, target_width: int) -> int:
    if display_width <= 0 or display_height <= 0 or target_width <= 0:
        return 2
    raw = float(display_height) * float(target_width) / float(display_width)
    return max(2, int(round(raw / 2.0)) * 2)


def _read_exact(stream: Any, size: int) -> Optional[bytes]:
    chunks: List[bytes] = []
    remaining = int(size)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _resolve_file_timeout_sec(
    duration: Any,
    file_timeout_sec: Optional[float],
) -> Optional[float]:
    """解析单文件解码超时预算：显式正数直用、<=0 关闭、None 按片长动态上限。"""
    if file_timeout_sec is not None:
        try:
            explicit = float(file_timeout_sec)
        except (TypeError, ValueError):
            explicit = None
        if explicit is not None and math.isfinite(explicit):
            if explicit <= 0:
                return None
            return explicit
    try:
        dur = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        dur = None
    if dur is not None and math.isfinite(dur) and dur > 0:
        return min(360.0, max(90.0, dur * 4.0 + 45.0))
    return 180.0


def _supports_timeout_kwarg(func: Any) -> bool:
    """判断目标可调用对象是否接受 timeout_sec 关键字（兼容既有测试 monkeypatch mock）。"""
    target = func
    side_effect = getattr(func, "side_effect", None)
    if callable(side_effect):
        target = side_effect
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return True
    params = signature.parameters
    if "timeout_sec" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_with_optional_timeout(
    func: Any,
    *args: Any,
    timeout_sec: Optional[float] = None,
    **kwargs: Any,
) -> Any:
    if timeout_sec is not None and _supports_timeout_kwarg(func):
        return func(*args, timeout_sec=timeout_sec, **kwargs)
    return func(*args, **kwargs)


def iter_decoded_frames(
    media_path: PathLike,
    out_width: int,
    out_height: int,
    fps: float,
    *,
    ffmpeg: Optional[str] = None,
    timeout_sec: Optional[float] = None,
) -> Iterator[Any]:
    """用独立版 ffmpeg stdout 管道流式逐帧解码为 BGR24 帧（不整片入内存/不拷贝 %TEMP%）。

    stderr 由守护线程并发持续排空（仅保留上限 64KB 摘要）避免双向管道死锁；
    timeout_sec > 0 时由看门狗在超时后强杀子进程并抛出 MotionTimeoutError。
    """
    _require_deps()
    source = Path(media_path)
    if not source.is_file():
        raise MotionError(f"找不到视频文件：{source}")
    width = int(out_width)
    height = int(out_height)
    if width <= 0 or height <= 0:
        raise MotionError(f"无效的解码输出尺寸：{width}x{height}")
    if fps <= 0:
        raise MotionError(f"无效的解码采样帧率：{fps}")
    try:
        executable = ffmpeg or find_ffmpeg()
    except BrainError as exc:
        raise MotionError(str(exc)) from exc
    command = [
        executable,
        "-hide_banner",
        "-loglevel", "error",
        "-nostats",
        "-nostdin",
        "-i", str(source),
        "-an",
        "-vf", f"fps={fps},scale={width}:{height}:flags=bilinear",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if sys.platform == "win32" else 0
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
    except OSError as exc:
        raise MotionError(f"启动 ffmpeg 解码失败：{exc}") from exc

    frame_bytes = width * height * 3
    timeout_value: Optional[float] = None
    if timeout_sec is not None:
        try:
            candidate = float(timeout_sec)
        except (TypeError, ValueError):
            candidate = None
        if candidate is not None and math.isfinite(candidate) and candidate > 0:
            timeout_value = candidate

    stderr_chunks: List[bytes] = []
    stderr_size = 0
    stderr_lock = threading.Lock()

    def _drain_stderr() -> None:
        nonlocal stderr_size
        stream = proc.stderr
        if stream is None:
            return
        read_fn = getattr(stream, "read1", None) or stream.read
        try:
            while True:
                chunk = read_fn(4096)
                if not chunk:
                    break
                with stderr_lock:
                    if stderr_size < STDERR_CAPTURE_LIMIT:
                        remaining = STDERR_CAPTURE_LIMIT - stderr_size
                        piece = chunk[:remaining]
                        stderr_chunks.append(piece)
                        stderr_size += len(piece)
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, name="motion-stderr-drain", daemon=True)
    stderr_thread.start()

    timed_out = threading.Event()
    timer: Optional[threading.Timer] = None
    if timeout_value is not None:
        def _on_timeout() -> None:
            timed_out.set()
            try:
                proc.kill()
            except Exception:
                pass

        timer = threading.Timer(timeout_value, _on_timeout)
        timer.daemon = True
        timer.start()

    stderr_text = ""
    try:
        while True:
            if timed_out.is_set():
                raise MotionTimeoutError(source, timeout_value or 0.0)
            try:
                buf = _read_exact(proc.stdout, frame_bytes)
            except Exception as exc:
                if timed_out.is_set():
                    raise MotionTimeoutError(source, timeout_value or 0.0) from exc
                raise MotionError(f"读取 ffmpeg 解码管道失败（文件 {source}）：{exc}") from exc
            if timed_out.is_set():
                raise MotionTimeoutError(source, timeout_value or 0.0)
            if buf is None:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy()
        if timed_out.is_set():
            raise MotionTimeoutError(source, timeout_value or 0.0)
        stderr_thread.join(timeout=2.0)
        with stderr_lock:
            stderr_text = decode_utf8(b"".join(stderr_chunks))
        returncode = proc.wait()
        if returncode != 0:
            raise MotionError(
                f"ffmpeg 解码失败（退出码 {returncode}，文件 {source}）：{stderr_text.strip()[:500]}"
            )
    finally:
        if timer is not None:
            timer.cancel()
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        if stderr_thread.is_alive():
            stderr_thread.join(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


def sample_luma_frames(
    media_path: PathLike,
    *,
    ffmpeg: Optional[str] = None,
    ffprobe: Optional[str] = None,
    fps: float = LUMA_SAMPLE_FPS,
    width: int = LUMA_SAMPLE_WIDTH,
    height: Optional[int] = None,
    timeout_sec: Optional[float] = None,
) -> List[Dict[str, float]]:
    """用 ffmpeg 管道低采样率读取单帧，计算全图灰度中位数 luma_samples。"""
    _require_deps()
    source = Path(media_path)
    if not source.is_file():
        raise MotionError(f"找不到视频文件：{source}")
    target_width = int(width)
    target_height = height
    if target_height is None or int(target_height) <= 0:
        meta = probe_video(source, ffprobe=ffprobe)
        display_width = meta.get("width")
        display_height = meta.get("height")
        if not display_width or not display_height:
            raise MotionError(f"无法获取视频显示宽高：{source}")
        target_height = _scaled_even_height(
            int(display_width), int(display_height), target_width
        )
    samples: List[Dict[str, float]] = []
    for index, raw in enumerate(
        _call_with_optional_timeout(
            iter_decoded_frames,
            source,
            target_width,
            int(target_height),
            float(fps),
            ffmpeg=ffmpeg,
            timeout_sec=timeout_sec,
        )
    ):
        frame = _as_bgr_frame(raw)
        b = frame[:, :, 0].astype(np.float32)
        g = frame[:, :, 1].astype(np.float32)
        r = frame[:, :, 2].astype(np.float32)
        luma = 0.114 * b + 0.587 * g + 0.299 * r
        samples.append(
            {
                "sec": _round(float(index) / float(fps), 3),
                "luma": _round(float(np.median(luma)), 3),
            }
        )
    return samples


# ---------------------------------------------------------------- 稠密光流与帧内统计

def _as_bgr_frame(frame: Any) -> Any:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise MotionError(f"不支持的帧数据形状：{getattr(arr, 'shape', None)}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def compute_exposure_ev(median_luma: Any) -> float:
    """以 18% 中灰约 118 为基准，由中位亮度粗估曝光偏差 EV。"""
    try:
        value = float(median_luma)
    except (TypeError, ValueError):
        return -8.0
    if not math.isfinite(value):
        return -8.0
    value = max(1.0, value)
    ev = math.log2(value / EXPOSURE_REFERENCE_LUMA)
    return float(_clamp(ev, -8.0, 4.0))


def _center_bounds(height: int, width: int) -> Tuple[int, int, int, int]:
    y0 = height // 4
    y1 = max(y0 + 1, (height * 3) // 4)
    x0 = width // 4
    x1 = max(x0 + 1, (width * 3) // 4)
    y1 = min(height, y1)
    x1 = min(width, x1)
    return y0, y1, x0, x1


def _foreground_bounds(height: int, width: int) -> Tuple[int, int, int, int]:
    """前景中心/中下部主体 ROI（高度约 35%、宽度约 25%）。"""
    roi_h = max(1, int(round(float(height) * FOREGROUND_ROI_HEIGHT_RATIO)))
    roi_w = max(1, int(round(float(width) * FOREGROUND_ROI_WIDTH_RATIO)))
    y0 = int(round(float(height) * FOREGROUND_ROI_TOP_RATIO))
    y0 = max(0, min(height - 1, y0))
    y1 = min(height, max(y0 + 1, y0 + roi_h))
    x0 = max(0, (width - roi_w) // 2)
    x1 = min(width, max(x0 + 1, x0 + roi_w))
    return y0, y1, x0, x1


def _frame_stats(frame: Any, gray: Any) -> Dict[str, float]:
    height, width = int(frame.shape[0]), int(frame.shape[1])
    b = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    r = frame[:, :, 2].astype(np.float32)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    median_luma = float(np.median(luma))
    clipped_white = float(np.mean(luma >= CLIPPED_WHITE_LUMA))
    clipped_black = float(np.mean(luma <= CLIPPED_BLACK_LUMA))
    mean_r = float(r.mean())
    mean_b = float(b.mean())
    rb_ratio = (mean_r + 1.0) / (mean_b + 1.0)
    y0, y1, x0, x1 = _center_bounds(height, width)
    center_luma = float(luma[y0:y1, x0:x1].mean())
    global_luma = float(luma.mean())
    fy0, fy1, fx0, fx1 = _foreground_bounds(height, width)
    fg_luma = luma[fy0:fy1, fx0:fx1]
    fg_median_luma = float(np.median(fg_luma)) if fg_luma.size else median_luma
    fg_p25_luma = float(np.percentile(fg_luma, 25.0)) if fg_luma.size else fg_median_luma
    top15_luma = float(np.percentile(luma, 85.0))
    center_gray = gray[y0:y1, x0:x1]
    center_contrast = float(center_gray.std())
    mask = np.ones((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = False
    if bool(mask.any()):
        edge_gray = gray[mask]
    else:
        edge_gray = gray.reshape(-1)
    edge_contrast = float(edge_gray.std())
    return {
        "median_luma": median_luma,
        "ev": compute_exposure_ev(median_luma),
        "clipped_white_ratio": clipped_white,
        "clipped_black_ratio": clipped_black,
        "rb_ratio": rb_ratio,
        "center_contrast": center_contrast,
        "edge_contrast": edge_contrast,
        "center_luma": center_luma,
        "global_luma": global_luma,
        "fg_median_luma": fg_median_luma,
        "fg_p25_luma": fg_p25_luma,
        "top15_luma": top15_luma,
    }


def classify_phase(center_motion: float, edge_motion: float, global_motion: float) -> str:
    """中心区 vs 边缘背景区相位分离分类。"""
    center = float(center_motion)
    edge = float(edge_motion)
    total = float(global_motion)
    if total < MOTION_STATIC_THRESHOLD:
        return "static"
    if center >= 0.8 and center >= edge * 1.5:
        return "center_motion"
    if edge >= center * 0.8:
        return "slow_pan" if total < MOTION_FAST_THRESHOLD else "fast_pan"
    return "mixed_motion"


def _collect_dense_signals(frames: Iterable[Any], fps: float) -> List[Dict[str, Any]]:
    signals: List[Dict[str, Any]] = []
    prev_gray: Optional[Any] = None
    for index, raw in enumerate(frames):
        frame = _as_bgr_frame(raw)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        stats = _frame_stats(frame, gray)
        center_motion = 0.0
        edge_motion = 0.0
        global_motion = 0.0
        motion_dx = 0.0
        motion_dy = 0.0
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            magnitude = np.hypot(flow[:, :, 0], flow[:, :, 1]).astype(np.float32)
            scale = float(DENSE_WIDTH) / float(width) if width > 0 else 1.0
            magnitude = magnitude * scale
            y0, y1, x0, x1 = _center_bounds(height, width)
            center_motion = float(magnitude[y0:y1, x0:x1].mean())
            mask = np.ones((height, width), dtype=bool)
            mask[y0:y1, x0:x1] = False
            if bool(mask.any()):
                edge_motion = float(magnitude[mask].mean())
            else:
                edge_motion = float(magnitude.mean())
            global_motion = float(magnitude.mean())
            motion_dx = float(flow[:, :, 0].mean())
            motion_dy = float(flow[:, :, 1].mean())
        phase = classify_phase(center_motion, edge_motion, global_motion)
        signal: Dict[str, Any] = {
            "index": index,
            "time_sec": float(index) / float(fps),
            "phase": phase,
            "center_motion": center_motion,
            "edge_motion": edge_motion,
            "global_motion": global_motion,
            "motion_dx": motion_dx,
            "motion_dy": motion_dy,
        }
        signal.update(stats)
        signals.append(signal)
        prev_gray = gray
    return signals


def detect_occlusion(
    signals: Sequence[Mapping[str, Any]],
    *,
    min_signals: int = OCCLUSION_MIN_SIGNALS,
    fps: float = DENSE_FPS,
    min_duration_sec: float = OCCLUSION_MIN_DURATION_SEC,
) -> Dict[str, Any]:
    """三信号联合判别路人遮挡：中心运动异常 / 中心对比度突变 / 中心亮度突变。

    仅在连续覆盖时长 >= min_duration_sec（按 fps 换算且至少连续 3 帧）时
    才记为遮挡候选，滤掉 1 帧 PPT 翻页等瞬变误报；只标候选与时间戳，不删原片。
    """
    if not signals:
        return {"occlusion_suspected": False, "occlusion_timestamps": [], "occlusion_events": []}
    center_contrasts = [float(s.get("center_contrast", 0.0)) for s in signals]
    center_lumas = [float(s.get("center_luma", 0.0)) for s in signals]
    baseline_contrast = float(np.median(center_contrasts)) if center_contrasts else 0.0
    baseline_luma = float(np.median(center_lumas)) if center_lumas else 0.0
    try:
        fps_value = float(fps)
    except (TypeError, ValueError):
        fps_value = DENSE_FPS
    if not math.isfinite(fps_value) or fps_value <= 0:
        fps_value = DENSE_FPS
    try:
        min_duration = float(min_duration_sec)
    except (TypeError, ValueError):
        min_duration = OCCLUSION_MIN_DURATION_SEC
    required_frames = max(
        OCCLUSION_MIN_CONSECUTIVE_FRAMES,
        int(math.ceil(max(0.0, min_duration) * fps_value - 1e-9)),
    )
    matched_events: List[Optional[Dict[str, Any]]] = []
    for index, signal in enumerate(signals):
        if index == 0:
            matched_events.append(None)
            continue
        center_motion = float(signal.get("center_motion", 0.0))
        edge_motion = float(signal.get("edge_motion", 0.0))
        center_contrast = float(signal.get("center_contrast", 0.0))
        center_luma = float(signal.get("center_luma", 0.0))
        matched: List[str] = []
        if (
            center_motion >= OCCLUSION_CENTER_MOTION_MIN
            and center_motion >= edge_motion * OCCLUSION_CENTER_MOTION_RATIO
        ):
            matched.append("center_motion")
        if (
            baseline_contrast > 1e-3
            and abs(center_contrast - baseline_contrast) / baseline_contrast >= OCCLUSION_CONTRAST_CHANGE
        ):
            matched.append("center_contrast_change")
        if abs(center_luma - baseline_luma) >= OCCLUSION_LUMA_SHIFT:
            matched.append("center_luma_shift")
        if len(matched) >= int(min_signals):
            timestamp = _round(signal.get("time_sec", float(index)), 3)
            matched_events.append(
                {
                    "time_sec": timestamp,
                    "signals": matched,
                    "center_motion": _round(center_motion, 3),
                    "edge_motion": _round(edge_motion, 3),
                    "center_contrast": _round(center_contrast, 3),
                    "center_luma": _round(center_luma, 3),
                }
            )
        else:
            matched_events.append(None)

    timestamps: List[float] = []
    events: List[Dict[str, Any]] = []
    run: List[Dict[str, Any]] = []
    for event in matched_events + [None]:
        if event is not None:
            run.append(event)
            continue
        if len(run) >= required_frames:
            for item in run:
                timestamps.append(float(item["time_sec"]))
                events.append(dict(item))
        run = []
    return {
        "occlusion_suspected": bool(timestamps),
        "occlusion_timestamps": timestamps,
        "occlusion_events": events,
    }


def summarize_dense(
    signals: Sequence[Mapping[str, Any]],
    fps: float,
    *,
    duration: Optional[float] = None,
    is_log_or_hdr: bool = False,
) -> Dict[str, Any]:
    """把逐帧稠密光流/统计信号汇总为虚拟子段、曝光、色温、遮挡与长空镜高光段。"""
    count = len(signals)
    if count == 0:
        raise MotionError("没有可分析的稠密光流帧")
    effective_duration = float(duration) if duration and duration > 0 else float(count) / float(fps)

    # 1) 虚拟子段（3 帧众数时序平滑逐帧相位标签，再按相位合并连续帧）
    smoothed_phases = _smooth_phase_sequence(signals)
    segments: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for index, signal in enumerate(signals):
        start = min(float(index) / float(fps), effective_duration)
        end = min(float(index + 1) / float(fps), effective_duration)
        if end < start:
            end = start
        phase = smoothed_phases[index]
        if current is None or current["phase_type"] != phase:
            if current is not None:
                segments.append(_finalize_segment(current, exposure_skipped=bool(is_log_or_hdr)))
            current = {
                "phase_type": phase,
                "start_sec": start,
                "end_sec": end,
                "_count": 1,
                "_sum_motion": float(signal.get("global_motion", 0.0)),
                "_sum_center": float(signal.get("center_motion", 0.0)),
                "_sum_edge": float(signal.get("edge_motion", 0.0)),
                "_sum_ev": float(signal.get("ev", 0.0)),
                "_sum_luma": float(signal.get("median_luma", 0.0)),
                "_sum_white": float(signal.get("clipped_white_ratio", 0.0)),
                "_sum_black": float(signal.get("clipped_black_ratio", 0.0)),
                "_motions": [float(signal.get("global_motion", 0.0))],
                "_dxs": [float(signal.get("motion_dx", 0.0))],
                "_dys": [float(signal.get("motion_dy", 0.0))],
                "_fg_medians": [_signal_fg_median(signal)],
                "_fg_p25s": [_signal_fg_p25(signal)],
                "_top15s": [_signal_top15(signal)],
            }
        else:
            current["end_sec"] = end
            current["_count"] += 1
            current["_sum_motion"] += float(signal.get("global_motion", 0.0))
            current["_sum_center"] += float(signal.get("center_motion", 0.0))
            current["_sum_edge"] += float(signal.get("edge_motion", 0.0))
            current["_sum_ev"] += float(signal.get("ev", 0.0))
            current["_sum_luma"] += float(signal.get("median_luma", 0.0))
            current["_sum_white"] += float(signal.get("clipped_white_ratio", 0.0))
            current["_sum_black"] += float(signal.get("clipped_black_ratio", 0.0))
            current["_motions"].append(float(signal.get("global_motion", 0.0)))
            current["_dxs"].append(float(signal.get("motion_dx", 0.0)))
            current["_dys"].append(float(signal.get("motion_dy", 0.0)))
            current["_fg_medians"].append(_signal_fg_median(signal))
            current["_fg_p25s"].append(_signal_fg_p25(signal))
            current["_top15s"].append(_signal_top15(signal))
    if current is not None:
        segments.append(_finalize_segment(current, exposure_skipped=bool(is_log_or_hdr)))

    # 2) 曝光指标
    frame_evs = [float(s.get("ev", 0.0)) for s in signals]
    median_lumas = [float(s.get("median_luma", 0.0)) for s in signals]
    clip_median_luma = float(np.median(median_lumas))
    exposure_ev = compute_exposure_ev(clip_median_luma)
    clipped_white_ratio = float(np.mean([float(s.get("clipped_white_ratio", 0.0)) for s in signals]))
    clipped_black_ratio = float(np.mean([float(s.get("clipped_black_ratio", 0.0)) for s in signals]))
    exposure_skipped = bool(is_log_or_hdr)
    exposure_alert: Optional[str] = None
    if not exposure_skipped and (
        abs(exposure_ev) >= EXPOSURE_EV_ABSOLUTE_THRESHOLD
        or clipped_white_ratio >= CLIPPED_WHITE_RATIO_LIMIT
        or clipped_black_ratio >= CLIPPED_BLACK_RATIO_LIMIT
    ):
        exposure_alert = "absolute"

    # 2.1) 背光黑主体检测：判定下沉到虚拟子段级，关键可用子段命中时提升至条级
    fg_lumas = [_signal_fg_median(s) for s in signals]
    fg_p25_lumas = [_signal_fg_p25(s) for s in signals]
    top15_lumas = [_signal_top15(s) for s in signals]
    fg_median_luma = float(np.median(fg_lumas)) if fg_lumas else 0.0
    fg_p25_luma = float(np.median(fg_p25_lumas)) if fg_p25_lumas else fg_median_luma
    top15_luma = float(np.median(top15_lumas)) if top15_lumas else clip_median_luma
    luma_samples = [
        {
            "sec": _round(float(s.get("time_sec", float(idx) / float(fps))), 3),
            "luma": _round(float(s.get("median_luma", 0.0)), 3),
        }
        for idx, s in enumerate(signals)
    ]
    backlit_underexposed = bool(
        any(
            seg.get("backlit_underexposed") and _is_key_backlit_segment(seg)
            for seg in segments
        )
    )
    if backlit_underexposed and exposure_alert is None:
        exposure_alert = "backlit_underexposed"

    exposure_jumps: List[Dict[str, Any]] = []
    for index in range(1, count):
        delta = frame_evs[index] - frame_evs[index - 1]
        if abs(delta) >= EXPOSURE_JUMP_EV:
            exposure_jumps.append(
                {
                    "time_sec": _round(float(index) / float(fps), 3),
                    "delta_ev": _round(delta, 3),
                    "ev_before": _round(frame_evs[index - 1], 3),
                    "ev_after": _round(frame_evs[index], 3),
                }
            )

    overexposed_ranges: List[Dict[str, Any]] = []
    range_start: Optional[int] = None
    max_ratio = 0.0
    max_ev = -99.0
    for index, signal in enumerate(signals):
        white_ratio = float(signal.get("clipped_white_ratio", 0.0))
        ev = float(signal.get("ev", 0.0))
        is_over = white_ratio >= CLIPPED_WHITE_RATIO_LIMIT or ev >= OVEREXPOSED_EV_LIMIT
        if is_over:
            if range_start is None:
                range_start = index
                max_ratio = 0.0
                max_ev = -99.0
            max_ratio = max(max_ratio, white_ratio)
            max_ev = max(max_ev, ev)
        elif range_start is not None:
            overexposed_ranges.append(
                {
                    "start_sec": _round(float(range_start) / float(fps), 3),
                    "end_sec": _round(min(float(index) / float(fps), effective_duration), 3),
                    "max_clipped_white_ratio": _round(max_ratio, 4),
                    "max_ev": _round(max_ev, 3),
                }
            )
            range_start = None
    if range_start is not None:
        overexposed_ranges.append(
            {
                "start_sec": _round(float(range_start) / float(fps), 3),
                "end_sec": _round(min(float(count) / float(fps), effective_duration), 3),
                "max_clipped_white_ratio": _round(max_ratio, 4),
                "max_ev": _round(max_ev, 3),
            }
        )

    # 3) 光流联动色温漂移（仅静止或极缓微移帧判别，防运镜换色误杀）
    wb_drift_timestamps: List[float] = []
    for index in range(1, count):
        prev_ratio = float(signals[index - 1].get("rb_ratio", 0.0))
        curr_ratio = float(signals[index].get("rb_ratio", 0.0))
        if prev_ratio <= 1e-6:
            continue
        relative_change = abs(curr_ratio - prev_ratio) / prev_ratio
        motion = float(signals[index].get("global_motion", 0.0))
        if relative_change >= WB_DRIFT_RATIO_THRESHOLD and motion <= WB_SLOW_MOTION_MAX:
            wb_drift_timestamps.append(_round(float(index) / float(fps), 3))

    # 4) 三信号联合遮挡
    occlusion = detect_occlusion(signals, fps=fps)

    # 5) 长空镜高光稳段拆分
    mean_motion = float(np.mean([float(s.get("global_motion", 0.0)) for s in signals]))
    highlight_segments: List[Dict[str, Any]] = []
    if effective_duration >= LONG_TAKE_MIN_DURATION and mean_motion <= LONG_TAKE_MAX_MOTION:
        chunk_count = max(1, int(math.ceil(effective_duration / HIGHLIGHT_CHUNK_SECONDS)))
        chunk_length = effective_duration / float(chunk_count)
        for chunk_index in range(chunk_count):
            start = chunk_index * chunk_length
            end = effective_duration if chunk_index == chunk_count - 1 else (chunk_index + 1) * chunk_length
            chunk_signals = [
                s
                for s in signals
                if start - 1e-9 <= float(s.get("time_sec", 0.0)) < end - 1e-9
            ]
            if not chunk_signals:
                chunk_signals = [
                    s
                    for s in signals
                    if start - 1e-9 <= float(s.get("time_sec", 0.0)) <= end + 1e-9
                ]
            values = [float(s.get("global_motion", 0.0)) for s in chunk_signals]
            motion_mean = float(np.mean(values)) if values else 0.0
            chunk_dxs = [float(s.get("motion_dx", 0.0)) for s in chunk_signals]
            chunk_dys = [float(s.get("motion_dy", 0.0)) for s in chunk_signals]
            chunk_jitter = _segment_jitter_score(values, chunk_dxs, chunk_dys)
            chunk_phase = "slow_pan" if motion_mean >= MOTION_STATIC_THRESHOLD else "static"
            chunk_consistency, chunk_reversals, _ = _direction_metrics(
                chunk_phase, values, chunk_dxs, chunk_dys
            )
            chunk_ev = (
                float(np.mean([float(s.get("ev", 0.0)) for s in chunk_signals]))
                if chunk_signals else 0.0
            )
            chunk_white = (
                float(np.mean([float(s.get("clipped_white_ratio", 0.0)) for s in chunk_signals]))
                if chunk_signals else 0.0
            )
            chunk_black = (
                float(np.mean([float(s.get("clipped_black_ratio", 0.0)) for s in chunk_signals]))
                if chunk_signals else 0.0
            )
            chunk_luma = (
                float(np.mean([float(s.get("median_luma", 0.0)) for s in chunk_signals]))
                if chunk_signals else 0.0
            )
            highlight_segments.append(
                {
                    "start_sec": _round(start, 3),
                    "end_sec": _round(end, 3),
                    "phase_type": "highlight",
                    "motion_magnitude": _round(motion_mean, 3),
                    "exposure_ev": _round(chunk_ev, 3),
                    "median_luma": _round(chunk_luma, 3),
                    "clipped_white_ratio": _round(chunk_white, 4),
                    "clipped_black_ratio": _round(chunk_black, 4),
                    "direction_consistency": _round(chunk_consistency, 3),
                    "direction_reversals": int(chunk_reversals),
                    "jitter_score": _round(chunk_jitter, 3),
                    "stability_score": _motion_stability_score(
                        motion_mean,
                        direction_consistency=chunk_consistency,
                        jitter_score=chunk_jitter,
                    ),
                    "candidate": True,
                }
            )

    # 6) 段内曝光择优排序（1 为最佳）与稳度标量
    for segment in segments:
        segment["stability_score"] = _motion_stability_score(
            float(segment.get("motion_magnitude", 0.0)),
            direction_consistency=float(segment.get("direction_consistency", 1.0)),
            jitter_score=float(segment.get("jitter_score", 0.0)),
            oscillating=segment.get("phase_type") == "oscillating",
            phase_type=str(segment.get("phase_type", "")),
            direction_reversals=int(segment.get("direction_reversals", 0)),
        )
    _assign_exposure_rank(segments)
    _assign_exposure_rank(highlight_segments)
    best_exposure_segment: Optional[Dict[str, Any]] = None
    pool = segments if segments else highlight_segments
    ranked = [seg for seg in pool if seg.get("exposure_rank") is not None]
    if ranked:
        best = min(ranked, key=lambda seg: int(seg.get("exposure_rank", 9999)))
        best_exposure_segment = {
            "start_sec": best.get("start_sec"),
            "end_sec": best.get("end_sec"),
            "phase_type": best.get("phase_type"),
            "exposure_ev": best.get("exposure_ev"),
            "exposure_rank": best.get("exposure_rank"),
        }

    return {
        "frames_analyzed": count,
        "virtual_segments": segments,
        "highlight_segments": highlight_segments,
        "best_exposure_segment": best_exposure_segment,
        "exposure_ev": _round(exposure_ev, 3),
        "median_luma": _round(clip_median_luma, 3),
        "clipped_white_ratio": _round(clipped_white_ratio, 4),
        "clipped_black_ratio": _round(clipped_black_ratio, 4),
        "exposure_alert": exposure_alert,
        "exposure_skipped": exposure_skipped,
        "backlit_underexposed": backlit_underexposed,
        "fg_median_luma": _round(fg_median_luma, 3),
        "fg_p25_luma": _round(fg_p25_luma, 3),
        "top15_luma": _round(top15_luma, 3),
        "luma_samples": luma_samples,
        "luma_sampled_only": False,
        "exposure_jumps": exposure_jumps,
        "overexposed_ranges": overexposed_ranges,
        "wb_drift_suspected": bool(wb_drift_timestamps),
        "wb_drift_timestamps": wb_drift_timestamps,
        "occlusion_suspected": bool(occlusion["occlusion_suspected"]),
        "occlusion_timestamps": list(occlusion["occlusion_timestamps"]),
        "occlusion_events": list(occlusion["occlusion_events"]),
        "motion_magnitude_mean": _round(mean_motion, 3),
    }


def _smooth_phase_sequence(signals: Sequence[Mapping[str, Any]]) -> List[str]:
    """对逐帧相位标签做 3 帧众数平滑，滤掉单帧微晃导致的相位毛刺。"""
    phases = [str(s.get("phase", "static")) for s in signals]
    count = len(phases)
    if count < PHASE_SMOOTH_WINDOW:
        return phases
    smoothed = list(phases)
    for index in range(count):
        left = phases[index - 1] if index - 1 >= 0 else None
        right = phases[index + 1] if index + 1 < count else None
        current = phases[index]
        if left is not None and right is not None and left == right and left != current:
            smoothed[index] = left
    return smoothed


def _signal_fg_median(signal: Mapping[str, Any]) -> float:
    return float(signal.get("fg_median_luma", signal.get("median_luma", 0.0)))


def _signal_fg_p25(signal: Mapping[str, Any]) -> float:
    fallback = signal.get("fg_median_luma", signal.get("median_luma", 0.0))
    return float(signal.get("fg_p25_luma", fallback))


def _signal_top15(signal: Mapping[str, Any]) -> float:
    return float(signal.get("top15_luma", signal.get("median_luma", 0.0)))


def _direction_metrics(
    phase_type: str,
    motions: Sequence[float],
    dxs: Sequence[float],
    dys: Sequence[float],
) -> Tuple[float, int, int]:
    """计算段内逐帧主流向一致性(0-1)、主方向反转次数与有效方向帧数。"""
    if phase_type == "static":
        return 1.0, 0, 0
    units: List[Tuple[float, float]] = []
    count = len(motions)
    for index in range(count):
        try:
            motion = float(motions[index])
            dx = float(dxs[index]) if index < len(dxs) else 0.0
            dy = float(dys[index]) if index < len(dys) else 0.0
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(motion) and math.isfinite(dx) and math.isfinite(dy)):
            continue
        if motion < OSCILLATING_MIN_MOTION:
            continue
        norm = math.hypot(dx, dy)
        if norm <= 1e-6:
            continue
        units.append((dx / norm, dy / norm))
    if len(units) < 2:
        return 1.0, 0, len(units)
    sum_x = sum(unit[0] for unit in units)
    sum_y = sum(unit[1] for unit in units)
    consistency = _clamp(math.hypot(sum_x, sum_y) / float(len(units)), 0.0, 1.0)
    reversals = 0
    for prev, curr in zip(units, units[1:]):
        if (prev[0] * curr[0] + prev[1] * curr[1]) < 0.0:
            reversals += 1
    return consistency, reversals, len(units)


def _segment_jitter_score(
    motions: Sequence[float],
    dxs: Sequence[float],
    dys: Sequence[float],
) -> float:
    """段级高频抖动残差：对逐帧运动矢量去线性匀速趋势后的 RMS 残差。"""
    count = len(motions)
    if count < 2:
        return 0.0
    vectors: List[Tuple[float, float]] = []
    for index in range(count):
        try:
            motion = float(motions[index])
            dx = float(dxs[index]) if index < len(dxs) else 0.0
            dy = float(dys[index]) if index < len(dys) else 0.0
        except (TypeError, ValueError):
            motion, dx, dy = 0.0, 0.0, 0.0
        if not (math.isfinite(motion) and math.isfinite(dx) and math.isfinite(dy)):
            motion, dx, dy = 0.0, 0.0, 0.0
        norm = math.hypot(dx, dy)
        if norm > 1e-6 and motion != 0.0:
            vectors.append((motion * dx / norm, motion * dy / norm))
        else:
            vectors.append((motion, 0.0))
    axis_values = (
        np.asarray([item[0] for item in vectors], dtype=np.float64),
        np.asarray([item[1] for item in vectors], dtype=np.float64),
    )
    total = 0.0
    axis_index = np.arange(count, dtype=np.float64)
    for values in axis_values:
        if count >= 3:
            try:
                coeff = np.polyfit(axis_index, values, 1)
                residual = values - np.polyval(coeff, axis_index)
            except Exception:
                residual = values - float(values.mean())
        else:
            residual = values - float(values.mean())
        total += float(np.mean(residual ** 2))
    return math.sqrt(total)


def _is_oscillating(
    phase_type: str,
    consistency: float,
    reversals: int,
    direction_frames: int,
) -> bool:
    """短时内明显往返抽动/方向反复反转判定。"""
    if phase_type in {"static", "transition", "mixed_motion", "oscillating"}:
        return False
    if direction_frames < OSCILLATING_MIN_DIRECTION_FRAMES:
        return False
    if consistency < OSCILLATING_LOW_CONSISTENCY and reversals >= 1:
        return True
    if reversals >= OSCILLATING_MIN_REVERSALS and consistency < OSCILLATING_CONSISTENCY_MAX:
        return True
    return False


def _backlit_hit(
    fg_median_luma: float,
    fg_p25_luma: float,
    top15_luma: float,
    median_luma: float,
    *,
    exposure_skipped: bool,
) -> bool:
    """背光黑主体判定：高亮背景 + 中下部暗主体（兼顾暗部低分位）。"""
    if exposure_skipped:
        return False
    dark_fg = min(float(fg_median_luma), float(fg_p25_luma))
    bg_is_bright = (
        top15_luma >= BACKLIT_TOP15_LUMA_MIN
        or (top15_luma / max(dark_fg, 1.0)) >= 2.5
        or (
            dark_fg <= median_luma * BACKLIT_FG_RATIO_MAX
            and (median_luma - dark_fg) >= BACKLIT_LUMA_DIFF_MIN
        )
    )
    fg_is_dark = (
        dark_fg <= BACKLIT_FG_LUMA_MAX
        or compute_exposure_ev(fg_median_luma) <= -EXPOSURE_EV_ABSOLUTE_THRESHOLD
    )
    return bool(
        bg_is_bright
        and fg_is_dark
        and (top15_luma - dark_fg) >= BACKLIT_LUMA_DIFF_MIN
    )


def _is_key_backlit_segment(segment: Mapping[str, Any]) -> bool:
    """判断命中背光的子段是否为可用于剪辑的关键子段（时长足够且非过渡/抽动）。"""
    if str(segment.get("phase_type", "")) in BACKLIT_KEY_EXCLUDED_PHASES:
        return False
    try:
        duration = float(segment.get("end_sec", 0.0)) - float(segment.get("start_sec", 0.0))
    except (TypeError, ValueError):
        return False
    return duration >= BACKLIT_KEY_MIN_DURATION - 1e-9


def _motion_stability_score(
    motion_magnitude: float,
    *,
    direction_consistency: float = 1.0,
    jitter_score: float = 0.0,
    oscillating: bool = False,
    phase_type: str = "",
    direction_reversals: int = 0,
) -> float:
    """按方向一致性与段级高频抖动残差综合输出 0-100 稳度（越高越稳）。

    平滑单向 fast_pan（高方向一致性、低折返）按运动幅值做速度归一化减罚，
    抵消缓起/缓停与近景视差带来的幅值残差；真实高频抖动或往返抽动仍重罚。
    """
    try:
        motion = float(motion_magnitude)
    except (TypeError, ValueError):
        motion = 0.0
    if not math.isfinite(motion) or motion < 0:
        motion = 0.0
    try:
        consistency = float(direction_consistency)
    except (TypeError, ValueError):
        consistency = 1.0
    if not math.isfinite(consistency):
        consistency = 1.0
    consistency = _clamp(consistency, 0.0, 1.0)
    try:
        jitter = float(jitter_score)
    except (TypeError, ValueError):
        jitter = 0.0
    if not math.isfinite(jitter) or jitter < 0:
        jitter = 0.0
    try:
        reversals = int(direction_reversals)
    except (TypeError, ValueError):
        reversals = 0
    effective_jitter = jitter
    if (
        not oscillating
        and str(phase_type) == "fast_pan"
        and consistency >= SMOOTH_PAN_MIN_CONSISTENCY
        and reversals <= SMOOTH_PAN_MAX_REVERSALS
    ):
        allowance = min(
            SMOOTH_PAN_JITTER_ALLOWANCE_CAP,
            motion * SMOOTH_PAN_JITTER_ALLOWANCE_RATIO,
        )
        effective_jitter = max(0.0, jitter - allowance)
    jitter_factor = _clamp(1.0 - effective_jitter / SEGMENT_JITTER_PENALTY_SCALE, 0.0, 1.0)
    score = 100.0 * consistency * jitter_factor
    if oscillating:
        score = min(score * OSCILLATING_SCORE_MULTIPLIER, OSCILLATING_SCORE_CAP)
    return round(_clamp(score, 0.0, 100.0), 2)


def _exposure_penalty(segment: Mapping[str, Any]) -> float:
    """亮度越接近中灰、死白/死黑占比越低，惩罚越小。"""
    ev = abs(float(segment.get("exposure_ev", 0.0)))
    white = max(0.0, float(segment.get("clipped_white_ratio", 0.0)))
    black = max(0.0, float(segment.get("clipped_black_ratio", 0.0)))
    return ev + white * 4.0 + black * 4.0


def _assign_exposure_rank(segments: List[Dict[str, Any]]) -> None:
    """为段列表写入 exposure_rank（1 为曝光最正常，依次向后）。"""
    if not segments:
        return
    order = sorted(
        range(len(segments)),
        key=lambda idx: (_exposure_penalty(segments[idx]), idx),
    )
    for rank, idx in enumerate(order, start=1):
        segments[idx]["exposure_rank"] = rank


def _is_uniform_unidirectional(
    phase_type: str,
    motions: Sequence[float],
    dxs: Sequence[float],
    dys: Sequence[float],
) -> bool:
    """判断纯相位段内是否单向连续匀速（用于完整运镜标记）。"""
    if phase_type in NON_PURE_PHASES:
        return False
    values = [float(m) for m in motions if math.isfinite(float(m))]
    if not values:
        return False
    if phase_type == "static":
        # 静止稳段：帧间运动始终处于静止阈值内且无突兀跳变
        return max(values) <= MOTION_STATIC_THRESHOLD * 1.5
    # 运镜段：允许首帧无上一帧参考导致 0 运动，其余帧应连续且速度平稳
    if values[0] <= 1e-6 and len(values) > 1:
        moving = values[1:]
    else:
        moving = values
    if len(moving) < 2:
        return False
    if any(v < MOTION_STATIC_THRESHOLD for v in moving):
        return False
    mean = sum(moving) / float(len(moving))
    if mean <= 0:
        return False
    variance = sum((v - mean) ** 2 for v in moving) / float(len(moving))
    if math.sqrt(variance) / mean > MOTION_UNIFORM_CV_LIMIT:
        return False
    vectors: List[Tuple[float, float]] = []
    for dx, dy in zip(dxs, dys):
        fx, fy = float(dx), float(dy)
        if math.isfinite(fx) and math.isfinite(fy) and math.hypot(fx, fy) > 1e-6:
            vectors.append((fx, fy))
    if vectors:
        mean_dx = sum(v[0] for v in vectors) / float(len(vectors))
        mean_dy = sum(v[1] for v in vectors) / float(len(vectors))
        mean_norm = math.hypot(mean_dx, mean_dy)
        if mean_norm <= 1e-6:
            return False
        for vx, vy in vectors:
            norm = math.hypot(vx, vy)
            if norm <= 1e-6:
                continue
            cos = (vx * mean_dx + vy * mean_dy) / (norm * mean_norm)
            if cos < MOTION_DIRECTION_COS_MIN:
                return False
    return True


def _finalize_segment(
    raw: Mapping[str, Any],
    *,
    exposure_skipped: bool = False,
) -> Dict[str, Any]:
    count = max(1, int(raw.get("_count", 1)))
    phase_type = str(raw.get("phase_type", "static"))
    start_sec = _round(raw.get("start_sec", 0.0), 3)
    end_sec = _round(raw.get("end_sec", 0.0), 3)
    motions = [float(m) for m in raw.get("_motions", [])]
    dxs = [float(d) for d in raw.get("_dxs", [])]
    dys = [float(d) for d in raw.get("_dys", [])]
    direction_consistency, direction_reversals, direction_frames = _direction_metrics(
        phase_type, motions, dxs, dys
    )
    oscillating = _is_oscillating(
        phase_type, direction_consistency, direction_reversals, direction_frames
    )
    if oscillating:
        phase_type = "oscillating"
    jitter_score = _segment_jitter_score(motions, dxs, dys)
    segment_median_luma = float(raw.get("_sum_luma", 0.0)) / float(count)
    fg_medians = [float(v) for v in raw.get("_fg_medians", [])]
    fg_p25s = [float(v) for v in raw.get("_fg_p25s", [])]
    top15s = [float(v) for v in raw.get("_top15s", [])]
    seg_fg_median = float(np.median(fg_medians)) if fg_medians else segment_median_luma
    seg_fg_p25 = float(np.median(fg_p25s)) if fg_p25s else seg_fg_median
    seg_top15 = float(np.median(top15s)) if top15s else segment_median_luma
    seg_backlit = _backlit_hit(
        seg_fg_median,
        seg_fg_p25,
        seg_top15,
        segment_median_luma,
        exposure_skipped=exposure_skipped,
    )
    safe_start_sec: Optional[float] = None
    safe_end_sec: Optional[float] = None
    if phase_type not in NON_PURE_PHASES:
        candidate_start = _round(float(raw.get("start_sec", 0.0)) + SAFE_EDGE_INSET_SEC, 3)
        candidate_end = _round(float(raw.get("end_sec", 0.0)) - SAFE_EDGE_INSET_SEC, 3)
        if (candidate_end - candidate_start) >= SAFE_MIN_USABLE_SEC:
            safe_start_sec = candidate_start
            safe_end_sec = candidate_end
    is_complete_motion = bool(
        not oscillating
        and safe_start_sec is not None
        and safe_end_sec is not None
        and (safe_end_sec - safe_start_sec) >= COMPLETE_MOTION_MIN_SAFE_SEC
        and _is_uniform_unidirectional(phase_type, motions, dxs, dys)
    )
    return {
        "phase_type": phase_type,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "safe_start_sec": safe_start_sec,
        "safe_end_sec": safe_end_sec,
        "is_complete_motion": is_complete_motion,
        "motion_magnitude": _round(float(raw.get("_sum_motion", 0.0)) / float(count), 3),
        "center_motion": _round(float(raw.get("_sum_center", 0.0)) / float(count), 3),
        "edge_motion": _round(float(raw.get("_sum_edge", 0.0)) / float(count), 3),
        "exposure_ev": _round(float(raw.get("_sum_ev", 0.0)) / float(count), 3),
        "median_luma": _round(segment_median_luma, 3),
        "clipped_white_ratio": _round(float(raw.get("_sum_white", 0.0)) / float(count), 4),
        "clipped_black_ratio": _round(float(raw.get("_sum_black", 0.0)) / float(count), 4),
        "direction_consistency": _round(direction_consistency, 3),
        "direction_reversals": int(direction_reversals),
        "jitter_score": _round(jitter_score, 3),
        "backlit_underexposed": bool(seg_backlit),
        "fg_median_luma": _round(seg_fg_median, 3),
        "fg_p25_luma": _round(seg_fg_p25, 3),
        "top15_luma": _round(seg_top15, 3),
    }


def analyze_dense_frames(
    frames: Iterable[Any],
    *,
    fps: float = DENSE_FPS,
    duration: Optional[float] = None,
    is_log_or_hdr: bool = False,
) -> Dict[str, Any]:
    """纯函数入口：注入合成 BGR numpy 帧列表做低采样率稠密光流与帧内统计。"""
    _require_deps()
    signals = _collect_dense_signals(frames, fps)
    if not signals:
        raise MotionError("没有可分析的视频帧")
    return summarize_dense(signals, fps, duration=duration, is_log_or_hdr=is_log_or_hdr)


# ---------------------------------------------------------------- 稀疏角点追踪与高频抖动


def _laplacian_variance_gray(gray: Any) -> float:
    arr = gray.astype(np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def compute_jitter_score(positions: Sequence[Any], fps: float) -> float:
    """对累积轨迹去线性匀速趋势后，用 FFT 提取 2-8Hz 高频残差 RMS（像素）。"""
    _require_deps()
    if fps is None or fps <= 0:
        return 0.0
    try:
        points = np.asarray(list(positions), dtype=np.float64)
    except Exception:
        return 0.0
    if points.ndim != 2 or points.shape[0] < 8 or points.shape[1] < 2:
        return 0.0
    length = int(points.shape[0])
    axis_index = np.arange(length, dtype=np.float64)
    residual = np.empty((length, 2), dtype=np.float64)
    for axis in range(2):
        values = points[:, axis]
        try:
            coeff = np.polyfit(axis_index, values, 1)
            residual[:, axis] = values - np.polyval(coeff, axis_index)
        except Exception:
            residual[:, axis] = values - float(values.mean())
    freqs = np.fft.rfftfreq(length, d=1.0 / float(fps))
    upper = min(JITTER_BAND_HIGH, float(fps) / 2.0)
    mask = (freqs >= JITTER_BAND_LOW - 1e-9) & (freqs <= upper + 1e-9)
    if not bool(np.any(mask)):
        return 0.0
    filtered = np.zeros_like(residual)
    for axis in range(2):
        spectrum = np.fft.rfft(residual[:, axis])
        spectrum[~mask] = 0.0
        filtered[:, axis] = np.fft.irfft(spectrum, n=length)
    return float(np.sqrt(np.mean(np.sum(filtered ** 2, axis=1))))


def classify_stability(
    jitter_score: float,
    *,
    tracked_points_mean: float = 100.0,
    valid_pair_ratio: float = 1.0,
    blur_var_mean: float = 1000.0,
) -> Tuple[str, bool, str]:
    """根据高频残差、有效追踪点与清晰度判定稳定度档位。"""
    if float(valid_pair_ratio) < MIN_VALID_PAIR_RATIO or float(tracked_points_mean) < MIN_TRACKED_POINTS:
        return "severe_blur_or_shake", False, "insufficient_features"
    if float(blur_var_mean) < SPARSE_BLUR_VAR_MIN:
        return "severe_blur_or_shake", False, "blur"
    if float(jitter_score) >= SEVERE_JITTER_THRESHOLD:
        return "severe_blur_or_shake", False, "severe_high_frequency_shake"
    if float(jitter_score) >= MODERATE_JITTER_THRESHOLD:
        return "moderate_shake", True, "moderate_high_frequency_shake"
    return "stable", False, "stable"


def compute_stability_score(
    jitter_score: float,
    *,
    tracked_points_mean: float = 100.0,
    valid_pair_ratio: float = 1.0,
    blur_var_mean: float = 1000.0,
) -> float:
    """输出 0-100 规范化稳度标量（越高越稳），与 stability 档位口径一致。"""
    try:
        jitter = float(jitter_score)
    except (TypeError, ValueError):
        jitter = 0.0
    if not math.isfinite(jitter) or jitter < 0:
        jitter = 0.0
    base = 100.0 * (1.0 - _clamp(jitter / SEVERE_JITTER_THRESHOLD, 0.0, 1.0))
    try:
        ratio = float(valid_pair_ratio)
        points = float(tracked_points_mean)
        blur = float(blur_var_mean)
    except (TypeError, ValueError):
        ratio, points, blur = 0.0, 0.0, 0.0
    if ratio < MIN_VALID_PAIR_RATIO or points < MIN_TRACKED_POINTS:
        base *= 0.2
    if blur < SPARSE_BLUR_VAR_MIN:
        base *= 0.2
    feature_factor = _clamp(min(ratio / 0.6, points / 20.0, 1.0), 0.2, 1.0)
    score = base * feature_factor
    return round(_clamp(score, 0.0, 100.0), 2)


def _collect_sparse_signals(frames: Iterable[Any], fps: float) -> List[Dict[str, Any]]:
    signals: List[Dict[str, Any]] = []
    prev_gray: Optional[Any] = None
    for index, raw in enumerate(frames):
        frame = _as_bgr_frame(raw)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_var = _laplacian_variance_gray(gray)
        tracked_points = 0
        dx = 0.0
        dy = 0.0
        if prev_gray is not None:
            try:
                corners = cv2.goodFeaturesToTrack(
                    prev_gray,
                    maxCorners=SPARSE_MAX_CORNERS,
                    qualityLevel=SPARSE_QUALITY_LEVEL,
                    minDistance=SPARSE_MIN_DISTANCE,
                )
                if corners is not None and len(corners) >= 2:
                    next_points, status, _err = cv2.calcOpticalFlowPyrLK(
                        prev_gray, gray, corners, None, winSize=(21, 21), maxLevel=3
                    )
                    if next_points is not None and status is not None:
                        ok = status.reshape(-1) == 1
                        p0 = corners.reshape(-1, 2)[ok]
                        p1 = next_points.reshape(-1, 2)[ok]
                        if len(p0) >= 2:
                            disp = p1 - p0
                            dx = float(np.median(disp[:, 0]))
                            dy = float(np.median(disp[:, 1]))
                            tracked_points = int(len(p0))
            except cv2.error:
                tracked_points = 0
                dx = 0.0
                dy = 0.0
        signals.append(
            {
                "index": index,
                "time_sec": float(index) / float(fps),
                "tracked_points": tracked_points,
                "dx": dx,
                "dy": dy,
                "blur_var": blur_var,
            }
        )
        prev_gray = gray
    return signals


def summarize_sparse(signals: Sequence[Mapping[str, Any]], fps: float) -> Dict[str, Any]:
    """把逐帧稀疏追踪信号汇总为去趋势后的 2-8Hz 抖动残差与稳定度档位。"""
    count = len(signals)
    if count == 0:
        raise MotionError("没有可分析的稀疏追踪帧")
    positions: List[Tuple[float, float]] = [(0.0, 0.0)]
    tracked_counts: List[int] = []
    blur_values: List[float] = []
    valid_pairs = 0
    for index, signal in enumerate(signals):
        blur_values.append(float(signal.get("blur_var", 0.0)))
        if index == 0:
            continue
        points = int(signal.get("tracked_points", 0))
        tracked_counts.append(points)
        dx = float(signal.get("dx", 0.0))
        dy = float(signal.get("dy", 0.0))
        if points > 0:
            valid_pairs += 1
            last_x, last_y = positions[-1]
            positions.append((last_x + dx, last_y + dy))
        else:
            positions.append(positions[-1])
    pairs = max(1, count - 1)
    valid_pair_ratio = float(valid_pairs) / float(pairs) if count > 1 else 0.0
    tracked_points_mean = float(np.mean(tracked_counts)) if tracked_counts else 0.0
    blur_var_mean = float(np.mean(blur_values)) if blur_values else 0.0
    jitter_score = compute_jitter_score(positions, fps)
    stability, needs_stabilize, reason = classify_stability(
        jitter_score,
        tracked_points_mean=tracked_points_mean,
        valid_pair_ratio=valid_pair_ratio,
        blur_var_mean=blur_var_mean,
    )
    stability_score = compute_stability_score(
        jitter_score,
        tracked_points_mean=tracked_points_mean,
        valid_pair_ratio=valid_pair_ratio,
        blur_var_mean=blur_var_mean,
    )
    end_x, end_y = positions[-1]
    return {
        "sparse_frames_analyzed": count,
        "jitter_score": _round(jitter_score, 3),
        "stability": stability,
        "stability_score": stability_score,
        "needs_stabilize": bool(needs_stabilize),
        "stability_reason": reason,
        "tracked_points_mean": _round(tracked_points_mean, 2),
        "valid_pair_ratio": _round(valid_pair_ratio, 3),
        "blur_var_mean": _round(blur_var_mean, 2),
        "trajectory_end": [_round(end_x, 3), _round(end_y, 3)],
    }


def analyze_sparse_frames(
    frames: Iterable[Any],
    *,
    fps: float = SPARSE_FPS,
    duration: Optional[float] = None,
) -> Dict[str, Any]:
    """纯函数入口：注入合成 BGR numpy 帧列表做高采样率角点追踪与抖动判定。"""
    _require_deps()
    signals = _collect_sparse_signals(frames, fps)
    if not signals:
        raise MotionError("没有可分析的视频帧")
    return summarize_sparse(signals, fps)


# ---------------------------------------------------------------- 组合入口


def _smooth_pan_cross_validation(result: Mapping[str, Any]) -> bool:
    """稀疏 moderate_shake 是否可由稠密平滑单向摇镜 + 持续单向位移交叉验证排除。"""
    if result.get("stability") != "moderate_shake" or not result.get("needs_stabilize"):
        return False
    reason = str(result.get("stability_reason") or "")
    if reason in {"insufficient_features", "blur"}:
        return False
    try:
        jitter = float(result.get("jitter_score"))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(jitter) or jitter >= SMOOTH_PAN_FALSE_POSITIVE_JITTER_MAX:
        return False
    trajectory = result.get("trajectory_end")
    try:
        traj_x = float(trajectory[0])  # type: ignore[index]
        traj_y = float(trajectory[1])  # type: ignore[index]
    except Exception:
        return False
    if math.hypot(traj_x, traj_y) < SMOOTH_PAN_MIN_TRAJECTORY_PX:
        return False
    segments = result.get("virtual_segments") or []
    if not isinstance(segments, Sequence):
        return False
    has_smooth_pan = False
    weighted_consistency = 0.0
    total_weight = 0.0
    total_reversals = 0
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        phase = str(segment.get("phase_type", ""))
        if phase == "oscillating":
            return False
        try:
            consistency = float(segment.get("direction_consistency", 0.0))
            reversals = int(segment.get("direction_reversals", 0))
            duration = float(segment.get("end_sec", 0.0)) - float(segment.get("start_sec", 0.0))
            motion = float(segment.get("motion_magnitude", 0.0))
        except (TypeError, ValueError):
            continue
        if (
            phase in {"fast_pan", "slow_pan"}
            and consistency >= SMOOTH_PAN_MIN_CONSISTENCY
            and reversals <= SMOOTH_PAN_MAX_REVERSALS
            and duration >= SMOOTH_PAN_MIN_SEGMENT_SEC
        ):
            has_smooth_pan = True
        if phase != "static" and motion >= OSCILLATING_MIN_MOTION:
            weight = max(motion, 1e-6) * max(duration, 1e-6)
            weighted_consistency += consistency * weight
            total_weight += weight
            total_reversals += reversals
    if not has_smooth_pan or total_weight <= 0:
        return False
    if (weighted_consistency / total_weight) < SMOOTH_PAN_MIN_CONSISTENCY:
        return False
    if total_reversals > SMOOTH_PAN_MAX_REVERSALS:
        return False
    return True


def _maybe_relax_smooth_pan(result: Dict[str, Any]) -> None:
    if not _smooth_pan_cross_validation(result):
        return
    result["stability"] = "stable"
    result["needs_stabilize"] = False
    result["stability_reason"] = "smooth_unidirectional_pan"
    try:
        current = float(result.get("stability_score") or 0.0)
    except (TypeError, ValueError):
        current = 0.0
    result["stability_score"] = round(
        _clamp(max(current, SMOOTH_PAN_STABILITY_FLOOR), 0.0, 100.0), 2
    )


def _combine_results(
    meta: Mapping[str, Any],
    dense: Mapping[str, Any],
    sparse: Mapping[str, Any],
    fps_dense: float,
    fps_sparse: float,
    *,
    path: Optional[PathLike] = None,
) -> Dict[str, Any]:
    is_log_or_hdr = bool(meta.get("is_log_or_hdr"))
    duration = meta.get("duration")
    if duration is None:
        dense_frames = dense.get("frames_analyzed")
        if dense_frames:
            duration = float(dense_frames) / float(fps_dense)
    result: Dict[str, Any] = {
        "version": 1,
        "path": str(path) if path is not None else meta.get("path"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "rotation": meta.get("rotation", 0),
        "duration": _round(duration, 3) if duration is not None else None,
        "color_transfer": meta.get("color_transfer"),
        "is_log_or_hdr": is_log_or_hdr,
        "skipped_long": False,
        "skipped_excluded": False,
        "skip_reason": None,
        "sampling": {
            "dense_fps": float(fps_dense),
            "dense_width": DENSE_WIDTH,
            "sparse_fps": float(fps_sparse),
            "sparse_width": SPARSE_WIDTH,
        },
    }
    result.update(dense)
    result.update(sparse)
    _maybe_relax_smooth_pan(result)
    return result


def analyze_video_frames(
    dense_frames: Iterable[Any],
    sparse_frames: Iterable[Any],
    *,
    fps_dense: float = DENSE_FPS,
    fps_sparse: float = SPARSE_FPS,
    duration: Optional[float] = None,
    probe_meta: Optional[Mapping[str, Any]] = None,
    path: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """纯函数入口：注入低/高采样率两组合成帧列表，返回完整分析结果。"""
    _require_deps()
    meta: Dict[str, Any] = dict(probe_meta or {})
    if duration is None:
        duration = meta.get("duration")
    if duration is None and hasattr(dense_frames, "__len__"):
        try:
            duration = float(len(dense_frames)) / float(fps_dense)  # type: ignore[arg-type]
        except Exception:
            duration = None
    if meta.get("duration") is None and duration is not None:
        meta["duration"] = duration
    dense = analyze_dense_frames(
        dense_frames,
        fps=fps_dense,
        duration=duration,
        is_log_or_hdr=bool(meta.get("is_log_or_hdr")),
    )
    sparse = analyze_sparse_frames(sparse_frames, fps=fps_sparse, duration=duration)
    return _combine_results(
        meta,
        dense,
        sparse,
        fps_dense,
        fps_sparse,
        path=path if path is not None else meta.get("path"),
    )


def analyze_video(
    media_path: PathLike,
    *,
    ffmpeg: Optional[str] = None,
    ffprobe: Optional[str] = None,
    dense_fps: float = DENSE_FPS,
    sparse_fps: float = SPARSE_FPS,
    skip_long_sec: Optional[float] = None,
    file_timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """分析单条视频：ffprobe 探测 + 两趟 ffmpeg 管道流式解码 + 纯 CPU 光流统计。

    skip_long_sec > 0 且探测时长超过该阈值时，跳过光流解码并返回
    skipped_long=True 与 skip_reason，避免超长采访/长片拖死目录批量扫描。
    file_timeout_sec 控制单条视频总解码超时预算（默认按片长动态计算，<=0 关闭）。
    """
    _require_deps()
    source = Path(media_path)
    if not source.is_file():
        raise MotionError(f"找不到视频文件：{source}")
    meta = probe_video(source, ffprobe=ffprobe)
    duration = meta.get("duration")
    if (
        skip_long_sec is not None
        and float(skip_long_sec) > 0
        and duration is not None
        and float(duration) > float(skip_long_sec)
    ):
        record = _empty_result_record(
            source,
            meta=meta,
            skipped_long=True,
            skip_reason="duration_exceeds_skip_long_sec",
        )
        record["skip_long_sec"] = float(skip_long_sec)
        return record
    display_width = meta.get("width")
    display_height = meta.get("height")
    if not display_width or not display_height:
        raise MotionError(f"无法获取视频显示宽高：{source}")
    dense_height = _scaled_even_height(int(display_width), int(display_height), DENSE_WIDTH)
    sparse_height = _scaled_even_height(int(display_width), int(display_height), SPARSE_WIDTH)

    timeout_limit = _resolve_file_timeout_sec(duration, file_timeout_sec)
    deadline = time.monotonic() + timeout_limit if timeout_limit is not None else None

    def _remaining_timeout() -> Optional[float]:
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MotionTimeoutError(source, timeout_limit or 0.0)
        return remaining

    dense_iter = _call_with_optional_timeout(
        iter_decoded_frames,
        source,
        DENSE_WIDTH,
        dense_height,
        dense_fps,
        ffmpeg=ffmpeg,
        timeout_sec=_remaining_timeout(),
    )
    dense = analyze_dense_frames(
        dense_iter,
        fps=dense_fps,
        duration=meta.get("duration"),
        is_log_or_hdr=bool(meta.get("is_log_or_hdr")),
    )
    if duration is None and dense.get("frames_analyzed"):
        duration = float(dense["frames_analyzed"]) / float(dense_fps)
        meta["duration"] = duration
    sparse_iter = _call_with_optional_timeout(
        iter_decoded_frames,
        source,
        SPARSE_WIDTH,
        sparse_height,
        sparse_fps,
        ffmpeg=ffmpeg,
        timeout_sec=_remaining_timeout(),
    )
    sparse = analyze_sparse_frames(sparse_iter, fps=sparse_fps, duration=duration)
    result = _combine_results(meta, dense, sparse, dense_fps, sparse_fps, path=source)
    luma_height = _scaled_even_height(
        int(display_width), int(display_height), LUMA_SAMPLE_WIDTH
    )
    try:
        luma_samples = _call_with_optional_timeout(
            sample_luma_frames,
            source,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            fps=LUMA_SAMPLE_FPS,
            width=LUMA_SAMPLE_WIDTH,
            height=luma_height,
            timeout_sec=_remaining_timeout(),
        )
    except Exception:
        luma_samples = []
    if luma_samples:
        result["luma_samples"] = luma_samples
        result["median_luma"] = _round(
            float(np.median([float(item["luma"]) for item in luma_samples])), 3
        )
    else:
        result["luma_samples"] = []
    result["luma_sampled_only"] = True
    return result


def _empty_result_record(
    path: PathLike,
    *,
    meta: Optional[Mapping[str, Any]] = None,
    skipped_long: bool = False,
    skipped_excluded: bool = False,
    skip_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """构造跳过/未分析视频的向后兼容占位记录（明确标记原因，不静默丢弃）。"""
    info = meta or {}
    duration = info.get("duration")
    return {
        "version": 1,
        "path": str(path),
        "width": info.get("width"),
        "height": info.get("height"),
        "rotation": info.get("rotation", 0),
        "duration": _round(duration, 3) if duration is not None else None,
        "color_transfer": info.get("color_transfer"),
        "is_log_or_hdr": bool(info.get("is_log_or_hdr")),
        "skipped_long": bool(skipped_long),
        "skipped_excluded": bool(skipped_excluded),
        "skip_reason": skip_reason,
        "virtual_segments": [],
        "highlight_segments": [],
        "best_exposure_segment": None,
        "exposure_ev": None,
        "exposure_alert": None,
        "exposure_skipped": bool(info.get("is_log_or_hdr")),
        "backlit_underexposed": False,
        "fg_median_luma": None,
        "luma_samples": [],
        "luma_sampled_only": True,
        "exposure_jumps": [],
        "overexposed_ranges": [],
        "occlusion_suspected": False,
        "occlusion_timestamps": [],
        "occlusion_events": [],
        "wb_drift_suspected": False,
        "wb_drift_timestamps": [],
        "stability": None,
        "stability_score": None,
        "needs_stabilize": False,
        "jitter_score": None,
    }


# ---------------------------------------------------------------- 目录批量与相对 EV


def _natural_sort_key(text: str) -> List[Any]:
    parts: List[Any] = []
    buffer = ""
    for char in text.lower():
        if char.isdigit():
            buffer += char
        else:
            if buffer:
                parts.append(int(buffer))
                buffer = ""
            parts.append(char)
    if buffer:
        parts.append(int(buffer))
    return parts


def apply_relative_exposure(
    records: Sequence[Dict[str, Any]],
    *,
    threshold: float = RELATIVE_EV_THRESHOLD,
) -> List[Dict[str, Any]]:
    """对同场相邻镜比较曝光 EV，跳差 >= threshold 标 exposure_alert='relative_candidate'。"""
    groups: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        if record.get("skipped_long") or record.get("skipped_excluded"):
            continue
        scene = record.get("scene")
        if not scene:
            raw_path = record.get("path")
            if raw_path:
                try:
                    scene = str(Path(raw_path).resolve().parent).lower()
                except Exception:
                    scene = str(raw_path).lower()
            else:
                scene = "__default__"
        groups.setdefault(str(scene), []).append((index, record))
    for entries in groups.values():
        for (_, first), (_, second) in zip(entries, entries[1:]):
            if first.get("is_log_or_hdr") or second.get("is_log_or_hdr"):
                continue
            ev_first = first.get("exposure_ev")
            ev_second = second.get("exposure_ev")
            if ev_first is None or ev_second is None:
                continue
            try:
                jump = abs(float(ev_first) - float(ev_second))
            except (TypeError, ValueError):
                continue
            if jump < float(threshold):
                continue
            for record in (first, second):
                if record.get("exposure_alert") != "absolute":
                    record["exposure_alert"] = "relative_candidate"
                previous = record.get("relative_exposure_jump_ev")
                try:
                    previous_value = float(previous) if previous is not None else 0.0
                except (TypeError, ValueError):
                    previous_value = 0.0
                record["relative_exposure_jump_ev"] = _round(max(previous_value, jump), 3)
    return list(records)


def _normalize_exclude_patterns(exclude: Optional[Union[str, Sequence[str]]]) -> List[str]:
    """把 --exclude 的逗号分隔/多次传参统一展开为去重文件名/路径匹配串。"""
    if exclude is None:
        return []
    raw_items: List[str] = []
    if isinstance(exclude, str):
        raw_items.extend(exclude.split(","))
    else:
        for item in exclude:
            if item is None:
                continue
            raw_items.extend(str(item).split(","))
    patterns: List[str] = []
    seen = set()
    for item in raw_items:
        token = item.strip().strip('"').strip("'")
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        patterns.append(token)
    return patterns


def _is_excluded(
    file_path: Path,
    root: Path,
    patterns: Sequence[str],
) -> bool:
    """按文件名/相对路径/绝对路径（支持通配符与路径子串）匹配需跳过的原片。"""
    if not patterns:
        return False
    try:
        relative = file_path.relative_to(root).as_posix()
    except Exception:
        relative = file_path.name
    absolute = str(file_path).replace("\\", "/")
    name = file_path.name
    stem = file_path.stem
    for token in patterns:
        token_norm = token.replace("\\", "/").lower()
        if token_norm in (name.lower(), stem.lower(), relative.lower(), absolute.lower()):
            return True
        for candidate in (name.lower(), relative.lower(), absolute.lower()):
            if fnmatch.fnmatch(candidate, token_norm):
                return True
        if ("/" in token_norm) and (
            token_norm in relative.lower() or token_norm in absolute.lower()
        ):
            return True
    return False


def _norm_cache_path(path: PathLike) -> str:
    """统一缓存键路径形态：解析绝对路径 + 平台大小写归一 + 正斜杠。"""
    try:
        return os.path.normcase(Path(path).resolve().as_posix())
    except Exception:
        return Path(path).as_posix().casefold()


def _resolve_cache_dir(cache_dir: Optional[PathLike] = None) -> Path:
    """解析单文件增量缓存目录：显式参数 > 环境变量 > 用户目录默认位置。"""
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir)
    env_dir = os.environ.get(CACHE_DIR_ENV)
    if env_dir and env_dir.strip():
        return Path(env_dir)
    return Path.home() / DEFAULT_CACHE_DIRNAME / DEFAULT_CACHE_SUBDIR


def _cache_file_path(cache_dir: Path, norm_path: str) -> Path:
    digest = hashlib.sha1(norm_path.encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"motion_{digest}.json"


def _strip_relative_fields(record: Mapping[str, Any]) -> Dict[str, Any]:
    """剥离依赖同场多片的相对字段，避免缓存污染不同目录的相对 EV 判定。"""
    cleaned = copy.deepcopy(dict(record))
    cleaned.pop("scene", None)
    cleaned.pop("relative_exposure_jump_ev", None)
    if cleaned.get("exposure_alert") == "relative_candidate":
        cleaned["exposure_alert"] = None
    return cleaned


def _write_cache_record(
    cache_dir: Path,
    norm_path: str,
    size: int,
    mtime_ns: int,
    record: Mapping[str, Any],
) -> None:
    """同目录临时文件 + os.replace 原子写缓存；目录只读/写失败静默降级。"""
    tmp_path: Optional[Path] = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = _cache_file_path(cache_dir, norm_path)
        payload = {
            "schema_version": MOTION_CACHE_SCHEMA_VERSION,
            "norm_path": norm_path,
            "size": int(size),
            "mtime_ns": int(mtime_ns),
            "record": _strip_relative_fields(record),
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp_path = cache_dir / (
            f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except Exception:
                pass


def _load_cache_record(
    cache_dir: Path,
    norm_path: str,
    size: int,
    mtime_ns: int,
) -> Optional[Dict[str, Any]]:
    """严格校验缓存键，命中返回记录；损坏/不匹配/非法 JSON 静默视作未命中。"""
    try:
        target = _cache_file_path(cache_dir, norm_path)
        if not target.is_file():
            return None
        with open(target, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            return None
        if payload.get("schema_version") != MOTION_CACHE_SCHEMA_VERSION:
            return None
        if payload.get("norm_path") != norm_path:
            return None
        if int(payload.get("size")) != int(size):
            return None
        if int(payload.get("mtime_ns")) != int(mtime_ns):
            return None
        record = payload.get("record")
        if not isinstance(record, dict):
            return None
        return _strip_relative_fields(record)
    except Exception:
        return None


def merge_motion_into_manifest(
    manifest_path: PathLike,
    motion_result: Mapping[str, Any],
) -> Dict[str, Any]:
    """把 motion 关键客观信号回填进骨架版 clip_manifest.json，绝不覆盖人工槽位。"""
    target = Path(manifest_path)
    if not target.is_file():
        raise MotionError(f"找不到 manifest 文件：{target}")
    try:
        with open(target, "r", encoding="utf-8-sig") as handle:
            manifest = json.load(handle)
    except Exception as exc:
        raise MotionError(f"无法读取 manifest：{exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
        raise MotionError("manifest 结构异常：缺少 list 类型 clips 字段")
    if not isinstance(motion_result, Mapping):
        raise MotionError("motion_result 必须为映射对象")
    videos = motion_result.get("videos") or []
    by_norm: Dict[str, Mapping[str, Any]] = {}
    if isinstance(videos, Sequence):
        for video in videos:
            if not isinstance(video, Mapping):
                continue
            for key in ("path", "norm_path"):
                raw = video.get(key)
                if raw:
                    by_norm[_norm_cache_path(raw)] = video
    clips = manifest["clips"]
    matched = 0
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        video: Optional[Mapping[str, Any]] = None
        for key in ("norm_path", "path"):
            raw = clip.get(key)
            if raw:
                video = by_norm.get(_norm_cache_path(raw))
                if video is not None:
                    break
        if video is None:
            continue
        clip["motion"] = {key: video.get(key) for key in MOTION_MANIFEST_KEYS}
        matched += 1
    tmp_path: Optional[Path] = None
    try:
        parent = target.parent if str(target.parent) else Path(".")
        tmp_path = parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        text = json.dumps(manifest, ensure_ascii=False, indent=2)
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        os.replace(tmp_path, target)
    except Exception as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise MotionError(f"写入 manifest 失败：{exc}") from exc
    return {
        "manifest_path": str(target.resolve()),
        "matched_count": matched,
        "total_clips": len(clips),
    }


def analyze_dir(
    directory: PathLike,
    *,
    ffmpeg: Optional[str] = None,
    ffprobe: Optional[str] = None,
    relative_threshold: float = RELATIVE_EV_THRESHOLD,
    skip_long_sec: float = DEFAULT_SKIP_LONG_SEC,
    exclude: Optional[Union[str, Sequence[str]]] = None,
    workers: int = DEFAULT_WORKERS,
    cache_dir: Optional[PathLike] = None,
    use_cache: bool = True,
    manifest_path: Optional[PathLike] = None,
    file_timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """批量扫描目录内视频，并补充同场相邻镜相对 EV 跳差候选标记。

    skip_long_sec 默认 180 秒，超长固定条跳过光流解码并标记 skipped_long=True；
    传 0（或负数）显式关闭。exclude 支持逗号分隔或多次传参文件名/路径匹配，
    命中已确认的 A-roll 采访原片时记录 skipped_excluded=True 并跳过解码。
    支持单文件增量缓存、保守轻量并行与可选回填 clip_manifest.json。
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise MotionError("workers 必须为正整数")
    _require_deps()
    root = Path(directory)
    if not root.is_dir():
        raise MotionError(f"找不到目录：{root}")
    exclude_patterns = _normalize_exclude_patterns(exclude)
    try:
        skip_long_value = float(skip_long_sec) if skip_long_sec is not None else 0.0
    except (TypeError, ValueError):
        skip_long_value = 0.0
    if not math.isfinite(skip_long_value) or skip_long_value < 0:
        skip_long_value = 0.0
    try:
        file_timeout_value: Optional[float] = (
            float(file_timeout_sec) if file_timeout_sec is not None else None
        )
    except (TypeError, ValueError):
        file_timeout_value = None
    files = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    files.sort(key=lambda item: _natural_sort_key(item.relative_to(root).as_posix()))
    cache_enabled = bool(use_cache)
    resolved_cache_dir = _resolve_cache_dir(cache_dir)

    def _scene_for(file_path: Path) -> str:
        try:
            relative_parent = file_path.parent.relative_to(root)
            return "." if str(relative_parent) == "." else relative_parent.as_posix()
        except Exception:
            return "."

    def _process_file(
        file_path: Path,
        scene: str,
        *,
        retry_mode: bool = False,
    ) -> Tuple[Dict[str, Any], bool]:
        norm_path: Optional[str] = None
        size = 0
        mtime_ns = 0
        cached_record: Optional[Dict[str, Any]] = None
        if cache_enabled:
            try:
                stat = file_path.stat()
                norm_path = _norm_cache_path(file_path)
                size = int(stat.st_size)
                mtime_ns = int(stat.st_mtime_ns)
                cached_record = _load_cache_record(
                    resolved_cache_dir, norm_path, size, mtime_ns
                )
            except Exception:
                cached_record = None
        if cached_record is not None:
            duration_raw = cached_record.get("duration")
            try:
                duration_value = float(duration_raw) if duration_raw is not None else None
            except (TypeError, ValueError):
                duration_value = None
            if bool(cached_record.get("skipped_long")):
                if skip_long_value == 0 or (
                    duration_value is not None and duration_value <= skip_long_value
                ):
                    cached_record = None
            elif (
                skip_long_value > 0
                and duration_value is not None
                and duration_value > skip_long_value
            ):
                meta = {
                    "width": cached_record.get("width"),
                    "height": cached_record.get("height"),
                    "rotation": cached_record.get("rotation", 0),
                    "duration": duration_value,
                    "color_transfer": cached_record.get("color_transfer"),
                    "is_log_or_hdr": cached_record.get("is_log_or_hdr"),
                }
                record = _empty_result_record(
                    file_path,
                    meta=meta,
                    skipped_long=True,
                    skip_reason="duration_exceeds_skip_long_sec",
                )
                record["skip_long_sec"] = skip_long_value
                record["scene"] = scene
                return record, True
        if cached_record is not None:
            record = cached_record
            record.setdefault("skipped_long", False)
            record.setdefault("skipped_excluded", False)
            record.setdefault("skip_reason", None)
            record["scene"] = scene
            return record, True
        try:
            result = analyze_video(
                file_path,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                skip_long_sec=skip_long_value if skip_long_value > 0 else None,
                file_timeout_sec=file_timeout_value,
            )
            result.setdefault("skipped_long", False)
            result.setdefault("skipped_excluded", False)
            result.setdefault("skip_reason", None)
            if cache_enabled and norm_path is not None:
                _write_cache_record(
                    resolved_cache_dir, norm_path, size, mtime_ns, result
                )
            result["scene"] = scene
            return result, False
        except MotionTimeoutError as exc:
            if not retry_mode:
                raise
            record = _empty_result_record(file_path)
            record.update(
                {
                    "scene": scene,
                    "error": f"{type(exc).__name__}: {exc}",
                    "timed_out": True,
                }
            )
            return record, False
        except Exception as exc:
            record = _empty_result_record(file_path)
            update: Dict[str, Any] = {
                "scene": scene,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if retry_mode:
                update["timed_out"] = True
            record.update(update)
            return record, False

    results: List[Optional[Dict[str, Any]]] = [None] * len(files)
    pending: List[Tuple[int, Path, str]] = []
    for index, file_path in enumerate(files):
        scene = _scene_for(file_path)
        if _is_excluded(file_path, root, exclude_patterns):
            record = _empty_result_record(
                file_path,
                skipped_excluded=True,
                skip_reason="excluded_by_user",
            )
            record["scene"] = scene
            results[index] = record
            continue
        pending.append((index, file_path, scene))

    effective_workers = min(workers, max(1, len(pending)))
    cache_hit_count = 0
    cache_miss_count = 0
    pending_retries: List[Tuple[int, Path, str]] = []
    if workers == 1 or len(pending) <= 1:
        workers_used = 1
        for index, file_path, scene in pending:
            try:
                record, cache_hit = _process_file(file_path, scene)
            except MotionTimeoutError:
                cache_miss_count += 1
                pending_retries.append((index, file_path, scene))
                continue
            if cache_hit:
                cache_hit_count += 1
            else:
                cache_miss_count += 1
            results[index] = record
    else:
        workers_used = effective_workers
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = [
                executor.submit(_process_file, file_path, scene)
                for _, file_path, scene in pending
            ]
            for (index, file_path, scene), future in zip(pending, futures):
                try:
                    record, cache_hit = future.result()
                except MotionTimeoutError:
                    cache_miss_count += 1
                    pending_retries.append((index, file_path, scene))
                    continue
                if cache_hit:
                    cache_hit_count += 1
                else:
                    cache_miss_count += 1
                results[index] = record

    timeout_retry_count = 0
    timeout_failed_count = 0
    if pending_retries:
        timeout_retry_count = len(pending_retries)
        for index, file_path, scene in pending_retries:
            record, _ = _process_file(file_path, scene, retry_mode=True)
            if record.get("timed_out"):
                timeout_failed_count += 1
            results[index] = record

    final_results: List[Dict[str, Any]] = [
        record if record is not None else _empty_result_record(files[i])
        for i, record in enumerate(results)
    ]
    apply_relative_exposure(final_results, threshold=relative_threshold)

    manifest_updated = False
    manifest_path_value: Optional[str] = None
    if manifest_path is not None:
        manifest_path_value = str(Path(manifest_path).resolve())
        if Path(manifest_path).is_file():
            merge_motion_into_manifest(manifest_path, {"videos": final_results})
            manifest_updated = True

    summary = {
        "exposure_absolute_count": sum(1 for r in final_results if r.get("exposure_alert") == "absolute"),
        "relative_candidate_count": sum(
            1 for r in final_results if r.get("exposure_alert") == "relative_candidate"
        ),
        "needs_stabilize_count": sum(1 for r in final_results if r.get("needs_stabilize")),
        "occlusion_suspected_count": sum(1 for r in final_results if r.get("occlusion_suspected")),
        "wb_drift_suspected_count": sum(1 for r in final_results if r.get("wb_drift_suspected")),
        "skipped_long_count": sum(1 for r in final_results if r.get("skipped_long")),
        "skipped_excluded_count": sum(1 for r in final_results if r.get("skipped_excluded")),
        "cache_hit_count": cache_hit_count,
        "cache_miss_count": cache_miss_count,
        "workers_used": workers_used,
        "timeout_retry_count": timeout_retry_count,
        "timeout_failed_count": timeout_failed_count,
        "stability_counts": {
            "stable": sum(1 for r in final_results if r.get("stability") == "stable"),
            "moderate_shake": sum(1 for r in final_results if r.get("stability") == "moderate_shake"),
            "severe_blur_or_shake": sum(
                1 for r in final_results if r.get("stability") == "severe_blur_or_shake"
            ),
        },
        "error_count": sum(1 for r in final_results if r.get("error")),
    }
    return {
        "version": 1,
        "directory": str(root),
        "video_count": len(final_results),
        "relative_ev_threshold": float(relative_threshold),
        "skip_long_sec": skip_long_value,
        "exclude_patterns": list(exclude_patterns),
        "cache_enabled": cache_enabled,
        "workers": int(workers),
        "file_timeout_sec": file_timeout_value,
        "manifest_updated": manifest_updated,
        "manifest_path": manifest_path_value,
        "videos": final_results,
        "summary": summary,
    }


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="motion.py",
        description="剪映 MCP 本地 0 积分光流与画质信号分析（纯 CPU，FFmpeg 管道流式解码）",
        epilog=(
            "用法示例：\n"
            "  motion.py scan <video> [--file-timeout-sec SEC] [--json] [--out FILE]\n"
            "  motion.py scan-dir <dir> [--skip-long-sec 180] [--exclude A001.mp4,采访.mp4]"
            " [--workers 2] [--file-timeout-sec SEC] [--cache-dir DIR] [--no-cache]"
            " [--manifest clip_manifest.json] [--json] [--out FILE]"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    scan = subparsers.add_parser("scan", help="分析单条视频")
    scan.add_argument("video", help="视频文件路径")
    scan.add_argument(
        "--file-timeout-sec",
        type=float,
        default=None,
        dest="file_timeout_sec",
        help="单文件解码超时秒数（默认按片长动态计算上限，传 0 关闭超时保护）",
    )
    scan.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出到标准输出")
    scan.add_argument("--out", default=None, help="结果 JSON 输出文件（UTF-8 无 BOM）")
    scan_dir = subparsers.add_parser("scan-dir", help="批量分析目录内视频")
    scan_dir.add_argument("directory", help="视频目录路径")
    scan_dir.add_argument(
        "--skip-long-sec",
        type=float,
        default=DEFAULT_SKIP_LONG_SEC,
        dest="skip_long_sec",
        help=(
            f"超过该秒数的长条跳过光流解码并标记 skipped_long（默认 {DEFAULT_SKIP_LONG_SEC:g}，"
            "传 0 显式关闭）"
        ),
    )
    scan_dir.add_argument(
        "--exclude",
        action="append",
        default=None,
        metavar="NAME_OR_PATH",
        help="跳过已确认的 A-roll 采访原片（支持逗号分隔或多次传参文件名/路径匹配）",
    )
    scan_dir.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"保守并行分析线程数（默认 {DEFAULT_WORKERS}，传 1 退回单线程顺序模式）",
    )
    scan_dir.add_argument(
        "--file-timeout-sec",
        type=float,
        default=None,
        dest="file_timeout_sec",
        help="单文件解码超时秒数（默认按片长动态计算上限，传 0 关闭超时保护）",
    )
    scan_dir.add_argument(
        "--cache-dir",
        default=None,
        dest="cache_dir",
        metavar="DIR",
        help="单文件增量缓存目录（默认读取环境变量或用户目录缓存）",
    )
    scan_dir.add_argument(
        "--no-cache",
        action="store_true",
        dest="no_cache",
        help="关闭增量缓存，强制重新分析全部视频",
    )
    scan_dir.add_argument(
        "--manifest",
        default=None,
        dest="manifest",
        metavar="FILE",
        help="扫描结束后将关键客观信号回填合并进骨架版 clip_manifest.json",
    )
    scan_dir.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出到标准输出")
    scan_dir.add_argument("--out", default=None, help="结果 JSON 输出文件（UTF-8 无 BOM）")
    return parser


def _print_scan_summary(result: Mapping[str, Any]) -> None:
    print(f"文件：{result.get('path')}", flush=True)
    print(
        f"时长：{result.get('duration')}s，显示尺寸：{result.get('width')}x{result.get('height')}"
        f"（rotation={result.get('rotation')}，color_transfer={result.get('color_transfer')}）",
        flush=True,
    )
    print(
        f"曝光：EV={result.get('exposure_ev')}，alert={result.get('exposure_alert')}，"
        f"白死比={result.get('clipped_white_ratio')}，黑死比={result.get('clipped_black_ratio')}",
        flush=True,
    )
    print(
        f"背光黑主体={result.get('backlit_underexposed')}，前景中位亮度={result.get('fg_median_luma')}，"
        f"亮度采样数={len(result.get('luma_samples') or [])}",
        flush=True,
    )
    print(
        f"抖动：stability={result.get('stability')}，needs_stabilize={result.get('needs_stabilize')}，"
        f"jitter_score={result.get('jitter_score')}，stability_score={result.get('stability_score')}",
        flush=True,
    )
    print(
        f"色温漂移={result.get('wb_drift_suspected')}，遮挡={result.get('occlusion_suspected')}，"
        f"虚拟子段={len(result.get('virtual_segments') or [])}，高光稳段={len(result.get('highlight_segments') or [])}",
        flush=True,
    )


def _print_dir_summary(result: Mapping[str, Any]) -> None:
    summary = result.get("summary") or {}
    print(
        f"目录：{result.get('directory')}，共 {result.get('video_count')} 条视频",
        flush=True,
    )
    print(
        f"曝光绝对异常={summary.get('exposure_absolute_count', 0)}，"
        f"相对跳差候选={summary.get('relative_candidate_count', 0)}，"
        f"待防抖={summary.get('needs_stabilize_count', 0)}，"
        f"疑似遮挡={summary.get('occlusion_suspected_count', 0)}，"
        f"疑似色温漂移={summary.get('wb_drift_suspected_count', 0)}，"
        f"超长跳过={summary.get('skipped_long_count', 0)}，"
        f"排除跳过={summary.get('skipped_excluded_count', 0)}",
        flush=True,
    )
    print(
        f"缓存命中={summary.get('cache_hit_count', 0)}，"
        f"缓存未命中={summary.get('cache_miss_count', 0)}，"
        f"并发数={summary.get('workers_used', 1)}",
        flush=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            result = analyze_video(args.video, file_timeout_sec=args.file_timeout_sec)
        else:
            result = analyze_dir(
                args.directory,
                skip_long_sec=args.skip_long_sec,
                exclude=args.exclude,
                workers=args.workers,
                cache_dir=args.cache_dir,
                use_cache=not args.no_cache,
                manifest_path=args.manifest,
                file_timeout_sec=args.file_timeout_sec,
            )
    except MotionError as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        return 2
    if args.out:
        out_path = write_json(args.out, result)
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    elif args.command == "scan":
        _print_scan_summary(result)
    else:
        _print_dir_summary(result)
    if args.out and not args.as_json:
        print(f"结果已写入：{out_path}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
