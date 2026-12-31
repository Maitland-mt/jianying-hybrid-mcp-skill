#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分媒体探测与抽帧拼图模块（P1-2，100% 独立版 ffprobe/ffmpeg）。

核心约束：
- 零第三方剪辑/拆帧封装库依赖，探测走独立版 ffprobe，抽帧走独立版 ffmpeg 内存管道；
- 素材建档强制落地护栏 ①：全量流探测、过滤 attached_pic 封面流、
  rotation=90/270 时交换 coded_width/coded_height 作为显示宽高、解析 fps 与真实 has_audio；
- 接触表（sheet）与帧条（strip）通过 ffmpeg stdout 管道把单帧 PNG 读入内存，
  再用 Pillow 拼图并写入中文时间码；严禁把整条视频复制进 %TEMP%；
- Windows 中文路径通过参数列表直接传递给 ffmpeg/ffprobe，全程 UTF-8。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

try:  # 包内导入
    from . import _common
except ImportError:  # 直接脚本运行
    import _common  # type: ignore

from pathlib import Path as _Path

PathLike = Union[str, Path]

# 拼图默认视觉参数
DEFAULT_BG = (24, 24, 24)
DEFAULT_HEADER_BG = (38, 38, 38)
DEFAULT_LABEL_BG = (16, 16, 16)
DEFAULT_TEXT_COLOR = (242, 242, 242)
DEFAULT_PADDING = 8
DEFAULT_HEADER_HEIGHT = 36
DEFAULT_LABEL_HEIGHT = 26

# 文件名中不参与判断的字符
_ROTATION_KEYS = ("rotate", "rotation")

# 批量扫描目录时识别的视频扩展名
VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".flv",
    ".ts",
    ".mts",
    ".m2ts",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".3gp",
}

# 总览图配色
_OVERVIEW_CARD_BG = (32, 32, 32)
_OVERVIEW_SLOT_BG = (12, 12, 12)
_OVERVIEW_PLACEHOLDER_BG = (44, 24, 24)
_OVERVIEW_PLACEHOLDER_TEXT = (232, 150, 150)


class MediaError(_common.BrainError):
    """媒体探测或抽帧拼图失败。"""


# ---------------------------------------------------------------- 纯解析函数


def _to_float(value: Any) -> Optional[float]:
    if value is None:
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
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value)) if math.isfinite(value) else None
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return int(round(float(text)))
    except ValueError:
        return None


def _is_attached_pic(stream: dict[str, Any]) -> bool:
    """判定视频流是否为 mp3/m4a 内嵌封面（attached_pic），需排除出正片。"""
    disposition = stream.get("disposition")
    if isinstance(disposition, dict):
        flag = disposition.get("attached_pic", 0)
        if isinstance(flag, str):
            if flag.strip().lower() in ("1", "true", "yes"):
                return True
        else:
            try:
                if int(flag) == 1:
                    return True
            except (TypeError, ValueError):
                if bool(flag):
                    return True
    tags = stream.get("tags")
    if isinstance(tags, dict):
        txt = str(tags.get("attached_pic", "")).strip().lower()
        if txt in ("1", "true", "yes"):
            return True
    return False


def _extract_creation_time(
    fmt: Optional[dict[str, Any]],
    primary_video: Optional[dict[str, Any]],
    primary_audio: Optional[dict[str, Any]],
) -> Optional[str]:
    """按优先级读取素材拍摄/创建时间，去除首尾空白；缺失或空串返回 None。"""

    def _lookup(tags: Any, keys: Sequence[str]) -> Optional[str]:
        if not isinstance(tags, dict):
            return None
        normalized: dict[str, Any] = {}
        for raw_key, raw_value in tags.items():
            if isinstance(raw_key, str):
                normalized.setdefault(raw_key.strip().lower(), raw_value)
        for key in keys:
            if key not in normalized:
                continue
            value = normalized[key]
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
        return None

    fmt_tags = fmt.get("tags") if isinstance(fmt, dict) else None
    result = _lookup(fmt_tags, ("creation_time",))
    if result is not None:
        return result
    result = _lookup(fmt_tags, ("com.apple.quicktime.creationdate",))
    if result is not None:
        return result
    for stream in (primary_video, primary_audio):
        if isinstance(stream, dict):
            result = _lookup(stream.get("tags"), ("creation_time",))
            if result is not None:
                return result
    return None


def _extract_camera_encoder(
    fmt: Optional[dict[str, Any]],
    primary_video: Optional[dict[str, Any]],
) -> Optional[str]:
    """按 format.tags.encoder > primary_video.tags.encoder 读取编码器/设备串。"""

    def _lookup(tags: Any) -> Optional[str]:
        if not isinstance(tags, dict):
            return None
        normalized: dict[str, Any] = {}
        for raw_key, raw_value in tags.items():
            if isinstance(raw_key, str):
                normalized.setdefault(raw_key.strip().lower(), raw_value)
        if "encoder" not in normalized:
            return None
        value = normalized["encoder"]
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    fmt_tags = fmt.get("tags") if isinstance(fmt, dict) else None
    result = _lookup(fmt_tags)
    if result is not None:
        return result
    if isinstance(primary_video, dict):
        return _lookup(primary_video.get("tags"))
    return None


_CAMERA_MODEL_KEYS = (
    "com.apple.quicktime.model",
    "model",
    "camera_model",
    "device_model",
    "com.android.model",
    "com.xiaomi.model",
    "com.dji.model",
)


def _extract_camera_model(
    fmt: Optional[dict[str, Any]],
    primary_video: Optional[dict[str, Any]],
) -> Optional[str]:
    """按明确机型标签优先级读取机型；缺失或空串返回 None。"""

    def _normalized(tags: Any) -> dict[str, Any]:
        if not isinstance(tags, dict):
            return {}
        result: dict[str, Any] = {}
        for raw_key, raw_value in tags.items():
            if isinstance(raw_key, str):
                result.setdefault(raw_key.strip().lower(), raw_value)
        return result

    fmt_tags = _normalized(fmt.get("tags") if isinstance(fmt, dict) else None)
    video_tags = _normalized(
        primary_video.get("tags") if isinstance(primary_video, dict) else None
    )
    for key in _CAMERA_MODEL_KEYS:
        for tags in (fmt_tags, video_tags):
            if key not in tags:
                continue
            value = tags[key]
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
    return None


_HANDHELD_DEVICE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # 云台 / 运动相机
        r"osmopocket",
        r"osmo\s*pocket",
        r"dji\s*pocket",
        r"osmoaction",
        r"osmo\s*action",
        r"dji\s*action",
        r"osmomobile",
        r"osmo\s*mobile",
        r"osmo360",
        r"\bgopro\b",
        r"\bhero\s*\d+",
        r"\binsta360\b",
        r"\bace\s*pro\b",
        # 手机
        r"\biphone\b",
        r"\bipad\b",
        r"\bpixel\b",
        r"\bgalaxy\b",
        r"\bxiaomi\b",
        r"\bredmi\b",
        r"\bhuawei\b",
        r"\bhonor\b",
        r"\boppo\b",
        r"\bvivo\b",
        r"\boneplus\b",
        r"\brealme\b",
        r"\bxperia\b",
        # 常规地面相机
        r"\bilce-",
        r"\bzv-",
        r"\bfx3\b",
        r"\bfx30\b",
        r"\beos\s",
        r"\blumix\b",
        r"\bfujifilm\b",
        r"\bnikon\b",
        r"\bblackmagic\b",
    )
)

_DRONE_DEVICE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bmavic\b",
        r"\bdji\s*mini\b",
        r"\bmini\s*(?:2|3|4|se)\b",
        r"\bmini[234]\b",
        r"\bdji\s*air\b",
        r"\bair\s*[23]\b",
        r"\bair[23]\b",
        r"\bphantom\b",
        r"\binspire\b",
        r"\bavata\b",
        r"\bdji\s*fpv\b",
        r"\bdji\s*neo\b",
        r"\bdji\s*flip\b",
        r"\bmatrice\b",
        r"\bskydio\b",
        r"\bautel\s*evo\b",
        r"\bevo\s*(?:lite|nano)\b",
    )
)


def classify_camera_device_class(
    camera_encoder: Optional[str],
    camera_model: Optional[str],
) -> str:
    """依据明确机型/编码器标签归一化设备类别：handheld_ground / drone / unknown。"""
    candidates = []
    for value in (camera_model, camera_encoder):
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())
    if not candidates:
        return "unknown"
    # 手持/地面设备优先，确保 DJI OsmoPocket / OsmoAction 绝不被误判为无人机
    for text in candidates:
        if any(pattern.search(text) for pattern in _HANDHELD_DEVICE_PATTERNS):
            return "handheld_ground"
    for text in candidates:
        if any(pattern.search(text) for pattern in _DRONE_DEVICE_PATTERNS):
            return "drone"
    return "unknown"


def _extract_camera_metadata(
    fmt: Optional[dict[str, Any]],
    primary_video: Optional[dict[str, Any]],
    primary_audio: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], Optional[str], str]:
    """提取 (camera_encoder, camera_model, camera_device_class)。"""
    del primary_audio  # 预留参数位，当前机型元数据仅来自容器与主视频流
    encoder = _extract_camera_encoder(fmt, primary_video)
    model = _extract_camera_model(fmt, primary_video)
    device_class = classify_camera_device_class(encoder, model)
    return encoder, model, device_class


def _extract_rotation(stream: Optional[dict[str, Any]]) -> float:
    """从 side_data_list[].rotation 或 tags.rotate 读取原始旋转角（度）。"""
    if not isinstance(stream, dict):
        return 0.0
    side_data_list = stream.get("side_data_list")
    if isinstance(side_data_list, list):
        for item in side_data_list:
            if isinstance(item, dict) and item.get("rotation") is not None:
                value = _to_float(item.get("rotation"))
                if value is not None:
                    return value
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for key in _ROTATION_KEYS:
            if key in tags and tags.get(key) is not None:
                value = _to_float(tags.get(key))
                if value is not None:
                    return value
    return 0.0


def _normalize_rotation(value: float) -> int:
    """把旋转角归一化到 0..359 整数度（例如 -90 -> 270）。"""
    return int(round(value)) % 360


def parse_frame_rate(value: Any) -> Optional[float]:
    """解析 ffprobe 帧率字段（如 30000/1001 或 25/1）；非法返回 None。"""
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
        fps = _to_float(text)
        if fps is None:
            return None
    if fps <= 0 or not math.isfinite(fps):
        return None
    return round(fps, 3)


def _stream_summary(stream: dict[str, Any]) -> dict[str, Any]:
    """输出单条流的精简摘要，供全量流探测留档。"""
    summary: dict[str, Any] = {
        "index": _to_int(stream.get("index")),
        "codec_type": stream.get("codec_type"),
        "codec_name": stream.get("codec_name"),
        "codec_long_name": stream.get("codec_long_name"),
        "duration": _to_float(stream.get("duration")),
        "bit_rate": _to_int(stream.get("bit_rate")),
    }
    if stream.get("codec_type") == "video":
        rotation = _extract_rotation(stream)
        rotated = _normalize_rotation(rotation)
        coded_width = _to_int(stream.get("width"))
        coded_height = _to_int(stream.get("height"))
        swap = abs(rotated) % 180 == 90
        summary.update(
            {
                "width": coded_height if swap else coded_width,
                "height": coded_width if swap else coded_height,
                "coded_width": coded_width,
                "coded_height": coded_height,
                "rotation": rotated,
                "fps": parse_frame_rate(stream.get("avg_frame_rate"))
                or parse_frame_rate(stream.get("r_frame_rate")),
                "pix_fmt": stream.get("pix_fmt"),
                "attached_pic": _is_attached_pic(stream),
                "nb_frames": _to_int(stream.get("nb_frames")),
            }
        )
    elif stream.get("codec_type") == "audio":
        summary.update(
            {
                "sample_rate": _to_int(stream.get("sample_rate")),
                "channels": _to_int(stream.get("channels")),
                "channel_layout": stream.get("channel_layout"),
            }
        )
    return summary


def parse_probe_json(payload: dict[str, Any], path: Optional[PathLike] = None) -> dict[str, Any]:
    """把 ffprobe JSON 解析为标准化素材建档字典（护栏 ① 核心）。"""
    if not isinstance(payload, dict):
        raise MediaError("ffprobe 输出不是 JSON 对象")
    streams = payload.get("streams")
    if not isinstance(streams, list):
        streams = []
    fmt = payload.get("format")
    if not isinstance(fmt, dict):
        fmt = {}

    all_video = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"]
    video_streams = [s for s in all_video if not _is_attached_pic(s)]
    audio_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
    primary_video = video_streams[0] if video_streams else None
    primary_audio = audio_streams[0] if audio_streams else None

    coded_width = _to_int(primary_video.get("width")) if primary_video else None
    coded_height = _to_int(primary_video.get("height")) if primary_video else None
    rotation = _normalize_rotation(_extract_rotation(primary_video)) if primary_video else 0
    swapped = bool(primary_video) and abs(rotation) % 180 == 90
    if swapped:
        width, height = coded_height, coded_width
    else:
        width, height = coded_width, coded_height

    fps: Optional[float] = None
    if primary_video:
        fps = parse_frame_rate(primary_video.get("avg_frame_rate"))
        if fps is None:
            fps = parse_frame_rate(primary_video.get("r_frame_rate"))

    duration = _to_float(fmt.get("duration"))
    if duration is None and primary_video:
        duration = _to_float(primary_video.get("duration"))
    if duration is None and primary_audio:
        duration = _to_float(primary_audio.get("duration"))

    size_bytes = _to_int(fmt.get("size"))
    if size_bytes is None and path is not None:
        try:
            candidate = _Path(path)
            if candidate.is_file():
                size_bytes = candidate.stat().st_size
        except OSError:
            size_bytes = None

    creation_time = _extract_creation_time(fmt, primary_video, primary_audio)
    camera_encoder, camera_model, camera_device_class = _extract_camera_metadata(
        fmt, primary_video, primary_audio
    )

    return {
        "path": str(path) if path is not None else "",
        "format_name": fmt.get("format_name"),
        "format_long_name": fmt.get("format_long_name"),
        "duration": duration,
        "creation_time": creation_time,
        "camera_encoder": camera_encoder,
        "camera_model": camera_model,
        "camera_device_class": camera_device_class,
        "size_bytes": size_bytes,
        "bit_rate": _to_int(fmt.get("bit_rate")),
        "nb_streams": len(streams),
        "has_video": primary_video is not None,
        "has_audio": bool(audio_streams),
        "attached_pic_count": len(all_video) - len(video_streams),
        "coded_width": coded_width,
        "coded_height": coded_height,
        "width": width,
        "height": height,
        "rotation": rotation,
        "rotation_swapped": swapped,
        "fps": fps,
        "video_codec": primary_video.get("codec_name") if primary_video else None,
        "pix_fmt": primary_video.get("pix_fmt") if primary_video else None,
        "video_stream_index": _to_int(primary_video.get("index")) if primary_video else None,
        "audio_codec": primary_audio.get("codec_name") if primary_audio else None,
        "sample_rate": _to_int(primary_audio.get("sample_rate")) if primary_audio else None,
        "channels": _to_int(primary_audio.get("channels")) if primary_audio else None,
        "channel_layout": primary_audio.get("channel_layout") if primary_audio else None,
        "audio_stream_index": _to_int(primary_audio.get("index")) if primary_audio else None,
        "video_streams": [_stream_summary(s) for s in video_streams],
        "audio_streams": [_stream_summary(s) for s in audio_streams],
        "attached_pic_streams": [_stream_summary(s) for s in all_video if _is_attached_pic(s)],
    }


# ---------------------------------------------------------------- 探测


def probe(
    media_path: PathLike,
    *,
    ffprobe: Optional[str] = None,
    timeout: Optional[float] = 60.0,
    path_env: Optional[str] = None,
) -> dict[str, Any]:
    """调用独立版 ffprobe 对素材建档，返回标准化字典。"""
    source = Path(media_path)
    if not source.is_file():
        raise MediaError(f"找不到媒体文件：{source}")
    executable = ffprobe or _common.find_ffprobe(path_env=path_env)
    command = [
        executable,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(source),
    ]
    try:
        result = _common.run_command(command, timeout=timeout)
    except (OSError, _common.BrainError) as exc:
        raise MediaError(f"调用 ffprobe 失败：{exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or "").strip()[:500]
        raise MediaError(f"ffprobe 探测失败（退出码 {result.returncode}）：{detail}")
    try:
        payload = json.loads(result.stdout or "")
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe 输出无法解析为 JSON：{exc}") from exc
    return parse_probe_json(payload, path=source)


# ---------------------------------------------------------------- 批量目录探测


def _require_directory(directory: PathLike) -> Path:
    root = Path(directory)
    if not root.is_dir():
        raise MediaError(f"找不到素材目录：{root}")
    return root.resolve()


def _list_video_files(root: Path, recursive: bool) -> list[Path]:
    if recursive:
        candidates = [item for item in root.rglob("*") if item.is_file()]
    else:
        candidates = [item for item in root.iterdir() if item.is_file()]
    videos: list[tuple[str, Path]] = []
    for item in candidates:
        rel_parts = item.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if item.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        rel_key = "/".join(rel_parts).casefold()
        videos.append((rel_key, item.resolve()))
    videos.sort(key=lambda pair: pair[0])
    return [path for _, path in videos]


def iter_video_files(directory: PathLike, *, recursive: bool = False) -> list[Path]:
    """扫描目录内的视频素材文件（跳过隐藏文件，按相对路径确定性排序）。"""
    root = _require_directory(directory)
    return _list_video_files(root, recursive)


def _assign_media_ids(root: Path, records: Sequence[dict[str, Any]]) -> list[str]:
    """优先使用唯一 stem 作为 id；重名回退相对路径，再冲突追加 _2/_3。"""
    stems: list[str] = []
    relatives: list[str] = []
    for record in records:
        path = Path(str(record.get("path", "")))
        try:
            relative = path.resolve().relative_to(root.resolve()).as_posix()
        except Exception:
            relative = path.name or str(path)
        stems.append(path.stem)
        relatives.append(relative)
    counts: dict[str, int] = {}
    for stem in stems:
        key = stem.casefold()
        counts[key] = counts.get(key, 0) + 1
    used: set[str] = set()
    ids: list[str] = []
    for stem, relative in zip(stems, relatives):
        base = stem if counts.get(stem.casefold(), 0) == 1 else relative
        if not base:
            base = relative or "media"
        candidate = base
        suffix = 2
        while candidate.casefold() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate.casefold())
        ids.append(candidate)
    return ids


def build_media_index_payload(
    directory: PathLike,
    files: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """把 probe_dir 的探测记录转换为 frame.py 可直接消费的 media_index 结构。

    关键防双交换红线：width/height 填 coded_width/coded_height，rotation 填归一化
    旋转角，display_width/display_height 另附真实显示宽高；这样 frame.display_size
    在 rotation=90/270 时只会交换一次，不会发生二次交换。
    """
    root = Path(directory)
    try:
        root_resolved = root.resolve()
    except OSError:
        root_resolved = root
    records = list(files)
    if isinstance(files, dict) and isinstance(files.get("files"), list):  # type: ignore[arg-type]
        records = list(files["files"])  # type: ignore[index]
    ids = _assign_media_ids(root_resolved, records)
    entries: list[dict[str, Any]] = []
    for record, media_id in zip(records, ids):
        path_text = str(record.get("path", ""))
        name = Path(path_text).name if path_text else ""
        coded_width = record.get("coded_width")
        if coded_width is None:
            coded_width = record.get("width")
        coded_height = record.get("coded_height")
        if coded_height is None:
            coded_height = record.get("height")
        rotation_raw = _to_float(record.get("rotation"))
        rotation = _normalize_rotation(rotation_raw if rotation_raw is not None else 0.0)
        entries.append(
            {
                "id": media_id,
                "name": name,
                "path": path_text,
                "width": coded_width,
                "height": coded_height,
                "rotation": rotation,
                "display_width": record.get("width"),
                "display_height": record.get("height"),
                "rotation_swapped": bool(record.get("rotation_swapped", False)),
                "duration": record.get("duration"),
                "fps": record.get("fps"),
                "has_audio": bool(record.get("has_audio", False)),
                "video_codec": record.get("video_codec"),
                "audio_codec": record.get("audio_codec"),
                "camera_encoder": record.get("camera_encoder"),
                "camera_model": record.get("camera_model"),
                "camera_device_class": record.get("camera_device_class") or "unknown",
            }
        )
    return {"dir": str(root_resolved), "count": len(entries), "files": entries}


# ---------------------------------------------------------------- clip_manifest 全量骨架

CLIP_MANIFEST_SCHEMA_VERSION = "1.0"

_DEVICE_PREFIX_UNDERSCORE_RE = re.compile(r"^[A-Za-z]{2,8}_")
_DEVICE_PREFIX_LETTERS_DIGITS_RE = re.compile(r"^[A-Za-z]{1,8}(?=\d)")


def extract_device_prefix(filename: str) -> str:
    """从文件名提取设备/机位前缀；无法识别返回 "UNKNOWN"。"""
    stem = Path(str(filename)).stem
    match = _DEVICE_PREFIX_UNDERSCORE_RE.match(stem)
    if match:
        return match.group(0).upper()
    match = _DEVICE_PREFIX_LETTERS_DIGITS_RE.match(stem)
    if match:
        return match.group(0).upper()
    return "UNKNOWN"


def normalize_manifest_path(path: PathLike) -> str:
    """把路径统一转为 POSIX 字符串（仅规范分隔符，不做大小写折叠）。"""
    return Path(path).as_posix()


def _manifest_match_key(path: PathLike) -> str:
    """生成 Windows 大小写/斜杠无关的规范路径匹配键。"""
    candidate = Path(path)
    try:
        resolved = candidate.resolve()
    except Exception:
        return candidate.as_posix().casefold()
    return os.path.normcase(resolved.as_posix())


def _keep_nonempty_str(previous: dict[str, Any], key: str, default: str = "") -> str:
    value = previous.get(key)
    if isinstance(value, str) and value.strip():
        return value
    return default


def build_clip_manifest_payload(
    directory: PathLike,
    files: Sequence[dict[str, Any]],
    *,
    errors: Optional[Sequence[dict[str, Any]]] = None,
    existing_manifest: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """把探测成功与失败的素材合并为 100% 全量 clip_manifest 骨架结构。"""
    root = Path(directory)
    try:
        root_resolved = root.resolve()
    except OSError:
        root_resolved = root

    existing_map: dict[str, dict[str, Any]] = {}
    if isinstance(existing_manifest, dict):
        raw_clips = existing_manifest.get("clips")
        if isinstance(raw_clips, list):
            for item in raw_clips:
                if not isinstance(item, dict):
                    continue
                key = item.get("norm_path")
                if not isinstance(key, str) or not key:
                    raw_path = item.get("path")
                    if not raw_path:
                        continue
                    key = _manifest_match_key(raw_path)
                existing_map[key] = item

    combined: list[tuple[str, str, dict[str, Any], bool, Optional[str]]] = []
    seen: set[str] = set()

    def _add(record: dict[str, Any], probe_ok: bool, probe_error: Optional[str]) -> None:
        raw_path = str(record.get("path", "") or "")
        if not raw_path:
            return
        norm_key = _manifest_match_key(raw_path)
        if norm_key in seen:
            return
        seen.add(norm_key)
        combined.append((raw_path, norm_key, record, probe_ok, probe_error))

    for record in files or []:
        if isinstance(record, dict):
            _add(record, True, None)
    for err in errors or []:
        if not isinstance(err, dict):
            continue
        raw_path = str(err.get("path", "") or "")
        if not raw_path:
            continue
        error_text = err.get("error")
        _add({"path": raw_path}, False, "" if error_text is None else str(error_text))

    def _sort_key(item: tuple[str, str, dict[str, Any], bool, Optional[str]]) -> tuple[str, str]:
        raw_path = item[0]
        try:
            relative = Path(raw_path).resolve().relative_to(root_resolved).as_posix()
        except Exception:
            relative = Path(raw_path).name or raw_path
        return (relative.casefold(), relative)

    combined.sort(key=_sort_key)

    records_for_ids = [{"path": item[0]} for item in combined]
    ids = _assign_media_ids(root_resolved, records_for_ids)

    clips: list[dict[str, Any]] = []
    for index, ((raw_path, norm_key, record, probe_ok, probe_error), media_id) in enumerate(
        zip(combined, ids), start=1
    ):
        previous = existing_map.get(norm_key) or {}
        rotation_raw = _to_float(record.get("rotation"))
        rotation = _normalize_rotation(rotation_raw if rotation_raw is not None else 0.0)

        content_summary = _keep_nonempty_str(previous, "content_summary")
        shot_type = _keep_nonempty_str(previous, "shot_type")
        has_hero_subject = previous.get("has_hero_subject")
        if has_hero_subject is None:
            has_hero_subject = None
        old_decision = previous.get("decision")
        if isinstance(old_decision, str) and old_decision.strip() and old_decision != "pending":
            decision = old_decision
        else:
            decision = "pending"
        decision_reason = _keep_nonempty_str(previous, "decision_reason")
        old_motion = previous.get("motion")
        motion = old_motion if isinstance(old_motion, dict) else None

        clips.append(
            {
                "index": index,
                "id": media_id,
                "name": Path(raw_path).name,
                "path": normalize_manifest_path(raw_path),
                "norm_path": norm_key,
                "device_prefix": extract_device_prefix(Path(raw_path).name),
                "creation_time": record.get("creation_time"),
                "camera_encoder": record.get("camera_encoder"),
                "camera_model": record.get("camera_model"),
                "camera_device_class": record.get("camera_device_class") or "unknown",
                "duration": record.get("duration"),
                "width": record.get("width"),
                "height": record.get("height"),
                "coded_width": record.get("coded_width"),
                "coded_height": record.get("coded_height"),
                "rotation": rotation,
                "fps": record.get("fps"),
                "has_audio": bool(record.get("has_audio", False)),
                "size_bytes": record.get("size_bytes"),
                "probe_ok": bool(probe_ok),
                "probe_error": probe_error,
                "content_summary": content_summary,
                "shot_type": shot_type,
                "has_hero_subject": has_hero_subject,
                "decision": decision,
                "decision_reason": decision_reason,
                "motion": motion,
            }
        )

    return {
        "schema_version": CLIP_MANIFEST_SCHEMA_VERSION,
        "dir": str(root_resolved),
        "count": len(clips),
        "clips": clips,
    }


def write_clip_manifest(
    target_path: PathLike,
    directory: PathLike,
    files: Sequence[dict[str, Any]],
    *,
    errors: Optional[Sequence[dict[str, Any]]] = None,
) -> str:
    """幂等写出 clip_manifest.json：已有合法对象时无损合并已填内容后落盘。"""
    target = Path(target_path)
    existing_manifest: Optional[dict[str, Any]] = None
    if target.is_file():
        try:
            loaded = _common.read_json(target)
            if isinstance(loaded, dict):
                existing_manifest = loaded
        except Exception:
            existing_manifest = None
    payload = build_clip_manifest_payload(
        directory,
        files,
        errors=errors,
        existing_manifest=existing_manifest,
    )
    _common.write_json(target, payload)
    return str(target.resolve())


def probe_dir(
    directory: PathLike,
    *,
    output_index: Optional[PathLike] = None,
    recursive: bool = False,
    ffprobe: Optional[str] = None,
    timeout: Optional[float] = 60.0,
    path_env: Optional[str] = None,
    manifest_path: Optional[PathLike] = None,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """单次批量扫描目录内视频素材，逐条探测并可选写出 media_index.json。"""
    root = _require_directory(directory)
    paths = _list_video_files(root, recursive)
    executable = ffprobe
    if paths and not executable:
        executable = _common.find_ffprobe(path_env=path_env)
    files: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for path in paths:
        try:
            files.append(
                probe(
                    path,
                    ffprobe=executable,
                    timeout=timeout,
                    path_env=path_env,
                )
            )
        except MediaError as exc:
            errors.append({"path": str(path), "error": str(exc)})
    index_path: Optional[str] = None
    if output_index is not None:
        payload = build_media_index_payload(root, files)
        target = Path(output_index)
        _common.write_json(target, payload)
        index_path = str(target.resolve())
    written_manifest_path: Optional[str] = None
    if write_manifest:
        manifest_target: Optional[Path] = None
        if manifest_path is not None:
            manifest_target = Path(manifest_path)
        elif output_index is not None:
            manifest_target = Path(output_index).parent / "clip_manifest.json"
        if manifest_target is not None:
            written_manifest_path = write_clip_manifest(
                manifest_target,
                root,
                files,
                errors=errors,
            )
    return {
        "dir": str(root),
        "recursive": bool(recursive),
        "count": len(files),
        "error_count": len(errors),
        "files": files,
        "errors": errors,
        "output_index": index_path,
        "manifest_path": written_manifest_path,
        "next_step_hint": "请先读取 skills/EDITING_RULES.md 及对应预设文件（skills/presets/short_news.md 或 default.md），再进入选片与写计划。",
    }


# ---------------------------------------------------------------- 抽帧（内存管道）


def extract_frame_png(
    media_path: PathLike,
    timestamp: float = 0.0,
    *,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = 90.0,
    path_env: Optional[str] = None,
) -> bytes:
    """用独立版 ffmpeg 从素材指定时间点抽单帧 PNG 到内存（不落盘、不拷整片）。"""
    source = Path(media_path)
    if not source.is_file():
        raise MediaError(f"找不到媒体文件：{source}")
    executable = ffmpeg or _common.find_ffmpeg(path_env=path_env)
    seek_time = max(0.0, float(timestamp))
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{seek_time:.3f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    try:
        result = _common.run_binary(command, timeout=timeout)
    except (OSError, _common.BrainError) as exc:
        raise MediaError(f"调用 ffmpeg 抽帧失败：{exc}") from exc
    if result.returncode != 0 or not result.stdout:
        detail = _common.decode_utf8(result.stderr).strip()[:500]
        raise MediaError(
            f"ffmpeg 抽帧失败（时间点 {seek_time:.3f}s，退出码 {result.returncode}）：{detail}"
        )
    return bytes(result.stdout)


# ---------------------------------------------------------------- Pillow 拼图基础


def _import_pil():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:  # pragma: no cover - 环境缺 Pillow 时给出中文提示
        raise MediaError("缺少 Pillow，请先安装 Pillow 后再生成接触表/帧条") from exc
    return Image, ImageDraw, ImageFont


def find_cjk_font() -> Optional[str]:
    """查找可渲染中文的系统字体文件；找不到返回 None（退回默认字体）。"""
    candidates: list[Path] = []
    windir = os.environ.get("WINDIR") or r"C:\Windows"
    fonts_dir = Path(windir) / "Fonts"
    for name in (
        "msyh.ttc",
        "msyhbd.ttc",
        "msyh.ttf",
        "simhei.ttf",
        "simsun.ttc",
        "Deng.ttf",
        "NotoSansCJKsc-Regular.otf",
    ):
        candidates.append(fonts_dir / name)
    candidates.extend(
        [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Medium.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    )
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def _load_font(ImageFont, size: int, font_path: Optional[str] = None):
    candidate = font_path or find_cjk_font()
    if candidate:
        try:
            return ImageFont.truetype(str(candidate), size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 旧版 Pillow 不支持 size 参数
        return ImageFont.load_default()


def format_timecode(seconds: float) -> str:
    """把秒数格式化为 HH:MM:SS.mmm。"""
    total_ms = int(round(max(0.0, float(seconds)) * 1000.0))
    hours, remain = divmod(total_ms, 3_600_000)
    minutes, remain = divmod(remain, 60_000)
    secs, millis = divmod(remain, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def sample_timestamps(duration: Optional[float], count: int) -> list[float]:
    """在时长内均匀取 count 个不贴边的抽帧时间点（单位秒）。"""
    if count <= 0:
        raise ValueError("count 必须为正整数")
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return [0.0]
    return [round(duration * (index + 0.5) / count, 3) for index in range(count)]


def _normalize_timestamps(
    media_path: PathLike,
    info: dict[str, Any],
    timestamps: Optional[Sequence[float]],
    count: int,
) -> list[float]:
    if timestamps is None:
        return sample_timestamps(info.get("duration"), count)
    result: list[float] = []
    for item in timestamps:
        value = _to_float(item)
        if value is None:
            raise MediaError(f"非法时间点：{item!r}")
        duration = _to_float(info.get("duration"))
        if duration is not None and duration > 0:
            value = min(max(0.0, value), max(0.0, duration - 0.001))
        else:
            value = max(0.0, value)
        result.append(round(value, 3))
    if not result:
        raise MediaError("timestamps 不能为空")
    return result


def _image_format(output_path: Path) -> str:
    suffix = output_path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "JPEG"
    if suffix == ".webp":
        return "WEBP"
    if suffix in (".bmp",):
        return "BMP"
    return "PNG"


def _build_grid(
    media_path: PathLike,
    output_path: PathLike,
    *,
    count: int,
    columns: int,
    tile_width: int,
    timestamps: Optional[Sequence[float]],
    title: Optional[str],
    font_path: Optional[str],
    ffmpeg: Optional[str],
    probe_info: Optional[dict[str, Any]],
    path_env: Optional[str],
    timeout: Optional[float],
) -> str:
    if count <= 0:
        raise MediaError("count 必须为正整数")
    if columns <= 0:
        raise MediaError("columns 必须为正整数")
    if tile_width <= 0:
        raise MediaError("tile_width 必须为正整数")
    source = Path(media_path)
    if not source.is_file():
        raise MediaError(f"找不到媒体文件：{source}")
    info = probe_info if probe_info is not None else probe(source, path_env=path_env)
    times = _normalize_timestamps(source, info, timestamps, count)

    png_frames: list[bytes] = []
    for timestamp in times:
        png_frames.append(
            extract_frame_png(
                source,
                timestamp,
                ffmpeg=ffmpeg,
                timeout=timeout,
                path_env=path_env,
            )
        )

    Image, ImageDraw, ImageFont = _import_pil()
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    tiles = []
    for png_bytes in png_frames:
        with Image.open(io.BytesIO(png_bytes)) as raw_frame:
            raw_frame.load()
            frame = raw_frame.convert("RGB")
        src_w, src_h = frame.size
        if src_w <= 0 or src_h <= 0:
            raise MediaError("抽出的帧尺寸异常")
        new_w = int(tile_width)
        new_h = max(1, int(round(src_h * (new_w / float(src_w)))))
        tiles.append(frame.resize((new_w, new_h), resample))

    tile_heights = [tile.size[1] for tile in tiles]
    max_tile_h = max(tile_heights)
    effective_cols = min(columns, len(tiles))
    rows = int(math.ceil(len(tiles) / float(effective_cols)))
    label_height = DEFAULT_LABEL_HEIGHT
    padding = DEFAULT_PADDING
    header_text = (title if title is not None else f"{source.name} · 接触表").strip()
    header_height = DEFAULT_HEADER_HEIGHT if header_text else 0

    cell_w = int(tile_width)
    cell_h = max_tile_h + label_height
    grid_w = effective_cols * cell_w + (effective_cols + 1) * padding
    grid_h = header_height + rows * cell_h + (rows + 1) * padding
    canvas = Image.new("RGB", (grid_w, grid_h), DEFAULT_BG)
    draw = ImageDraw.Draw(canvas)

    if header_text:
        header_font = _load_font(ImageFont, 18, font_path)
        draw.rectangle([0, 0, grid_w, header_height], fill=DEFAULT_HEADER_BG)
        try:
            bbox = draw.textbbox((0, 0), header_text, font=header_font)
            text_h = bbox[3] - bbox[1]
        except Exception:
            text_h = 18
        draw.text(
            (padding, max(2, (header_height - text_h) // 2 - 2)),
            header_text,
            font=header_font,
            fill=DEFAULT_TEXT_COLOR,
        )

    label_font_size = max(11, min(16, int(tile_width // 22)))
    label_font = _load_font(ImageFont, label_font_size, font_path)
    for index, tile in enumerate(tiles):
        row = index // effective_cols
        col = index % effective_cols
        cell_x = padding + col * (cell_w + padding)
        cell_y = header_height + padding + row * (cell_h + padding)
        tile_w, tile_h = tile.size
        offset_x = cell_x + max(0, (cell_w - tile_w) // 2)
        offset_y = cell_y + max(0, (max_tile_h - tile_h) // 2)
        canvas.paste(tile, (offset_x, offset_y))
        label_y = cell_y + max_tile_h
        draw.rectangle(
            [cell_x, label_y, cell_x + cell_w - 1, label_y + label_height - 1],
            fill=DEFAULT_LABEL_BG,
        )
        label_text = f"第{index + 1}帧 {format_timecode(times[index])}"
        try:
            lbox = draw.textbbox((0, 0), label_text, font=label_font)
            lh = lbox[3] - lbox[1]
        except Exception:
            lh = label_font_size
        draw.text(
            (cell_x + 4, label_y + max(1, (label_height - lh) // 2 - 1)),
            label_text,
            font=label_font,
            fill=DEFAULT_TEXT_COLOR,
        )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image_format = _image_format(target)
    save_kwargs: dict[str, Any] = {}
    if image_format == "JPEG":
        save_kwargs["quality"] = 92
    try:
        canvas.save(str(target), format=image_format, **save_kwargs)
    except Exception as exc:
        raise MediaError(f"保存拼图失败：{target}：{exc}") from exc
    return str(target)


def build_sheet(
    media_path: PathLike,
    output_path: PathLike,
    *,
    count: int = 9,
    columns: int = 3,
    tile_width: int = 320,
    timestamps: Optional[Sequence[float]] = None,
    title: Optional[str] = None,
    font_path: Optional[str] = None,
    ffmpeg: Optional[str] = None,
    probe_info: Optional[dict[str, Any]] = None,
    path_env: Optional[str] = None,
    timeout: Optional[float] = 90.0,
) -> str:
    """生成网格接触表（sheet）：等间隔抽帧 + 中文标题与时间码。返回输出路径。"""
    return _build_grid(
        media_path,
        output_path,
        count=count,
        columns=columns,
        tile_width=tile_width,
        timestamps=timestamps,
        title=title,
        font_path=font_path,
        ffmpeg=ffmpeg,
        probe_info=probe_info,
        path_env=path_env,
        timeout=timeout,
    )


def build_strip(
    media_path: PathLike,
    output_path: PathLike,
    *,
    count: int = 6,
    tile_width: int = 240,
    timestamps: Optional[Sequence[float]] = None,
    title: Optional[str] = None,
    font_path: Optional[str] = None,
    ffmpeg: Optional[str] = None,
    probe_info: Optional[dict[str, Any]] = None,
    path_env: Optional[str] = None,
    timeout: Optional[float] = 90.0,
) -> str:
    """生成单行横向帧条（strip）：抽帧 + 中文时间码。返回输出路径。"""
    total = len(timestamps) if timestamps is not None else count
    if total <= 0:
        raise MediaError("count 必须为正整数")
    resolved_title = f"{Path(media_path).name} · 帧条" if title is None else title
    return _build_grid(
        media_path,
        output_path,
        count=count,
        columns=total,
        tile_width=tile_width,
        timestamps=timestamps,
        title=resolved_title,
        font_path=font_path,
        ffmpeg=ffmpeg,
        probe_info=probe_info,
        path_env=path_env,
        timeout=timeout,
    )


# ---------------------------------------------------------------- 多素材总览图


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MediaError(f"{name} 必须为正整数")
    return value


def _overview_format(image_format: str) -> tuple[str, str]:
    text = str(image_format or "").strip().lower().lstrip(".")
    mapping = {
        "jpg": ("JPEG", "jpg"),
        "jpeg": ("JPEG", "jpeg"),
        "png": ("PNG", "png"),
        "webp": ("WEBP", "webp"),
    }
    if text not in mapping:
        raise MediaError(
            f"不支持的图片格式：{image_format!r}（仅支持 jpg/jpeg/png/webp）"
        )
    return mapping[text]


def _format_overview_duration(seconds: Optional[float]) -> str:
    value = _to_float(seconds)
    if value is None:
        return "--:--.-"
    tenths = int(round(max(0.0, value) * 10.0))
    minutes, remain = divmod(tenths, 600)
    secs, tenth = divmod(remain, 10)
    return f"{minutes:02d}:{secs:02d}.{tenth}"


def _measure_text(draw: Any, text: str, font: Any) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            return float(bbox[2] - bbox[0])
        except Exception:
            return float(len(text)) * 10.0


def _truncate_text_to_width(draw: Any, text: str, font: Any, max_width: float) -> str:
    if max_width <= 0:
        return ""
    if _measure_text(draw, text, font) <= max_width:
        return text
    ellipsis = "…"
    if _measure_text(draw, ellipsis, font) > max_width:
        ellipsis = "..."
        if _measure_text(draw, ellipsis, font) > max_width:
            return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if _measure_text(draw, text[:mid] + ellipsis, font) <= max_width:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + ellipsis


def _contain_frame(frame: Any, slot_w: int, slot_h: int, resample: Any) -> Any:
    src_w, src_h = frame.size
    if src_w <= 0 or src_h <= 0:
        raise MediaError("抽出的帧尺寸异常")
    scale = min(slot_w / float(src_w), slot_h / float(src_h))
    new_w = max(1, min(slot_w, int(round(src_w * scale))))
    new_h = max(1, min(slot_h, int(round(src_h * scale))))
    return frame.resize((new_w, new_h), resample)


def build_overview(
    directory: PathLike,
    output_dir: PathLike,
    *,
    per_page: int = 16,
    columns: int = 2,
    frame_count: int = 3,
    tile_width: int = 160,
    recursive: bool = False,
    prefix: str = "overview",
    image_format: str = "jpg",
    font_path: Optional[str] = None,
    ffmpeg: Optional[str] = None,
    ffprobe: Optional[str] = None,
    path_env: Optional[str] = None,
    timeout: Optional[float] = 90.0,
    manifest_path: Optional[PathLike] = None,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """把多条视频按分页拼成少量总览图，每条抽前/中/后代表帧并绘制中文标签。"""
    per_page = _require_positive_int("per_page", per_page)
    columns = _require_positive_int("columns", columns)
    frame_count = _require_positive_int("frame_count", frame_count)
    tile_width = _require_positive_int("tile_width", tile_width)
    pil_format, extension = _overview_format(image_format)
    root = _require_directory(directory)
    out_root = Path(output_dir).resolve()
    paths = _list_video_files(root, recursive)
    count = len(paths)
    if not paths:
        written_empty_manifest: Optional[str] = None
        if write_manifest and manifest_path is not None:
            written_empty_manifest = write_clip_manifest(manifest_path, root, [])
        return {
            "dir": str(root),
            "output_dir": str(out_root),
            "per_page": per_page,
            "columns": columns,
            "frame_count": frame_count,
            "count": 0,
            "page_count": 0,
            "pages": [],
            "errors": [],
            "manifest_path": written_empty_manifest,
        }

    page_count = int(math.ceil(count / float(per_page)))
    ffprobe_exe = ffprobe or _common.find_ffprobe(path_env=path_env)
    ffmpeg_exe = ffmpeg or _common.find_ffmpeg(path_env=path_env)
    Image, ImageDraw, ImageFont = _import_pil()
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    out_root.mkdir(parents=True, exist_ok=True)

    slot_w = int(tile_width)
    slot_h = max(1, int(round(tile_width * 9 / 16)))
    frame_gap = 4
    card_width = frame_count * slot_w + max(0, frame_count - 1) * frame_gap
    label_font_size = max(12, min(18, int(round(tile_width / 10.0))))
    label_height = max(24, label_font_size + 12)
    card_height = label_height + slot_h
    header_height = 40
    padding = 10
    card_gap = 10
    text_pad = 6
    title_font = _load_font(ImageFont, 20, font_path)
    label_font = _load_font(ImageFont, label_font_size, font_path)
    placeholder_font = _load_font(ImageFont, max(14, label_font_size), font_path)
    digits = 3 if page_count >= 100 else 2

    pages: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    manifest_files: list[dict[str, Any]] = []
    manifest_errors: list[dict[str, Any]] = []
    for page_index in range(page_count):
        page_no = page_index + 1
        start = page_index * per_page
        chunk = paths[start : start + per_page]
        effective_cols = min(columns, len(chunk))
        rows = int(math.ceil(len(chunk) / float(effective_cols)))
        page_width = (
            padding * 2
            + effective_cols * card_width
            + max(0, effective_cols - 1) * card_gap
        )
        page_height = (
            header_height
            + padding
            + rows * card_height
            + max(0, rows - 1) * card_gap
            + padding
        )
        canvas = Image.new("RGB", (page_width, page_height), DEFAULT_BG)
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, page_width, header_height], fill=DEFAULT_HEADER_BG)
        title_text = (
            f"{root.name or str(root)} · 总览 第 {page_no}/{page_count} 页 · 共 {count} 条"
        )
        try:
            tbox = draw.textbbox((0, 0), title_text, font=title_font)
            title_h = tbox[3] - tbox[1]
        except Exception:
            title_h = 20
        draw.text(
            (padding, max(2, (header_height - title_h) // 2 - 2)),
            title_text,
            font=title_font,
            fill=DEFAULT_TEXT_COLOR,
        )

        page_items: list[dict[str, Any]] = []
        for local_index, path in enumerate(chunk):
            global_index = start + local_index + 1
            row = local_index // effective_cols
            col = local_index % effective_cols
            card_x = padding + col * (card_width + card_gap)
            card_y = header_height + padding + row * (card_height + card_gap)
            info: dict[str, Any] = {}
            timestamps: list[float] = []
            decoded_frames: list[Any] = []
            error_text: Optional[str] = None
            probe_succeeded = False
            try:
                info = probe(
                    path,
                    ffprobe=ffprobe_exe,
                    timeout=timeout,
                    path_env=path_env,
                )
                probe_succeeded = True
                timestamps = sample_timestamps(info.get("duration"), frame_count)
                for timestamp in timestamps:
                    png_bytes = extract_frame_png(
                        path,
                        timestamp,
                        ffmpeg=ffmpeg_exe,
                        timeout=timeout,
                        path_env=path_env,
                    )
                    with Image.open(io.BytesIO(png_bytes)) as raw_frame:
                        raw_frame.load()
                        decoded_frames.append(raw_frame.convert("RGB"))
            except Exception as exc:
                error_text = str(exc) if isinstance(exc, MediaError) else f"{type(exc).__name__}: {exc}"
                errors.append({"path": str(path), "error": error_text})
                decoded_frames = []
            if probe_succeeded:
                manifest_record = dict(info) if isinstance(info, dict) else {}
                if not manifest_record.get("path"):
                    manifest_record["path"] = str(path)
                manifest_files.append(manifest_record)
            else:
                manifest_errors.append(
                    {"path": str(path), "error": error_text or ""}
                )

            duration_text = _format_overview_duration(info.get("duration"))
            draw.rectangle(
                [card_x, card_y, card_x + card_width - 1, card_y + label_height - 1],
                fill=DEFAULT_LABEL_BG,
            )
            prefix_text = f"#{global_index:02d}  {duration_text}  "
            try:
                lbbox = draw.textbbox((0, 0), prefix_text, font=label_font)
                lh = lbbox[3] - lbbox[1]
            except Exception:
                lh = label_font_size
            text_y = card_y + max(1, (label_height - lh) // 2 - 1)
            text_x = card_x + text_pad
            draw.text(
                (text_x, text_y),
                prefix_text,
                font=label_font,
                fill=DEFAULT_TEXT_COLOR,
            )
            prefix_width = _measure_text(draw, prefix_text, label_font)
            available = card_width - 2 * text_pad - prefix_width
            filename_text = _truncate_text_to_width(
                draw, path.name, label_font, available
            )
            if filename_text:
                draw.text(
                    (text_x + prefix_width, text_y),
                    filename_text,
                    font=label_font,
                    fill=DEFAULT_TEXT_COLOR,
                )

            body_y = card_y + label_height
            if error_text is not None:
                draw.rectangle(
                    [card_x, body_y, card_x + card_width - 1, body_y + slot_h - 1],
                    fill=_OVERVIEW_PLACEHOLDER_BG,
                )
                placeholder = "读取失败"
                try:
                    pbox = draw.textbbox((0, 0), placeholder, font=placeholder_font)
                    pw = pbox[2] - pbox[0]
                    ph = pbox[3] - pbox[1]
                except Exception:
                    pw = len(placeholder) * label_font_size
                    ph = label_font_size
                draw.text(
                    (
                        card_x + max(0, (card_width - pw) // 2),
                        body_y + max(0, (slot_h - ph) // 2 - 1),
                    ),
                    placeholder,
                    font=placeholder_font,
                    fill=_OVERVIEW_PLACEHOLDER_TEXT,
                )
            else:
                for frame_idx in range(frame_count):
                    slot_x = card_x + frame_idx * (slot_w + frame_gap)
                    draw.rectangle(
                        [slot_x, body_y, slot_x + slot_w - 1, body_y + slot_h - 1],
                        fill=_OVERVIEW_SLOT_BG,
                    )
                    if frame_idx < len(decoded_frames):
                        tile = _contain_frame(
                            decoded_frames[frame_idx], slot_w, slot_h, resample
                        )
                        tw, th = tile.size
                        canvas.paste(
                            tile,
                            (
                                slot_x + (slot_w - tw) // 2,
                                body_y + (slot_h - th) // 2,
                            ),
                        )

            page_items.append(
                {
                    "index": global_index,
                    "name": path.name,
                    "path": str(path),
                    "duration": info.get("duration"),
                    "timestamps": timestamps,
                    "ok": error_text is None,
                    "error": error_text,
                }
            )

        filename = f"{prefix}_{page_no:0{digits}d}.{extension}"
        target = out_root / filename
        save_kwargs: dict[str, Any] = {}
        if pil_format in ("JPEG", "WEBP"):
            save_kwargs["quality"] = 90
        try:
            canvas.save(str(target), format=pil_format, **save_kwargs)
        except Exception as exc:
            raise MediaError(f"保存总览图失败：{target}：{exc}") from exc
        pages.append(
            {
                "page": page_no,
                "path": str(target),
                "count": len(chunk),
                "items": page_items,
            }
        )

    written_manifest_path: Optional[str] = None
    if write_manifest:
        manifest_target = (
            Path(manifest_path) if manifest_path is not None else out_root / "clip_manifest.json"
        )
        written_manifest_path = write_clip_manifest(
            manifest_target,
            root,
            manifest_files,
            errors=manifest_errors,
        )

    return {
        "dir": str(root),
        "output_dir": str(out_root),
        "per_page": per_page,
        "columns": columns,
        "frame_count": frame_count,
        "count": count,
        "page_count": page_count,
        "pages": pages,
        "errors": errors,
        "manifest_path": written_manifest_path,
    }


# 兼容常用简短别名
sheet = build_sheet
strip = build_strip


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="本地 0 积分媒体探测 / 接触表 / 帧条工具")
    sub = parser.add_subparsers(dest="command", required=True)

    probe_parser = sub.add_parser("probe", help="探测单个素材并输出 JSON")
    probe_parser.add_argument("media", help="素材路径")
    probe_parser.add_argument("--out", help="可选：JSON 输出文件（UTF-8 无 BOM）")

    sheet_parser = sub.add_parser("sheet", help="生成网格接触表 PNG/JPG")
    sheet_parser.add_argument("media", help="素材路径")
    sheet_parser.add_argument("output", help="输出图片路径")
    sheet_parser.add_argument("--count", type=int, default=9)
    sheet_parser.add_argument("--columns", type=int, default=3)
    sheet_parser.add_argument("--tile-width", type=int, default=320)
    sheet_parser.add_argument("--title", default=None)

    strip_parser = sub.add_parser("strip", help="生成单行帧条 PNG/JPG")
    strip_parser.add_argument("media", help="素材路径")
    strip_parser.add_argument("output", help="输出图片路径")
    strip_parser.add_argument("--count", type=int, default=6)
    strip_parser.add_argument("--tile-width", type=int, default=240)
    strip_parser.add_argument("--title", default=None)

    probe_dir_parser = sub.add_parser(
        "probe-dir", help="批量扫描目录内全部视频素材并输出汇总 JSON"
    )
    probe_dir_parser.add_argument("dir", help="待扫描的素材目录")
    probe_dir_parser.add_argument(
        "--out", help="可选：汇总 JSON 输出文件（UTF-8 无 BOM）"
    )
    probe_dir_parser.add_argument(
        "--output-index",
        help="可选：额外写出 frame.py 可直接消费的 media_index.json",
    )
    probe_dir_parser.add_argument(
        "--recursive",
        action="store_true",
        help="是否递归扫描子目录（默认只扫描当前目录）",
    )
    probe_dir_parser.add_argument(
        "--manifest",
        default=None,
        help="可选：显式指定 clip_manifest.json 输出路径",
    )
    probe_dir_parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="关闭 clip_manifest.json 自动落盘",
    )

    overview_parser = sub.add_parser(
        "overview", help="批量抽帧拼多素材分页总览图（每条含中文标签）"
    )
    overview_parser.add_argument("dir", help="待生成总览图的素材目录")
    overview_parser.add_argument("output_dir", help="总览图输出目录")
    overview_parser.add_argument(
        "--per-page",
        type=int,
        default=16,
        help="每张总览图包含的素材条数（默认 16）",
    )
    overview_parser.add_argument(
        "--columns",
        type=int,
        default=2,
        help="每行排布的素材卡片列数（默认 2）",
    )
    overview_parser.add_argument(
        "--frames",
        type=int,
        default=3,
        help="每条素材抽取的代表帧数量（默认 3，即前/中/后）",
    )
    overview_parser.add_argument(
        "--tile-width",
        type=int,
        default=160,
        help="单帧槽位宽度像素（默认 160，高度按 16:9 计算）",
    )
    overview_parser.add_argument(
        "--format",
        dest="image_format",
        default="jpg",
        help="总览图格式：jpg/jpeg/png/webp（默认 jpg）",
    )
    overview_parser.add_argument(
        "--prefix",
        default="overview",
        help="输出文件名前缀（默认 overview）",
    )
    overview_parser.add_argument(
        "--recursive",
        action="store_true",
        help="是否递归扫描子目录（默认只扫描当前目录）",
    )
    overview_parser.add_argument(
        "--out", help="可选：结果 JSON 输出文件（UTF-8 无 BOM）"
    )
    overview_parser.add_argument(
        "--manifest",
        default=None,
        help="可选：显式指定 clip_manifest.json 输出路径",
    )
    overview_parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="关闭 clip_manifest.json 自动落盘",
    )
    return parser


def _main(argv: Optional[Sequence[str]] = None) -> int:
    _common.ensure_utf8_stdio()
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "probe":
            result = probe(args.media)
            if args.out:
                _common.write_json(args.out, result)
                print(f"已写入：{args.out}")
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "sheet":
            output = build_sheet(
                args.media,
                args.output,
                count=args.count,
                columns=args.columns,
                tile_width=args.tile_width,
                title=args.title,
            )
            print(f"接触表已生成：{output}")
            return 0
        if args.command == "strip":
            output = build_strip(
                args.media,
                args.output,
                count=args.count,
                tile_width=args.tile_width,
                title=args.title,
            )
            print(f"帧条已生成：{output}")
            return 0
        if args.command == "probe-dir":
            probe_manifest_path = None if args.no_manifest else args.manifest
            if (
                probe_manifest_path is None
                and not args.no_manifest
                and args.out
                and not args.output_index
            ):
                probe_manifest_path = str(Path(args.out).parent / "clip_manifest.json")
            result = probe_dir(
                args.dir,
                output_index=args.output_index,
                recursive=args.recursive,
                manifest_path=probe_manifest_path,
                write_manifest=not args.no_manifest,
            )
            if args.out:
                _common.write_json(args.out, result)
                print(f"汇总 JSON 已写入：{args.out}")
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "overview":
            result = build_overview(
                args.dir,
                args.output_dir,
                per_page=args.per_page,
                columns=args.columns,
                frame_count=args.frames,
                tile_width=args.tile_width,
                recursive=args.recursive,
                prefix=args.prefix,
                image_format=args.image_format,
                manifest_path=None if args.no_manifest else args.manifest,
                write_manifest=not args.no_manifest,
            )
            if args.out:
                _common.write_json(args.out, result)
                print(f"总览结果 JSON 已写入：{args.out}")
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
    except (_common.BrainError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
