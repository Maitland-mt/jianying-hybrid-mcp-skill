#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按需可选的人脸构图参谋（本地 0 积分大脑层）。

职责：
- 通过独立版 ffmpeg 内存管道抽取 640px 宽单帧，不落地临时视频、不复制整条素材；
- 用 OpenCV YuNet（cv2.FaceDetectorYN）检测人脸，支持注入自定义检测器做离线测试；
- 计算 9:16 等目标画布下的基础缩放、遮挡带、统一场景缩放与逐镜偏移，并给出头顶/下巴/字幕带警告。

坐标约定：
- 人脸坐标、遮挡矩形、transform 偏移均使用“目标画布归一化坐标”（左上 0,0；右下 1,1）；
- transform 公式：canvas_x = 0.5 + (source_x - 0.5) * scale_x + x
                canvas_y = 0.5 + (source_y - 0.5) * scale_y + y
  其中 source_x/source_y 是“旋转校正后显示方向”的归一化坐标，scale_x/scale_y 已含 base_scale 与 zoom。
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np
except Exception:  # pragma: no cover - 缺依赖时在使用处给出清晰报错
    np = None  # type: ignore[assignment]

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    from ._common import (
        BrainError,
        CommandError,
        decode_utf8,
        ensure_utf8_stdio,
        find_ffmpeg,
        read_json,
        run_binary,
        write_json,
    )
except ImportError:
    from _common import (
        BrainError,
        CommandError,
        decode_utf8,
        ensure_utf8_stdio,
        find_ffmpeg,
        read_json,
        run_binary,
        write_json,
    )

PathLike = Union[str, Path]

# ---------------------------------------------------------------- 构图常数

BAND_TOP = 0.710
BAND_MARGIN = 0.012
EYE_TARGET_X = 0.50
EYE_TARGET_Y = 0.445
GROUP_TARGET_Y = 0.470
HEAD_CENTER_Y = 0.437
HEAD_WEIGHT = 0.5
EYE_RATIO_MIN = 0.30
EYE_RATIO_MAX = 0.62
HEAD_TOP_MIN = 0.06
CHIN_LIMIT = 0.68
TOLERANCE = 0.05
SCALE_MAX = 1.30
SCALE_PAD = 1.015
FAR_RATIO = 0.55
SCENE_TALENT_MIN = 0.12
MULTI_MIN_RATIO = 0.40

DEFAULT_CANVAS: Tuple[int, int] = (1080, 1920)
DEFAULT_FRAME_WIDTH = 640
DEFAULT_SCORE_THRESHOLD = 0.6
DEFAULT_NMS_THRESHOLD = 0.3
DEFAULT_TOP_K = 5000
DEFAULT_EYE_RATIO = 0.42

# 单人特写目标脸高：由“头顶安全线”与“下巴安全线”的中值区域推导，避免额外硬编码魔数。
TARGET_FACE_HEIGHT = max(SCENE_TALENT_MIN, (CHIN_LIMIT - HEAD_TOP_MIN) * 0.5)

__all__ = [
    "BAND_TOP",
    "BAND_MARGIN",
    "EYE_TARGET_X",
    "EYE_TARGET_Y",
    "GROUP_TARGET_Y",
    "HEAD_CENTER_Y",
    "HEAD_WEIGHT",
    "EYE_RATIO_MIN",
    "EYE_RATIO_MAX",
    "HEAD_TOP_MIN",
    "CHIN_LIMIT",
    "TOLERANCE",
    "SCALE_MAX",
    "SCALE_PAD",
    "FAR_RATIO",
    "SCENE_TALENT_MIN",
    "MULTI_MIN_RATIO",
    "load_media_index",
    "display_size",
    "extract_frame_bgr",
    "detect_faces",
    "select_subject",
    "measure_shot",
    "assign_frames",
    "analyze_shots",
    "main",
]


# ---------------------------------------------------------------- 基础工具


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round(value: Any, digits: int = 6) -> float:
    try:
        return round(float(value), digits)
    except Exception:
        return 0.0


def _first_float(mapping: Dict[str, Any], keys: Sequence[str]) -> Optional[float]:
    for key in keys:
        if key not in mapping or mapping[key] is None:
            continue
        value = mapping[key]
        if isinstance(value, bool):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _parse_time_value(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 1:
        result = nums[0]
    elif len(nums) == 2:
        result = nums[0] * 60.0 + nums[1]
    elif len(nums) >= 3:
        result = nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
    else:
        return None
    return max(0.0, result)


def _parse_canvas(canvas: Any = None, item: Optional[Dict[str, Any]] = None) -> Tuple[int, int]:
    if canvas is None and isinstance(item, dict):
        for key in ("canvas", "target_canvas", "canvas_size"):
            if item.get(key) is not None:
                canvas = item[key]
                break
        if canvas is None and item.get("canvas_width") and item.get("canvas_height"):
            canvas = (item["canvas_width"], item["canvas_height"])
    if canvas is None:
        return DEFAULT_CANVAS
    if isinstance(canvas, str):
        text = canvas.strip().lower().replace("×", "x").replace("*", "x").replace(",", "x")
        parts = [p for p in text.replace(" ", "").split("x") if p]
        if len(parts) >= 2:
            try:
                cw, ch = int(round(float(parts[0]))), int(round(float(parts[1])))
                if cw > 0 and ch > 0:
                    return cw, ch
            except ValueError:
                pass
        raise BrainError(f"无法解析画布尺寸: {canvas!r}，应类似 1080x1920")
    if isinstance(canvas, dict):
        cw = canvas.get("width", canvas.get("w"))
        ch = canvas.get("height", canvas.get("h"))
        if cw and ch:
            cw, ch = int(round(float(cw))), int(round(float(ch)))
            if cw > 0 and ch > 0:
                return cw, ch
        raise BrainError(f"无法解析画布尺寸: {canvas!r}")
    if isinstance(canvas, (list, tuple)) and len(canvas) >= 2:
        cw, ch = int(round(float(canvas[0]))), int(round(float(canvas[1])))
        if cw > 0 and ch > 0:
            return cw, ch
    raise BrainError(f"无法解析画布尺寸: {canvas!r}")


def _normalize_rotation(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        raw = float(str(value).strip())
    except (TypeError, ValueError):
        return 0
    deg = int(round(raw)) % 360
    if deg not in (0, 90, 180, 270):
        deg = (int(round(deg / 90.0)) * 90) % 360
    return deg


def _collect_nested_dicts(item: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    seen = set()
    queue: List[Dict[str, Any]] = [item]
    nested_keys = ("media", "item", "probe", "meta", "metadata", "video", "stream", "info", "asset", "properties", "source_info")
    while queue:
        current = queue.pop(0)
        if not isinstance(current, dict) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for key in nested_keys:
            value = current.get(key)
            if isinstance(value, dict):
                queue.append(value)


_WIDTH_KEYS = ("width", "w", "video_width", "source_width", "coded_width", "frame_width")
_HEIGHT_KEYS = ("height", "h", "video_height", "source_height", "coded_height", "frame_height")
_ROTATION_KEYS = (
    "rotation",
    "rotate",
    "rot",
    "display_rotation",
    "side_data_rotation",
    "video_rotation",
    "rotation_degrees",
    "degrees",
)


def _item_dims_optional(item: Any) -> Tuple[Optional[int], Optional[int]]:
    if not isinstance(item, dict):
        return None, None
    width: Optional[int] = None
    height: Optional[int] = None
    for node in _collect_nested_dicts(item):
        if width is None:
            for key in _WIDTH_KEYS:
                if key in node and node[key] is not None and not isinstance(node[key], bool):
                    try:
                        value = int(round(float(node[key])))
                        if value > 0:
                            width = value
                            break
                    except (TypeError, ValueError):
                        pass
        if height is None:
            for key in _HEIGHT_KEYS:
                if key in node and node[key] is not None and not isinstance(node[key], bool):
                    try:
                        value = int(round(float(node[key])))
                        if value > 0:
                            height = value
                            break
                    except (TypeError, ValueError):
                        pass
        if width and height:
            break
    return width, height


def _item_rotation(item: Any) -> int:
    if not isinstance(item, dict):
        return 0
    for node in _collect_nested_dicts(item):
        for key in _ROTATION_KEYS:
            if key in node and node[key] is not None:
                rot = _normalize_rotation(node[key])
                if rot:
                    return rot
        tags = node.get("tags")
        if isinstance(tags, dict):
            for key in ("rotate", "rotation"):
                if tags.get(key) is not None:
                    rot = _normalize_rotation(tags[key])
                    if rot:
                        return rot
    return 0


_PATH_KEYS = ("path", "file", "file_path", "source_path", "abs_path", "local_path", "media_path", "src", "input")


def _media_path(item: Any, extra_dirs: Sequence[str] = ()) -> Optional[str]:
    raw: Optional[str] = None
    if isinstance(item, (str, Path)):
        raw = str(item)
    elif isinstance(item, dict):
        for key in _PATH_KEYS:
            value = item.get(key)
            if isinstance(value, (str, Path)) and str(value).strip():
                raw = str(value)
                break
            if isinstance(value, dict):
                for sub_key in _PATH_KEYS:
                    sub = value.get(sub_key)
                    if isinstance(sub, (str, Path)) and str(sub).strip():
                        raw = str(sub)
                        break
                if raw:
                    break
        if raw is None:
            for key in ("name", "filename", "file_name"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    raw = value
                    break
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path)
    candidates: List[str] = []
    if isinstance(item, dict) and item.get("_base_dir"):
        candidates.append(str(item["_base_dir"]))
    candidates.extend(str(d) for d in extra_dirs if d)
    for base in candidates:
        try:
            cand = Path(base) / raw
            if cand.exists():
                return str(cand)
        except Exception:
            continue
    return raw


# ---------------------------------------------------------------- 遮挡归一化


def _band_rect(top: float = BAND_TOP) -> Dict[str, float]:
    return {"x0": 0.0, "y0": _clamp(float(top), 0.0, 1.0), "x1": 1.0, "y1": 1.0}


def _norm_rect_values(values: Sequence[Any], canvas_size: Tuple[int, int], pixel_hint: Optional[bool] = None) -> Dict[str, float]:
    cw, ch = canvas_size
    x0, y0, x1, y1 = (float(v) for v in values[:4])
    if x1 <= x0 or y1 <= y0:
        w, h = x1, y1
        if w > 0 and h > 0:
            x1, y1 = x0 + w, y0 + h
    if pixel_hint is True:
        is_px = True
    elif pixel_hint is False:
        is_px = False
    else:
        is_px = max(abs(x0), abs(y0), abs(x1), abs(y1)) > 1.0001
    if is_px:
        x0, x1 = x0 / float(cw), x1 / float(cw)
        y0, y1 = y0 / float(ch), y1 / float(ch)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return {
        "x0": _round(_clamp(x0, 0.0, 1.0)),
        "y0": _round(_clamp(y0, 0.0, 1.0)),
        "x1": _round(_clamp(x1, 0.0, 1.0)),
        "y1": _round(_clamp(y1, 0.0, 1.0)),
    }


def _normalize_occlusion(value: Any, canvas_size: Tuple[int, int] = DEFAULT_CANVAS) -> List[Dict[str, float]]:
    cw, ch = canvas_size
    if value is None:
        return [_band_rect()]
    if isinstance(value, bool):
        return [_band_rect()] if value else []
    if isinstance(value, (int, float)):
        top = float(value)
        if top > 1.0001:
            top /= float(ch)
        return [_band_rect(top)]
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "none", "off", "false", "0", "no", "disabled", "clear"):
            return []
        if text in ("default", "subtitle", "subtitles", "band", "bottom", "on", "true", "yes"):
            return [_band_rect()]
        try:
            return _normalize_occlusion(float(text), canvas_size)
        except ValueError:
            return [_band_rect()]
    if isinstance(value, dict):
        unit = str(value.get("unit", "")).strip().lower()
        pixel_hint: Optional[bool]
        if unit in ("px", "pixel", "pixels"):
            pixel_hint = True
        elif unit in ("norm", "normalized", "ratio"):
            pixel_hint = False
        elif "pixels" in value:
            pixel_hint = bool(value.get("pixels"))
        elif "normalized" in value:
            pixel_hint = not bool(value.get("normalized"))
        else:
            pixel_hint = None
        for list_key in ("rects", "regions", "boxes", "areas", "masks", "items"):
            if list_key in value and value[list_key] is not None:
                return _normalize_occlusion(value[list_key], canvas_size)
        for single_key in ("rect", "box", "bbox", "region"):
            if single_key in value and value[single_key] is not None:
                return _normalize_occlusion(value[single_key], canvas_size)
        if all(k in value for k in ("x0", "y0", "x1", "y1")):
            return [_norm_rect_values([value["x0"], value["y0"], value["x1"], value["y1"]], canvas_size, pixel_hint)]
        if all(k in value for k in ("left", "top", "right", "bottom")):
            return [_norm_rect_values([value["left"], value["top"], value["right"], value["bottom"]], canvas_size, pixel_hint)]
        if all(k in value for k in ("x", "y", "w", "h")):
            return [_norm_rect_values([value["x"], value["y"], value["w"], value["h"]], canvas_size, pixel_hint)]
        if all(k in value for k in ("x", "y", "width", "height")):
            return [_norm_rect_values([value["x"], value["y"], value["width"], value["height"]], canvas_size, pixel_hint)]
        band_top = _first_float(value, ("band_top", "top", "y0", "y", "start"))
        bottom = _first_float(value, ("bottom", "height", "h"))
        if band_top is not None:
            top = band_top / float(ch) if (pixel_hint is True or (pixel_hint is None and band_top > 1.0001)) else band_top
            return [_band_rect(top)]
        if bottom is not None:
            height = bottom / float(ch) if (pixel_hint is True or (pixel_hint is None and bottom > 1.0001)) else bottom
            return [_band_rect(1.0 - height)]
        return []
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return []
        if len(value) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            return [_norm_rect_values(value, canvas_size)]
        rects: List[Dict[str, float]] = []
        for entry in value:
            if isinstance(entry, dict):
                rects.extend(_normalize_occlusion(entry, canvas_size))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 4:
                rects.append(_norm_rect_values(entry, canvas_size))
        return rects
    return []


def _occlusion_band_top(rects: Sequence[Dict[str, float]], explicit: bool) -> Optional[float]:
    if not explicit:
        return BAND_TOP
    if not rects:
        return None
    best: Optional[float] = None
    for rect in rects:
        width = float(rect["x1"]) - float(rect["x0"])
        if width >= 0.6 and float(rect["y1"]) >= 0.9 and float(rect["y0"]) >= 0.15:
            if best is None or float(rect["y0"]) < best:
                best = float(rect["y0"])
    return best


def _get_explicit_occlusion(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return None
    for key in ("occlusion", "occlusions", "occlusion_rects", "blocked", "masks", "mask"):
        if key in obj and obj[key] is not None:
            return obj[key]
    for key in ("meta", "metadata", "composition", "framing"):
        value = obj.get(key)
        if isinstance(value, dict):
            nested = _get_explicit_occlusion(value)
            if nested is not None:
                return nested
    return None


# ---------------------------------------------------------------- 素材索引


def _norm_key(value: Any) -> str:
    return str(value).strip().replace("\\", "/").lower()


def _item_aliases(item: Dict[str, Any]) -> List[str]:
    aliases: List[str] = []
    for key in ("id", "source_id", "media_id", "name", "path", "file", "file_path", "filename", "file_name", "_id"):
        value = item.get(key)
        if isinstance(value, (str, Path)) and str(value).strip():
            text = str(value)
            aliases.append(text)
            if key in ("path", "file", "file_path", "filename", "file_name"):
                try:
                    p = Path(text)
                    aliases.append(p.name)
                    aliases.append(p.stem)
                except Exception:
                    pass
    return aliases


class MediaIndex(dict):
    """兼容 files / items 两种结构的素材索引；dict 子类，支持按 id/source_id/name/path 查找。"""

    def __init__(self) -> None:
        super().__init__()
        self._ordered: List[Dict[str, Any]] = []
        self._aliases: Dict[str, str] = {}

    def add(self, key: str, item: Dict[str, Any]) -> None:
        final_key = key
        suffix = 1
        while final_key in self:
            final_key = f"{key}#{suffix}"
            suffix += 1
        self[final_key] = item
        self._ordered.append(item)
        for alias in _item_aliases(item):
            self._aliases.setdefault(_norm_key(alias), final_key)
        self._aliases.setdefault(_norm_key(final_key), final_key)

    def resolve(self, ref: Any) -> Optional[Dict[str, Any]]:
        if ref is None:
            return None
        if isinstance(ref, dict):
            if _has_media_info(ref):
                return ref
            for key in ("id", "source_id", "media_id", "name", "path", "file"):
                if ref.get(key) is not None:
                    found = self.resolve(ref[key])
                    if found is not None:
                        return found
            return None
        if isinstance(ref, (str, Path)):
            text = str(ref)
            if text in self:
                return dict.__getitem__(self, text)
            norm = _norm_key(text)
            key = self._aliases.get(norm)
            if key is not None and key in self:
                return dict.__getitem__(self, key)
            if "/" not in text and "\\" not in text:
                lower = text.lower()
                for item in self._ordered:
                    path = _media_path(item)
                    if path:
                        try:
                            p = Path(path)
                            if p.name.lower() == lower or p.stem.lower() == lower:
                                return item
                        except Exception:
                            pass
        return None


def _has_media_info(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if _get_explicit_occlusion(obj) is not None:
        return True
    if _media_path(obj) is not None:
        return True
    width, height = _item_dims_optional(obj)
    return bool(width and height)


def _lookup_media(index: Any, ref: Any) -> Optional[Dict[str, Any]]:
    if ref is None:
        return None
    if isinstance(index, MediaIndex):
        return index.resolve(ref)
    if isinstance(ref, dict):
        if _has_media_info(ref):
            return ref
        for key in ("id", "source_id", "media_id", "name", "path", "file"):
            if ref.get(key) is not None:
                found = _lookup_media(index, ref[key])
                if found is not None:
                    return found
        return None
    if not isinstance(index, dict):
        return None
    if isinstance(ref, (str, Path)):
        text = str(ref)
        if text in index:
            return index[text]
        norm = _norm_key(text)
        for item in index.values():
            if not isinstance(item, dict):
                continue
            for alias in _item_aliases(item):
                if _norm_key(alias) == norm:
                    return item
            if "/" not in text and "\\" not in text:
                path = _media_path(item)
                if path:
                    try:
                        p = Path(path)
                        if p.name.lower() == text.lower() or p.stem.lower() == text.lower():
                            return item
                    except Exception:
                        pass
    return None


def load_media_index(source: Any) -> MediaIndex:
    """读取素材索引，兼容 {"files":[...]} 与 {"items":[...]} 两种结构。"""
    base_dir: Optional[str] = None
    if source is None:
        return MediaIndex()
    if isinstance(source, (str, Path)):
        path = Path(source)
        base_dir = str(path.resolve().parent)
        data = read_json(path)
    elif isinstance(source, dict):
        data = source
    elif isinstance(source, MediaIndex):
        return source
    else:
        raise BrainError("素材索引必须是 JSON 文件路径或字典")

    entries: List[Any] = []
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        for key in ("files", "items", "media", "sources", "assets"):
            if isinstance(data.get(key), list):
                entries = data[key]
                break
        else:
            for key, value in data.items():
                if isinstance(value, dict):
                    entry = dict(value)
                    entry.setdefault("id", key)
                    entries.append(entry)
                elif isinstance(value, str):
                    entries.append({"id": key, "path": value})
    else:
        raise BrainError("素材索引格式无法识别")

    index = MediaIndex()
    for i, entry in enumerate(entries):
        if isinstance(entry, (str, Path)):
            entry = {"path": str(entry)}
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        if base_dir and "_base_dir" not in item:
            item["_base_dir"] = base_dir
        primary = item.get("id") or item.get("source_id") or item.get("media_id")
        if primary is None:
            primary = item.get("name") or item.get("path") or item.get("file") or f"item_{i}"
        item["_id"] = str(primary)
        index.add(str(primary), item)
    return index


# ---------------------------------------------------------------- 画布显示尺寸


def display_size(item: Dict[str, Any], canvas: Any = None) -> Dict[str, Any]:
    """计算素材在目标画布下的显示尺寸、base_scale、自动裁切与遮挡带。

    - rotation=90/270 时交换显示宽高；
    - 横屏入竖屏（以及任意比例不一致）采用 cover 自动居中裁切；
    - item 显式提供 occlusion 时优先使用，否则使用默认底部字幕带 [BAND_TOP, 1]。
    """
    if not isinstance(item, dict):
        raise BrainError("display_size 需要包含宽高信息的素材字典")
    width, height = _item_dims_optional(item)
    if not width or not height:
        raise BrainError("素材条目缺少有效的 width / height，无法计算显示尺寸")
    rotation = _item_rotation(item)
    cw, ch = _parse_canvas(canvas, item)
    if rotation in (90, 270):
        disp_w, disp_h = height, width
    else:
        disp_w, disp_h = width, height
    base_scale = max(cw / float(disp_w), ch / float(disp_h))
    scale_x = base_scale * disp_w / float(cw)
    scale_y = base_scale * disp_h / float(ch)
    scaled_w = disp_w * base_scale
    scaled_h = disp_h * base_scale
    crop_x = (scaled_w - cw) / 2.0
    crop_y = (scaled_h - ch) / 2.0

    occlusion_value = _get_explicit_occlusion(item)
    explicit = occlusion_value is not None
    if explicit:
        rects = _normalize_occlusion(occlusion_value, (cw, ch))
    else:
        rects = [_band_rect()]
    band_top = _occlusion_band_top(rects, explicit)

    return {
        "source_width": int(width),
        "source_height": int(height),
        "rotation": int(rotation),
        "width": int(disp_w),
        "height": int(disp_h),
        "display_width": int(disp_w),
        "display_height": int(disp_h),
        "canvas_width": int(cw),
        "canvas_height": int(ch),
        "base_scale": float(base_scale),
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
        "scaled_width": float(scaled_w),
        "scaled_height": float(scaled_h),
        "crop_x": float(crop_x),
        "crop_y": float(crop_y),
        "crop_width": int(cw),
        "crop_height": int(ch),
        "source_crop": {
            "x": float(crop_x / base_scale),
            "y": float(crop_y / base_scale),
            "width": float(cw / base_scale),
            "height": float(ch / base_scale),
        },
        "landscape_to_portrait": bool(disp_w > disp_h and ch > cw),
        "orientation": "portrait" if disp_h > disp_w else ("landscape" if disp_w > disp_h else "square"),
        "occlusion": rects,
        "occlusion_source": "explicit" if explicit else "default",
        "band_top": band_top,
    }


# ---------------------------------------------------------------- 抽帧与检测


def extract_frame_bgr(
    source: Any,
    time_sec: Any = 0.0,
    *,
    width: int = DEFAULT_FRAME_WIDTH,
    timeout: float = 60.0,
    ffmpeg: Optional[str] = None,
) -> Any:
    """通过 ffmpeg 内存管道抽取单帧（默认 640px 宽 PNG），并用 cv2.imdecode 内存解码。"""
    if cv2 is None or np is None:
        raise BrainError("缺少 opencv-python 或 numpy，无法解码抽帧图像")
    path = _media_path(source)
    if not path:
        raise BrainError("素材条目缺少可用的视频路径")
    parsed_time = _parse_time_value(time_sec)
    t = 0.0 if parsed_time is None else max(0.0, parsed_time)
    exe = ffmpeg or find_ffmpeg()
    args = [
        exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{t:.3f}",
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-an",
        "-vf",
        f"scale={int(width)}:-2:flags=lanczos",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]
    proc = run_binary(args, timeout=timeout)
    buf = proc.stdout or b""
    if proc.returncode != 0 or not buf:
        stderr_text = decode_utf8(proc.stderr)
        raise CommandError(
            f"抽帧失败（{path} @ {t:.3f}s，ffmpeg 退出码 {proc.returncode}）: {stderr_text.strip()}",
            command=args,
            returncode=proc.returncode,
            stderr=stderr_text,
        )
    image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise BrainError(f"抽帧数据无法解码为图像（{path} @ {t:.3f}s）")
    return image


_TEMP_MODEL_DIRS: List[str] = []


def _cleanup_temp_models() -> None:
    for directory in _TEMP_MODEL_DIRS:
        try:
            shutil.rmtree(directory, ignore_errors=True)
        except Exception:
            pass


atexit.register(_cleanup_temp_models)


def _resolve_model_path(model: Optional[PathLike] = None) -> Path:
    if model:
        path = Path(model).expanduser()
        if not path.is_file():
            raise BrainError(f"人脸检测模型文件不存在: {path}")
        return path
    env_path = os.environ.get("CAPCUT_YUNET_MODEL") or os.environ.get("YUNET_MODEL")
    candidates: List[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "models" / "yunet.onnx",
            here / "yunet.onnx",
            here / "assets" / "yunet.onnx",
            here.parent / "models" / "yunet.onnx",
            here.parent / "assets" / "yunet.onnx",
            here.parent.parent / "models" / "yunet.onnx",
            Path.cwd() / "models" / "yunet.onnx",
            Path.cwd() / "yunet.onnx",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise BrainError("未找到人脸检测模型 yunet.onnx，请通过 --model 指定模型文件路径")


def _ascii_model_path(model_path: PathLike) -> str:
    """仅当模型自身路径含非 ASCII 字符时，把小模型复制到临时 ASCII 目录。"""
    source = Path(model_path).expanduser().resolve()
    source_text = str(source)
    if source_text.isascii():
        return source_text
    bases: List[str] = []
    for candidate in (tempfile.gettempdir(), os.environ.get("TEMP"), os.environ.get("TMP")):
        if candidate:
            bases.append(str(candidate))
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot") or "C:/Windows"
        bases.append(str(Path(system_root) / "Temp"))
        bases.append("C:/Temp")
    seen = set()
    for base in bases:
        if not base or not base.isascii():
            continue
        key = os.path.normcase(base)
        if key in seen:
            continue
        seen.add(key)
        try:
            Path(base).mkdir(parents=True, exist_ok=True)
            temp_dir = Path(tempfile.mkdtemp(prefix="capcut_yunet_", dir=base))
            if not str(temp_dir).isascii():
                shutil.rmtree(temp_dir, ignore_errors=True)
                continue
            target = temp_dir / "yunet.onnx"
            shutil.copy2(str(source), str(target))
            _TEMP_MODEL_DIRS.append(str(temp_dir))
            return str(target)
        except Exception:
            continue
    raise BrainError("模型路径包含非 ASCII 字符，且无法创建可用的临时 ASCII 目录")


def _create_yunet_detector(model_path: PathLike, image_size: Tuple[int, int], score_threshold: float, nms_threshold: float, top_k: int) -> Any:
    if cv2 is None:
        raise BrainError("缺少 opencv-python，无法使用 YuNet 人脸检测")
    if not hasattr(cv2, "FaceDetectorYN"):
        raise BrainError("当前 OpenCV 版本缺少 cv2.FaceDetectorYN，请升级 opencv-python")
    ascii_path = _ascii_model_path(model_path)
    width, height = int(image_size[0]), int(image_size[1])
    return cv2.FaceDetectorYN.create(
        ascii_path,
        "",
        (width, height),
        float(score_threshold),
        float(nms_threshold),
        int(top_k),
    )


def _extract_landmark_dict(raw: Dict[str, Any], is_pixel: bool, img_w: float, img_h: float) -> Dict[str, Tuple[float, float]]:
    landmarks: Dict[str, Tuple[float, float]] = {}
    source = raw.get("landmarks") or raw.get("landmark") or raw.get("kps") or raw.get("keypoints")
    pairs: Dict[str, Any] = {}

    def convert(point: Any) -> Optional[Tuple[float, float]]:
        if isinstance(point, dict):
            px = _first_float(point, ("x", "px", "0"))
            py = _first_float(point, ("y", "py", "1"))
            if px is None or py is None:
                return None
            point = (px, py)
        if isinstance(point, (list, tuple, np.ndarray if np is not None else list)) and len(point) >= 2:
            try:
                px, py = float(point[0]), float(point[1])
            except (TypeError, ValueError):
                return None
            if is_pixel or max(abs(px), abs(py)) > 1.0001:
                return px / img_w, py / img_h
            return px, py
        return None

    if isinstance(source, dict):
        pairs.update(source)
    elif isinstance(source, (list, tuple)):
        if len(source) >= 5 and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in source[:5]):
            names = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
            for name, point in zip(names, source[:5]):
                pairs[name] = point
        elif len(source) >= 10 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in source[:10]):
            names = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
            for i, name in enumerate(names):
                pairs[name] = (source[2 * i], source[2 * i + 1])

    alias_groups = (
        ("right_eye", ("right_eye", "eye_right", "re", "rightEye", "eye_r")),
        ("left_eye", ("left_eye", "eye_left", "le", "leftEye", "eye_l")),
        ("nose", ("nose", "nose_tip", "nt", "noseTip")),
        ("right_mouth", ("right_mouth", "mouth_right", "right_mouth_corner", "rm", "rcm")),
        ("left_mouth", ("left_mouth", "mouth_left", "left_mouth_corner", "lm", "lcm")),
    )
    for canonical, aliases in alias_groups:
        for alias in aliases:
            if alias in pairs:
                converted = convert(pairs[alias])
                if converted is not None:
                    landmarks[canonical] = converted
                    break
    return landmarks


def _normalize_face(raw: Any, img_w: float, img_h: float) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if np is not None and isinstance(raw, np.ndarray):
        raw = raw.tolist()

    landmarks: Dict[str, Tuple[float, float]] = {}
    explicit_eye: Optional[Tuple[float, float]] = None
    score = 0.0

    if isinstance(raw, dict):
        bbox = raw.get("bbox") or raw.get("box") or raw.get("rect")
        pixel_hint = raw.get("pixel", raw.get("pixels"))
        normalized_hint = raw.get("normalized")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                x, y, bw, bh = (float(v) for v in bbox[:4])
            except (TypeError, ValueError):
                return None
        else:
            x = _first_float(raw, ("x", "x0", "left"))
            y = _first_float(raw, ("y", "y0", "top"))
            x1 = _first_float(raw, ("x1", "right"))
            y1 = _first_float(raw, ("y1", "bottom"))
            bw = _first_float(raw, ("w", "width"))
            bh = _first_float(raw, ("h", "height"))
            if x is None or y is None:
                return None
            if bw is None and x1 is not None:
                bw = x1 - x
            if bh is None and y1 is not None:
                bh = y1 - y
            if bw is None or bh is None:
                return None
        if bw <= 0 or bh <= 0:
            return None
        if pixel_hint is True:
            is_px = True
        elif pixel_hint is False or normalized_hint is True:
            is_px = False
        else:
            is_px = max(abs(x), abs(y), abs(bw), abs(bh)) > 1.0001
        if is_px:
            x, bw = x / img_w, bw / img_w
            y, bh = y / img_h, bh / img_h
        score = _first_float(raw, ("score", "confidence", "conf", "prob")) or 0.0
        landmarks = _extract_landmark_dict(raw, is_px, img_w, img_h)
        eye_x_val = _first_float(raw, ("eye_x", "eyes_x"))
        eye_y_val = _first_float(raw, ("eye_y", "eyes_y"))
        if eye_x_val is not None and eye_y_val is not None:
            if is_px or max(abs(eye_x_val), abs(eye_y_val)) > 1.0001:
                eye_x_val, eye_y_val = eye_x_val / img_w, eye_y_val / img_h
            explicit_eye = (eye_x_val, eye_y_val)
    elif isinstance(raw, (list, tuple)):
        try:
            row = [float(v) for v in raw]
        except (TypeError, ValueError):
            return None
        if len(row) < 4:
            return None
        x, y, bw, bh = row[:4]
        if bw <= 0 or bh <= 0:
            return None
        is_px = max(abs(x), abs(y), abs(bw), abs(bh)) > 1.0001
        if len(row) >= 15:
            score = row[14]
            names = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
            for i, name in enumerate(names):
                px, py = row[4 + 2 * i], row[5 + 2 * i]
                if is_px or max(abs(px), abs(py)) > 1.0001:
                    landmarks[name] = (px / img_w, py / img_h)
                else:
                    landmarks[name] = (px, py)
        elif len(row) >= 5:
            score = row[4]
        if is_px:
            x, bw = x / img_w, bw / img_w
            y, bh = y / img_h, bh / img_h
    else:
        return None

    x0, y0 = float(x), float(y)
    x1, y1 = x0 + float(bw), y0 + float(bh)
    right_eye = landmarks.get("right_eye")
    left_eye = landmarks.get("left_eye")
    if right_eye is not None and left_eye is not None:
        eye_x = (right_eye[0] + left_eye[0]) / 2.0
        eye_y = (right_eye[1] + left_eye[1]) / 2.0
        eye_distance = math.hypot(left_eye[0] - right_eye[0], left_eye[1] - right_eye[1])
    elif explicit_eye is not None:
        eye_x, eye_y = explicit_eye
        eye_distance = float(bw) * 0.35
    else:
        eye_x = x0 + float(bw) * 0.5
        eye_y = y0 + float(bh) * DEFAULT_EYE_RATIO
        eye_distance = float(bw) * 0.35
    if eye_distance <= 0:
        eye_distance = float(bw) * 0.35
    raw_ratio = (eye_y - y0) / float(bh) if bh > 0 else DEFAULT_EYE_RATIO
    eye_ratio_in_range = bool(EYE_RATIO_MIN <= raw_ratio <= EYE_RATIO_MAX)
    eye_ratio = _clamp(raw_ratio, EYE_RATIO_MIN, EYE_RATIO_MAX)
    head_center_y = y0 + float(bh) * 0.5

    return {
        "x": float(x0),
        "y": float(y0),
        "w": float(bw),
        "h": float(bh),
        "x0": float(x0),
        "y0": float(y0),
        "x1": float(x1),
        "y1": float(y1),
        "cx": float(x0 + bw / 2.0),
        "cy": float(y0 + bh / 2.0),
        "score": float(score),
        "eye_x": float(eye_x),
        "eye_y": float(eye_y),
        "eye_ratio": float(eye_ratio),
        "eye_ratio_raw": float(raw_ratio),
        "eye_ratio_in_range": eye_ratio_in_range,
        "eye_distance": float(eye_distance),
        "eye_width_ratio": float(eye_distance / bw) if bw > 0 else 0.0,
        "head_top": float(y0),
        "chin": float(y1),
        "head_center_y": float(head_center_y),
        "landmarks": {name: [float(pt[0]), float(pt[1])] for name, pt in landmarks.items()},
    }


def detect_faces(
    image_bgr: Any,
    detector: Any = None,
    *,
    model: Optional[PathLike] = None,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    nms_threshold: float = DEFAULT_NMS_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> List[Dict[str, Any]]:
    """检测人脸并返回归一化结果。

    detector 可注入自定义检测器函数（离线测试用）：
    - callable(image_bgr) -> list[dict] / list[tuple] / Nx15 数组；
    - 或带 .detect(image_bgr) 方法的对象（例如已创建的 cv2.FaceDetectorYN）。
    自定义结果坐标默认按归一化坐标解释；若最大坐标 > 1.0001 则按像素坐标除以图像宽高。
    """
    if image_bgr is None or not hasattr(image_bgr, "shape"):
        return []
    img_h, img_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    if img_w <= 0 or img_h <= 0:
        return []

    raw: Any
    if detector is not None:
        if callable(detector):
            raw = detector(image_bgr)
        elif hasattr(detector, "detect"):
            if hasattr(detector, "setInputSize"):
                detector.setInputSize((img_w, img_h))
            result = detector.detect(image_bgr)
            raw = result[1] if isinstance(result, tuple) and len(result) >= 2 else result
        else:
            raise BrainError("detector 参数必须是可调用函数或带 detect 方法的检测器对象")
    else:
        model_path = _resolve_model_path(model)
        yunet = _create_yunet_detector(model_path, (img_w, img_h), score_threshold, nms_threshold, top_k)
        if hasattr(yunet, "setInputSize"):
            yunet.setInputSize((img_w, img_h))
        result = yunet.detect(image_bgr)
        raw = result[1] if isinstance(result, tuple) and len(result) >= 2 else result

    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], (int, float, bool)):
        raw = raw[1]
    if raw is None:
        return []
    if np is not None and isinstance(raw, np.ndarray):
        if raw.ndim == 1:
            raw = [raw] if raw.size >= 4 else []
        elif raw.ndim == 2:
            raw = [row for row in raw]
        else:
            raw = []
    if isinstance(raw, dict):
        raw_list: List[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        if raw and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw) and len(raw) >= 4:
            raw_list = [raw]
        else:
            raw_list = list(raw)
    else:
        raw_list = []

    faces: List[Dict[str, Any]] = []
    for entry in raw_list:
        face = _normalize_face(entry, float(img_w), float(img_h))
        if face is None:
            continue
        if face["score"] > 0 and face["score"] < float(score_threshold):
            continue
        faces.append(face)
    return faces


# ---------------------------------------------------------------- 主体选择


def select_subject(
    faces: Sequence[Dict[str, Any]],
    *,
    target_x: float = EYE_TARGET_X,
    target_y: float = EYE_TARGET_Y,
    far_ratio: float = FAR_RATIO,
    multi_min_ratio: float = MULTI_MIN_RATIO,
    scene_talent_min: float = SCENE_TALENT_MIN,
) -> Optional[Dict[str, Any]]:
    """从人脸列表里选出主主体，并附带多人镜头 / 人才镜头判断。"""
    valid = [f for f in (faces or []) if isinstance(f, dict) and float(f.get("h", 0.0)) > 0]
    if not valid:
        return None
    max_h = max(float(f["h"]) for f in valid)
    candidates = [f for f in valid if float(f["h"]) >= max_h * float(far_ratio)]
    if not candidates:
        candidates = valid

    def score_face(face: Dict[str, Any]) -> Tuple[float, float, float]:
        height = float(face["h"])
        ex = float(face.get("eye_x", face.get("cx", 0.0)))
        ey = float(face.get("eye_y", face.get("cy", 0.0)))
        distance = math.hypot(ex - float(target_x), ey - float(target_y))
        size_score = height / max_h if max_h > 0 else 0.0
        pos_score = max(0.0, 1.0 - distance / 0.5)
        total = 0.65 * size_score + 0.35 * pos_score
        return total, height, -distance

    best = max(candidates, key=score_face)
    main_h = float(best["h"])
    group_faces = [f for f in valid if float(f["h"]) >= main_h * float(multi_min_ratio)]
    group_faces.sort(key=lambda f: float(f.get("h", 0.0)), reverse=True)
    second_h = 0.0
    for f in valid:
        if f is not best:
            second_h = max(second_h, float(f["h"]))
    selected = dict(best)
    selected["is_group"] = bool(len(group_faces) >= 2)
    selected["group_faces"] = group_faces
    selected["face_count"] = len(valid)
    selected["second_ratio"] = float(second_h / main_h) if main_h > 0 else 0.0
    selected["talent"] = bool(main_h >= float(scene_talent_min))
    return selected


# ---------------------------------------------------------------- 缩放与偏移


def _suggest_scale(
    display: Dict[str, Any],
    subject: Dict[str, Any],
    band_top: Optional[float],
    max_scale: float,
) -> Tuple[float, bool, bool, float]:
    """返回 (建议缩放, 是否人才镜头, 是否触顶截断, 基础脸高占比)。"""
    sx0 = float(display["scale_x"])
    sy0 = float(display["scale_y"])
    face_h_base = float(subject["h"]) * sy0
    if face_h_base < float(SCENE_TALENT_MIN) or face_h_base <= 0:
        return 1.0, False, False, face_h_base
    raw = float(TARGET_FACE_HEIGHT) / face_h_base
    if raw <= 1.0:
        return 1.0, True, False, face_h_base
    scaled = raw * float(SCALE_PAD)
    if subject.get("is_group"):
        group = subject.get("group_faces") or [subject]
        min_x = min(float(f.get("x0", f.get("x", 0.0))) for f in group)
        max_x = max(float(f.get("x1", float(f.get("x", 0.0)) + float(f.get("w", 0.0)))) for f in group)
        min_y = min(float(f.get("head_top", f.get("y0", f.get("y", 0.0)))) for f in group)
        max_y = max(float(f.get("chin", f.get("y1", float(f.get("y", 0.0)) + float(f.get("h", 0.0))))) for f in group)
        width_base = max(0.0, (max_x - min_x) * sx0)
        height_base = max(0.0, (max_y - min_y) * sy0)
        band_limit = float(CHIN_LIMIT)
        if band_top is not None:
            band_limit = min(band_limit, float(band_top) - float(BAND_MARGIN))
        available_h = max(0.10, band_limit - float(HEAD_TOP_MIN))
        fit = scaled
        if width_base > 1e-6:
            fit = min(fit, 0.92 / width_base)
        if height_base > 1e-6:
            fit = min(fit, available_h / height_base)
        scaled = max(1.0, min(scaled, fit))
    capped = scaled > float(max_scale) + 1e-9
    return _clamp(scaled, 1.0, float(max_scale)), True, capped, face_h_base


def _expand_occlusion(rect: Dict[str, float]) -> Dict[str, float]:
    return {
        "x0": float(rect["x0"]),
        "y0": max(0.0, float(rect["y0"]) - float(BAND_MARGIN)),
        "x1": float(rect["x1"]),
        "y1": float(rect["y1"]),
    }


def _rects_overlap(a: Dict[str, float], b: Dict[str, float]) -> bool:
    return not (
        float(a["x1"]) <= float(b["x0"])
        or float(a["x0"]) >= float(b["x1"])
        or float(a["y1"]) <= float(b["y0"])
        or float(a["y0"]) >= float(b["y1"])
    )


def _identity_transform(display: Dict[str, Any]) -> Dict[str, float]:
    sx = float(display["scale_x"])
    sy = float(display["scale_y"])
    return {
        "scale": 1.0,
        "x": 0.0,
        "y": 0.0,
        "x_px": 0.0,
        "y_px": 0.0,
        "base_scale": _round(display["base_scale"]),
        "total_scale": _round(display["base_scale"]),
        "scale_x": _round(sx),
        "scale_y": _round(sy),
        "margin_x": _round(max(0.0, (sx - 1.0) / 2.0)),
        "margin_y": _round(max(0.0, (sy - 1.0) / 2.0)),
    }


def _finalize_framing(
    display: Dict[str, Any],
    subject: Dict[str, Any],
    occlusion_rects: Sequence[Dict[str, float]],
    band_top: Optional[float],
    scale: float,
    *,
    tolerance: float,
    eye_y: float,
    eye_x: float,
    head_center: float,
    head_weight: float,
) -> Dict[str, Any]:
    cw = float(display["canvas_width"])
    ch = float(display["canvas_height"])
    sx = float(display["scale_x"]) * float(scale)
    sy = float(display["scale_y"]) * float(scale)

    def map_x(u: float) -> float:
        return 0.5 + (float(u) - 0.5) * sx

    def map_y(v: float) -> float:
        return 0.5 + (float(v) - 0.5) * sy

    warnings: List[str] = []
    is_group = bool(subject.get("is_group"))
    ex0 = map_x(subject["eye_x"])
    ey0 = map_y(subject["eye_y"])
    head_center0 = map_y(subject["head_center_y"])

    target_ex = float(eye_x)
    if is_group:
        target_ey = float(GROUP_TARGET_Y)
    else:
        desired_eye_for_head = ey0 + (float(head_center) - head_center0)
        target_ey = (1.0 - float(head_weight)) * float(eye_y) + float(head_weight) * desired_eye_for_head

    raw_tx = target_ex - ex0
    raw_ty = target_ey - ey0
    margin_x = max(0.0, (sx - 1.0) / 2.0)
    margin_y = max(0.0, (sy - 1.0) / 2.0)
    tx = _clamp(raw_tx, -margin_x, margin_x)
    ty = _clamp(raw_ty, -margin_y, margin_y)
    clamped_x = abs(tx - raw_tx) > 1e-9
    clamped_y = abs(ty - raw_ty) > 1e-9

    # 字幕带 / 显式底部遮挡避让：优先把下巴抬到安全线以上
    band_limit = float(CHIN_LIMIT)
    if band_top is not None:
        band_limit = min(band_limit, float(band_top) - float(BAND_MARGIN))
    chin_without_offset = map_y(subject["chin"])
    if chin_without_offset + ty > band_limit + 1e-9:
        excess = (chin_without_offset + ty) - band_limit
        lifted = ty - excess
        ty = max(lifted, -margin_y)

    ex = ex0 + tx
    ey = ey0 + ty
    head_top_c = map_y(subject["head_top"]) + ty
    chin_c = map_y(subject["chin"]) + ty
    left_c = map_x(subject["x0"]) + tx
    right_c = map_x(subject["x1"]) + tx
    face_rect = {
        "x0": _round(left_c),
        "y0": _round(head_top_c),
        "x1": _round(right_c),
        "y1": _round(chin_c),
    }

    if not subject.get("eye_ratio_in_range", True):
        warnings.append("eye_ratio_out_of_range")
    if head_top_c < float(HEAD_TOP_MIN) - 1e-9:
        warnings.append("head_top_too_high")
    if chin_c > float(CHIN_LIMIT) + 1e-9:
        warnings.append("chin_below_limit")
    if band_top is not None and chin_c > float(band_top) - float(BAND_MARGIN) + 1e-9:
        warnings.append("subtitle_band_overlap")
    for occ in occlusion_rects or []:
        if _rects_overlap(face_rect, _expand_occlusion(occ)):
            warnings.append("occlusion_overlap")
            break
    if left_c < -1e-9 or right_c > 1.0 + 1e-9 or head_top_c < -1e-9 or chin_c > 1.0 + 1e-9:
        warnings.append("face_out_of_frame")
    if abs(ex - target_ex) > float(tolerance) + 1e-9:
        warnings.append("eye_x_missed")
    if abs(ey - target_ey) > float(tolerance) + 1e-9:
        warnings.append("eye_y_missed")
    if clamped_x:
        warnings.append("x_offset_clamped")
    if clamped_y:
        warnings.append("y_offset_clamped")

    group_rects: List[Dict[str, float]] = []
    if is_group:
        for member in subject.get("group_faces") or []:
            gx0 = map_x(member.get("x0", member.get("x", 0.0))) + tx
            gx1 = map_x(member.get("x1", float(member.get("x", 0.0)) + float(member.get("w", 0.0)))) + tx
            gy0 = map_y(member.get("head_top", member.get("y0", member.get("y", 0.0)))) + ty
            gy1 = map_y(member.get("chin", member.get("y1", float(member.get("y", 0.0)) + float(member.get("h", 0.0))))) + ty
            group_rects.append({"x0": _round(gx0), "y0": _round(gy0), "x1": _round(gx1), "y1": _round(gy1)})
            if gx0 < -1e-9 or gx1 > 1.0 + 1e-9 or gy0 < -1e-9 or gy1 > 1.0 + 1e-9:
                warnings.append("group_face_out_of_frame")
            if gy0 < float(HEAD_TOP_MIN) - 1e-9 or gy1 > float(CHIN_LIMIT) + 1e-9:
                warnings.append("group_boundary_warning")

    warnings = list(dict.fromkeys(warnings))
    transform = {
        "scale": _round(scale),
        "x": _round(tx),
        "y": _round(ty),
        "x_px": _round(tx * cw, 2),
        "y_px": _round(ty * ch, 2),
        "base_scale": _round(display["base_scale"]),
        "total_scale": _round(float(display["base_scale"]) * float(scale)),
        "scale_x": _round(sx),
        "scale_y": _round(sy),
        "margin_x": _round(margin_x),
        "margin_y": _round(margin_y),
    }
    placement = {
        "eye_x": _round(ex),
        "eye_y": _round(ey),
        "target_eye_x": _round(target_ex),
        "target_eye_y": _round(target_ey),
        "head_center_y": _round(map_y(subject["head_center_y"]) + ty),
        "head_top": _round(head_top_c),
        "chin": _round(chin_c),
        "face_rect": face_rect,
        "group_rects": group_rects,
    }
    return {"transform": transform, "placement": placement, "warnings": warnings}


# ---------------------------------------------------------------- 镜头数据解析


def _shot_id(shot: Any, index: int = 0) -> str:
    if isinstance(shot, dict):
        for key in ("id", "shot_id", "clip_id", "uuid"):
            value = shot.get(key)
            if value is not None and str(value).strip():
                return str(value)
    return f"shot_{index + 1}"


def _scene_key(shot: Any) -> str:
    if not isinstance(shot, dict):
        return "default"
    for key in ("scene_id", "scene", "scene_index", "group", "group_id", "sequence", "seq"):
        value = shot.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            for sub in ("id", "index", "name"):
                if value.get(sub) is not None:
                    return str(value[sub])
            continue
        if str(value).strip():
            return str(value)
    return "default"


def _shot_bounds(shot: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(shot, dict):
        return None
    start = None
    end = None
    for key in ("start", "start_time", "start_sec", "t_start", "in", "from"):
        if shot.get(key) is not None:
            start = _parse_time_value(shot[key])
            if start is not None:
                break
    for key in ("end", "end_time", "end_sec", "t_end", "out", "to"):
        if shot.get(key) is not None:
            end = _parse_time_value(shot[key])
            if end is not None:
                break
    if start is None and end is None:
        return None
    if start is None:
        start = 0.0
    if end is None:
        end = start
    if end < start:
        start, end = end, start
    return float(start), float(end)


def _shot_time(shot: Any) -> float:
    if not isinstance(shot, dict):
        return 0.0
    for key in ("sample_time", "frame_time", "time", "t", "timestamp", "t_sec", "time_sec", "mid", "center", "at"):
        if shot.get(key) is not None:
            parsed = _parse_time_value(shot[key])
            if parsed is not None:
                return max(0.0, parsed)
    bounds = _shot_bounds(shot)
    if bounds is not None:
        return max(0.0, (bounds[0] + bounds[1]) / 2.0)
    return 0.0


def _shot_media_ref(shot: Any) -> Any:
    if not isinstance(shot, dict):
        return None
    for key in ("media_id", "source_id", "media_ref", "material_id", "media", "asset", "clip", "file", "path", "filename", "name"):
        value = shot.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            if _has_media_info(value):
                return value
            for sub in ("id", "source_id", "media_id", "name", "path", "file"):
                if value.get(sub) is not None:
                    return value
            continue
        if isinstance(value, (str, Path)) and str(value).strip():
            return str(value)
    return None


def _merge_media(shot: Any, item: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(item, dict):
        merged = dict(item)
    elif isinstance(item, (str, Path)):
        merged = {"path": str(item)}
    else:
        merged = {}
    if not isinstance(shot, dict):
        return merged
    width, height = _item_dims_optional(merged)
    if not width or not height:
        for key in ("width", "height", "w", "h", "video_width", "video_height", "rotation", "rotate"):
            if key in shot and shot[key] is not None and key not in merged:
                merged[key] = shot[key]
    if _media_path(merged) is None:
        for key in _PATH_KEYS:
            if isinstance(shot.get(key), (str, Path)) and str(shot[key]).strip():
                merged["path"] = str(shot[key])
                break
    if merged.get("id") is None:
        for key in ("media_id", "source_id", "media"):
            value = shot.get(key)
            if isinstance(value, (str, Path)) and str(value).strip():
                merged["id"] = str(value)
                break
    return merged


def _media_id(item: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    for key in ("id", "source_id", "media_id", "_id", "name"):
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _resolve_shot_media_item(shot: Any, media: Any) -> Dict[str, Any]:
    if media is None and isinstance(shot, dict):
        for key in ("media", "source", "asset", "clip"):
            value = shot.get(key)
            if isinstance(value, dict) and _has_media_info(value):
                media = value
                break
    item = _merge_media(shot, media if isinstance(media, dict) else (media if isinstance(media, (str, Path)) else None))
    return item


# ---------------------------------------------------------------- 单镜测量


def measure_shot(
    shot: Any,
    media: Any = None,
    frame_bgr: Any = None,
    *,
    detector: Any = None,
    model: Optional[PathLike] = None,
    canvas: Any = None,
    max_scale: float = SCALE_MAX,
    tolerance: float = TOLERANCE,
    eye_y: float = EYE_TARGET_Y,
    eye_x: float = EYE_TARGET_X,
    head_center: float = HEAD_CENTER_Y,
    head_weight: float = HEAD_WEIGHT,
    scale: Optional[float] = None,
    extract: bool = True,
    extra_dirs: Sequence[str] = (),
) -> Dict[str, Any]:
    """测量单个镜头的构图建议（抽帧 -> 人脸 -> 主体 -> 缩放/偏移/警告）。"""
    shot_dict = shot if isinstance(shot, dict) else {"id": str(shot)}
    media_item = _resolve_shot_media_item(shot_dict, media)
    display = display_size(media_item, canvas)
    cw, ch = int(display["canvas_width"]), int(display["canvas_height"])

    shot_occlusion = _get_explicit_occlusion(shot_dict)
    if shot_occlusion is not None:
        occlusion_rects = _normalize_occlusion(shot_occlusion, (cw, ch))
        explicit = True
        band_top = _occlusion_band_top(occlusion_rects, True)
        occlusion_source = "explicit"
    else:
        occlusion_rects = list(display["occlusion"])
        explicit = display["occlusion_source"] == "explicit"
        band_top = display["band_top"]
        occlusion_source = display["occlusion_source"]

    sample_time = _shot_time(shot_dict)
    if frame_bgr is None:
        for key in ("frame_bgr", "frame"):
            candidate = shot_dict.get(key)
            if candidate is not None and hasattr(candidate, "shape"):
                frame_bgr = candidate
                break
    if frame_bgr is None and extract:
        path = _media_path(media_item, extra_dirs)
        if not path:
            raise BrainError("镜头缺少素材路径，无法抽帧")
        frame_bgr = extract_frame_bgr(path, sample_time)
    if frame_bgr is None:
        raise BrainError("未提供帧图像且已禁用抽帧")

    faces = detect_faces(frame_bgr, detector=detector, model=model)
    subject = select_subject(faces, target_x=eye_x, target_y=eye_y)

    base_result: Dict[str, Any] = {
        "shot_id": _shot_id(shot_dict),
        "index": shot_dict.get("index"),
        "scene": _scene_key(shot_dict),
        "media_id": _media_id(media_item),
        "path": _media_path(media_item, extra_dirs),
        "time": _round(sample_time),
        "canvas": {"width": cw, "height": ch},
        "display": display,
        "face_count": len(faces),
        "faces": faces,
        "occlusion": occlusion_rects,
        "occlusion_source": occlusion_source,
        "band_top": band_top,
    }

    if subject is None:
        base_result.update(
            {
                "subject_found": False,
                "subject": None,
                "is_group": False,
                "talent": False,
                "scale_raw": 1.0,
                "scale": 1.0,
                "scale_capped": False,
                "transform": _identity_transform(display),
                "placement": None,
                "warnings": ["no_face"],
                "status": "no_face",
            }
        )
        return base_result

    suggested, talent, capped, face_h_base = _suggest_scale(display, subject, band_top, max_scale)
    if scale is not None:
        effective_scale = _clamp(float(scale), 1.0, float(max_scale))
    else:
        effective_scale = suggested

    if not talent:
        warnings = ["face_too_small"]
        if not subject.get("eye_ratio_in_range", True):
            warnings.append("eye_ratio_out_of_range")
        base_result.update(
            {
                "subject_found": True,
                "subject": subject,
                "is_group": bool(subject.get("is_group")),
                "talent": False,
                "face_height_ratio": _round(face_h_base),
                "scale_raw": 1.0,
                "scale": 1.0,
                "scale_capped": False,
                "transform": _identity_transform(display),
                "placement": None,
                "warnings": warnings,
                "status": "wide",
            }
        )
        return base_result

    framing = _finalize_framing(
        display,
        subject,
        occlusion_rects,
        band_top,
        effective_scale,
        tolerance=tolerance,
        eye_y=eye_y,
        eye_x=eye_x,
        head_center=head_center,
        head_weight=head_weight,
    )
    warnings = list(framing["warnings"])
    if capped:
        warnings.insert(0, "scale_capped")
    warnings = list(dict.fromkeys(warnings))
    base_result.update(
        {
            "subject_found": True,
            "subject": subject,
            "is_group": bool(subject.get("is_group")),
            "talent": True,
            "face_height_ratio": _round(face_h_base),
            "scale_raw": _round(suggested),
            "scale": _round(effective_scale),
            "scale_capped": bool(capped),
            "transform": framing["transform"],
            "placement": framing["placement"],
            "warnings": warnings,
            "status": "ok",
        }
    )
    return base_result


# ---------------------------------------------------------------- 帧分配


def _frame_time(frame: Any) -> Optional[float]:
    if isinstance(frame, dict):
        for key in ("time", "t", "timestamp", "time_sec", "t_sec", "pts_time", "seconds", "at"):
            if frame.get(key) is not None:
                parsed = _parse_time_value(frame[key])
                if parsed is not None:
                    return parsed
    return None


def assign_frames(shots: Any, frames: Any = None) -> List[Dict[str, Any]]:
    """为每个镜头确定采样时间，并把给定帧记录按时间归属到镜头。

    - frames=None：只生成每个镜头的采样时间（shot 显式 time 或 start/end 中点）；
    - frames 为 dict：按 shot_id / index 直接匹配；
    - frames 为 list：每项可为带 time 的帧字典或数字时间，按 [start,end] 归属到镜头。
    """
    if isinstance(shots, dict) and isinstance(shots.get("shots"), list):
        shot_list = list(shots["shots"])
    elif isinstance(shots, (list, tuple)):
        shot_list = list(shots)
    else:
        raise BrainError("shots 必须是镜头列表或包含 shots 的字典")

    results: List[Dict[str, Any]] = []
    bounds_list: List[Optional[Tuple[float, float]]] = []
    for i, raw_shot in enumerate(shot_list):
        shot = raw_shot if isinstance(raw_shot, dict) else {"id": str(raw_shot)}
        results.append(
            {
                "index": i,
                "shot_id": _shot_id(shot, i),
                "scene": _scene_key(shot),
                "time": _round(_shot_time(shot)),
                "frames": [],
                "frame": None,
                "_shot": shot,
            }
        )
        bounds_list.append(_shot_bounds(shot))

    if frames is None:
        for entry in results:
            entry.pop("_shot", None)
        return results

    if isinstance(frames, dict):
        for entry in results:
            payload = frames.get(entry["shot_id"])
            if payload is None:
                payload = frames.get(entry["index"])
            if payload is None:
                payload = frames.get(str(entry["index"]))
            if payload is not None:
                entry["frame"] = payload
                entry["frames"] = list(payload) if isinstance(payload, list) else [payload]
        for entry in results:
            entry.pop("_shot", None)
        return results

    frame_list = list(frames or [])
    if frame_list and all(_frame_time(fr) is None for fr in frame_list):
        for i, fr in enumerate(frame_list):
            target = results[min(i, len(results) - 1)] if results else None
            if target is None:
                break
            payload = fr
            if isinstance(fr, dict):
                for key in ("frame", "bgr", "image"):
                    if fr.get(key) is not None:
                        payload = fr[key]
                        break
            target["frames"].append(payload)
            if target["frame"] is None:
                target["frame"] = payload
    else:
        for fr in frame_list:
            ft = _frame_time(fr)
            if ft is None:
                continue
            payload = fr
            if isinstance(fr, dict):
                for key in ("frame", "bgr", "image"):
                    if fr.get(key) is not None:
                        payload = fr[key]
                        break
            chosen = None
            for i, bounds in enumerate(bounds_list):
                if bounds is None:
                    continue
                start, end = bounds
                if start <= ft < end or (abs(ft - start) <= 1e-6) or (abs(ft - end) <= 1e-6 and i == len(bounds_list) - 1):
                    chosen = i
                    break
            if chosen is None:
                chosen = min(range(len(results)), key=lambda i: abs(results[i]["time"] - ft))
            results[chosen]["frames"].append(payload)
            if results[chosen]["frame"] is None or abs(ft - results[chosen]["time"]) < 1e-6:
                results[chosen]["frame"] = payload

    for entry in results:
        entry.pop("_shot", None)
    return results


# ---------------------------------------------------------------- 批量分析


def analyze_shots(
    media_index: Any,
    shots: Any,
    *,
    out: Optional[PathLike] = None,
    canvas: Any = DEFAULT_CANVAS,
    max_scale: float = SCALE_MAX,
    tolerance: float = TOLERANCE,
    eye_y: float = EYE_TARGET_Y,
    eye_x: float = EYE_TARGET_X,
    head_center: float = HEAD_CENTER_Y,
    head_weight: float = HEAD_WEIGHT,
    model: Optional[PathLike] = None,
    detector: Any = None,
    frame_loader: Any = None,
    extract: bool = True,
) -> Dict[str, Any]:
    """批量分析镜头：同场景中位数统一缩放 + 逐镜 transform 偏移。"""
    shots_base_dir: Optional[str] = None
    if isinstance(shots, (str, Path)):
        shots_path = Path(shots)
        shots_base_dir = str(shots_path.resolve().parent)
        shots_data = read_json(shots_path)
    else:
        shots_data = shots
    if isinstance(shots_data, dict):
        if isinstance(shots_data.get("shots"), list):
            shot_list = list(shots_data["shots"])
        elif isinstance(shots_data.get("items"), list):
            shot_list = list(shots_data["items"])
        else:
            shot_list = [shots_data]
    elif isinstance(shots_data, (list, tuple)):
        shot_list = list(shots_data)
    else:
        raise BrainError("shots 必须是 JSON 文件路径、镜头列表或包含 shots 的字典")

    media_base_dir: Optional[str] = None
    if isinstance(media_index, (str, Path)):
        media_path = Path(media_index)
        media_base_dir = str(media_path.resolve().parent)
        index: Any = load_media_index(media_path)
    elif isinstance(media_index, MediaIndex):
        index = media_index
    elif isinstance(media_index, dict):
        index = media_index
    elif media_index is None:
        index = {}
    else:
        index = load_media_index(media_index)

    cw, ch = _parse_canvas(canvas)
    extra_dirs = tuple(d for d in (shots_base_dir, media_base_dir) if d)
    assigned = assign_frames(shot_list, None)
    measurements: List[Dict[str, Any]] = []

    for i, raw_shot in enumerate(shot_list):
        shot = raw_shot if isinstance(raw_shot, dict) else {"id": str(raw_shot)}
        sid = _shot_id(shot, i)
        scene_key = assigned[i]["scene"] if i < len(assigned) else _scene_key(shot)
        sample_time = float(assigned[i]["time"]) if i < len(assigned) else _shot_time(shot)
        try:
            ref = _shot_media_ref(shot)
            resolved = _lookup_media(index, ref)
            media_item = _merge_media(shot, resolved)
            frame = None
            for key in ("frame_bgr", "frame"):
                candidate = shot.get(key)
                if candidate is not None and hasattr(candidate, "shape"):
                    frame = candidate
                    break
            if frame is None and callable(frame_loader):
                frame = frame_loader(shot, sample_time)
            if frame is None and not extract:
                raise BrainError("未提供帧且已禁用抽帧")
            measurement = measure_shot(
                shot,
                media_item,
                frame,
                detector=detector,
                model=model,
                canvas=(cw, ch),
                max_scale=max_scale,
                tolerance=tolerance,
                eye_y=eye_y,
                eye_x=eye_x,
                head_center=head_center,
                head_weight=head_weight,
                scale=None,
                extract=extract,
                extra_dirs=extra_dirs,
            )
            measurement["index"] = i
            measurement["shot_id"] = sid
            measurement["scene"] = scene_key
            measurement["time"] = _round(sample_time)
            measurements.append(measurement)
        except Exception as exc:  # 单镜失败不拖垮整批
            measurements.append(
                {
                    "index": i,
                    "shot_id": sid,
                    "scene": scene_key,
                    "time": _round(sample_time),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "warnings": ["analysis_error"],
                    "subject_found": False,
                    "faces": [],
                    "face_count": 0,
                    "scale_raw": 1.0,
                    "scale": 1.0,
                    "scale_capped": False,
                    "transform": None,
                    "placement": None,
                    "canvas": {"width": cw, "height": ch},
                }
            )

    scene_groups: Dict[str, List[Dict[str, Any]]] = {}
    for measurement in measurements:
        scene_groups.setdefault(str(measurement.get("scene", "default")), []).append(measurement)

    scene_summary: Dict[str, Dict[str, Any]] = {}
    for scene_key, group in scene_groups.items():
        scale_values = [
            float(m.get("scale_raw", 1.0))
            for m in group
            if m.get("status") == "ok" and m.get("talent") and m.get("subject_found")
        ]
        if scale_values:
            scene_scale = _clamp(float(statistics.median(scale_values)), 1.0, float(max_scale))
        else:
            scene_scale = 1.0
        for measurement in group:
            measurement["scene_scale"] = _round(scene_scale)
            if measurement.get("status") == "ok" and measurement.get("talent") and measurement.get("subject_found"):
                framing = _finalize_framing(
                    measurement["display"],
                    measurement["subject"],
                    measurement.get("occlusion", []),
                    measurement.get("band_top"),
                    scene_scale,
                    tolerance=tolerance,
                    eye_y=eye_y,
                    eye_x=eye_x,
                    head_center=head_center,
                    head_weight=head_weight,
                )
                warnings = list(framing["warnings"])
                if measurement.get("scale_capped"):
                    warnings.insert(0, "scale_capped")
                measurement["warnings"] = list(dict.fromkeys(warnings))
                measurement["scale"] = _round(scene_scale)
                measurement["transform"] = framing["transform"]
                measurement["placement"] = framing["placement"]
        scene_summary[str(scene_key)] = {
            "scene": str(scene_key),
            "shot_count": len(group),
            "talent_count": len(scale_values),
            "scale": _round(scene_scale),
            "shot_ids": [m.get("shot_id") for m in group],
            "warnings": sorted({w for m in group for w in (m.get("warnings") or [])}),
        }

    all_warnings = sorted({w for m in measurements for w in (m.get("warnings") or [])})
    result: Dict[str, Any] = {
        "version": 1,
        "canvas": {"width": cw, "height": ch},
        "parameters": {
            "max_scale": float(max_scale),
            "tolerance": float(tolerance),
            "eye_y": float(eye_y),
            "eye_x": float(eye_x),
            "head_center": float(head_center),
            "head_weight": float(head_weight),
            "band_top": BAND_TOP,
            "band_margin": BAND_MARGIN,
            "group_target_y": GROUP_TARGET_Y,
            "head_top_min": HEAD_TOP_MIN,
            "chin_limit": CHIN_LIMIT,
            "scene_talent_min": SCENE_TALENT_MIN,
            "multi_min_ratio": MULTI_MIN_RATIO,
            "far_ratio": FAR_RATIO,
        },
        "shots": measurements,
        "scenes": scene_summary,
        "warnings": all_warnings,
        "summary": {
            "shot_count": len(measurements),
            "ok": sum(1 for m in measurements if m.get("status") == "ok"),
            "no_face": sum(1 for m in measurements if m.get("status") == "no_face"),
            "wide": sum(1 for m in measurements if m.get("status") == "wide"),
            "error": sum(1 for m in measurements if m.get("status") == "error"),
            "scene_count": len(scene_groups),
        },
    }
    if out is not None:
        write_json(out, result)
    return result


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frame.py",
        description="按需可选的人脸构图参谋（本地 0 积分，不调用剪映 MCP）",
    )
    parser.add_argument("--media-index", required=True, help="素材索引 JSON（支持 files / items 结构）")
    parser.add_argument("--shots", required=True, help="镜头列表 JSON")
    parser.add_argument("--out", default=None, help="输出分析结果 JSON（UTF-8 无 BOM、LF）")
    parser.add_argument("--canvas", default="1080x1920", help="目标画布，默认 1080x1920")
    parser.add_argument("--max-scale", type=float, default=SCALE_MAX, help=f"最大放大倍数，默认 {SCALE_MAX}")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE, help=f"目标偏差告警阈值，默认 {TOLERANCE}")
    parser.add_argument("--eye-y", type=float, default=EYE_TARGET_Y, help=f"眼线目标纵向位置，默认 {EYE_TARGET_Y}")
    parser.add_argument("--eye-x", type=float, default=EYE_TARGET_X, help=f"眼线目标横向位置，默认 {EYE_TARGET_X}")
    parser.add_argument("--head-center", type=float, default=HEAD_CENTER_Y, help=f"头部中心目标纵向位置，默认 {HEAD_CENTER_Y}")
    parser.add_argument("--head-weight", type=float, default=HEAD_WEIGHT, help=f"头部中心权重，默认 {HEAD_WEIGHT}")
    parser.add_argument("--model", default=None, help="YuNet 模型 yunet.onnx 路径")
    parser.add_argument("--print", dest="print_json", action="store_true", help="把完整结果 JSON 打印到 stdout")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        canvas = _parse_canvas(args.canvas)
        media_index = load_media_index(args.media_index)
        result = analyze_shots(
            media_index,
            args.shots,
            out=args.out,
            canvas=canvas,
            max_scale=args.max_scale,
            tolerance=args.tolerance,
            eye_y=args.eye_y,
            eye_x=args.eye_x,
            head_center=args.head_center,
            head_weight=args.head_weight,
            model=args.model,
        )
    except Exception as exc:
        sys.stderr.write(f"构图分析失败: {type(exc).__name__}: {exc}\n")
        return 1

    if args.print_json:
        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        summary = result.get("summary", {})
        sys.stdout.write(
            "构图分析完成：镜头 {shot_count}，成功 {ok}，无人脸 {no_face}，广角跳过 {wide}，失败 {error}，场景 {scene_count}\n".format(
                shot_count=summary.get("shot_count", 0),
                ok=summary.get("ok", 0),
                no_face=summary.get("no_face", 0),
                wide=summary.get("wide", 0),
                error=summary.get("error", 0),
                scene_count=summary.get("scene_count", 0),
            )
        )
        if result.get("warnings"):
            sys.stdout.write("警告: " + ", ".join(result["warnings"]) + "\n")
        if args.out:
            sys.stdout.write(f"已写出: {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
