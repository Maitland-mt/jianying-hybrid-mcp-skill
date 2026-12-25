# -*- coding: utf-8 -*-
"""标准剪辑计划（edit_plan.json v1.0）Schema 与前置硬校验器（护栏 ③）。

纯 Python 标准库实现：只负责读取/校验/归一化剪辑计划，不触碰剪映草稿与素材。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
from pathlib import Path
import sys
from typing import Any, Optional

try:
    from .guards import (
        DraftGuardError,
        MediaProbeError,
        PlainDraftError,
        probe_media,
        validate_draft_base_name,
    )
except ImportError:  # 兼容直接脚本/单文件导入
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from guards import (  # type: ignore
        DraftGuardError,
        MediaProbeError,
        PlainDraftError,
        probe_media,
        validate_draft_base_name,
    )

SCHEMA_VERSION = "1.0"
MIN_FPS = 15.0
MAX_FPS = 120.0
MIN_CANVAS_DIM = 240
MAX_CANVAS_DIM = 7680
MIN_GAIN_DB = -60.0
MAX_GAIN_DB = 24.0
MIN_VOLUME = 0.0
MAX_VOLUME = 16.0
MIN_SCALE = 0.05
MAX_SCALE = 10.0
MIN_TRANSFORM = -2.0
MAX_TRANSFORM = 2.0
DEFAULT_SUBTITLE_TRANSFORM_Y = -0.78

ALLOWED_SEGMENT_KEYS = frozenset(
    {
        "path",
        "source_start_us",
        "source_start_sec",
        "source_duration_us",
        "source_duration_sec",
        "target_start_us",
        "target_start_sec",
        "target_duration_us",
        "target_duration_sec",
        "mute",
        "volume_db",
        "volume",
        "auto_landscape_fill",
        "scale",
        "scale_x",
        "scale_y",
        "transform_x",
        "transform_y",
        "role",
        "note",
        "bucket",
        "name",
        "visible",
    }
)

ALLOWED_SUBTITLE_KEYS = frozenset(
    {
        "text",
        "target_start_us",
        "target_start_sec",
        "target_duration_us",
        "target_duration_sec",
        "transform_x",
        "transform_y",
        "font_size",
        "text_color",
        "border_color",
        "border_width",
    }
)

ALLOWED_EXPORT_RANGE_KEYS = frozenset(
    {
        "start_us",
        "start_sec",
        "duration_us",
        "duration_sec",
        "end_us",
        "end_sec",
    }
)

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

_COMMON_SEGMENT_KEY_TYPOS = {
    "gain_db": "volume_db",
    "audio_gain_db": "volume_db",
    "auto_fill_landscape": "auto_landscape_fill",
    "landscape_fill": "auto_landscape_fill",
}

_MISSING = object()


class PlanValidationError(PlainDraftError):
    """剪辑计划校验失败，聚合保存全部中文错误明细。"""

    def __init__(self, errors: Any) -> None:
        if isinstance(errors, str):
            items = [errors]
        else:
            try:
                items = [str(item) for item in (errors or [])]
            except TypeError:
                items = [str(errors)]
        if not items:
            items = ["未知校验错误"]
        self.errors: list[str] = list(items)
        details = "\n".join(
            "  {}. {}".format(index, message)
            for index, message in enumerate(self.errors, start=1)
        )
        message = "剪辑计划校验失败（共 {} 项错误）：\n{}".format(
            len(self.errors), details
        )
        super().__init__(message)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]
    warnings: list[str]
    normalized_plan: Optional[dict[str, Any]]
    media_info: dict[str, dict[str, Any]]


def db_to_linear_volume(gain_db: float) -> float:
    """把 dB 增益换算为线性倍率（保留 6 位小数）。"""
    return round(10.0 ** (float(gain_db) / 20.0), 6)


def linear_volume_to_db(volume: float) -> Optional[float]:
    """把线性倍率换算为 dB；<=0 返回 None。"""
    vol = float(volume)
    if vol <= 0.0:
        return None
    return round(20.0 * math.log10(vol), 4)


def compute_landscape_fill_scale(
    media_w: int, media_h: int, canvas_w: int, canvas_h: int
) -> float:
    """横屏素材放入竖屏画布时计算铺满缩放倍率，其余情况返回 1.0。"""
    if (
        media_w > media_h
        and canvas_w < canvas_h
        and media_h > 0
        and canvas_w > 0
        and canvas_h > 0
    ):
        return round((media_w / media_h) / (canvas_w / canvas_h), 6)
    return 1.0


def load_edit_plan(path: Any) -> dict[str, Any]:
    """以 UTF-8 读取 edit_plan.json，并强制顶层为 JSON 对象。"""
    plan_path = Path(path)
    try:
        text = plan_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise PlanValidationError(
            ["无法读取剪辑计划文件：{}（{}）".format(plan_path, exc)]
        ) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PlanValidationError(
            ["剪辑计划不是合法 JSON：{}（{}）".format(plan_path, exc)]
        ) from exc
    if not isinstance(data, dict):
        raise PlanValidationError(
            [
                "剪辑计划顶层必须是 JSON 对象（dict），当前为 {}：{}".format(
                    type(data).__name__, plan_path
                )
            ]
        )
    return data


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _positive_int_from_media(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        result = int(value)
        return result if result > 0 else None
    return None


def _parse_time_field(
    obj: dict[str, Any],
    base: str,
    label: str,
    errors: list[str],
    *,
    required: bool,
    default: Any = None,
) -> Any:
    us_key = "{}_us".format(base)
    sec_key = "{}_sec".format(base)
    has_us = us_key in obj
    has_sec = sec_key in obj

    us_val: Optional[int] = None
    sec_val: Optional[int] = None

    if has_us:
        raw_us = obj[us_key]
        if isinstance(raw_us, bool) or not isinstance(raw_us, int):
            errors.append("{} 的 {} 必须是整数（微秒）".format(label, us_key))
        else:
            us_val = raw_us

    if has_sec:
        raw_sec = obj[sec_key]
        num = _finite_number(raw_sec)
        if num is None:
            errors.append("{} 的 {} 必须是有限数字（秒）".format(label, sec_key))
        else:
            scaled = num * 1_000_000.0
            if not math.isfinite(scaled):
                errors.append("{} 的 {} 数值超出可表示范围".format(label, sec_key))
            else:
                sec_val = int(round(scaled))

    if has_us and has_sec:
        if us_val is not None and sec_val is not None and us_val != sec_val:
            errors.append(
                "{} 同时提供了 {} 与 {} 且数值不一致（{} != {}）".format(
                    label, us_key, sec_key, us_val, sec_val
                )
            )
        value = us_val if us_val is not None else sec_val
    elif has_us:
        value = us_val
    elif has_sec:
        value = sec_val
    else:
        if required:
            errors.append(
                "{} 缺少必填时间字段 {}（或 {}）".format(label, us_key, sec_key)
            )
        return default

    return value


def _optional_number(
    obj: dict[str, Any], key: str, label: str, errors: list[str]
) -> tuple[bool, Optional[float]]:
    if key not in obj:
        return False, None
    raw = obj[key]
    value = _finite_number(raw)
    if value is None:
        errors.append(
            "{} 的 {} 必须是有限数字（拒绝 bool/NaN/Inf）".format(label, key)
        )
        return True, None
    return True, value


def _resolve_media_path(raw_path: str, base_dir: Path) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def _probe_media_cached(
    abs_path: Path,
    cache: dict[str, dict[str, Any]],
    media_prober: Any,
) -> dict[str, Any]:
    abs_key = str(abs_path)
    if abs_key in cache:
        return cache[abs_key]
    try:
        info = media_prober(abs_key)
        if not isinstance(info, dict):
            raise TypeError("probe_media 返回类型必须是 dict")
        entry: dict[str, Any] = {"ok": True, "info": dict(info)}
    except Exception as exc:  # noqa: BLE001 - 探测失败转为可读校验错误
        entry = {
            "ok": False,
            "error": "{}: {}".format(type(exc).__name__, exc),
        }
    cache[abs_key] = entry
    return entry


def _check_overlap(
    timed: list[tuple[int, int, str]], scope_label: str, errors: list[str]
) -> None:
    ordered = sorted(timed, key=lambda item: item[0])
    for index in range(1, len(ordered)):
        prev_start, prev_dur, prev_label = ordered[index - 1]
        cur_start, _cur_dur, cur_label = ordered[index]
        prev_end = prev_start + prev_dur
        if prev_end > cur_start:
            errors.append(
                "{} 存在时间轴重叠：{}（结束 {}us）晚于 {} 的起点 {}us；"
                "已立即拦截".format(scope_label, prev_label, prev_end, cur_label, cur_start)
            )
            return


def validate_edit_plan(
    plan: Any,
    *,
    media_prober: Any = None,
    base_dir: Any = None,
) -> ValidationResult:
    """按 edit_plan.json v1.0 规范校验并返回归一化结果。"""
    errors: list[str] = []
    warnings: list[str] = []
    media_info: dict[str, dict[str, Any]] = {}

    effective_base: Optional[Path] = Path(base_dir) if base_dir is not None else None
    if isinstance(plan, (str, os.PathLike)):
        plan_path = Path(plan)
        try:
            plan_doc = load_edit_plan(plan_path)
        except PlanValidationError as exc:
            return ValidationResult(
                ok=False,
                errors=list(exc.errors),
                warnings=warnings,
                normalized_plan=None,
                media_info=media_info,
            )
        except Exception as exc:  # noqa: BLE001
            return ValidationResult(
                ok=False,
                errors=["无法加载剪辑计划：{}".format(exc)],
                warnings=warnings,
                normalized_plan=None,
                media_info=media_info,
            )
        if effective_base is None:
            effective_base = plan_path.resolve().parent
    elif isinstance(plan, dict):
        plan_doc = plan
    else:
        return ValidationResult(
            ok=False,
            errors=[
                "剪辑计划必须是 dict 或 JSON 文件路径，当前为 {}".format(
                    type(plan).__name__
                )
            ],
            warnings=warnings,
            normalized_plan=None,
            media_info=media_info,
        )

    if effective_base is None:
        effective_base = Path.cwd()

    prober = media_prober if media_prober is not None else probe_media
    probe_cache: dict[str, dict[str, Any]] = {}

    # a) schema_version
    if "schema_version" not in plan_doc:
        normalized_version = SCHEMA_VERSION
    else:
        raw_version = plan_doc["schema_version"]
        if isinstance(raw_version, str):
            valid_ver = raw_version.strip() == SCHEMA_VERSION
        else:
            version_num = _finite_number(raw_version)
            valid_ver = version_num is not None and version_num == 1.0
        if not valid_ver:
            errors.append(
                "schema_version 必须为 {!r}（当前值：{!r}）".format(
                    SCHEMA_VERSION, raw_version
                )
            )
        normalized_version = SCHEMA_VERSION

    # b) draft_name
    normalized_draft_name = ""
    try:
        normalized_draft_name = validate_draft_base_name(plan_doc.get("draft_name"))
    except (DraftGuardError, Exception) as exc:  # noqa: BLE001
        errors.append("draft_name 非法：{}".format(exc))

    # c) canvas
    canvas_raw = plan_doc.get("canvas")
    canvas_w: Optional[int] = None
    canvas_h: Optional[int] = None
    canvas_ratio: Optional[str] = None
    normalized_canvas: dict[str, Any] = {}
    if not isinstance(canvas_raw, dict):
        errors.append("canvas 必须是包含 width/height 的对象（dict）")
    else:
        raw_w = canvas_raw.get("width")
        raw_h = canvas_raw.get("height")
        if (
            isinstance(raw_w, bool)
            or not isinstance(raw_w, int)
            or not (MIN_CANVAS_DIM <= raw_w <= MAX_CANVAS_DIM)
        ):
            errors.append(
                "canvas.width 必须是 [{} , {}] 范围内的整数（当前值：{!r}）".format(
                    MIN_CANVAS_DIM, MAX_CANVAS_DIM, raw_w
                )
            )
        else:
            canvas_w = raw_w
        if (
            isinstance(raw_h, bool)
            or not isinstance(raw_h, int)
            or not (MIN_CANVAS_DIM <= raw_h <= MAX_CANVAS_DIM)
        ):
            errors.append(
                "canvas.height 必须是 [{} , {}] 范围内的整数（当前值：{!r}）".format(
                    MIN_CANVAS_DIM, MAX_CANVAS_DIM, raw_h
                )
            )
        else:
            canvas_h = raw_h

        if "ratio" in canvas_raw:
            raw_ratio = canvas_raw["ratio"]
            if not isinstance(raw_ratio, str) or not raw_ratio.strip():
                errors.append("canvas.ratio 显式给出时必须是非空字符串")
                canvas_ratio = raw_ratio if isinstance(raw_ratio, str) else None
            else:
                canvas_ratio = raw_ratio.strip()
        elif canvas_w is not None and canvas_h is not None:
            if canvas_w == 1080 and canvas_h == 1920:
                canvas_ratio = "9:16"
            elif canvas_w == 1920 and canvas_h == 1080:
                canvas_ratio = "16:9"
            elif canvas_w == canvas_h:
                canvas_ratio = "1:1"
            else:
                canvas_ratio = "custom"
        else:
            canvas_ratio = "custom"

        normalized_canvas = {
            "width": canvas_w if canvas_w is not None else raw_w,
            "height": canvas_h if canvas_h is not None else raw_h,
            "ratio": canvas_ratio,
        }

    # d) fps
    raw_fps = plan_doc.get("fps")
    fps_num = _finite_number(raw_fps)
    normalized_fps: Optional[float] = None
    if fps_num is None:
        errors.append("fps 必须是有限数字（拒绝 bool/NaN/Inf，当前值：{!r}）".format(raw_fps))
    elif not (MIN_FPS <= fps_num <= MAX_FPS):
        errors.append(
            "fps 必须在 [{} , {}] 范围内（当前值：{}）".format(
                MIN_FPS, MAX_FPS, fps_num
            )
        )
    else:
        normalized_fps = float(fps_num)

    # e) video_tracks
    tracks_raw = plan_doc.get("video_tracks")
    normalized_tracks: list[dict[str, Any]] = []
    total_end_us = 0
    segment_fps_values: list[float] = []
    track_list_valid = isinstance(tracks_raw, list) and len(tracks_raw) > 0
    if not isinstance(tracks_raw, list):
        errors.append("video_tracks 必须是非空列表（list）")
    elif len(tracks_raw) == 0:
        errors.append("video_tracks 必须是非空列表（当前为空）")
    else:
        for track_index, track_raw in enumerate(tracks_raw):
            track_label = "video_tracks[{}]".format(track_index)
            if not isinstance(track_raw, dict):
                errors.append("{} 必须是对象（dict）".format(track_label))
                continue

            track_name_raw = track_raw.get("name", _MISSING)
            if track_name_raw is _MISSING:
                track_name = "main" if track_index == 0 else "overlay_{}".format(
                    track_index
                )
            elif not isinstance(track_name_raw, str):
                errors.append("{} 的 name 必须是字符串".format(track_label))
                track_name = "main" if track_index == 0 else "overlay_{}".format(
                    track_index
                )
            else:
                track_name = track_name_raw

            if "is_overlay" in track_raw:
                overlay_raw = track_raw["is_overlay"]
                if not isinstance(overlay_raw, bool):
                    errors.append("{} 的 is_overlay 必须是布尔值（bool）".format(track_label))
                    is_overlay = track_index > 0
                else:
                    is_overlay = overlay_raw
            else:
                is_overlay = track_index > 0

            if "visible" in track_raw:
                track_visible_raw = track_raw["visible"]
                if not isinstance(track_visible_raw, bool):
                    errors.append("{} 的 visible 必须是布尔值（bool）".format(track_label))
                    track_visible = True
                else:
                    track_visible = track_visible_raw
            else:
                track_visible = True

            segments_raw = track_raw.get("segments", _MISSING)
            if segments_raw is _MISSING or not isinstance(segments_raw, list):
                if segments_raw is _MISSING:
                    errors.append("{} 缺少 segments 列表".format(track_label))
                else:
                    errors.append("{} 的 segments 必须是列表（list）".format(track_label))
                segments_list: list[Any] = []
            else:
                segments_list = segments_raw
                if track_index == 0 and len(segments_list) == 0:
                    errors.append("第 0 条主轨 {} 的 segments 不能为空".format(track_label))

            normalized_segments: list[dict[str, Any]] = []
            track_timed: list[tuple[int, int, str]] = []

            for seg_index, seg_raw in enumerate(segments_list):
                seg_label = "{}.segments[{}]".format(track_label, seg_index)
                if not isinstance(seg_raw, dict):
                    errors.append("{} 必须是对象（dict）".format(seg_label))
                    continue

                # 防静默忽略未知/拼错字段（如 gain_db / auto_fill_landscape）
                unknown_keys = sorted(
                    key for key in seg_raw.keys() if key not in ALLOWED_SEGMENT_KEYS
                )
                for bad_key in unknown_keys:
                    suggestion = _COMMON_SEGMENT_KEY_TYPOS.get(bad_key)
                    if suggestion:
                        errors.append(
                            "{} 包含未识别字段 {!r}，请改用标准字段 {!r}".format(
                                seg_label, bad_key, suggestion
                            )
                        )
                    else:
                        errors.append(
                            "{} 包含未识别字段 {!r}（已拒绝静默忽略，请核对 edit_plan.json 字段名）".format(
                                seg_label, bad_key
                            )
                        )

                # f) 路径与探测
                raw_path = seg_raw.get("path")
                abs_path: Optional[Path] = None
                abs_path_key: Optional[str] = None
                probe_entry: Optional[dict[str, Any]] = None
                if not isinstance(raw_path, str) or not raw_path.strip():
                    errors.append("{} 的 path 必须是非空字符串".format(seg_label))
                else:
                    try:
                        abs_path = _resolve_media_path(raw_path.strip(), effective_base)
                    except (OSError, ValueError) as exc:
                        errors.append(
                            "{} 的 path 无法解析：{}（{}）".format(
                                seg_label, raw_path, exc
                            )
                        )
                    else:
                        abs_path_key = str(abs_path)
                        if not abs_path.is_file():
                            errors.append(
                                "{} 素材文件不存在或不是普通文件：{}".format(
                                    seg_label, abs_path
                                )
                            )
                        else:
                            probe_entry = _probe_media_cached(
                                abs_path, probe_cache, prober
                            )
                            if probe_entry["ok"]:
                                info_copy = probe_entry["info"]
                                media_info[abs_path_key] = info_copy
                            else:
                                errors.append(
                                    "{} 素材探测失败：{}（{}）".format(
                                        seg_label,
                                        abs_path,
                                        probe_entry.get("error", "未知错误"),
                                    )
                                )

                media_duration_us: Optional[int] = None
                media_info_dict: Optional[dict[str, Any]] = None
                if probe_entry is not None and probe_entry["ok"]:
                    media_info_dict = probe_entry["info"]
                    seg_fps = _finite_number(media_info_dict.get("fps"))
                    if seg_fps is not None and seg_fps > 0:
                        segment_fps_values.append(seg_fps)
                    media_duration_us = _positive_int_from_media(
                        media_info_dict.get("duration_us")
                    )
                    if media_duration_us is None:
                        errors.append(
                            "{} 的素材探测结果缺少有效的 duration_us：{}".format(
                                seg_label, abs_path_key
                            )
                        )

                # 时间字段
                source_start = _parse_time_field(
                    seg_raw, "source_start", seg_label, errors, required=True
                )
                source_duration = _parse_time_field(
                    seg_raw, "source_duration", seg_label, errors, required=True
                )
                target_start = _parse_time_field(
                    seg_raw, "target_start", seg_label, errors, required=True
                )
                target_duration_raw = _parse_time_field(
                    seg_raw,
                    "target_duration",
                    seg_label,
                    errors,
                    required=False,
                    default=_MISSING,
                )

                if source_start is not None and source_start < 0:
                    errors.append(
                        "{} 的 source_start_us 必须 >= 0（当前值：{}）".format(
                            seg_label, source_start
                        )
                    )
                if source_duration is not None and source_duration <= 0:
                    errors.append(
                        "{} 的 source_duration_us 必须 > 0（当前值：{}）".format(
                            seg_label, source_duration
                        )
                    )
                if target_start is not None and target_start < 0:
                    errors.append(
                        "{} 的 target_start_us 必须 >= 0（当前值：{}）".format(
                            seg_label, target_start
                        )
                    )

                if target_duration_raw is _MISSING:
                    target_duration = source_duration
                else:
                    target_duration = target_duration_raw
                    if target_duration is not None:
                        if target_duration <= 0:
                            errors.append(
                                "{} 的 target_duration_us 必须 > 0（当前值：{}）".format(
                                    seg_label, target_duration
                                )
                            )
                        if (
                            source_duration is not None
                            and source_duration > 0
                            and target_duration != source_duration
                        ):
                            errors.append(
                                "{} 恒速 1.0 要求 target_duration_us 等于 "
                                "source_duration_us（{} != {}）".format(
                                    seg_label, target_duration, source_duration
                                )
                            )

                # 素材入出点越界校验
                if (
                    media_duration_us is not None
                    and source_start is not None
                    and source_duration is not None
                    and source_start >= 0
                    and source_duration > 0
                    and source_start + source_duration > media_duration_us
                ):
                    errors.append(
                        "{} 素材入出点越界：source_start_us + source_duration_us = "
                        "{} 超过素材总时长 {}us（{}）".format(
                            seg_label,
                            source_start + source_duration,
                            media_duration_us,
                            abs_path_key,
                        )
                    )

                # g) 音频参数
                if "mute" in seg_raw:
                    mute_raw = seg_raw["mute"]
                    if not isinstance(mute_raw, bool):
                        errors.append("{} 的 mute 必须是布尔值（bool）".format(seg_label))
                        normalized_mute = False
                    else:
                        normalized_mute = mute_raw
                else:
                    normalized_mute = False

                has_gain_db, gain_db_val = _optional_number(
                    seg_raw, "volume_db", seg_label, errors
                )
                if gain_db_val is not None and not (
                    MIN_GAIN_DB <= gain_db_val <= MAX_GAIN_DB
                ):
                    errors.append(
                        "{} 的 volume_db 必须在 [{} , {}] 范围内（当前值：{}）".format(
                            seg_label, MIN_GAIN_DB, MAX_GAIN_DB, gain_db_val
                        )
                    )
                has_volume, volume_val = _optional_number(
                    seg_raw, "volume", seg_label, errors
                )
                if volume_val is not None and not (
                    MIN_VOLUME <= volume_val <= MAX_VOLUME
                ):
                    errors.append(
                        "{} 的 volume 必须在 [{} , {}] 范围内（当前值：{}）".format(
                            seg_label, MIN_VOLUME, MAX_VOLUME, volume_val
                        )
                    )
                if has_gain_db and has_volume:
                    warnings.append(
                        "{} 同时提供了 volume_db 与 volume，归一化时按 volume_db 优先".format(
                            seg_label
                        )
                    )

                if normalized_mute:
                    normalized_volume = 0.0
                elif has_gain_db and gain_db_val is not None:
                    normalized_volume = db_to_linear_volume(gain_db_val)
                elif has_volume and volume_val is not None:
                    normalized_volume = float(volume_val)
                else:
                    normalized_volume = 1.0

                # h) 构图参数
                if "auto_landscape_fill" in seg_raw:
                    auto_raw = seg_raw["auto_landscape_fill"]
                    if not isinstance(auto_raw, bool):
                        errors.append(
                            "{} 的 auto_landscape_fill 必须是布尔值（bool）".format(
                                seg_label
                            )
                        )
                        auto_fill = False
                    else:
                        auto_fill = auto_raw
                else:
                    auto_fill = False

                if "visible" in seg_raw:
                    visible_raw = seg_raw["visible"]
                    if not isinstance(visible_raw, bool):
                        errors.append(
                            "{} 的 visible 必须是布尔值（bool）".format(seg_label)
                        )
                        normalized_visible = True
                    else:
                        normalized_visible = visible_raw
                else:
                    normalized_visible = True

                has_scale, scale_val = _optional_number(
                    seg_raw, "scale", seg_label, errors
                )
                has_scale_x, scale_x_val = _optional_number(
                    seg_raw, "scale_x", seg_label, errors
                )
                has_scale_y, scale_y_val = _optional_number(
                    seg_raw, "scale_y", seg_label, errors
                )
                for scale_key, scale_candidate in (
                    ("scale", scale_val),
                    ("scale_x", scale_x_val),
                    ("scale_y", scale_y_val),
                ):
                    if scale_candidate is not None and not (
                        MIN_SCALE <= scale_candidate <= MAX_SCALE
                    ):
                        errors.append(
                            "{} 的 {} 必须在 [{} , {}] 范围内（当前值：{}）".format(
                                seg_label,
                                scale_key,
                                MIN_SCALE,
                                MAX_SCALE,
                                scale_candidate,
                            )
                        )

                base_scale = scale_val if (has_scale and scale_val is not None) else 1.0
                norm_scale_x = (
                    scale_x_val if (has_scale_x and scale_x_val is not None) else base_scale
                )
                norm_scale_y = (
                    scale_y_val if (has_scale_y and scale_y_val is not None) else base_scale
                )
                if auto_fill and not (has_scale or has_scale_x or has_scale_y):
                    if (
                        media_info_dict is not None
                        and canvas_w is not None
                        and canvas_h is not None
                    ):
                        media_w = _positive_int_from_media(media_info_dict.get("width"))
                        media_h = _positive_int_from_media(media_info_dict.get("height"))
                        if media_w is None or media_h is None:
                            errors.append(
                                "{} 启用 auto_landscape_fill 但素材探测结果缺少有效宽高（width/height）".format(
                                    seg_label
                                )
                            )
                        else:
                            fill_scale = compute_landscape_fill_scale(
                                media_w, media_h, canvas_w, canvas_h
                            )
                            norm_scale_x = fill_scale
                            norm_scale_y = fill_scale
                    elif media_info_dict is None:
                        errors.append(
                            "{} 启用 auto_landscape_fill 但素材探测信息不可用".format(
                                seg_label
                            )
                        )
                    else:
                        errors.append(
                            "{} 启用 auto_landscape_fill 但画布尺寸无效，无法计算铺满缩放".format(
                                seg_label
                            )
                        )

                has_tx, tx_val = _optional_number(
                    seg_raw, "transform_x", seg_label, errors
                )
                has_ty, ty_val = _optional_number(
                    seg_raw, "transform_y", seg_label, errors
                )
                if tx_val is not None and not (MIN_TRANSFORM <= tx_val <= MAX_TRANSFORM):
                    errors.append(
                        "{} 的 transform_x 必须在 [{} , {}] 范围内（当前值：{}）".format(
                            seg_label, MIN_TRANSFORM, MAX_TRANSFORM, tx_val
                        )
                    )
                if ty_val is not None and not (MIN_TRANSFORM <= ty_val <= MAX_TRANSFORM):
                    errors.append(
                        "{} 的 transform_y 必须在 [{} , {}] 范围内（当前值：{}）".format(
                            seg_label, MIN_TRANSFORM, MAX_TRANSFORM, ty_val
                        )
                    )
                norm_tx = tx_val if (has_tx and tx_val is not None) else 0.0
                norm_ty = ty_val if (has_ty and ty_val is not None) else 0.0

                role_raw = seg_raw.get("role")
                if isinstance(role_raw, str) and role_raw.strip():
                    role = role_raw
                else:
                    role = "main" if track_index == 0 else "overlay"

                if (
                    target_start is not None
                    and target_start >= 0
                    and target_duration is not None
                    and target_duration > 0
                ):
                    track_timed.append((target_start, target_duration, seg_label))
                    end_us = target_start + target_duration
                    if end_us > total_end_us:
                        total_end_us = end_us

                normalized_segments.append(
                    {
                        "abs_path": abs_path_key if abs_path_key is not None else "",
                        "source_start_us": source_start,
                        "source_duration_us": source_duration,
                        "target_start_us": target_start,
                        "target_duration_us": target_duration,
                        "volume": normalized_volume,
                        "mute": normalized_mute,
                        "scale_x": float(norm_scale_x),
                        "scale_y": float(norm_scale_y),
                        "transform_x": float(norm_tx),
                        "transform_y": float(norm_ty),
                        "role": role,
                        "visible": normalized_visible,
                    }
                )

            # i) 同轨零重叠
            _check_overlap(
                track_timed,
                "第 {} 条视频轨（{}）".format(track_index, track_label),
                errors,
            )

            normalized_tracks.append(
                {
                    "name": track_name,
                    "is_overlay": is_overlay,
                    "visible": track_visible,
                    "segments": normalized_segments,
                }
            )

    # j) subtitles
    subtitles_raw = plan_doc.get("subtitles", _MISSING)
    normalized_subtitles: list[dict[str, Any]] = []
    subtitle_timed: list[tuple[int, int, str]] = []
    if subtitles_raw is _MISSING:
        subtitles_list: list[Any] = []
    elif not isinstance(subtitles_raw, list):
        errors.append("subtitles 必须是列表（list）")
        subtitles_list = []
    else:
        subtitles_list = subtitles_raw

    for sub_index, sub_raw in enumerate(subtitles_list):
        sub_label = "subtitles[{}]".format(sub_index)
        if not isinstance(sub_raw, dict):
            errors.append("{} 必须是对象（dict）".format(sub_label))
            continue

        unknown_sub_keys = sorted(
            key for key in sub_raw.keys() if key not in ALLOWED_SUBTITLE_KEYS
        )
        for bad_key in unknown_sub_keys:
            errors.append(
                "{} 包含未识别字段 {!r}（已拒绝静默忽略，请核对 edit_plan.json 字段名）".format(
                    sub_label, bad_key
                )
            )

        text_raw = sub_raw.get("text")
        if not isinstance(text_raw, str) or not text_raw.strip():
            errors.append("{} 的 text 必须是非空字符串".format(sub_label))
            text_val: Optional[str] = None
        else:
            text_val = text_raw

        sub_start = _parse_time_field(
            sub_raw, "target_start", sub_label, errors, required=True
        )
        sub_duration = _parse_time_field(
            sub_raw, "target_duration", sub_label, errors, required=True
        )
        if sub_start is not None and sub_start < 0:
            errors.append(
                "{} 的 target_start_us 必须 >= 0（当前值：{}）".format(
                    sub_label, sub_start
                )
            )
        if sub_duration is not None and sub_duration <= 0:
            errors.append(
                "{} 的 target_duration_us 必须 > 0（当前值：{}）".format(
                    sub_label, sub_duration
                )
            )

        has_sub_tx, sub_tx_val = _optional_number(
            sub_raw, "transform_x", sub_label, errors
        )
        if sub_tx_val is not None and not (
            MIN_TRANSFORM <= sub_tx_val <= MAX_TRANSFORM
        ):
            errors.append(
                "{} 的 transform_x 必须在 [{} , {}] 范围内（当前值：{}）".format(
                    sub_label, MIN_TRANSFORM, MAX_TRANSFORM, sub_tx_val
                )
            )
        has_sub_ty, sub_ty_val = _optional_number(
            sub_raw, "transform_y", sub_label, errors
        )
        if sub_ty_val is not None and not (
            MIN_TRANSFORM <= sub_ty_val <= MAX_TRANSFORM
        ):
            errors.append(
                "{} 的 transform_y 必须在 [{} , {}] 范围内（当前值：{}）".format(
                    sub_label, MIN_TRANSFORM, MAX_TRANSFORM, sub_ty_val
                )
            )
        sub_tx = sub_tx_val if (has_sub_tx and sub_tx_val is not None) else 0.0
        sub_ty = (
            sub_ty_val
            if (has_sub_ty and sub_ty_val is not None)
            else DEFAULT_SUBTITLE_TRANSFORM_Y
        )

        has_font_size, font_size_val = _optional_number(
            sub_raw, "font_size", sub_label, errors
        )
        if font_size_val is not None and font_size_val <= 0:
            errors.append(
                "{} 的 font_size 必须 > 0（当前值：{}）".format(
                    sub_label, font_size_val
                )
            )
        norm_font_size = (
            float(font_size_val)
            if (has_font_size and font_size_val is not None and font_size_val > 0)
            else 8.0
        )

        text_color_raw = sub_raw.get("text_color", "#FFFFFF")
        if not isinstance(text_color_raw, str) or not _HEX_COLOR_RE.match(
            text_color_raw
        ):
            errors.append(
                "{} 的 text_color 必须是 #RGB 或 #RRGGBB 十六进制颜色（当前值：{!r}）".format(
                    sub_label, text_color_raw
                )
            )
            norm_text_color = "#FFFFFF"
        else:
            norm_text_color = text_color_raw

        border_color_raw = sub_raw.get("border_color", "#000000")
        if not isinstance(border_color_raw, str) or not _HEX_COLOR_RE.match(
            border_color_raw
        ):
            errors.append(
                "{} 的 border_color 必须是 #RGB 或 #RRGGBB 十六进制颜色（当前值：{!r}）".format(
                    sub_label, border_color_raw
                )
            )
            norm_border_color = "#000000"
        else:
            norm_border_color = border_color_raw

        has_border_width, border_width_val = _optional_number(
            sub_raw, "border_width", sub_label, errors
        )
        if border_width_val is not None and border_width_val < 0:
            errors.append(
                "{} 的 border_width 必须 >= 0（当前值：{}）".format(
                    sub_label, border_width_val
                )
            )
        norm_border_width = (
            float(border_width_val)
            if (has_border_width and border_width_val is not None and border_width_val >= 0)
            else 0.08
        )

        if (
            sub_start is not None
            and sub_start >= 0
            and sub_duration is not None
            and sub_duration > 0
        ):
            subtitle_timed.append((sub_start, sub_duration, sub_label))
            end_us = sub_start + sub_duration
            if end_us > total_end_us:
                total_end_us = end_us

        normalized_subtitles.append(
            {
                "text": text_val if text_val is not None else "",
                "target_start_us": sub_start,
                "target_duration_us": sub_duration,
                "transform_x": float(sub_tx),
                "transform_y": float(sub_ty),
                "font_size": norm_font_size,
                "text_color": norm_text_color,
                "border_color": norm_border_color,
                "border_width": norm_border_width,
            }
        )

    _check_overlap(subtitle_timed, "字幕轨（subtitles）", errors)

    # refinements 可选透传
    refinements_raw = plan_doc.get("refinements", _MISSING)
    if refinements_raw is _MISSING:
        normalized_refinements: list[Any] = []
    elif isinstance(refinements_raw, list):
        normalized_refinements = list(refinements_raw)
    else:
        errors.append("refinements 必须是列表（list，可选透传）")
        normalized_refinements = []

    # total_duration_us
    if total_end_us <= 0:
        errors.append("total_duration_us 必须 > 0（没有有效的视频片段或字幕时段）")

    # export_range 可选导出区间
    export_range_raw = plan_doc.get("export_range", _MISSING)
    normalized_export_range: Optional[dict[str, int]] = None
    if export_range_raw is not _MISSING and export_range_raw is not None:
        if not isinstance(export_range_raw, dict):
            errors.append("export_range 必须是对象（dict）或 null")
        else:
            er_label = "export_range"
            for bad_key in sorted(
                key
                for key in export_range_raw.keys()
                if key not in ALLOWED_EXPORT_RANGE_KEYS
            ):
                errors.append(
                    "{} 包含未识别字段 {!r}（仅支持 start_us/start_sec、"
                    "duration_us/duration_sec、end_us/end_sec）".format(
                        er_label, bad_key
                    )
                )
            er_start = _parse_time_field(
                export_range_raw, "start", er_label, errors, required=True
            )
            has_dur = (
                "duration_us" in export_range_raw
                or "duration_sec" in export_range_raw
            )
            has_end = "end_us" in export_range_raw or "end_sec" in export_range_raw
            er_dur = (
                _parse_time_field(
                    export_range_raw, "duration", er_label, errors, required=False
                )
                if has_dur
                else None
            )
            er_end = (
                _parse_time_field(
                    export_range_raw, "end", er_label, errors, required=False
                )
                if has_end
                else None
            )
            if has_dur and has_end:
                errors.append(
                    "export_range 不能同时提供 duration 与 end（请二选一，避免冲突）"
                )
            elif not has_dur and not has_end:
                errors.append(
                    "export_range 缺少 duration（duration_us/duration_sec）"
                    "或 end（end_us/end_sec）"
                )
            if er_start is not None and er_start < 0:
                errors.append(
                    "export_range 的 start 必须 >= 0（当前值：{}）".format(er_start)
                )
            if er_dur is not None and er_dur <= 0:
                errors.append(
                    "export_range 的 duration 必须 > 0（当前值：{}）".format(er_dur)
                )
            if er_end is not None and er_start is not None and er_end <= er_start:
                errors.append(
                    "export_range 的 end 必须大于 start（end={}，start={}）".format(
                        er_end, er_start
                    )
                )
            resolved_duration: Optional[int] = None
            if has_dur and not has_end and er_dur is not None and er_dur > 0:
                resolved_duration = er_dur
            elif (
                has_end
                and not has_dur
                and er_end is not None
                and er_start is not None
                and er_end > er_start
            ):
                resolved_duration = er_end - er_start
            if (
                er_start is not None
                and er_start >= 0
                and resolved_duration is not None
                and resolved_duration > 0
            ):
                if er_start + resolved_duration > total_end_us:
                    errors.append(
                        "export_range 超出总时长：start + duration = {}us "
                        "超过 total_duration_us {}us".format(
                            er_start + resolved_duration, total_end_us
                        )
                    )
                else:
                    normalized_export_range = {
                        "start_us": int(er_start),
                        "duration_us": int(resolved_duration),
                    }

    if errors:
        return ValidationResult(
            ok=False,
            errors=errors,
            warnings=warnings,
            normalized_plan=None,
            media_info=media_info,
        )

    # 3 条非阻塞启发式提示（仅在无硬错误时追加，不改变 ok=True）
    # (a) 字幕样式/断行提示
    if normalized_subtitles:
        subtitle_style_risky = False
        for sub_raw in subtitles_list:
            if not isinstance(sub_raw, dict):
                continue
            if (
                sub_raw.get("font_size") is None
                or sub_raw.get("transform_y") is None
            ):
                subtitle_style_risky = True
                break
            raw_text = sub_raw.get("text")
            if isinstance(raw_text, str):
                stripped_text = raw_text.strip()
                if (
                    len(stripped_text) > 14
                    or "," in stripped_text
                    or "，" in stripped_text
                ):
                    subtitle_style_risky = True
                    break
        if subtitle_style_risky:
            warnings.append(
                "字幕样式/断行提示：检测到字幕未显式设置 font_size 或 transform_y、"
                "单行超过 14 字或包含逗号，请核对预设字幕默认值"
                "（横屏 6.0 / -0.78、竖屏 10.0 / -0.55、"
                "短新闻单行 ≤12–13 字且去逗号）。"
            )

    # (b) FPS 模式提示
    if (
        segment_fps_values
        and normalized_fps is not None
        and normalized_fps <= 30.0
    ):
        high_fps_count = sum(1 for value in segment_fps_values if value >= 50.0)
        if high_fps_count * 2 > len(segment_fps_values):
            warnings.append(
                "帧率模式提示：所选视频素材多数为高帧率（≥50fps），"
                "但计划 fps={} 不高于 30，请确认是否将计划 fps 提升到与素材模式一致"
                "（如 60fps）。".format(normalized_fps)
            )

    # (c) 默认备选布局提示
    has_hidden_track = any(
        track.get("visible") is False for track in normalized_tracks
    )
    all_segments: list[dict[str, Any]] = [
        seg
        for track in normalized_tracks
        for seg in (track.get("segments") or [])
        if isinstance(seg, dict)
    ]
    has_hidden_segment = any(
        seg.get("visible") is False for seg in all_segments
    )
    backup_export_end_us: Optional[int] = None
    if normalized_export_range is not None:
        backup_export_end_us = (
            normalized_export_range["start_us"]
            + normalized_export_range["duration_us"]
        )
    has_post_export_clip = backup_export_end_us is not None and any(
        isinstance(seg.get("target_start_us"), int)
        and seg["target_start_us"] >= backup_export_end_us
        for seg in all_segments
    )
    if (
        not has_hidden_track
        and not has_hidden_segment
        and not has_post_export_clip
    ):
        warnings.append(
            "未检测到默认备选布局：若用户未明确要求不要备选，请按默认规范补齐"
            "同镜头闭眼备胎（visible: false）与主出点右侧备用池。"
        )

    normalized_plan: dict[str, Any] = {
        "schema_version": normalized_version,
        "draft_name": normalized_draft_name,
        "canvas": normalized_canvas,
        "fps": normalized_fps,
        "total_duration_us": total_end_us,
        "video_tracks": normalized_tracks,
        "subtitles": normalized_subtitles,
        "refinements": normalized_refinements,
        "export_range": normalized_export_range,
    }
    return ValidationResult(
        ok=True,
        errors=[],
        warnings=warnings,
        normalized_plan=normalized_plan,
        media_info=media_info,
    )


def validate_or_raise(
    plan: Any,
    *,
    media_prober: Any = None,
    base_dir: Any = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """校验计划；失败抛出 PlanValidationError，成功返回 (normalized_plan, media_info)。"""
    result = validate_edit_plan(plan, media_prober=media_prober, base_dir=base_dir)
    if result.ok and result.normalized_plan is not None:
        return result.normalized_plan, result.media_info
    raise PlanValidationError(result.errors)


__all__ = [
    "SCHEMA_VERSION",
    "MIN_FPS",
    "MAX_FPS",
    "MIN_CANVAS_DIM",
    "MAX_CANVAS_DIM",
    "MIN_GAIN_DB",
    "MAX_GAIN_DB",
    "MIN_VOLUME",
    "MAX_VOLUME",
    "MIN_SCALE",
    "MAX_SCALE",
    "MIN_TRANSFORM",
    "MAX_TRANSFORM",
    "DEFAULT_SUBTITLE_TRANSFORM_Y",
    "ALLOWED_SEGMENT_KEYS",
    "ALLOWED_SUBTITLE_KEYS",
    "ALLOWED_EXPORT_RANGE_KEYS",
    "PlanValidationError",
    "ValidationResult",
    "db_to_linear_volume",
    "linear_volume_to_db",
    "compute_landscape_fill_scale",
    "load_edit_plan",
    "validate_edit_plan",
    "validate_or_raise",
]
