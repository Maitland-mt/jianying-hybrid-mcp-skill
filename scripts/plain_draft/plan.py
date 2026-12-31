# -*- coding: utf-8 -*-
"""标准剪辑计划（edit_plan.json v1.0）Schema 与前置硬校验器（护栏 ③）。

纯 Python 标准库实现：只负责读取/校验/归一化剪辑计划，不触碰剪映草稿与素材。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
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
EPS = 0.015
COVERAGE_THRESHOLD = 0.70
AROLL_MAX_UNCOVERED_SEC = 9.0
AROLL_LOW_COVERAGE_MIN_TOTAL_SEC = 15.0
AROLL_LOW_COVERAGE_RATIO = 0.35
AROLL_FLASH_FACE_MAX_SEC = 2.5
AROLL_FLASH_FACE_MIN_SEC = 0.05
_AROLL_MERGE_GAP_SEC = 0.05
_AROLL_EDGE_TOLERANCE_SEC = 0.1

_VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".m4v",
        ".webm",
        ".flv",
        ".wmv",
        ".mts",
        ".m2ts",
        ".3gp",
        ".ts",
    }
)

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
        "motion",
        "motion_magnitude",
        "phase_type",
        "creation_time",
        "needs_stabilize",
        "exposure_alert",
        "exposure_delta_ev",
        "exposure_ev",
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
        "visible",
    }
)

_MOTION_DIRECTION_OPPOSITES = {
    "pan_left": "pan_right",
    "pan_right": "pan_left",
    "tilt_up": "tilt_down",
    "tilt_down": "tilt_up",
    "zoom_in": "zoom_out",
    "zoom_out": "zoom_in",
}

_STRONG_MOTION_MAGNITUDES = frozenset({"strong", "high", "fast"})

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


def _normalize_analysis_fields(
    seg_raw: dict[str, Any], seg_label: str, warnings: list[str]
) -> dict[str, Any]:
    """轻量归一化分析透传字段；类型不合法仅追加非阻塞告警，绝不阻断旧计划。"""
    result: dict[str, Any] = {}
    if "motion" in seg_raw:
        motion_raw = seg_raw["motion"]
        if isinstance(motion_raw, str) and motion_raw.strip():
            result["motion"] = motion_raw.strip()
        else:
            warnings.append(
                "{} 的 motion 建议为非空字符串（当前值：{!r}），已忽略该透传字段".format(
                    seg_label, motion_raw
                )
            )
    if "motion_magnitude" in seg_raw:
        mag_raw = seg_raw["motion_magnitude"]
        if isinstance(mag_raw, str) and mag_raw.strip():
            result["motion_magnitude"] = mag_raw.strip()
        else:
            mag_num = _finite_number(mag_raw)
            if mag_num is not None:
                result["motion_magnitude"] = mag_raw
            else:
                warnings.append(
                    "{} 的 motion_magnitude 建议为非空字符串或有限数字（当前值：{!r}），已忽略该透传字段".format(
                        seg_label, mag_raw
                    )
                )
    if "phase_type" in seg_raw:
        phase_raw = seg_raw["phase_type"]
        if isinstance(phase_raw, str) and phase_raw.strip():
            result["phase_type"] = phase_raw.strip()
        else:
            warnings.append(
                "{} 的 phase_type 建议为非空字符串（当前值：{!r}），已忽略该透传字段".format(
                    seg_label, phase_raw
                )
            )
    if "creation_time" in seg_raw:
        created_raw = seg_raw["creation_time"]
        if isinstance(created_raw, str) and created_raw.strip():
            result["creation_time"] = created_raw.strip()
        else:
            created_num = _finite_number(created_raw)
            if created_num is not None:
                result["creation_time"] = created_raw
            else:
                warnings.append(
                    "{} 的 creation_time 建议为非空字符串或有限数字（当前值：{!r}），已忽略该透传字段".format(
                        seg_label, created_raw
                    )
                )
    if "needs_stabilize" in seg_raw:
        stab_raw = seg_raw["needs_stabilize"]
        if isinstance(stab_raw, bool):
            result["needs_stabilize"] = stab_raw
        else:
            warnings.append(
                "{} 的 needs_stabilize 建议为布尔值（当前值：{!r}），已忽略该透传字段".format(
                    seg_label, stab_raw
                )
            )
    if "exposure_alert" in seg_raw:
        alert_raw = seg_raw["exposure_alert"]
        if (
            isinstance(alert_raw, (bool, str, int, float))
            and not (
                isinstance(alert_raw, float) and not math.isfinite(alert_raw)
            )
        ):
            result["exposure_alert"] = alert_raw
        else:
            warnings.append(
                "{} 的 exposure_alert 建议为布尔值/字符串/数字（当前值：{!r}），已忽略该透传字段".format(
                    seg_label, alert_raw
                )
            )
    for numeric_key in ("exposure_delta_ev", "exposure_ev"):
        if numeric_key in seg_raw:
            raw_val = seg_raw[numeric_key]
            num_val = _finite_number(raw_val)
            if num_val is not None:
                result[numeric_key] = raw_val
            else:
                warnings.append(
                    "{} 的 {} 建议为有限数字（当前值：{!r}），已忽略该透传字段".format(
                        seg_label, numeric_key, raw_val
                    )
                )
    return result


def _normalize_motion_token(value: Any) -> Optional[str]:
    if isinstance(value, str):
        text = value.strip().lower()
        if text:
            return text
    return None


_NON_PURE_PHASE_TYPES = frozenset({"transition", "mixed_motion", "oscillating"})
_MOTION_V03_NEW_FIELDS = (
    "exposure_rank",
    "stability_score",
    "is_complete_motion",
    "backlit_underexposed",
)
_BACKUP_ROLE_KEYS = frozenset({"backup_pool", "backup", "备用", "备选"})


def _load_report_document(
    report: Any,
    *,
    base_dir: Path,
    label: str,
    warnings: list[str],
) -> Any:
    """读取关联分析报告（JSON 路径或已解析对象）；任何失败仅追加非阻塞告警。"""
    if report is None:
        return None
    if isinstance(report, (dict, list)):
        return report
    if isinstance(report, (str, os.PathLike)):
        text = str(report).strip()
        if not text:
            warnings.append("{} 路径为空，已忽略相关非阻塞检查".format(label))
            return None
        candidate = Path(text)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        try:
            raw = candidate.read_text(encoding="utf-8-sig")
            doc = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            warnings.append(
                "无法读取{}：{}（{}），已跳过相关非阻塞检查".format(
                    label, candidate, exc
                )
            )
            return None
        if not isinstance(doc, (dict, list)):
            warnings.append(
                "{} 顶层必须是 JSON 对象或列表，已跳过相关非阻塞检查".format(label)
            )
            return None
        return doc
    warnings.append("{} 必须是路径或 JSON 对象，已忽略相关非阻塞检查".format(label))
    return None


def _looks_like_motion_record(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if "virtual_segments" in obj:
        return True
    if "path" in obj and any(
        key in obj
        for key in (
            "duration",
            "exposure_ev",
            "stability",
            "skipped_long",
            "skipped_excluded",
            "backlit_underexposed",
            "frames_analyzed",
            "width",
        )
    ):
        return True
    return False


def _extract_motion_records(report_doc: Any) -> list[dict[str, Any]]:
    """兼容 scan-dir（items/results/files/videos 列表或字典）与单条 scan JSON。"""
    records: list[dict[str, Any]] = []
    if isinstance(report_doc, list):
        for item in report_doc:
            if isinstance(item, dict):
                if _looks_like_motion_record(item):
                    records.append(item)
                else:
                    records.extend(_extract_motion_records(item))
        return records
    if not isinstance(report_doc, dict):
        return records
    if _looks_like_motion_record(report_doc):
        return [report_doc]
    for key in ("videos", "items", "results", "files", "records"):
        if key not in report_doc:
            continue
        value = report_doc[key]
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    records.append(item)
        elif isinstance(value, dict):
            for map_key, item in value.items():
                if isinstance(item, dict):
                    record = dict(item)
                    if "path" not in record and isinstance(map_key, str):
                        record["path"] = map_key
                    records.append(record)
        if records:
            return records
    for map_key, item in report_doc.items():
        if isinstance(item, dict) and _looks_like_motion_record(item):
            record = dict(item)
            if "path" not in record and isinstance(map_key, str):
                record["path"] = map_key
            records.append(record)
        elif isinstance(item, list):
            for sub in item:
                if isinstance(sub, dict) and _looks_like_motion_record(sub):
                    records.append(sub)
    return records


def _path_match_keys(raw_path: Any) -> list[str]:
    if not isinstance(raw_path, str):
        return []
    text = raw_path.strip().replace("\\", "/")
    if not text:
        return []
    keys: list[str] = [text.lower()]
    name = text.rsplit("/", 1)[-1].lower()
    if name and name not in keys:
        keys.append(name)
    return keys


def _build_motion_record_index(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        for key in _path_match_keys(record.get("path")):
            index.setdefault(key, record)
    return index


def _lookup_motion_record(
    index: dict[str, dict[str, Any]], raw_path: Any
) -> Optional[dict[str, Any]]:
    for key in _path_match_keys(raw_path):
        if key in index:
            return index[key]
    return None


def _motion_schema_warnings(
    records: list[dict[str, Any]], warnings: list[str]
) -> None:
    affected = 0
    missing_fields: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get("skipped_long") or record.get("skipped_excluded"):
            continue
        vsegs = record.get("virtual_segments")
        vseg_items = (
            [item for item in vsegs if isinstance(item, dict)]
            if isinstance(vsegs, list)
            else []
        )
        missing_here: list[str] = []
        for field in _MOTION_V03_NEW_FIELDS:
            present = field in record
            if not present:
                present = any(field in item for item in vseg_items)
            if not present:
                missing_here.append(field)
        if missing_here:
            affected += 1
            missing_fields.update(missing_here)
    if affected:
        warnings.append(
            "旧缓存 Schema 提示：关联 motion 报告有 {} 条未跳过光流的记录缺少 "
            "V0.3-P1/P2 新字段（{}），疑似旧缓存；请在新的独立 scratch 子目录"
            "重跑 motion.py scan-dir。".format(
                affected, "、".join(sorted(missing_fields))
            )
        )


def _motion_phase_warnings(
    normalized_tracks: list[dict[str, Any]],
    records: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    if not records:
        return
    index = _build_motion_record_index(records)
    if not index:
        return
    eps = 1e-6
    for track_index, track in enumerate(normalized_tracks):
        if not isinstance(track, dict):
            continue
        if track.get("visible") is False:
            continue
        for seg_index, seg in enumerate(track.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            # 只跳过不可见/备用池片段；静音或 volume=0 的 V2 B-roll 仍须检查
            if seg.get("visible") is False:
                continue
            role_val = seg.get("role")
            if isinstance(role_val, str):
                role_key = role_val.strip().lower().replace(" ", "_")
                if role_key in _BACKUP_ROLE_KEYS:
                    continue
            record = _lookup_motion_record(index, seg.get("abs_path"))
            if record is None:
                continue
            vsegs = record.get("virtual_segments")
            if not isinstance(vsegs, list) or not vsegs:
                continue
            start_us = seg.get("source_start_us")
            dur_us = seg.get("source_duration_us")
            if (
                isinstance(start_us, bool)
                or isinstance(dur_us, bool)
                or not isinstance(start_us, int)
                or not isinstance(dur_us, int)
                or start_us < 0
                or dur_us <= 0
            ):
                continue
            seg_start = start_us / 1_000_000.0
            seg_end = (start_us + dur_us) / 1_000_000.0

            parsed: list[
                tuple[str, float, float, Optional[float], Optional[float], bool]
            ] = []
            for item in vsegs:
                if not isinstance(item, dict):
                    continue
                ps = _finite_number(item.get("start_sec"))
                pe = _finite_number(item.get("end_sec"))
                if ps is None or pe is None or pe <= ps:
                    continue
                phase = str(item.get("phase_type") or "")
                safe_s = _finite_number(item.get("safe_start_sec"))
                safe_e = _finite_number(item.get("safe_end_sec"))
                complete = bool(item.get("is_complete_motion"))
                parsed.append((phase, ps, pe, safe_s, safe_e, complete))
            if not parsed:
                continue

            has_oscillating_phase = any(item[0] == "oscillating" for item in parsed)

            halved_complete: list[
                tuple[str, float, float, Optional[float], Optional[float]]
            ] = []
            fits_pure = False
            for phase, ps, pe, safe_s, safe_e, complete in parsed:
                if phase in _NON_PURE_PHASE_TYPES:
                    continue
                lo = safe_s if safe_s is not None else ps
                hi = safe_e if safe_e is not None else pe
                overlap = min(seg_end, pe) - max(seg_start, ps)
                if overlap <= eps:
                    continue
                covers_safe = seg_start <= lo + eps and seg_end >= hi - eps
                if complete and not covers_safe:
                    halved_complete.append((phase, ps, pe, safe_s, safe_e))
                    continue
                if seg_start >= lo - eps and seg_end <= hi + eps:
                    fits_pure = True
                    break
            if fits_pure and not halved_complete:
                continue

            non_pure_overlaps: list[tuple[str, float, float]] = []
            pure_overlaps: list[tuple[str, float, float]] = []
            for phase, ps, pe, _safe_s, _safe_e, _complete in parsed:
                overlap = min(seg_end, pe) - max(seg_start, ps)
                if overlap <= eps:
                    continue
                if phase in _NON_PURE_PHASE_TYPES:
                    non_pure_overlaps.append((phase, ps, pe))
                else:
                    pure_overlaps.append((phase, ps, pe))

            reasons: list[str] = []
            if non_pure_overlaps:
                phase_text = "、".join(
                    "{}({:.2f}–{:.2f}s)".format(phase, ps, pe)
                    for phase, ps, pe in non_pure_overlaps
                )
                reasons.append("吃进 {} 拐点".format(phase_text))
            if len(pure_overlaps) > 1:
                reasons.append("跨越多段纯相位子段（{} 段）".format(len(pure_overlaps)))
            if halved_complete:
                halved_text = "、".join(
                    "{}(完整稳段 {:.2f}–{:.2f}s)".format(
                        phase,
                        safe_s if safe_s is not None else ps,
                        safe_e if safe_e is not None else pe,
                    )
                    for phase, ps, pe, safe_s, safe_e in halved_complete
                )
                reasons.append("腰斩完整运镜 {}".format(halved_text))
            if has_oscillating_phase and "避免选用往返抽动区间" not in "，".join(
                reasons
            ):
                reasons.append("避免选用往返抽动区间（oscillating 抽动相位）")
            if not reasons:
                reasons.append("未完整落在某个纯相位稳段安全区间内")

            pure_candidates = [
                item for item in parsed if item[0] not in _NON_PURE_PHASE_TYPES
            ]
            best: Optional[
                tuple[str, float, float, Optional[float], Optional[float], bool]
            ] = None
            if pure_candidates:
                def _rank(
                    item: tuple[
                        str, float, float, Optional[float], Optional[float], bool
                    ]
                ) -> tuple[float, float]:
                    _phase, ps, pe, _ss, _se, _complete = item
                    overlap = min(seg_end, pe) - max(seg_start, ps)
                    center_distance = abs(
                        (ps + pe) / 2.0 - (seg_start + seg_end) / 2.0
                    )
                    return (overlap, -center_distance)

                best = max(pure_candidates, key=_rank)

            safe_hint = "建议重新裁剪到单个纯相位稳段内"
            if best is not None:
                _phase, ps, pe, safe_s, safe_e, _complete = best
                if safe_s is not None and safe_e is not None:
                    safe_hint = "推荐改取 [{:.2f}, {:.2f}]s".format(safe_s, safe_e)
                else:
                    safe_hint = "该纯相位稳段约 [{:.2f}, {:.2f}]s".format(ps, pe)

            seg_name = seg.get("name")
            if not isinstance(seg_name, str) or not seg_name.strip():
                raw_abs = seg.get("abs_path")
                seg_name = (
                    Path(str(raw_abs)).name if raw_abs else "片段#{}".format(seg_index)
                )
            warnings.append(
                "纯相位越界提示：片段「{}」（第 {} 条轨第 {} 段，源 {:.2f}–{:.2f}s）{}；{}。".format(
                    seg_name,
                    track_index,
                    seg_index,
                    seg_start,
                    seg_end,
                    "，".join(reasons),
                    safe_hint,
                )
            )


_DEVICE_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z_-]*?)(?=\d)")
_BURST_MAX_INTERVAL_SEC = 120.0


def _report_ref_given(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _has_visible_video_segment(normalized_tracks: list[dict[str, Any]]) -> bool:
    for track in normalized_tracks:
        if not isinstance(track, dict) or track.get("visible") is False:
            continue
        for seg in track.get("segments") or []:
            if isinstance(seg, dict) and seg.get("visible") is not False:
                return True
    return False


def _missing_motion_report_warning(
    plan_doc: Any,
    motion_report: Any,
    normalized_tracks: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    plan_ref = plan_doc.get("motion_report") if isinstance(plan_doc, dict) else None
    if _report_ref_given(motion_report) or _report_ref_given(plan_ref):
        return
    if not _has_visible_video_segment(normalized_tracks):
        return
    warnings.append(
        "运镜与背光检查未激活：当前计划包含可见视频片段，但未传入 --motion-report，"
        "且计划中也未关联 motion_report 路径；请先运行 `python scripts/brain/motion.py "
        "scan-dir <素材目录>` 生成报告，并在 validate/build 时传入 --motion-report "
        "<报告.json>，以激活运镜相位越界与背光黑主体检查。"
    )


def _extract_device_prefix(raw_path: Any) -> Optional[str]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    name = Path(raw_path.strip().replace("\\", "/")).name
    stem = Path(name).stem
    match = _DEVICE_PREFIX_RE.match(stem)
    if not match:
        return None
    prefix = match.group(1).strip().lower()
    return prefix or None


def _parse_creation_time(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = _finite_number(value)
        return number
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        try:
            return dt.timestamp()
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _orbit_direction_from_token(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    lowered = raw.lower()
    token = lowered.replace("-", "_").replace(" ", "_")
    if "orbit" not in token and "环绕" not in raw:
        return None
    left_markers = (
        "left",
        "ccw",
        "counterclockwise",
        "counter_clockwise",
        "anticlockwise",
        "anti_clockwise",
        "逆时针",
        "左",
    )
    right_markers = (
        "right",
        "cw",
        "clockwise",
        "顺时针",
        "右",
    )
    if any(marker in token for marker in left_markers):
        return "left"
    if any(marker in token for marker in right_markers):
        return "right"
    return "unspecified"


def _record_overlapping_phase(
    record: Optional[dict[str, Any]], seg: dict[str, Any]
) -> Optional[str]:
    if not isinstance(record, dict):
        return None
    vsegs = record.get("virtual_segments")
    if not isinstance(vsegs, list):
        return None
    start_us = seg.get("source_start_us")
    dur_us = seg.get("source_duration_us")
    if (
        isinstance(start_us, bool)
        or isinstance(dur_us, bool)
        or not isinstance(start_us, int)
        or not isinstance(dur_us, int)
        or start_us < 0
        or dur_us <= 0
    ):
        return None
    seg_start = start_us / 1_000_000.0
    seg_end = (start_us + dur_us) / 1_000_000.0
    best_phase: Optional[str] = None
    best_overlap = 0.0
    for item in vsegs:
        if not isinstance(item, dict):
            continue
        ps = _finite_number(item.get("start_sec"))
        pe = _finite_number(item.get("end_sec"))
        if ps is None or pe is None or pe <= ps:
            continue
        overlap = min(seg_end, pe) - max(seg_start, ps)
        if overlap > best_overlap:
            best_overlap = overlap
            phase_raw = item.get("phase_type")
            if isinstance(phase_raw, str) and phase_raw.strip():
                best_phase = phase_raw.strip()
    return best_phase


def _segment_display_name(seg: dict[str, Any], seg_index: int) -> str:
    name = seg.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    raw_abs = seg.get("abs_path")
    if isinstance(raw_abs, str) and raw_abs.strip():
        return Path(raw_abs).name
    return "片段#{}".format(seg_index)


def _segment_stack_metadata(
    seg: dict[str, Any],
    seg_index: int,
    record_index: dict[str, dict[str, Any]],
    media_info: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    abs_path = seg.get("abs_path")
    record = (
        _lookup_motion_record(record_index, abs_path) if record_index else None
    )
    creation_time_raw = seg.get("creation_time")
    if creation_time_raw is None and isinstance(record, dict):
        creation_time_raw = record.get("creation_time")
    if creation_time_raw is None and isinstance(media_info, dict):
        meta = media_info.get(str(abs_path)) if abs_path is not None else None
        if isinstance(meta, dict):
            creation_time_raw = meta.get("creation_time")
    phase_raw = seg.get("phase_type")
    if not isinstance(phase_raw, str) or not phase_raw.strip():
        phase_raw = None
        if isinstance(record, dict):
            rec_phase = record.get("phase_type")
            if isinstance(rec_phase, str) and rec_phase.strip():
                phase_raw = rec_phase.strip()
            else:
                phase_raw = _record_overlapping_phase(record, seg)
    motion_raw = seg.get("motion")
    if not isinstance(motion_raw, str) or not motion_raw.strip():
        motion_raw = None
        if isinstance(record, dict):
            for key in ("motion", "motion_type", "motion_direction"):
                candidate = record.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    motion_raw = candidate.strip()
                    break
    orbit_direction = _orbit_direction_from_token(phase_raw)
    if orbit_direction is None:
        orbit_direction = _orbit_direction_from_token(motion_raw)
    return {
        "seg_index": seg_index,
        "name": _segment_display_name(seg, seg_index),
        "prefix": _extract_device_prefix(abs_path),
        "creation_time": _parse_creation_time(creation_time_raw),
        "orbit_direction": orbit_direction,
        "target_start_us": seg.get("target_start_us"),
    }


def _emit_burst_stack_warning(
    track_label: str,
    run: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    names = "」「".join(item["name"] for item in run)
    warnings.append(
        "同机位连拍堆叠提示：{}的相邻可见片段「{}」疑似同设备短时连拍重拍"
        "（相同文件名前缀 {}，creation_time 间隔均 < 120s），"
        "建议去重并丰富景别与拍摄时段覆盖。".format(
            track_label, names, run[0]["prefix"]
        )
    )


def _emit_orbit_stack_warning(
    track_label: str,
    run: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    names = "」「".join(item["name"] for item in run)
    direction = run[0]["orbit_direction"]
    direction_text = {
        "left": "（同向：逆时针/左环绕）",
        "right": "（同向：顺时针/右环绕）",
    }.get(direction, "")
    warnings.append(
        "同向环绕堆叠提示：{}的相邻可见片段「{}」均为同向 orbit 环绕运镜{}，"
        "建议去重并丰富景别与拍摄时段覆盖。".format(
            track_label, names, direction_text
        )
    )


def _adjacent_stack_warnings(
    normalized_tracks: list[dict[str, Any]],
    records: list[dict[str, Any]],
    media_info: dict[str, dict[str, Any]],
    warnings: list[str],
) -> None:
    record_index = _build_motion_record_index(records) if records else {}
    for track_index, track in enumerate(normalized_tracks):
        if not isinstance(track, dict) or track.get("visible") is False:
            continue
        track_label = "第 {} 条视频轨（{}）".format(
            track_index, track.get("name", "")
        )
        entries: list[tuple[int, dict[str, Any]]] = []
        for seg_index, seg in enumerate(track.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            if seg.get("visible") is False:
                continue
            role_val = seg.get("role")
            if isinstance(role_val, str):
                role_key = role_val.strip().lower().replace(" ", "_")
                if role_key in _BACKUP_ROLE_KEYS:
                    continue
            if not isinstance(seg.get("target_start_us"), int) or isinstance(
                seg.get("target_start_us"), bool
            ):
                continue
            entries.append((seg_index, seg))
        entries.sort(key=lambda item: (item[1]["target_start_us"], item[0]))
        metas = [
            _segment_stack_metadata(seg, seg_index, record_index, media_info)
            for seg_index, seg in entries
        ]

        burst_run: list[dict[str, Any]] = []
        for meta in metas:
            if not burst_run:
                burst_run = [meta]
                continue
            prev = burst_run[-1]
            chained = (
                prev["prefix"] is not None
                and meta["prefix"] is not None
                and prev["prefix"] == meta["prefix"]
                and prev["creation_time"] is not None
                and meta["creation_time"] is not None
                and abs(meta["creation_time"] - prev["creation_time"])
                < _BURST_MAX_INTERVAL_SEC
            )
            if chained:
                burst_run.append(meta)
            else:
                if len(burst_run) >= 2:
                    _emit_burst_stack_warning(track_label, burst_run, warnings)
                burst_run = [meta]
        if len(burst_run) >= 2:
            _emit_burst_stack_warning(track_label, burst_run, warnings)

        orbit_run: list[dict[str, Any]] = []
        for meta in metas:
            if not orbit_run:
                orbit_run = [meta]
                continue
            prev = orbit_run[-1]
            chained = (
                prev["orbit_direction"] is not None
                and meta["orbit_direction"] is not None
                and prev["orbit_direction"] == meta["orbit_direction"]
            )
            if chained:
                orbit_run.append(meta)
            else:
                if len(orbit_run) >= 2:
                    _emit_orbit_stack_warning(track_label, orbit_run, warnings)
                orbit_run = [meta]
        if len(orbit_run) >= 2:
            _emit_orbit_stack_warning(track_label, orbit_run, warnings)


def _loudness_scope_warnings(
    normalized_tracks: list[dict[str, Any]],
    media_info: dict[str, dict[str, Any]],
    loudness_doc: Any,
    warnings: list[str],
) -> None:
    if loudness_doc is None:
        return
    if isinstance(loudness_doc, list):
        docs = [item for item in loudness_doc if isinstance(item, dict)]
    elif isinstance(loudness_doc, dict):
        docs = [loudness_doc]
    else:
        return
    if not docs:
        return

    has_trimmed_aroll = False
    if normalized_tracks:
        main_track = normalized_tracks[0]
        if isinstance(main_track, dict):
            for seg in main_track.get("segments") or []:
                if not isinstance(seg, dict):
                    continue
                if seg.get("mute") is True or seg.get("visible") is False:
                    continue
                volume_val = _finite_number(seg.get("volume", 1.0))
                if volume_val is not None and volume_val <= 0.0:
                    continue
                start_us = seg.get("source_start_us")
                dur_us = seg.get("source_duration_us")
                if not isinstance(start_us, int) or not isinstance(dur_us, int):
                    continue
                if start_us > 0:
                    has_trimmed_aroll = True
                    break
                abs_path = seg.get("abs_path")
                meta = media_info.get(str(abs_path)) if isinstance(media_info, dict) else None
                if isinstance(meta, dict):
                    media_dur = meta.get("duration_us")
                    if isinstance(media_dur, int) and media_dur > 0 and dur_us < media_dur:
                        has_trimmed_aroll = True
                        break
    if not has_trimmed_aroll:
        return

    bad_scopes: list[Any] = []
    for doc in docs:
        scope = doc.get("measurement_scope")
        if scope in ("segment", "plan_segments"):
            continue
        segments = doc.get("segments")
        if isinstance(segments, list) and segments:
            seg_scopes = [
                item.get("measurement_scope")
                for item in segments
                if isinstance(item, dict)
            ]
            if seg_scopes and all(
                item in ("segment", "plan_segments") for item in seg_scopes
            ):
                continue
        bad_scopes.append(scope)
    if bad_scopes:
        warnings.append(
            "整片响度防呆提示：关联 loudness 报告仍是整片测量"
            "（measurement_scope={!r}），但计划含已裁剪的未静音主轨 A-roll 片段；"
            "请改为按截取区间分段测算（loudness.py --plan <edit_plan.json>）。".format(
                bad_scopes[0]
            )
        )


def _merge_time_ranges(
    ranges: list[tuple[float, float]], *, gap: float = 0.0
) -> list[tuple[float, float]]:
    ordered = sorted(
        (float(start), float(end))
        for start, end in ranges
        if float(end) > float(start)
    )
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + gap:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _subtract_time_ranges(
    base_ranges: list[tuple[float, float]],
    cut_ranges: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for start, end in base_ranges:
        cursor = start
        for cut_start, cut_end in cut_ranges:
            if cut_end <= cursor:
                continue
            if cut_start >= end:
                break
            if cut_start > cursor:
                result.append((cursor, min(cut_start, end)))
            cursor = max(cursor, cut_end)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


def _aroll_broll_rhythm_warnings(
    normalized_tracks: list[dict[str, Any]],
    normalized_export_range: Optional[dict[str, Any]],
    media_info: dict[str, dict[str, Any]],
    warnings: list[str],
) -> None:
    """采访区 A-roll/B-roll 节奏质检（非阻塞，仅追加 warnings）。"""
    if not isinstance(normalized_tracks, list) or not normalized_tracks:
        return

    export_bounds: Optional[tuple[float, float]] = None
    if isinstance(normalized_export_range, dict):
        er_start = _finite_number(normalized_export_range.get("start_us"))
        er_dur = _finite_number(normalized_export_range.get("duration_us"))
        if er_start is not None and er_start >= 0 and er_dur is not None and er_dur > 0:
            export_bounds = (
                er_start / 1_000_000.0,
                (er_start + er_dur) / 1_000_000.0,
            )

    def _clip(start: float, end: float) -> Optional[tuple[float, float]]:
        if export_bounds is not None:
            start = max(start, export_bounds[0])
            end = min(end, export_bounds[1])
        if end - start <= 1e-9:
            return None
        return (start, end)

    def _track_excluded(track: Any) -> bool:
        if not isinstance(track, dict) or track.get("visible") is False:
            return True
        if _is_backup_role(track.get("role")):
            return True
        track_name = track.get("name")
        if isinstance(track_name, str) and track_name.strip().lower() == "backup_pool":
            return True
        return False

    def _segment_usable(track: Any, seg: Any) -> bool:
        if _track_excluded(track):
            return False
        if not isinstance(seg, dict) or seg.get("visible") is False:
            return False
        if _is_backup_role(seg.get("role")):
            return False
        return True

    def _segment_range(seg: dict[str, Any]) -> Optional[tuple[float, float]]:
        start_us = seg.get("target_start_us")
        dur_us = seg.get("target_duration_us")
        if (
            isinstance(start_us, bool)
            or isinstance(dur_us, bool)
            or not isinstance(start_us, int)
            or not isinstance(dur_us, int)
            or start_us < 0
            or dur_us <= 0
        ):
            return None
        start = start_us / 1_000_000.0
        return _clip(start, start + dur_us / 1_000_000.0)

    aroll_segments: list[tuple[float, float]] = []
    main_track = normalized_tracks[0]
    if not _track_excluded(main_track):
        for seg in main_track.get("segments") or []:
            if not _segment_usable(main_track, seg):
                continue
            if seg.get("mute") is True:
                continue
            volume_val = _finite_number(seg.get("volume", 1.0))
            if volume_val is not None and volume_val <= 0.0:
                continue
            abs_path = seg.get("abs_path")
            if isinstance(media_info, dict) and abs_path is not None:
                meta = media_info.get(str(abs_path))
                if isinstance(meta, dict) and meta.get("has_audio") is False:
                    continue
            clipped = _segment_range(seg)
            if clipped is not None:
                aroll_segments.append(clipped)

    broll_ranges: list[tuple[float, float]] = []
    for track in normalized_tracks[1:]:
        if _track_excluded(track):
            continue
        for seg in track.get("segments") or []:
            if not _segment_usable(track, seg):
                continue
            clipped = _segment_range(seg)
            if clipped is not None:
                broll_ranges.append(clipped)

    if not aroll_segments:
        return

    aroll_merged = _merge_time_ranges(aroll_segments, gap=_AROLL_MERGE_GAP_SEC)
    broll_merged = _merge_time_ranges(broll_ranges)
    uncovered = _subtract_time_ranges(aroll_merged, broll_merged)

    # 告警 1a：采访区超长纯露脸空窗
    for start, end in uncovered:
        duration = end - start
        if duration > AROLL_MAX_UNCOVERED_SEC:
            warnings.append(
                "采访区纯露脸空窗提示：成片 {:.2f}s–{:.2f}s（{:.2f}s）连续无 V2 B-roll "
                "遮挡，超过 {}s，建议补插关联 B-roll 画面保持视觉节奏。".format(
                    start, end, duration, AROLL_MAX_UNCOVERED_SEC
                )
            )

    # 告警 1b：整体 B-roll 覆盖偏低
    total_aroll = sum(end - start for start, end in aroll_merged)
    uncovered_total = sum(end - start for start, end in uncovered)
    if total_aroll > 0 and total_aroll >= AROLL_LOW_COVERAGE_MIN_TOTAL_SEC:
        covered_total = max(0.0, total_aroll - uncovered_total)
        coverage = covered_total / total_aroll
        if coverage < AROLL_LOW_COVERAGE_RATIO:
            warnings.append(
                "采访区 B-roll 覆盖率偏低提示：正片总有声 A-roll 时长 {:.2f}s，"
                "V2+ B-roll 覆盖 {:.2f}s，覆盖率仅 {:.1f}%（低于 {:.0f}%），"
                "建议在长段纯露脸采访中补插关联 B-roll 画面保持视觉节奏。".format(
                    total_aroll,
                    covered_total,
                    coverage * 100.0,
                    AROLL_LOW_COVERAGE_RATIO * 100.0,
                )
            )

    # 告警 2：A-roll 极短闪脸
    for seg_start, seg_end in aroll_segments:
        parts = _subtract_time_ranges([(seg_start, seg_end)], broll_merged)
        for u_start, u_end in parts:
            duration = u_end - u_start
            if not (
                AROLL_FLASH_FACE_MIN_SEC < duration < AROLL_FLASH_FACE_MAX_SEC
            ):
                continue
            prev_broll_end = any(
                abs(u_start - b_end) <= _AROLL_EDGE_TOLERANCE_SEC
                for _b_start, b_end in broll_merged
            )
            next_broll_start = any(
                abs(u_end - b_start) <= _AROLL_EDGE_TOLERANCE_SEC
                for b_start, _b_end in broll_merged
            )
            sandwiched = prev_broll_end and next_broll_start
            head_cut = (
                abs(u_start - seg_start) <= _AROLL_EDGE_TOLERANCE_SEC
                and next_broll_start
                and u_end < seg_end - _AROLL_EDGE_TOLERANCE_SEC
            )
            if sandwiched or head_cut:
                warnings.append(
                    "A-roll 极短闪脸提示：成片 {:.2f}s–{:.2f}s（{:.2f}s）纯露脸过短"
                    "即被 B-roll 切走，建议将后段 B-roll 向前推合覆盖，"
                    "或拉宽露脸至 >= 3.5s 完整建立。".format(
                        u_start, u_end, duration
                    )
                )


def _iter_asr_refs(ref: Any) -> list[Any]:
    """把单路径、路径列表或逗号分隔字符串展开为待加载项列表。"""
    if ref is None:
        return []
    if isinstance(ref, str):
        text = ref.strip()
        if not text:
            return []
        if "," in text:
            return [part.strip() for part in text.split(",") if part.strip()]
        return [text]
    if isinstance(ref, os.PathLike):
        return [ref]
    if isinstance(ref, (list, tuple)):
        items: list[Any] = []
        for item in ref:
            if isinstance(item, str):
                text = item.strip()
                if not text:
                    continue
                if "," in text:
                    items.extend(part.strip() for part in text.split(",") if part.strip())
                else:
                    items.append(text)
            else:
                items.append(item)
        return items
    return [ref]


def _resolve_asr_report_documents(
    plan_doc: Any,
    *,
    base_dir: Path,
    asr_report: Any,
    warnings: list[str],
) -> list[dict[str, Any]]:
    """解析显式传入或计划顶层声明的 ASR 报告，返回报告文档列表（非阻塞）。"""
    ref = asr_report
    if ref is None and isinstance(plan_doc, dict):
        if plan_doc.get("asr_report") is not None:
            ref = plan_doc.get("asr_report")
        elif plan_doc.get("asr_reports") is not None:
            ref = plan_doc.get("asr_reports")
    docs: list[dict[str, Any]] = []
    for item in _iter_asr_refs(ref):
        loaded = _load_report_document(
            item,
            base_dir=base_dir,
            label="关联 ASR 报告",
            warnings=warnings,
        )
        if isinstance(loaded, dict):
            docs.append(loaded)
        elif isinstance(loaded, list):
            for sub in loaded:
                if isinstance(sub, dict):
                    docs.append(sub)
    return docs


def _parse_asr_word_entry(raw: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    start = _finite_number(raw.get("start_sec"))
    if start is None:
        start = _finite_number(raw.get("start"))
    end = _finite_number(raw.get("end_sec"))
    if end is None:
        end = _finite_number(raw.get("end"))
    if start is None or end is None or end <= start:
        return None
    word = raw.get("word")
    if not isinstance(word, str):
        word = str(word) if word is not None else ""
    return {"word": word, "start_sec": start, "end_sec": end}


def _extract_asr_words(report: dict[str, Any]) -> list[dict[str, Any]]:
    """展平 segments[].words 与顶层 words，按时间去重排序。"""
    words: list[dict[str, Any]] = []
    segments = report.get("segments")
    if isinstance(segments, list):
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            raw_words = seg.get("words")
            if isinstance(raw_words, list):
                for raw_word in raw_words:
                    parsed = _parse_asr_word_entry(raw_word)
                    if parsed is not None:
                        words.append(parsed)
    top_words = report.get("words")
    if isinstance(top_words, list):
        for raw_word in top_words:
            parsed = _parse_asr_word_entry(raw_word)
            if parsed is not None:
                words.append(parsed)
    seen: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []
    for item in sorted(words, key=lambda w: (w["start_sec"], w["end_sec"])):
        key = (
            item["word"],
            round(item["start_sec"], 4),
            round(item["end_sec"], 4),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _asr_report_keys(report: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for field in (
        "path",
        "media_path",
        "source_path",
        "source",
        "audio_path",
        "video_path",
        "file",
        "input",
        "audio",
        "name",
    ):
        raw = report.get(field)
        if isinstance(raw, str) and raw.strip():
            keys.update(_path_match_keys(raw))
    return keys


def _is_backup_role(role_val: Any) -> bool:
    if isinstance(role_val, str):
        return role_val.strip().lower().replace(" ", "_") in _BACKUP_ROLE_KEYS
    return False


def _asr_cut_warnings(
    normalized_tracks: list[dict[str, Any]],
    asr_docs: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    if not asr_docs:
        return
    parsed_docs: list[dict[str, Any]] = []
    for doc in asr_docs:
        if not isinstance(doc, dict):
            continue
        parsed_docs.append(
            {"words": _extract_asr_words(doc), "keys": _asr_report_keys(doc)}
        )
    if not parsed_docs:
        return
    for track_index, track in enumerate(normalized_tracks):
        if not isinstance(track, dict) or track.get("visible") is False:
            continue
        for seg_index, seg in enumerate(track.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            if seg.get("visible") is False:
                continue
            if _is_backup_role(seg.get("role")):
                continue
            if seg.get("mute") is True:
                continue
            volume_val = _finite_number(seg.get("volume", 1.0))
            if volume_val is not None and volume_val <= 0.0:
                continue
            start_us = seg.get("source_start_us")
            dur_us = seg.get("source_duration_us")
            if (
                isinstance(start_us, bool)
                or isinstance(dur_us, bool)
                or not isinstance(start_us, int)
                or not isinstance(dur_us, int)
                or start_us < 0
                or dur_us <= 0
            ):
                continue
            seg_start = start_us / 1_000_000.0
            seg_end = (start_us + dur_us) / 1_000_000.0
            seg_keys = set(_path_match_keys(seg.get("abs_path")))
            matched_docs: list[dict[str, Any]] = []
            if seg_keys:
                for info in parsed_docs:
                    if info["keys"] and (seg_keys & info["keys"]):
                        matched_docs.append(info)
            if not matched_docs:
                for info in parsed_docs:
                    if not info["keys"]:
                        matched_docs.append(info)
            if not matched_docs:
                continue
            seg_name = _segment_display_name(seg, seg_index)
            seen_cuts: set[tuple[Any, ...]] = set()
            for info in matched_docs:
                for word in info["words"]:
                    w_start = word["start_sec"]
                    w_end = word["end_sec"]
                    for cut_label, cut in (("入点", seg_start), ("出点", seg_end)):
                        if w_start + EPS < cut < w_end - EPS:
                            key = (
                                cut_label,
                                round(w_start, 3),
                                round(w_end, 3),
                                word["word"],
                            )
                            if key in seen_cuts:
                                continue
                            seen_cuts.add(key)
                            warnings.append(
                                "ASR 吃字提示：片段「{}」（第 {} 条视频轨第 {} 段）"
                                "源{} {:.3f}s 切在词「{}」（{:.3f}–{:.3f}s）内部，"
                                "可能吃字；建议执行 `python scripts/plain_draft/cli.py "
                                "snap <原计划> --out <新计划> --asr-report <报告>` "
                                "自动修边防吃字。".format(
                                    seg_name,
                                    track_index,
                                    seg_index,
                                    cut_label,
                                    cut,
                                    word["word"],
                                    w_start,
                                    w_end,
                                )
                            )


def _count_video_files_in_dir(directory: Any) -> int:
    if not isinstance(directory, (str, os.PathLike)):
        return 0
    text = str(directory).strip()
    if not text:
        return 0
    try:
        root = Path(text)
        if not root.is_dir():
            return 0
        count = 0
        for entry in root.rglob("*"):
            try:
                if entry.is_file() and entry.suffix.lower() in _VIDEO_EXTENSIONS:
                    count += 1
            except OSError:
                continue
        return count
    except OSError:
        return 0


def _motion_coverage_warnings(
    normalized_tracks: list[dict[str, Any]],
    motion_doc: Any,
    motion_records: list[dict[str, Any]],
    warnings: list[str],
    *,
    base_dir: Path,
) -> None:
    if not motion_records:
        return
    valid_records = [
        record
        for record in motion_records
        if isinstance(record, dict) and not record.get("error")
    ]
    index = _build_motion_record_index(valid_records)

    plan_media: list[str] = []
    seen_keys: set[str] = set()
    for track in normalized_tracks:
        if not isinstance(track, dict) or track.get("visible") is False:
            continue
        for seg in track.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            if seg.get("visible") is False:
                continue
            if _is_backup_role(seg.get("role")):
                continue
            raw_abs = seg.get("abs_path")
            keys = _path_match_keys(raw_abs)
            if not keys:
                continue
            canonical = keys[0]
            if canonical in seen_keys:
                continue
            seen_keys.add(canonical)
            plan_media.append(raw_abs)

    if plan_media:
        matched_plan = sum(
            1 for raw_abs in plan_media if _lookup_motion_record(index, raw_abs) is not None
        )
        plan_coverage = matched_plan / len(plan_media)
        if plan_coverage < COVERAGE_THRESHOLD:
            warnings.append(
                "Motion 扫描覆盖率提示：计划可见正片引用的 {} 个素材中仅 {} 个在 "
                "motion 报告中命中，覆盖率 {:.1f}% < {:.0f}%；请勿跳过全量 "
                "`python scripts/brain/motion.py scan-dir <素材目录>` 扫描。".format(
                    len(plan_media),
                    matched_plan,
                    plan_coverage * 100.0,
                    COVERAGE_THRESHOLD * 100.0,
                )
            )

    pool_total: Optional[int] = None
    directory: Any = None
    if isinstance(motion_doc, dict):
        pool_total = _positive_int_from_media(motion_doc.get("pool_total"))
        if pool_total is None:
            pool_total = _positive_int_from_media(motion_doc.get("total_videos"))
        directory = motion_doc.get("directory")
    if pool_total is None and isinstance(directory, (str, os.PathLike)):
        dir_text = str(directory).strip()
        if dir_text:
            dir_path = Path(dir_text)
            if not dir_path.is_absolute():
                dir_path = base_dir / dir_path
            dir_video_count = _count_video_files_in_dir(dir_path)
            if dir_video_count > 0:
                pool_total = dir_video_count
    if pool_total is not None and pool_total > 0:
        pool_coverage = len(motion_records) / pool_total
        if pool_coverage < COVERAGE_THRESHOLD:
            warnings.append(
                "Motion 扫描覆盖率提示：motion 报告仅扫描 {} 个素材 / 素材池共 {} 个，"
                "覆盖率 {:.1f}% < {:.0f}%；请勿跳过全量 "
                "`python scripts/brain/motion.py scan-dir <素材目录>` 扫描。".format(
                    len(motion_records),
                    pool_total,
                    pool_coverage * 100.0,
                    COVERAGE_THRESHOLD * 100.0,
                )
            )


def resolve_report_documents(
    plan_doc: Any,
    *,
    base_dir: Any = None,
    motion_report: Any = None,
    loudness_report: Any = None,
) -> tuple[Any, Any, list[str]]:
    """解析显式传入或计划顶层声明的 motion/loudness 报告，返回 (motion, loudness, warnings)。"""
    effective_base = Path(base_dir) if base_dir is not None else Path.cwd()
    warnings: list[str] = []
    motion_ref = motion_report
    loudness_ref = loudness_report
    if isinstance(plan_doc, dict):
        if motion_ref is None:
            motion_ref = plan_doc.get("motion_report")
        if loudness_ref is None:
            loudness_ref = plan_doc.get("loudness_report")
    motion_doc = _load_report_document(
        motion_ref,
        base_dir=effective_base,
        label="关联 motion 报告",
        warnings=warnings,
    )
    loudness_doc = _load_report_document(
        loudness_ref,
        base_dir=effective_base,
        label="关联 loudness 报告",
        warnings=warnings,
    )
    return motion_doc, loudness_doc, warnings


def extract_motion_records(report_doc: Any) -> list[dict[str, Any]]:
    """公开的 motion 报告记录提取入口（供 cli 复用）。"""
    return _extract_motion_records(report_doc)


def find_motion_record(
    records: list[dict[str, Any]], raw_path: Any
) -> Optional[dict[str, Any]]:
    """按素材路径匹配 motion 报告记录（支持绝对路径与 basename 回退）。"""
    return _lookup_motion_record(_build_motion_record_index(records), raw_path)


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
    motion_report: Any = None,
    loudness_report: Any = None,
    asr_report: Any = None,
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

    motion_doc, loudness_doc, report_warnings = resolve_report_documents(
        plan_doc,
        base_dir=effective_base,
        motion_report=motion_report,
        loudness_report=loudness_report,
    )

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

                analysis_fields = _normalize_analysis_fields(
                    seg_raw, seg_label, warnings
                )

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

                normalized_segment: dict[str, Any] = {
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
                seg_name_raw = seg_raw.get("name")
                if isinstance(seg_name_raw, str) and seg_name_raw.strip():
                    normalized_segment["name"] = seg_name_raw
                bucket_raw = seg_raw.get("bucket")
                if isinstance(bucket_raw, str) and bucket_raw.strip():
                    normalized_segment["bucket"] = bucket_raw
                normalized_segment.update(analysis_fields)
                normalized_segments.append(normalized_segment)

            # i) 同轨零重叠
            _check_overlap(
                track_timed,
                "第 {} 条视频轨（{}）".format(track_index, track_label),
                errors,
            )

            normalized_track: dict[str, Any] = {
                "name": track_name,
                "is_overlay": is_overlay,
                "visible": track_visible,
                "segments": normalized_segments,
            }
            track_role_raw = track_raw.get("role")
            if isinstance(track_role_raw, str) and track_role_raw.strip():
                normalized_track["role"] = track_role_raw
            normalized_tracks.append(normalized_track)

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

        if "visible" in sub_raw:
            sub_visible_raw = sub_raw["visible"]
            if not isinstance(sub_visible_raw, bool):
                errors.append(
                    "{} 的 visible 必须是布尔值（bool）".format(sub_label)
                )
                norm_sub_visible = True
            else:
                norm_sub_visible = sub_visible_raw
        else:
            norm_sub_visible = True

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
                "visible": norm_sub_visible,
            }
        )

    _check_overlap(subtitle_timed, "字幕轨（subtitles）", errors)

    # 顶层字幕整体显隐（可选 bool，默认 True）
    if "subtitles_visible" in plan_doc:
        subtitles_visible_raw = plan_doc["subtitles_visible"]
        if not isinstance(subtitles_visible_raw, bool):
            errors.append("subtitles_visible 必须是布尔值（bool）")
            normalized_subtitles_visible = True
        else:
            normalized_subtitles_visible = subtitles_visible_raw
    else:
        normalized_subtitles_visible = True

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

    # (e) 关联分析报告的非阻塞告警（motion 相位越界 / 旧缓存 Schema / 整片响度防呆）
    warnings.extend(report_warnings)
    motion_records = _extract_motion_records(motion_doc)
    if motion_records:
        _motion_schema_warnings(motion_records, warnings)
        _motion_phase_warnings(normalized_tracks, motion_records, warnings)
    _missing_motion_report_warning(plan_doc, motion_report, normalized_tracks, warnings)
    _adjacent_stack_warnings(normalized_tracks, motion_records, media_info, warnings)
    _loudness_scope_warnings(normalized_tracks, media_info, loudness_doc, warnings)
    _motion_coverage_warnings(
        normalized_tracks,
        motion_doc,
        motion_records,
        warnings,
        base_dir=effective_base,
    )
    asr_docs = _resolve_asr_report_documents(
        plan_doc,
        base_dir=effective_base,
        asr_report=asr_report,
        warnings=warnings,
    )
    _asr_cut_warnings(normalized_tracks, asr_docs, warnings)
    _aroll_broll_rhythm_warnings(
        normalized_tracks, normalized_export_range, media_info, warnings
    )

    # (d) 运镜/运动衔接轻告警（非阻塞，绝不改变 ok=True）
    for track_index, track in enumerate(normalized_tracks):
        track_label = "第 {} 条视频轨（{}）".format(
            track_index, track.get("name", "")
        )
        timed_visible_segments: list[tuple[int, dict[str, Any]]] = []
        for seg_index, seg in enumerate(track.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            if seg.get("visible") is False:
                continue
            if not isinstance(seg.get("target_start_us"), int):
                continue
            timed_visible_segments.append((seg_index, seg))
        timed_visible_segments.sort(
            key=lambda item: (item[1]["target_start_us"], item[0])
        )
        for pair_index in range(1, len(timed_visible_segments)):
            prev_index, prev_seg = timed_visible_segments[pair_index - 1]
            cur_index, cur_seg = timed_visible_segments[pair_index]
            prev_motion = _normalize_motion_token(prev_seg.get("motion"))
            cur_motion = _normalize_motion_token(cur_seg.get("motion"))
            prev_start_sec = round(prev_seg["target_start_us"] / 1000000.0, 3)
            cur_start_sec = round(cur_seg["target_start_us"] / 1000000.0, 3)
            if (
                prev_motion is not None
                and cur_motion is not None
                and _MOTION_DIRECTION_OPPOSITES.get(prev_motion) == cur_motion
            ):
                warnings.append(
                    "运镜衔接提示：{}的相邻可见片段（{}s 的片段 #{} 与 {}s 的片段 #{}）"
                    "运镜方向相反（{} → {}），可能造成镜头硬撞，建议调整顺序或加入过渡。".format(
                        track_label,
                        prev_start_sec,
                        prev_index,
                        cur_start_sec,
                        cur_index,
                        prev_motion,
                        cur_motion,
                    )
                )
            prev_mag = _normalize_motion_token(prev_seg.get("motion_magnitude"))
            cur_mag = _normalize_motion_token(cur_seg.get("motion_magnitude"))
            if prev_mag in _STRONG_MOTION_MAGNITUDES and (
                cur_mag == "static" or cur_motion == "static"
            ):
                warnings.append(
                    "运动衔接提示：{}的相邻可见片段（{}s 的片段 #{} 运动幅度 {} → "
                    "{}s 的片段 #{} 纯静 static），大幅运动急切纯静观感可能突兀，"
                    "建议加入过渡或调整节奏。".format(
                        track_label,
                        prev_start_sec,
                        prev_index,
                        prev_mag,
                        cur_start_sec,
                        cur_index,
                    )
                )

    normalized_plan: dict[str, Any] = {
        "schema_version": normalized_version,
        "draft_name": normalized_draft_name,
        "canvas": normalized_canvas,
        "fps": normalized_fps,
        "total_duration_us": total_end_us,
        "video_tracks": normalized_tracks,
        "subtitles": normalized_subtitles,
        "subtitles_visible": normalized_subtitles_visible,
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
    motion_report: Any = None,
    loudness_report: Any = None,
    asr_report: Any = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """校验计划；失败抛出 PlanValidationError，成功返回 (normalized_plan, media_info)。"""
    result = validate_edit_plan(
        plan,
        media_prober=media_prober,
        base_dir=base_dir,
        motion_report=motion_report,
        loudness_report=loudness_report,
        asr_report=asr_report,
    )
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
    "EPS",
    "COVERAGE_THRESHOLD",
    "ALLOWED_SEGMENT_KEYS",
    "ALLOWED_SUBTITLE_KEYS",
    "ALLOWED_EXPORT_RANGE_KEYS",
    "PlanValidationError",
    "ValidationResult",
    "db_to_linear_volume",
    "linear_volume_to_db",
    "compute_landscape_fill_scale",
    "load_edit_plan",
    "resolve_report_documents",
    "extract_motion_records",
    "find_motion_record",
    "validate_edit_plan",
    "validate_or_raise",
]
