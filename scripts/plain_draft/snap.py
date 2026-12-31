#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""明文草稿智能修边器（100% Python 标准库，离线可测）。

三大能力：
- A 采访刀口防吃字（--asr-report）：入点切词向左扩至静音谷底，出点切词一律向外
  （向右）扩至尾词后谷底，联动重排 V1 正片、同步字幕/V2/export_range 与右侧备选；
- B 画面避抽动与纯相位修边（--motion-report）：跳过 ASR 已对齐的人声 A-roll，
  把踩入 oscillating/transition 的片段吸附或平移到纯相位稳段；全片无稳段时
  绝不删换，只高亮 unfixable_oscillating 请人工换镜；
- C 右侧备选池动态灌装（--fill-backup）：按设备前缀分组、creation_time 分桶、
  连拍重拍去重，按正片时长动态定额并均匀轮取，截取 3-5s 纯稳段排到右侧。

红线：纯标准库；绝不覆盖原初稿（snap_and_write_plan 强制新路径）。
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    from .guards import PlainDraftError, write_json
    from .plan import extract_motion_records, find_motion_record, load_edit_plan
except ImportError:  # 兼容直接运行 python scripts/plain_draft/snap.py
    _SCRIPTS_DIR = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from plain_draft.guards import PlainDraftError, write_json  # type: ignore
    from plain_draft.plan import (  # type: ignore
        extract_motion_records,
        find_motion_record,
        load_edit_plan,
    )


EPS = 0.015
NON_PURE_PHASES = frozenset({"transition", "mixed_motion", "oscillating"})
_BACKUP_ROLE_KEYS = frozenset({"backup_pool", "backup", "备用", "备选"})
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
_UNFIXABLE_REASON = "全片无可用纯相位稳段（整段处于 oscillating 抽动区），请人工换镜"


# ------------------------------------------------------------------ 基础工具


def _r3(value: float) -> float:
    return round(float(value), 3)


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            return None
        return number if math.isfinite(number) else None
    return None


def _read_time(obj: dict[str, Any], base: str, default: Any = 0.0) -> Any:
    """统一读取 *_sec 或 *_us 时间字段（秒）。"""
    if not isinstance(obj, dict):
        return default
    sec_val = _num(obj.get("{}_sec".format(base)))
    if sec_val is not None:
        return sec_val
    us_val = _num(obj.get("{}_us".format(base)))
    if us_val is not None:
        return us_val / 1_000_000.0
    return default


def _write_time(obj: dict[str, Any], base: str, sec: float) -> None:
    """统一写回 round(sec, 3) 的 *_sec 字段并移除过期的 *_us 字段。"""
    obj["{}_sec".format(base)] = _r3(sec)
    obj.pop("{}_us".format(base), None)


def _role_key(seg: dict[str, Any]) -> str:
    role = seg.get("role")
    if isinstance(role, str):
        return role.strip().lower().replace(" ", "_")
    return ""


def _export_range_info(plan: dict[str, Any]) -> Optional[dict[str, float]]:
    er = plan.get("export_range")
    if not isinstance(er, dict):
        return None
    start = _read_time(er, "start", 0.0)
    dur = _read_time(er, "duration", None)
    if dur is None:
        end = _read_time(er, "end", None)
        if end is not None:
            dur = end - start
    if dur is None:
        return None
    return {"start": float(start), "duration": float(dur), "end": float(start) + float(dur)}


def _export_end(plan: dict[str, Any]) -> Optional[float]:
    info = _export_range_info(plan)
    return info["end"] if info else None


def _is_backup_track(track: Any) -> bool:
    if not isinstance(track, dict):
        return False
    if _role_key(track) in _BACKUP_ROLE_KEYS:
        return True
    name = track.get("name")
    return isinstance(name, str) and name.strip().lower() == "backup_pool"


def _is_backup_segment(seg: dict[str, Any], export_end: Optional[float]) -> bool:
    if not isinstance(seg, dict):
        return False
    if _role_key(seg) in _BACKUP_ROLE_KEYS:
        return True
    if export_end is not None:
        target_start = _read_time(seg, "target_start", 0.0)
        if target_start >= export_end - 1e-6:
            return True
    return False


def _track_name(track: dict[str, Any], index: int) -> str:
    raw = track.get("name")
    if isinstance(raw, str) and raw.strip():
        return raw
    return "main" if index == 0 else "overlay_{}".format(index)


def _seg_display_name(seg: dict[str, Any], seg_index: int) -> str:
    raw = seg.get("name")
    if isinstance(raw, str) and raw.strip():
        return raw
    path = seg.get("path")
    if isinstance(path, str) and path.strip():
        return Path(path.replace("\\", "/")).name
    return "片段#{}".format(seg_index)


def _seg_is_muted(seg: dict[str, Any]) -> bool:
    if seg.get("mute") is True:
        return True
    volume = _num(seg.get("volume"))
    if volume is not None and abs(volume) <= 1e-12:
        return True
    return False


def _path_keys(raw_path: Any) -> list[str]:
    if not isinstance(raw_path, str):
        return []
    text = raw_path.strip().replace("\\", "/")
    if not text:
        return []
    keys = [text.lower()]
    name = text.rsplit("/", 1)[-1].lower()
    if name and name not in keys:
        keys.append(name)
    return keys


def _load_json_or_obj(value: Any, base_dir: Optional[Path], label: str) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (str, os.PathLike)):
        text = str(value).strip()
        if not text:
            return None
        candidate = Path(text)
        if not candidate.is_absolute() and base_dir is not None:
            candidate = Path(base_dir) / candidate
        try:
            raw = candidate.read_text(encoding="utf-8-sig")
            doc = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise PlainDraftError(
                "无法读取{}：{}（{}）".format(label, candidate, exc)
            ) from exc
        if not isinstance(doc, (dict, list)):
            raise PlainDraftError(
                "{} 顶层必须是 JSON 对象或列表：{}".format(label, candidate)
            )
        return doc
    raise PlainDraftError("{} 必须是文件路径或 JSON 对象".format(label))


# ------------------------------------------------------------------ ASR 数据


def _asr_report_docs(asr_reports: Any, base_dir: Optional[Path]) -> list[dict[str, Any]]:
    if asr_reports is None:
        return []
    items = asr_reports if isinstance(asr_reports, (list, tuple)) else [asr_reports]
    docs: list[dict[str, Any]] = []
    for item in items:
        doc = _load_json_or_obj(item, base_dir, "ASR 报告")
        if isinstance(doc, list):
            for sub in doc:
                if isinstance(sub, dict):
                    docs.append(sub)
        elif isinstance(doc, dict):
            docs.append(doc)
    return docs


def _parse_word_entry(raw: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    start = _num(raw.get("start_sec"))
    if start is None:
        start = _num(raw.get("start"))
    end = _num(raw.get("end_sec"))
    if end is None:
        end = _num(raw.get("end"))
    if start is None or end is None or end <= start:
        return None
    word = raw.get("word")
    if not isinstance(word, str):
        word = str(word) if word is not None else ""
    return {"word": word, "start_sec": start, "end_sec": end}


def _extract_asr_data(report: dict[str, Any]) -> dict[str, Any]:
    words: list[dict[str, Any]] = []
    valleys: list[float] = []

    def add_valley(value: Any) -> None:
        number = _num(value)
        if number is not None:
            valleys.append(number)

    segments = report.get("segments")
    seg_list = [seg for seg in segments if isinstance(seg, dict)] if isinstance(segments, list) else []

    for seg in seg_list:
        raw_words = seg.get("words")
        if isinstance(raw_words, list):
            for raw_word in raw_words:
                parsed = _parse_word_entry(raw_word)
                if parsed is not None:
                    words.append(parsed)
        gaps = seg.get("word_gaps")
        if isinstance(gaps, list):
            for gap in gaps:
                if isinstance(gap, dict):
                    add_valley(gap.get("valley_sec"))
        add_valley(seg.get("snapped_start_sec"))
        add_valley(seg.get("snapped_end_sec"))

    top_words = report.get("words")
    if isinstance(top_words, list):
        for raw_word in top_words:
            parsed = _parse_word_entry(raw_word)
            if parsed is not None:
                words.append(parsed)

    # 去重并按时间排序
    seen_words: set[tuple[Any, ...]] = set()
    unique_words: list[dict[str, Any]] = []
    for item in sorted(words, key=lambda w: (w["start_sec"], w["end_sec"])):
        key = (
            item["word"],
            round(item["start_sec"], 4),
            round(item["end_sec"], 4),
        )
        if key in seen_words:
            continue
        seen_words.add(key)
        unique_words.append(item)

    for gap in report.get("word_gaps") or []:
        if isinstance(gap, dict):
            add_valley(gap.get("valley_sec"))
    for cut in report.get("cut_points") or []:
        if isinstance(cut, dict):
            add_valley(cut.get("start"))
            add_valley(cut.get("end"))

    sorted_valleys = sorted(set(round(v, 4) for v in valleys))

    identifiers: list[str] = []
    for key in (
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
        raw = report.get(key)
        if isinstance(raw, str) and raw.strip():
            identifiers.extend(_path_keys(raw))

    duration = None
    for key in ("duration_sec", "duration", "media_duration_sec", "total_duration_sec"):
        number = _num(report.get(key))
        if number is not None and number > 0:
            duration = number
            break

    return {
        "words": unique_words,
        "valleys": sorted_valleys,
        "keys": set(identifiers),
        "duration": duration,
    }


def _match_asr_info(
    report_infos: list[dict[str, Any]], seg_path: Any
) -> Optional[dict[str, Any]]:
    seg_keys = set(_path_keys(seg_path))
    if seg_keys:
        for info in report_infos:
            if info["keys"] and (seg_keys & info["keys"]):
                return info
    for info in report_infos:
        if not info["keys"]:
            return info
    return None


def _source_limit_for(
    seg_path: Any,
    report_info: Optional[dict[str, Any]],
    motion_records: list[dict[str, Any]],
    manifest_clips: list[dict[str, Any]],
    media_prober: Any,
) -> Optional[float]:
    candidates: list[float] = []
    if isinstance(report_info, dict):
        dur = _num(report_info.get("duration"))
        if dur is not None and dur > 0:
            candidates.append(dur)
    seg_keys = set(_path_keys(seg_path))
    if seg_keys:
        record = find_motion_record(motion_records, seg_path)
        if isinstance(record, dict):
            dur = _num(record.get("duration"))
            if dur is not None and dur > 0:
                candidates.append(dur)
        for clip in manifest_clips:
            if not isinstance(clip, dict):
                continue
            clip_path = clip.get("path") or clip.get("file")
            if seg_keys & set(_path_keys(clip_path)):
                dur = _num(clip.get("duration"))
                if dur is None:
                    dur = _num(clip.get("duration_sec"))
                if dur is not None and dur > 0:
                    candidates.append(dur)
                    break
        if not candidates and callable(media_prober) and isinstance(seg_path, str):
            for probe_key in (seg_path, str(Path(seg_path).resolve())):
                try:
                    info = media_prober(probe_key)
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(info, dict):
                    dur = _num(info.get("duration_sec"))
                    if dur is None:
                        dur_us = _num(info.get("duration_us"))
                        if dur_us is not None:
                            dur = dur_us / 1_000_000.0
                    if dur is not None and dur > 0:
                        candidates.append(dur)
                        break
    return min(candidates) if candidates else None


def _snap_interval_to_asr(
    src_start: float,
    src_end: float,
    words: list[dict[str, Any]],
    valleys: list[float],
    max_shift: float,
    source_limit: Optional[float],
) -> dict[str, Any]:
    new_start = src_start
    new_end = src_end
    left_word: Optional[str] = None
    right_word: Optional[str] = None
    clamped_left = False
    clamped_right = False
    max_shift = max(0.0, float(max_shift))

    # 入点切在词内部：一律向左扩到首词之前最近干净静音谷底
    for word in words:
        w_start = word["start_sec"]
        w_end = word["end_sec"]
        if w_start + EPS < src_start < w_end - EPS:
            left_word = word["word"]
            lower = max(0.0, src_start - max_shift)
            if w_start < lower - 1e-9:
                new_start = lower
                clamped_left = True
            else:
                valley_candidates = [
                    v for v in valleys if lower - 1e-9 <= v <= w_start + 1e-9
                ]
                if valley_candidates:
                    new_start = max(valley_candidates)
                else:
                    prev_end = 0.0
                    for other in words:
                        if other["end_sec"] <= w_start + 1e-9 and other is not word:
                            if other["end_sec"] > prev_end:
                                prev_end = other["end_sec"]
                    fallback = max(prev_end, lower, w_start - 0.08)
                    new_start = min(w_start, fallback)
            if new_start > src_start:
                new_start = src_start
            break

    # 出点切在词内部：严禁向左截断，一律向外（向右）扩至尾词之后谷底
    for index, word in enumerate(words):
        w_start = word["start_sec"]
        w_end = word["end_sec"]
        if w_start + EPS < src_end < w_end - EPS:
            right_word = word["word"]
            cap = src_end + max_shift
            if source_limit is not None:
                cap = min(cap, source_limit)
            if w_end > cap + 1e-9:
                new_end = max(src_end, cap)
                clamped_right = True
            else:
                valley_candidates = [
                    v for v in valleys if w_end - 1e-9 <= v <= cap + 1e-9
                ]
                if valley_candidates:
                    new_end = min(valley_candidates)
                else:
                    next_word = words[index + 1] if index + 1 < len(words) else None
                    next_start = next_word["start_sec"] if next_word else None
                    if next_start is not None and next_start <= w_end + 0.02:
                        if next_start > w_end:
                            new_end = (w_end + next_start) / 2.0
                        else:
                            new_end = w_end
                    else:
                        options = [cap, w_end + 0.12]
                        if next_start is not None:
                            options.append(next_start)
                        new_end = min(options)
                if new_end < w_end:
                    new_end = w_end
                if new_end > cap:
                    new_end = cap
            if new_end < src_end:
                new_end = src_end
            break

    return {
        "new_start": new_start,
        "new_end": new_end,
        "left_word": left_word,
        "right_word": right_word,
        "clamped_left": clamped_left,
        "clamped_right": clamped_right,
        "changed": abs(new_start - src_start) > 1e-9
        or abs(new_end - src_end) > 1e-9,
    }


# ------------------------------------------------------------------ 时间线联动


def _v1_main_entries(
    plan: dict[str, Any], export_end: Optional[float]
) -> list[tuple[int, dict[str, Any]]]:
    tracks = plan.get("video_tracks")
    if not isinstance(tracks, list) or not tracks:
        return []
    first = tracks[0]
    if not isinstance(first, dict):
        return []
    segments = first.get("segments")
    if not isinstance(segments, list):
        return []
    entries: list[tuple[int, dict[str, Any]]] = []
    for index, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        if _is_backup_segment(seg, export_end):
            continue
        entries.append((index, seg))
    return entries


def _v1_main_end(plan: dict[str, Any], export_end: Optional[float]) -> float:
    end = 0.0
    for _idx, seg in _v1_main_entries(plan, export_end):
        start = _read_time(seg, "target_start", 0.0)
        dur = _read_time(seg, "target_duration", _read_time(seg, "source_duration", 0.0))
        if start + dur > end:
            end = start + dur
    return end


def _collect_backups(
    plan: dict[str, Any], export_end: Optional[float]
) -> list[tuple[dict[str, Any], float]]:
    backups: list[tuple[dict[str, Any], float]] = []
    tracks = plan.get("video_tracks")
    if not isinstance(tracks, list):
        return backups
    for track in tracks:
        if not isinstance(track, dict):
            continue
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        track_is_backup = _is_backup_track(track)
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            if track_is_backup or _is_backup_segment(seg, export_end):
                backups.append((seg, _read_time(seg, "target_start", 0.0)))
    return backups


def _reflow_v1_main(
    plan: dict[str, Any],
    left_expand_map: dict[int, float],
    export_end: Optional[float],
    old_target_dur_map: Optional[dict[int, float]] = None,
) -> list[dict[str, float]]:
    entries = _v1_main_entries(plan, export_end)
    if not entries:
        return []
    old_target_dur_map = old_target_dur_map or {}
    ordered = sorted(
        entries,
        key=lambda item: (
            _read_time(item[1], "target_start", 0.0),
            item[0],
        ),
    )
    cursor = _read_time(ordered[0][1], "target_start", 0.0)
    mapping: list[dict[str, float]] = []
    for idx, seg in ordered:
        old_t_start = _read_time(seg, "target_start", 0.0)
        if id(seg) in old_target_dur_map:
            old_t_dur = float(old_target_dur_map[id(seg)])
        else:
            old_t_dur = _read_time(
                seg, "target_duration", _read_time(seg, "source_duration", 0.0)
            )
        old_t_end = old_t_start + old_t_dur
        new_t_dur = _read_time(seg, "source_duration", old_t_dur)
        new_t_start = cursor
        if (
            abs(new_t_start - old_t_start) > 1e-9
            or abs(new_t_dur - old_t_dur) > 1e-9
        ):
            _write_time(seg, "target_start", new_t_start)
            _write_time(seg, "target_duration", new_t_dur)
        new_t_end = new_t_start + new_t_dur
        mapping.append(
            {
                "old_t_start": old_t_start,
                "old_t_end": old_t_end,
                "new_t_start": new_t_start,
                "new_t_end": new_t_end,
                "left_expand": float(left_expand_map.get(id(seg), 0.0)),
            }
        )
        cursor = new_t_end
    return mapping


def _pick_mapping(mapping: list[dict[str, float]], point: float) -> dict[str, float]:
    for entry in mapping:
        if entry["old_t_start"] - 1e-6 <= point <= entry["old_t_end"] + 1e-6:
            return entry
    before = [entry for entry in mapping if entry["old_t_end"] <= point + 1e-6]
    if before:
        return before[-1]
    return mapping[0]


def _sync_subtitles(
    plan: dict[str, Any], mapping: list[dict[str, float]]
) -> int:
    subtitles = plan.get("subtitles")
    if not isinstance(subtitles, list) or not subtitles or not mapping:
        return 0
    entries: list[tuple[int, dict[str, Any], float, float, float, dict[str, float]]] = []
    for index, sub in enumerate(subtitles):
        if not isinstance(sub, dict):
            continue
        old_start = _read_time(sub, "target_start", 0.0)
        old_dur = _read_time(sub, "target_duration", 0.0)
        if old_dur <= 0:
            continue
        mid = old_start + old_dur / 2.0
        matched = _pick_mapping(mapping, mid)
        raw_start = (
            old_start
            + (matched["new_t_start"] - matched["old_t_start"])
            + matched["left_expand"]
        )
        entries.append((index, sub, old_start, old_dur, raw_start, matched))

    entries.sort(key=lambda item: (item[4], item[0]))
    prev_end = -1.0
    shifted = 0
    for _index, sub, old_start, old_dur, raw_start, matched in entries:
        seg_start = matched["new_t_start"]
        seg_end = matched["new_t_end"]
        seg_len = max(0.0, seg_end - seg_start)
        dur = old_dur
        if dur > seg_len and seg_len > 0:
            dur = max(0.001, seg_len)
        start = raw_start
        if start < seg_start:
            start = seg_start
        if start + dur > seg_end:
            start = seg_end - dur
        if start < prev_end:
            start = prev_end
        if start + dur > seg_end:
            remaining = seg_end - start
            if remaining >= 0.001:
                dur = remaining
            else:
                start = max(seg_start, seg_end - dur)
        start = max(0.0, start)
        dur = max(0.001, dur)
        if (
            abs(start - old_start) > 1e-9
            or abs(dur - old_dur) > 1e-9
        ):
            _write_time(sub, "target_start", start)
            _write_time(sub, "target_duration", dur)
            shifted += 1
        prev_end = start + dur
    return shifted


def _sync_overlay_segments(
    plan: dict[str, Any],
    mapping: list[dict[str, float]],
    export_end: Optional[float],
) -> int:
    tracks = plan.get("video_tracks")
    if not isinstance(tracks, list) or not mapping:
        return 0
    shifted = 0
    for track_index in range(1, len(tracks)):
        track = tracks[track_index]
        if not isinstance(track, dict):
            continue
        if _is_backup_track(track):
            continue
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            if _is_backup_segment(seg, export_end):
                continue
            old_t = _read_time(seg, "target_start", 0.0)
            matched = _pick_mapping(mapping, old_t)
            offset = matched["new_t_start"] - matched["old_t_start"]
            new_t = max(0.0, old_t + offset)
            if abs(new_t - old_t) > 1e-9:
                _write_time(seg, "target_start", new_t)
                shifted += 1
    return shifted


def _resolve_overlay_overlaps(plan: dict[str, Any]) -> int:
    tracks = plan.get("video_tracks")
    if not isinstance(tracks, list):
        return 0
    adjusted = 0
    for track_index in range(1, len(tracks)):
        track = tracks[track_index]
        if not isinstance(track, dict):
            continue
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        timed = [
            (index, seg, _read_time(seg, "target_start", 0.0))
            for index, seg in enumerate(segments)
            if isinstance(seg, dict)
        ]
        timed.sort(key=lambda item: (item[2], item[0]))
        prev_end = -1.0
        for _index, seg, start in timed:
            dur = _read_time(
                seg, "target_duration", _read_time(seg, "source_duration", 0.0)
            )
            new_start = start
            if new_start < prev_end - 1e-9:
                new_start = prev_end
                _write_time(seg, "target_start", new_start)
                adjusted += 1
            prev_end = new_start + dur
    return adjusted


def _update_export_range(plan: dict[str, Any], new_main_end: float) -> bool:
    er = plan.get("export_range")
    if not isinstance(er, dict):
        return False
    start = _read_time(er, "start", 0.0)
    duration = new_main_end - start
    if duration <= 0:
        duration = 0.001
    _write_time(er, "duration", duration)
    er.pop("end_sec", None)
    er.pop("end_us", None)
    return True


def _shift_backups(
    backups: list[tuple[dict[str, Any], float]],
    old_ref_end: float,
    new_ref_end: float,
) -> float:
    if not backups:
        return 0.0
    min_start = min(orig for _seg, orig in backups)
    gap = min_start - old_ref_end
    if gap < 0.0:
        gap = 0.0
    required = new_ref_end + gap
    delta = required - min_start
    if delta <= 1e-9:
        return 0.0
    for seg, orig_start in backups:
        _write_time(seg, "target_start", orig_start + delta)
    return delta


# ------------------------------------------------------------------ Motion 数据


def _parse_motion_phases(
    record: Any,
) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    pure: list[dict[str, Any]] = []
    oscillating: list[tuple[float, float]] = []
    if not isinstance(record, dict):
        return pure, oscillating
    vsegs = record.get("virtual_segments")
    if not isinstance(vsegs, list):
        return pure, oscillating
    rec_stab = _num(record.get("stability_score"))
    for item in vsegs:
        if not isinstance(item, dict):
            continue
        phase = str(item.get("phase_type") or "")
        ps = _num(item.get("start_sec"))
        pe = _num(item.get("end_sec"))
        if phase == "oscillating" and ps is not None and pe is not None and pe > ps:
            oscillating.append((ps, pe))
        if phase in NON_PURE_PHASES:
            continue
        ss = _num(item.get("safe_start_sec"))
        se = _num(item.get("safe_end_sec"))
        lo = ss if ss is not None else ps
        hi = se if se is not None else pe
        if lo is None or hi is None:
            continue
        safe_dur = hi - lo
        if safe_dur < 0.5 - 1e-9:
            continue
        stab = _num(item.get("stability_score"))
        if stab is None:
            stab = rec_stab if rec_stab is not None else 0.0
        rank_raw = item.get("exposure_rank")
        rank = int(rank_raw) if _num(rank_raw) is not None else 9999
        pure.append(
            {
                "phase_type": phase,
                "lo": lo,
                "hi": hi,
                "raw_start": ps if ps is not None else lo,
                "raw_end": pe if pe is not None else hi,
                "safe_dur": safe_dur,
                "stability_score": stab,
                "exposure_rank": rank,
                "direction_consistency": _num(item.get("direction_consistency")),
                "direction_reversals": _num(item.get("direction_reversals")),
                "is_complete_motion": bool(item.get("is_complete_motion")),
            }
        )
    return pure, oscillating


def _pure_rank_key(item: dict[str, Any]) -> tuple[float, int, float]:
    return (
        -float(item["stability_score"]),
        int(item["exposure_rank"]),
        -float(item["safe_dur"]),
    )


def _overlap_len(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _is_high_consistency_pan(item: dict[str, Any]) -> bool:
    if item.get("phase_type") not in {"slow_pan", "fast_pan"}:
        return False
    if item.get("is_complete_motion") is True:
        return True
    dc = item.get("direction_consistency")
    dr = item.get("direction_reversals")
    return dc is not None and dc >= 0.80 and dr is not None and dr <= 1


def _is_protected_complete_pan(
    src_start: float,
    src_end: float,
    pure: list[dict[str, Any]],
    oscillating: list[tuple[float, float]],
) -> bool:
    orig_dur = src_end - src_start
    if orig_dur <= 0 or not pure:
        return False
    osc_overlap = sum(
        _overlap_len(src_start, src_end, os_, oe) for os_, oe in oscillating
    )
    if osc_overlap > 0.15 or osc_overlap >= 0.1 * orig_dur:
        return False
    has_pan = False
    for item in pure:
        if not _is_high_consistency_pan(item):
            continue
        raw_start = item.get("raw_start")
        raw_end = item.get("raw_end")
        if raw_start is None or raw_end is None:
            raw_start, raw_end = item["lo"], item["hi"]
        if _overlap_len(src_start, src_end, raw_start, raw_end) >= 0.5 - 1e-9:
            has_pan = True
            break
    if not has_pan:
        return False
    intervals: list[tuple[float, float]] = []
    for item in pure:
        raw_start = item.get("raw_start")
        raw_end = item.get("raw_end")
        if raw_start is None or raw_end is None:
            raw_start, raw_end = item["lo"], item["hi"]
        lo = max(src_start, float(raw_start))
        hi = min(src_end, float(raw_end))
        if hi > lo:
            intervals.append((lo, hi))
    if not intervals:
        return False
    intervals.sort()
    covered = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e + 1e-9:
            if e > cur_e:
                cur_e = e
        else:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
    covered += cur_e - cur_s
    return covered >= 0.75 * orig_dur - 1e-9


def _motion_plan_for_interval(
    src_start: float,
    src_end: float,
    pure: list[dict[str, Any]],
    oscillating: list[tuple[float, float]],
) -> Optional[dict[str, Any]]:
    orig_dur = src_end - src_start
    if orig_dur <= 0:
        return None
    for item in pure:
        if src_start >= item["lo"] - 0.02 and src_end <= item["hi"] + 0.02:
            return None
    if _is_protected_complete_pan(src_start, src_end, pure, oscillating):
        return None
    osc_overlap = sum(
        _overlap_len(src_start, src_end, os_, oe)
        for os_, oe in oscillating
    )
    max_pure_overlap = 0.0
    for item in pure:
        overlap = _overlap_len(src_start, src_end, item["lo"], item["hi"])
        if overlap > max_pure_overlap:
            max_pure_overlap = overlap

    if osc_overlap >= 0.5 * orig_dur or (
        max_pure_overlap < 0.25 * orig_dur and osc_overlap > 1e-9
    ):
        if not pure:
            return {"action": "unfixable"}
        best = sorted(pure, key=_pure_rank_key)[0]
        new_start = best["lo"]
        new_end = min(best["hi"], best["lo"] + orig_dur)
        new_dur = new_end - new_start
        if new_dur <= 0:
            return None
        return {
            "action": "relocated_from_oscillating",
            "new_start": new_start,
            "new_duration": new_dur,
            "phase": "oscillating",
        }

    if not pure:
        return None
    best = None
    best_key = None
    for item in pure:
        overlap = _overlap_len(src_start, src_end, item["lo"], item["hi"])
        key = (overlap, float(item["stability_score"]), -int(item["exposure_rank"]), item["safe_dur"])
        if best_key is None or key > best_key:
            best_key = key
            best = item
    if best is None:
        return None
    if best["safe_dur"] >= orig_dur - 1e-9:
        new_start = min(max(src_start, best["lo"]), best["hi"] - orig_dur)
        new_dur = orig_dur
    elif best["safe_dur"] >= 0.5 - 1e-9:
        new_start = best["lo"]
        new_dur = best["safe_dur"]
    else:
        return None
    if abs(new_start - src_start) <= 1e-9 and abs(new_dur - orig_dur) <= 1e-9:
        return None
    return {
        "action": "snapped_to_safe_phase",
        "new_start": new_start,
        "new_duration": new_dur,
        "phase": str(best.get("phase_type") or "pure"),
    }


# ------------------------------------------------------------------ 备选池灌装


def _load_manifest_clips(
    manifest_path: Any, base_dir: Optional[Path]
) -> list[dict[str, Any]]:
    if manifest_path is None:
        return []
    doc = _load_json_or_obj(manifest_path, base_dir, "manifest")
    clips: list[dict[str, Any]] = []
    if isinstance(doc, dict):
        raw = doc.get("clips")
        if isinstance(raw, list):
            clips = [item for item in raw if isinstance(item, dict)]
        elif isinstance(raw, dict):
            for key, value in raw.items():
                if isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("path", key)
                    clips.append(item)
    elif isinstance(doc, list):
        clips = [item for item in doc if isinstance(item, dict)]
    return clips


def _new_candidate(raw_path: str) -> dict[str, Any]:
    return {
        "path": raw_path,
        "device_prefix": None,
        "creation_time": None,
        "duration": None,
        "probe_ok": True,
        "skipped_long": False,
        "skipped_excluded": False,
        "stability_score": None,
        "needs_stabilize": False,
        "occlusion_suspected": False,
        "exposure_alert": None,
        "record": None,
    }


def _find_candidate(
    candidates: list[dict[str, Any]], raw_path: Any
) -> Optional[dict[str, Any]]:
    keys = set(_path_keys(raw_path))
    if not keys:
        return None
    for cand in candidates:
        if keys & set(_path_keys(cand.get("path"))):
            return cand
    return None


def _attach_motion_record(cand: dict[str, Any], record: dict[str, Any]) -> None:
    cand["record"] = record
    if record.get("skipped_long") is True:
        cand["skipped_long"] = True
    if record.get("skipped_excluded") is True:
        cand["skipped_excluded"] = True
    if record.get("probe_ok") is False:
        cand["probe_ok"] = False
    for key in ("duration", "creation_time", "device_prefix"):
        if cand.get(key) is None and record.get(key) is not None:
            cand[key] = record.get(key)
    rec_stab = _num(record.get("stability_score"))
    if rec_stab is not None:
        cand["stability_score"] = rec_stab
    if record.get("needs_stabilize") is True:
        cand["needs_stabilize"] = True
    if record.get("occlusion_suspected") is True:
        cand["occlusion_suspected"] = True
    if cand.get("exposure_alert") is None and record.get("exposure_alert") is not None:
        cand["exposure_alert"] = record.get("exposure_alert")


def _collect_backup_candidates(
    manifest_clips: list[dict[str, Any]],
    motion_records: list[dict[str, Any]],
    media_dir: Any,
    base_dir: Optional[Path],
    media_prober: Any,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for clip in manifest_clips:
        if not isinstance(clip, dict):
            continue
        raw_path = clip.get("path") or clip.get("file") or clip.get("name")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        cand = _find_candidate(candidates, raw_path)
        if cand is None:
            cand = _new_candidate(raw_path.strip())
            candidates.append(cand)
        if clip.get("device_prefix") is not None:
            cand["device_prefix"] = clip.get("device_prefix")
        if clip.get("creation_time") is not None:
            cand["creation_time"] = clip.get("creation_time")
        dur = _num(clip.get("duration"))
        if dur is None:
            dur = _num(clip.get("duration_sec"))
        if dur is not None:
            cand["duration"] = dur
        if clip.get("probe_ok") is False:
            cand["probe_ok"] = False
        if clip.get("skipped_long") is True:
            cand["skipped_long"] = True
        if clip.get("skipped_excluded") is True:
            cand["skipped_excluded"] = True
        stab = _num(clip.get("stability_score"))
        if stab is not None:
            cand["stability_score"] = stab
        if clip.get("needs_stabilize") is True:
            cand["needs_stabilize"] = True
        if clip.get("occlusion_suspected") is True:
            cand["occlusion_suspected"] = True
        if clip.get("exposure_alert") is not None:
            cand["exposure_alert"] = clip.get("exposure_alert")
        nested_motion = clip.get("motion")
        if isinstance(nested_motion, dict):
            _attach_motion_record(cand, nested_motion)

    for record in motion_records:
        if not isinstance(record, dict):
            continue
        raw_path = record.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        cand = _find_candidate(candidates, raw_path)
        if cand is None:
            cand = _new_candidate(raw_path.strip())
            candidates.append(cand)
        _attach_motion_record(cand, record)

    if media_dir is not None:
        media_path = Path(media_dir)
        if not media_path.is_absolute() and base_dir is not None:
            media_path = Path(base_dir) / media_path
        if media_path.is_dir():
            try:
                files = sorted(
                    media_path.rglob("*"), key=lambda p: _natural_key(str(p))
                )
            except OSError:
                files = []
            for file_path in files:
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() not in _VIDEO_EXTENSIONS:
                    continue
                raw_path = str(file_path)
                cand = _find_candidate(candidates, raw_path)
                if cand is None:
                    candidates.append(_new_candidate(raw_path))

    # 过滤不可用素材
    filtered: list[dict[str, Any]] = []
    for cand in candidates:
        if cand.get("probe_ok") is False:
            continue
        if cand.get("skipped_long") or cand.get("skipped_excluded"):
            continue
        record = cand.get("record")
        pure, oscillating = _parse_motion_phases(record)
        vsegs = record.get("virtual_segments") if isinstance(record, dict) else None
        if isinstance(vsegs, list) and vsegs and not pure:
            # 有 motion 记录但全片无可用纯相位稳段（全片 oscillating）
            continue
        cand["pure"] = pure
        cand["oscillating"] = oscillating
        cand["ts"] = _parse_creation_time(cand.get("creation_time"))
        if cand.get("stability_score") is None:
            cand["stability_score"] = 0.0
        cand["device"] = _device_prefix(cand)
        if cand.get("duration") is None and callable(media_prober):
            _probe_candidate_duration(cand, media_prober)
        filtered.append(cand)
    return filtered


def _probe_candidate_duration(cand: dict[str, Any], media_prober: Any) -> None:
    raw_path = cand.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return
    probe_keys = [raw_path]
    try:
        resolved = str(Path(raw_path).resolve())
        if resolved not in probe_keys:
            probe_keys.append(resolved)
    except OSError:
        pass
    for key in probe_keys:
        try:
            info = media_prober(key)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(info, dict):
            continue
        dur = _num(info.get("duration_sec"))
        if dur is None:
            dur_us = _num(info.get("duration_us"))
            if dur_us is not None:
                dur = dur_us / 1_000_000.0
        if dur is not None and dur > 0:
            cand["duration"] = dur
            return


def _device_prefix(cand: dict[str, Any]) -> str:
    raw = cand.get("device_prefix")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().upper()
    path = cand.get("path")
    if not isinstance(path, str) or not path.strip():
        return "UNKNOWN"
    stem = Path(path.strip().replace("\\", "/")).stem
    match = re.match(r"^([A-Za-z]{2,8})_", stem)
    if match:
        return match.group(1).upper()
    match = re.match(r"^([A-Za-z]{1,8})(?=\d)", stem)
    if match:
        return match.group(1).upper()
    return "UNKNOWN"


def _parse_creation_time(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _num(value)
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


def _natural_key(text: str) -> list[Any]:
    parts = re.split(r"(\d+)", text.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def _cand_rank_key(cand: dict[str, Any]) -> tuple[Any, ...]:
    stab = _num(cand.get("stability_score"))
    if stab is None:
        stab = 0.0
    return (
        -float(stab),
        1 if cand.get("needs_stabilize") else 0,
        1 if cand.get("occlusion_suspected") else 0,
        0 if cand.get("exposure_alert") is None else 1,
    )


def _build_backup_buckets(
    candidates: list[dict[str, Any]],
    bucket_gap_sec: float,
    burst_window_sec: float,
) -> tuple[list[dict[str, Any]], int]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for cand in candidates:
        groups.setdefault(cand.get("device") or "UNKNOWN", []).append(cand)

    buckets: list[dict[str, Any]] = []
    deduped = 0
    for device in sorted(groups.keys()):
        items = groups[device]
        timestamped = [c for c in items if c.get("ts") is not None]
        no_ts = [c for c in items if c.get("ts") is None]
        timestamped.sort(key=lambda c: (float(c["ts"]), str(c.get("path"))))

        raw_buckets: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for cand in timestamped:
            if current and float(cand["ts"]) - float(current[-1]["ts"]) >= bucket_gap_sec - 1e-9:
                raw_buckets.append(current)
                current = []
            current.append(cand)
        if current:
            raw_buckets.append(current)

        processed_buckets: list[tuple[bool, list[dict[str, Any]]]] = []
        for cluster in raw_buckets:
            kept: list[dict[str, Any]] = []
            index = 0
            while index < len(cluster):
                end = index
                while (
                    end + 1 < len(cluster)
                    and float(cluster[end + 1]["ts"]) - float(cluster[end]["ts"])
                    < burst_window_sec - 1e-9
                ):
                    end += 1
                burst = cluster[index : end + 1]
                best = sorted(burst, key=_cand_rank_key)[0]
                kept.append(best)
                deduped += len(burst) - 1
                index = end + 1
            kept.sort(key=_cand_rank_key)
            processed_buckets.append((True, kept))

        no_ts.sort(key=lambda c: _natural_key(str(c.get("path"))))
        for start_index in range(0, len(no_ts), 5):
            chunk = no_ts[start_index : start_index + 5]
            chunk.sort(key=_cand_rank_key)
            processed_buckets.append((False, chunk))

        bucket_no = 0
        for is_timestamped, bucket_items in processed_buckets:
            if not bucket_items:
                continue
            bucket_no += 1
            buckets.append(
                {
                    "name": "{}_bucket_{}".format(device, bucket_no),
                    "device": device,
                    "timestamped": is_timestamped,
                    "items": bucket_items,
                }
            )
    return buckets, deduped


def _select_preview_segment(
    cand: dict[str, Any], preview_duration_sec: float
) -> tuple[float, float]:
    target = min(max(float(preview_duration_sec), 3.0), 5.0)
    pure = cand.get("pure") or []
    if pure:
        best = sorted(pure, key=_pure_rank_key)[0]
        lo = best["lo"]
        hi = best["hi"]
        safe_dur = hi - lo
        dur = min(target, safe_dur)
        if safe_dur >= target:
            slack = safe_dur - dur
            start = lo + slack * 0.35
        else:
            start = lo
        return _r3(start), _r3(dur)
    duration = _num(cand.get("duration"))
    if duration is not None and duration > 0:
        dur = min(target, duration)
        start = max(0.0, (duration - dur) / 2.0)
        return _r3(start), _r3(dur)
    return 0.0, 3.0


def _fill_backup_pool(
    plan: dict[str, Any],
    *,
    manifest_clips: list[dict[str, Any]],
    motion_records: list[dict[str, Any]],
    media_dir: Any,
    base_dir: Optional[Path],
    media_prober: Any,
    backup_sec_per_clip: float,
    backup_target_count: Optional[int],
    bucket_gap_sec: float,
    burst_window_sec: float,
    preview_duration_sec: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "enabled": True,
        "main_duration_sec": 0.0,
        "target_quota": 0,
        "existing_backup_count": 0,
        "available_count": 0,
        "need": 0,
        "added_backup_count": 0,
        "deduped_burst_count": 0,
        "buckets": [],
        "added": [],
    }
    export_info = _export_range_info(plan)
    export_end = _export_end(plan)
    if export_info is not None:
        main_duration_sec = export_info["duration"]
    else:
        main_duration_sec = _v1_main_end(plan, export_end)
    result["main_duration_sec"] = _r3(main_duration_sec)

    backups = _collect_backups(plan, export_end)
    existing_backup_count = len(backups)
    result["existing_backup_count"] = existing_backup_count

    if backup_target_count is not None:
        try:
            target_quota = max(0, int(backup_target_count))
        except (TypeError, ValueError):
            target_quota = 0
    elif backup_sec_per_clip and float(backup_sec_per_clip) > 0:
        target_quota = max(1, int(round(main_duration_sec / float(backup_sec_per_clip))))
    else:
        target_quota = 0
    result["target_quota"] = target_quota

    # 收集可用候选（排除已在正片与原有备选池使用的素材）
    candidates = _collect_backup_candidates(
        manifest_clips, motion_records, media_dir, base_dir, media_prober
    )
    used_keys: set[str] = set()
    tracks = plan.get("video_tracks")
    if isinstance(tracks, list):
        for track in tracks:
            if not isinstance(track, dict):
                continue
            for seg in track.get("segments") or []:
                if isinstance(seg, dict):
                    used_keys.update(_path_keys(seg.get("path")))
    available: list[dict[str, Any]] = []
    for cand in candidates:
        if set(_path_keys(cand.get("path"))) & used_keys:
            continue
        available.append(cand)

    buckets, deduped = _build_backup_buckets(
        available, bucket_gap_sec, burst_window_sec
    )
    result["deduped_burst_count"] = deduped
    result["buckets"] = [
        {
            "bucket": bucket["name"],
            "device": bucket["device"],
            "timestamped": bucket["timestamped"],
            "count": len(bucket["items"]),
        }
        for bucket in buckets
    ]
    available_count = sum(len(bucket["items"]) for bucket in buckets)
    result["available_count"] = available_count

    if main_duration_sec <= 0 or available_count == 0:
        return result
    need = max(0, min(available_count, target_quota - existing_backup_count))
    result["need"] = need
    if need <= 0:
        return result

    # 各桶均匀轮取
    queues = [list(bucket["items"]) for bucket in buckets]
    selected: list[tuple[str, dict[str, Any]]] = []
    while len(selected) < need:
        progressed = False
        for index, bucket in enumerate(buckets):
            if len(selected) >= need:
                break
            if queues[index]:
                selected.append((bucket["name"], queues[index].pop(0)))
                progressed = True
        if not progressed:
            break

    if not selected:
        return result

    if not isinstance(tracks, list) or not tracks or not isinstance(tracks[0], dict):
        raise PlainDraftError("剪辑计划缺少第 1 条视频轨（video_tracks[0]），无法灌装右侧备选")

    backup_track: Optional[dict[str, Any]] = None
    for track in tracks[1:]:
        if _is_backup_track(track):
            backup_track = track
            break
    if backup_track is None:
        backup_track = {
            "name": "backup_pool",
            "role": "backup_pool",
            "segments": [],
        }
        tracks.append(backup_track)
    backup_segments = backup_track.get("segments")
    if not isinstance(backup_segments, list):
        backup_segments = []
        backup_track["segments"] = backup_segments

    rightmost_existing_backup_end = 0.0
    for track in tracks:
        if not isinstance(track, dict):
            continue
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        track_is_backup = _is_backup_track(track)
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            if not track_is_backup and not _is_backup_segment(seg, export_end):
                continue
            start = _read_time(seg, "target_start", 0.0)
            dur = _read_time(
                seg, "target_duration", _read_time(seg, "source_duration", 0.0)
            )
            if start + dur > rightmost_existing_backup_end:
                rightmost_existing_backup_end = start + dur
    cursor = max(main_duration_sec, rightmost_existing_backup_end) + 5.0

    added: list[dict[str, Any]] = []
    for bucket_name, cand in selected:
        start, dur = _select_preview_segment(cand, preview_duration_sec)
        if dur <= 0:
            continue
        target_start = _r3(cursor)
        dur = _r3(dur)
        stability = _num(cand.get("stability_score"))
        stability_text = "{}".format(_r3(stability) if stability is not None else 0.0)
        note = "snap 自动灌装备选（稳度={}）".format(stability_text)
        segment = {
            "path": cand.get("path"),
            "source_start_sec": _r3(start),
            "source_duration_sec": dur,
            "target_start_sec": target_start,
            "target_duration_sec": dur,
            "mute": True,
            "auto_landscape_fill": True,
            "role": "backup_pool",
            "bucket": bucket_name,
            "note": note,
        }
        backup_segments.append(segment)
        added.append(
            {
                "path": cand.get("path"),
                "bucket": bucket_name,
                "source_start_sec": segment["source_start_sec"],
                "source_duration_sec": dur,
                "target_start_sec": target_start,
                "target_duration_sec": dur,
                "note": note,
            }
        )
        cursor = target_start + dur

    if added:
        if plan.get("export_range") is None:
            plan["export_range"] = {
                "start_sec": 0.0,
                "duration_sec": _r3(main_duration_sec),
            }
    result["added"] = added
    result["added_backup_count"] = len(added)
    if added:
        result["backup_track"] = backup_track.get("name")
    return result


# ------------------------------------------------------------------ 主入口


def snap_edit_plan(
    plan: Any,
    *,
    asr_reports: Any = None,
    motion_report: Any = None,
    manifest_path: Any = None,
    media_dir: Any = None,
    fill_backup: bool = False,
    base_dir: Any = None,
    max_asr_shift_sec: float = 0.8,
    backup_sec_per_clip: float = 5.0,
    backup_target_count: Optional[int] = None,
    bucket_gap_sec: float = 720.0,
    burst_window_sec: float = 120.0,
    preview_duration_sec: float = 4.0,
    media_prober: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """纯内存/离线主入口：返回 (snapped_plan, receipt)，绝不修改调用方传入的 plan。"""
    if isinstance(plan, dict):
        plan_doc = copy.deepcopy(plan)
        effective_base = Path(base_dir) if base_dir is not None else Path.cwd()
    elif isinstance(plan, (str, os.PathLike)):
        plan_doc = copy.deepcopy(load_edit_plan(plan))
        effective_base = (
            Path(base_dir) if base_dir is not None else Path(plan).resolve().parent
        )
    else:
        raise PlainDraftError("plan 必须是 edit_plan JSON 对象（dict）或文件路径")

    tracks = plan_doc.get("video_tracks")
    if not isinstance(tracks, list) or not tracks:
        raise PlainDraftError("剪辑计划缺少 video_tracks，无法执行 snap 修边")

    motion_doc = _load_json_or_obj(motion_report, effective_base, "motion 报告")
    motion_records = extract_motion_records(motion_doc) if motion_doc is not None else []
    manifest_clips = _load_manifest_clips(manifest_path, effective_base)

    receipt: dict[str, Any] = {
        "ok": True,
        "input_plan": None,
        "output_plan": None,
        "asr": {
            "reports": 0,
            "adjustments": [],
            "v1_reflow": [],
            "subtitles_shifted": 0,
            "v2_shifted": 0,
            "export_range_updated": False,
            "backups_shifted_sec": 0.0,
        },
        "motion": {
            "checked_segments": 0,
            "skipped_asr_voice_segments": 0,
            "adjustments": [],
            "unfixable_oscillating": [],
            "v1_reflow": [],
            "v2_overlap_adjusted": 0,
            "export_range_updated": False,
            "backups_shifted_sec": 0.0,
        },
        "asr_adjustments": [],
        "motion_adjustments": [],
        "unfixable_oscillating": [],
        "backup_fill": {
            "enabled": False,
            "main_duration_sec": 0.0,
            "target_quota": 0,
            "existing_backup_count": 0,
            "available_count": 0,
            "need": 0,
            "added_backup_count": 0,
            "deduped_burst_count": 0,
            "buckets": [],
            "added": [],
        },
        "timeline": {
            "v1_main_end_sec": 0.0,
            "export_range_duration_sec": None,
            "subtitles_total_shifted": 0,
            "v2_total_shifted": 0,
            "backup_total_shifted_sec": 0.0,
        },
    }

    asr_aligned_voice_ids: set[int] = set()

    # ------------------------------ A 采访刀口防吃字 ------------------------------
    if asr_reports:
        docs = _asr_report_docs(asr_reports, effective_base)
        report_infos = [_extract_asr_data(doc) for doc in docs]
        receipt["asr"]["reports"] = len(report_infos)
        export_end_a = _export_end(plan_doc)
        adjustments: list[dict[str, Any]] = []
        left_expand_map: dict[int, float] = {}
        old_target_dur_map_a: dict[int, float] = {}
        v1_segments = tracks[0].get("segments") if isinstance(tracks[0], dict) else None
        if isinstance(v1_segments, list):
            for seg_index, seg in enumerate(v1_segments):
                if not isinstance(seg, dict):
                    continue
                if _is_backup_segment(seg, export_end_a):
                    continue
                if _seg_is_muted(seg):
                    continue
                info = _match_asr_info(report_infos, seg.get("path"))
                if info is None:
                    continue
                asr_aligned_voice_ids.add(id(seg))
                src_start = _read_time(seg, "source_start", 0.0)
                src_dur = _read_time(seg, "source_duration", 0.0)
                if src_dur <= 0:
                    continue
                src_end = src_start + src_dur
                source_limit = _source_limit_for(
                    seg.get("path"),
                    info,
                    motion_records,
                    manifest_clips,
                    media_prober,
                )
                snapped = _snap_interval_to_asr(
                    src_start,
                    src_end,
                    info["words"],
                    info["valleys"],
                    max_asr_shift_sec,
                    source_limit,
                )
                if not snapped["changed"]:
                    continue
                new_start = snapped["new_start"]
                new_end = snapped["new_end"]
                new_duration = new_end - new_start
                if new_duration <= 0:
                    continue
                old_target_dur_map_a[id(seg)] = _read_time(seg, "target_duration", src_dur)
                _write_time(seg, "source_start", new_start)
                _write_time(seg, "source_duration", new_duration)
                left_expand = src_start - new_start
                left_expand_map[id(seg)] = left_expand
                adjustments.append(
                    {
                        "track": _track_name(tracks[0], 0),
                        "segment_index": seg_index,
                        "name": _seg_display_name(seg, seg_index),
                        "path": seg.get("path"),
                        "old_source_start_sec": _r3(src_start),
                        "old_source_end_sec": _r3(src_end),
                        "new_source_start_sec": _r3(new_start),
                        "new_source_end_sec": _r3(new_end),
                        "left_expand_sec": _r3(left_expand),
                        "right_expand_sec": _r3(new_end - src_end),
                        "left_word": snapped["left_word"],
                        "right_word": snapped["right_word"],
                        "clamped_left": bool(snapped["clamped_left"]),
                        "clamped_right": bool(snapped["clamped_right"]),
                    }
                )

        if adjustments:
            backups_a = _collect_backups(plan_doc, export_end_a)
            old_ref_end = (
                export_end_a
                if export_end_a is not None
                else _v1_main_end(plan_doc, export_end_a)
            )
            mapping = _reflow_v1_main(
                plan_doc, left_expand_map, export_end_a, old_target_dur_map_a
            )
            new_main_end = mapping[-1]["new_t_end"] if mapping else old_ref_end
            subs_shifted = _sync_subtitles(plan_doc, mapping)
            v2_shifted = _sync_overlay_segments(plan_doc, mapping, export_end_a)
            er_updated = _update_export_range(plan_doc, new_main_end)
            backup_delta = _shift_backups(backups_a, old_ref_end, new_main_end)
            _resolve_overlay_overlaps(plan_doc)
            receipt["asr"]["adjustments"] = adjustments
            receipt["asr_adjustments"] = adjustments
            receipt["asr"]["v1_reflow"] = [
                {
                    "old_start_sec": _r3(item["old_t_start"]),
                    "old_end_sec": _r3(item["old_t_end"]),
                    "new_start_sec": _r3(item["new_t_start"]),
                    "new_end_sec": _r3(item["new_t_end"]),
                    "left_expand_sec": _r3(item["left_expand"]),
                }
                for item in mapping
            ]
            receipt["asr"]["subtitles_shifted"] = subs_shifted
            receipt["asr"]["v2_shifted"] = v2_shifted
            receipt["asr"]["export_range_updated"] = er_updated
            receipt["asr"]["backups_shifted_sec"] = _r3(backup_delta)
            receipt["timeline"]["subtitles_total_shifted"] += subs_shifted
            receipt["timeline"]["v2_total_shifted"] += v2_shifted
            receipt["timeline"]["backup_total_shifted_sec"] = _r3(
                receipt["timeline"]["backup_total_shifted_sec"] + backup_delta
            )

    # ------------------------------ B 画面避抽动与纯相位修边 ------------------------------
    motion_adjustments: list[dict[str, Any]] = []
    unfixable: list[dict[str, Any]] = []
    if motion_records:
        export_end_b = _export_end(plan_doc)
        v1_left_map: dict[int, float] = {}
        old_target_dur_map_b: dict[int, float] = {}
        v1_changed = False
        checked = 0
        skipped_voice = 0
        for track_index, track in enumerate(tracks):
            if not isinstance(track, dict):
                continue
            if track.get("visible") is False:
                continue
            if _is_backup_track(track):
                continue
            segments = track.get("segments")
            if not isinstance(segments, list):
                continue
            for seg_index, seg in enumerate(segments):
                if not isinstance(seg, dict):
                    continue
                if seg.get("visible") is False:
                    continue
                if _is_backup_segment(seg, export_end_b):
                    continue
                if id(seg) in asr_aligned_voice_ids:
                    skipped_voice += 1
                    continue
                record = find_motion_record(motion_records, seg.get("path"))
                if record is None:
                    continue
                if record.get("skipped_long") or record.get("skipped_excluded"):
                    continue
                vsegs = record.get("virtual_segments")
                if not isinstance(vsegs, list) or not vsegs:
                    continue
                pure, oscillating = _parse_motion_phases(record)
                src_start = _read_time(seg, "source_start", 0.0)
                src_dur = _read_time(seg, "source_duration", 0.0)
                if src_dur <= 0:
                    continue
                src_end = src_start + src_dur
                checked += 1
                plan_res = _motion_plan_for_interval(
                    src_start, src_end, pure, oscillating
                )
                if plan_res is None:
                    continue
                if plan_res["action"] == "unfixable":
                    unfixable.append(
                        {
                            "track": _track_name(track, track_index),
                            "segment_index": seg_index,
                            "name": _seg_display_name(seg, seg_index),
                            "path": seg.get("path"),
                            "source_start_sec": _r3(src_start),
                            "source_duration_sec": _r3(src_dur),
                            "reason": _UNFIXABLE_REASON,
                        }
                    )
                    continue
                new_start = _r3(plan_res["new_start"])
                new_dur = _r3(plan_res["new_duration"])
                if new_dur <= 0:
                    continue
                if track_index == 0:
                    old_target_dur_map_b[id(seg)] = _read_time(
                        seg, "target_duration", src_dur
                    )
                _write_time(seg, "source_start", new_start)
                _write_time(seg, "source_duration", new_dur)
                if track_index == 0:
                    v1_left_map[id(seg)] = src_start - new_start
                    v1_changed = True
                else:
                    _write_time(seg, "target_duration", new_dur)
                motion_adjustments.append(
                    {
                        "track": _track_name(track, track_index),
                        "segment_index": seg_index,
                        "name": _seg_display_name(seg, seg_index),
                        "path": seg.get("path"),
                        "action": plan_res["action"],
                        "old_source_start_sec": _r3(src_start),
                        "old_source_duration_sec": _r3(src_dur),
                        "new_source_start_sec": _r3(new_start),
                        "new_source_duration_sec": _r3(new_dur),
                    }
                )
        receipt["motion"]["checked_segments"] = checked
        receipt["motion"]["skipped_asr_voice_segments"] = skipped_voice

        if v1_changed:
            backups_b = _collect_backups(plan_doc, export_end_b)
            old_ref_end_b = (
                export_end_b
                if export_end_b is not None
                else _v1_main_end(plan_doc, export_end_b)
            )
            mapping_b = _reflow_v1_main(
                plan_doc, v1_left_map, export_end_b, old_target_dur_map_b
            )
            new_main_end_b = mapping_b[-1]["new_t_end"] if mapping_b else old_ref_end_b
            subs_shifted_b = _sync_subtitles(plan_doc, mapping_b)
            v2_shifted_b = _sync_overlay_segments(plan_doc, mapping_b, export_end_b)
            er_updated_b = _update_export_range(plan_doc, new_main_end_b)
            backup_delta_b = _shift_backups(backups_b, old_ref_end_b, new_main_end_b)
            receipt["motion"]["v1_reflow"] = [
                {
                    "old_start_sec": _r3(item["old_t_start"]),
                    "old_end_sec": _r3(item["old_t_end"]),
                    "new_start_sec": _r3(item["new_t_start"]),
                    "new_end_sec": _r3(item["new_t_end"]),
                    "left_expand_sec": _r3(item["left_expand"]),
                }
                for item in mapping_b
            ]
            receipt["motion"]["export_range_updated"] = er_updated_b
            receipt["motion"]["backups_shifted_sec"] = _r3(backup_delta_b)
            receipt["timeline"]["subtitles_total_shifted"] += subs_shifted_b
            receipt["timeline"]["v2_total_shifted"] += v2_shifted_b
            receipt["timeline"]["backup_total_shifted_sec"] = _r3(
                receipt["timeline"]["backup_total_shifted_sec"] + backup_delta_b
            )

        if motion_adjustments:
            receipt["motion"]["v2_overlap_adjusted"] = _resolve_overlay_overlaps(plan_doc)
        receipt["motion"]["adjustments"] = motion_adjustments
        receipt["motion_adjustments"] = motion_adjustments
        receipt["motion"]["unfixable_oscillating"] = unfixable
        receipt["unfixable_oscillating"] = unfixable

    # ------------------------------ C 右侧备选池动态灌装 ------------------------------
    if fill_backup:
        backup_fill = _fill_backup_pool(
            plan_doc,
            manifest_clips=manifest_clips,
            motion_records=motion_records,
            media_dir=media_dir,
            base_dir=effective_base,
            media_prober=media_prober,
            backup_sec_per_clip=backup_sec_per_clip,
            backup_target_count=backup_target_count,
            bucket_gap_sec=bucket_gap_sec,
            burst_window_sec=burst_window_sec,
            preview_duration_sec=preview_duration_sec,
        )
        receipt["backup_fill"] = backup_fill

    # 汇总时间线
    final_export_end = _export_end(plan_doc)
    receipt["timeline"]["v1_main_end_sec"] = _r3(_v1_main_end(plan_doc, final_export_end))
    export_info_final = _export_range_info(plan_doc)
    receipt["timeline"]["export_range_duration_sec"] = (
        _r3(export_info_final["duration"]) if export_info_final else None
    )
    return plan_doc, receipt


def snap_and_write_plan(plan_path: Any, out_path: Any, **kwargs: Any) -> dict[str, Any]:
    """读取原初稿、执行 snap 并写入新路径；同路径（Windows 大小写无关）直接拒绝。"""
    src = Path(plan_path)
    dst = Path(out_path)
    try:
        src_key = os.path.normcase(str(src.resolve()))
        dst_key = os.path.normcase(str(dst.resolve()))
    except OSError as exc:
        raise PlainDraftError("无法解析输入/输出路径：{}".format(exc)) from exc
    if src_key == dst_key:
        raise PlainDraftError(
            "拒绝覆盖原初稿：--out 必须是与输入 plan_json 不同的新文件路径（{}）".format(
                dst
            )
        )
    call_kwargs = dict(kwargs)
    if call_kwargs.get("base_dir") is None:
        call_kwargs["base_dir"] = str(src.resolve().parent)
    snapped_plan, receipt = snap_edit_plan(str(src), **call_kwargs)
    dst.parent.mkdir(parents=True, exist_ok=True)
    write_json(dst, snapped_plan)
    receipt = dict(receipt)
    receipt["input_plan"] = str(src)
    receipt["output_plan"] = str(dst)
    return receipt


__all__ = [
    "EPS",
    "NON_PURE_PHASES",
    "snap_edit_plan",
    "snap_and_write_plan",
]
