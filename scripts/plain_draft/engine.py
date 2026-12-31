#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯自研剪映 12.0 明文草稿引擎（100% Python 标准库）。

本模块负责把已通过前置校验的「标准剪辑计划」构造为剪映专业版 12.0
可识别的 5 个明文草稿文件：
- draft_content.json
- draft_meta_info.json
- draft_virtual_store.json
- draft_agency_config.json
- draft_settings

设计红线：
- 只新建目录，绝不覆盖任何已有目录或文件，绝不触碰 root_meta_info.json；
- 不提供任何 force / 覆盖参数；
- 纯构造辅助函数不做任何磁盘 IO，便于单元测试；
- JSON 模板字段与 Phase 0 实测基线保持一致。
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    from .guards import (
        DRAFT_ROOT_NAME,
        GENERATED_FILES,
        DraftGuardError,
        PlainDraftError,
        find_draft_root,
        make_unique_draft_name,
        new_uuid,
        prepare_new_draft_dir,
        write_json,
        write_utf8_no_bom,
    )
    from .plan import PlanValidationError, validate_or_raise
except ImportError:  # 兼容直接脚本/单文件导入
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from guards import (  # type: ignore
        DRAFT_ROOT_NAME,
        GENERATED_FILES,
        DraftGuardError,
        PlainDraftError,
        find_draft_root,
        make_unique_draft_name,
        new_uuid,
        prepare_new_draft_dir,
        write_json,
        write_utf8_no_bom,
    )
    from plan import (  # type: ignore
        PlanValidationError,
        validate_or_raise,
    )

__all__ = [
    "REQUIRED_TOP_LEVEL_KEYS",
    "REQUIRED_MATERIAL_KEYS",
    "PLATFORM_INFO",
    "HANDOFF_MAP_FILENAME",
    "DraftBuildResult",
    "empty_materials",
    "base_clip",
    "build_local_material_ids",
    "build_rich_text_content",
    "build_draft_content",
    "build_meta_info",
    "build_virtual_store",
    "build_agency_config",
    "build_draft_settings",
    "build_handoff_map",
    "build_and_write_draft",
]


# ---------------------------------------------------------------- 常量模板

REQUIRED_TOP_LEVEL_KEYS = [
    "canvas_config",
    "color_space",
    "config",
    "cover",
    "create_time",
    "duration",
    "extra_info",
    "fps",
    "free_render_index_mode_on",
    "id",
    "keyframe_graph_list",
    "keyframes",
    "last_modified_platform",
    "materials",
    "mutable_config",
    "name",
    "new_version",
    "platform",
    "project_id",
    "render_index_track_mode_on",
    "retouch_cover",
    "source",
    "static_cover_image_path",
    "time_marks",
    "tracks",
    "update_time",
    "version",
]

REQUIRED_MATERIAL_KEYS = [
    "audio_balances",
    "audio_effects",
    "audio_fades",
    "audio_track_indexes",
    "audios",
    "beats",
    "canvases",
    "chromas",
    "color_curves",
    "digital_humans",
    "drafts",
    "effects",
    "flowers",
    "green_screens",
    "handwrites",
    "hsl",
    "images",
    "log_color_wheels",
    "loudnesses",
    "manual_deformations",
    "masks",
    "material_animations",
    "material_colors",
    "multi_language_refs",
    "placeholders",
    "plugin_effects",
    "primary_color_wheels",
    "realtime_denoises",
    "shapes",
    "smart_crops",
    "smart_relights",
    "sound_channel_mappings",
    "speeds",
    "stickers",
    "tail_leaders",
    "text_templates",
    "texts",
    "time_marks",
    "transitions",
    "video_effects",
    "video_trackings",
    "videos",
    "vocal_beautifys",
    "vocal_separations",
]

PLATFORM_INFO = {
    "app_id": 3704,
    "app_source": "lv",
    "app_version": "12.0.0",
    "os": "windows",
}

_SUBTITLE_RENDER_INDEX = 14000000
HANDOFF_MAP_FILENAME = "handoff_map.json"
_BACKUP_ROLE_KEYS = frozenset({"backup_pool", "backup", "备用", "备选"})


# ---------------------------------------------------------------- 结果数据类


@dataclass
class DraftBuildResult:
    """一次明文草稿生成的完整结果摘要。"""

    draft_name: str
    draft_id: str
    output_dir: Path
    files: list[str]
    video_track_count: int
    video_segment_count: int
    subtitle_count: int
    total_duration_us: int
    fps: float
    unique_media_count: int
    verified: bool
    pending_refinements: list[dict[str, Any]] = field(default_factory=list)
    handoff_map_path: Optional[Path] = None


# ---------------------------------------------------------------- 纯构造辅助


def empty_materials() -> dict[str, list[Any]]:
    """返回包含全部 44 个标准素材数组键名的空 materials 对象。"""
    return {key: [] for key in REQUIRED_MATERIAL_KEYS}


def base_clip(
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    transform_x: float = 0.0,
    transform_y: float = 0.0,
) -> dict[str, Any]:
    """构造剪映片段的标准 clip 缩放与位移对象。"""
    return {
        "alpha": 1.0,
        "flip": {"horizontal": False, "vertical": False},
        "rotation": 0.0,
        "scale": {"x": scale_x, "y": scale_y},
        "transform": {"x": transform_x, "y": transform_y},
    }


def _iter_plan_segments(normalized_plan: dict[str, Any]):
    """按轨道顺序遍历归一化计划中的全部视频片段。"""
    tracks = normalized_plan.get("video_tracks")
    if not isinstance(tracks, list):
        return
    for track in tracks:
        if not isinstance(track, dict):
            continue
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        for segment in segments:
            if isinstance(segment, dict):
                yield segment


def _posix_key(abs_path: Any) -> str:
    return Path(str(abs_path)).as_posix()


def build_local_material_ids(
    normalized_plan: dict[str, Any],
    media_info: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """按原片绝对路径归并生成 local_material_id；同一原片严格共享同一个 UUID。"""
    ids: dict[str, str] = {}
    for segment in _iter_plan_segments(normalized_plan):
        raw_abs = segment.get("abs_path")
        if not isinstance(raw_abs, str) or not raw_abs.strip():
            continue
        key = _posix_key(raw_abs)
        if key not in ids:
            ids[key] = new_uuid()
    return ids


def _parse_hex_color(value: Any, label: str = "color") -> list[float]:
    """把 #RRGGBB / #RGB 十六进制颜色转换为 [r, g, b] 浮点数组。"""
    if not isinstance(value, str):
        raise ValueError("{} 必须是十六进制颜色字符串: {!r}".format(label, value))
    text = value.strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError("{} 必须是 6 位十六进制颜色: {!r}".format(label, value))
    try:
        red = int(text[0:2], 16)
        green = int(text[2:4], 16)
        blue = int(text[4:6], 16)
    except ValueError as exc:
        raise ValueError(
            "{} 包含非法十六进制字符: {!r}".format(label, value)
        ) from exc
    return [
        round(red / 255.0, 6),
        round(green / 255.0, 6),
        round(blue / 255.0, 6),
    ]


def build_rich_text_content(
    text: str,
    font_size: float = 8.0,
    text_color: str = "#FFFFFF",
    border_color: str = "#000000",
    border_width: float = 0.08,
) -> str:
    """构造剪映富文本 content 字段（紧凑 JSON 字符串）。"""
    fill_color = _parse_hex_color(text_color, "text_color")
    stroke_color = _parse_hex_color(border_color, "border_color")
    style = {
        "fill": {
            "alpha": 1.0,
            "content": {"solid": {"alpha": 1.0, "color": fill_color}},
        },
        "font": {"id": "", "path": ""},
        "range": [0, len(text)],
        "size": font_size,
        "strokes": [
            {
                "content": {"solid": {"alpha": 1.0, "color": stroke_color}},
                "width": border_width,
            }
        ],
    }
    return json.dumps(
        {"styles": [style], "text": text},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _lookup_media_meta(
    media_info: dict[str, dict[str, Any]], abs_path: str
) -> dict[str, Any]:
    """按绝对路径取素材探测信息，兼容原生分隔符与 posix 分隔符两种键。"""
    if abs_path in media_info:
        meta = media_info[abs_path]
        if isinstance(meta, dict):
            return meta
    target_posix = _posix_key(abs_path)
    for key, meta in media_info.items():
        if isinstance(meta, dict) and _posix_key(key) == target_posix:
            return meta
    raise PlainDraftError("media_info 中缺少素材探测信息: {}".format(abs_path))


def _empty_material_animation() -> dict[str, Any]:
    return {
        "animations": [],
        "id": new_uuid(),
        "multifinish": False,
        "name": "",
        "type": "sticker_animation",
    }


def _add_video_material_and_refs(
    materials: dict[str, list[Any]],
    abs_path: Path,
    meta: dict[str, Any],
    local_material_id: str,
) -> tuple[str, list[str]]:
    """为单个视频片段追加独立素材与 4 个 extra_material_refs。"""
    video_id = new_uuid()
    speed_id = new_uuid()
    canvas_id = new_uuid()
    scm_id = new_uuid()
    anim_id = new_uuid()

    materials["videos"].append(
        {
            "aigc_type": "none",
            "audio_fade": None,
            "category_id": "",
            "category_name": "local",
            "check_flag": 63487,
            "crop": {
                "lower_left_x": 0.0,
                "lower_left_y": 1.0,
                "lower_right_x": 1.0,
                "lower_right_y": 1.0,
                "upper_left_x": 0.0,
                "upper_left_y": 0.0,
                "upper_right_x": 1.0,
                "upper_right_y": 0.0,
            },
            "crop_ratio": "free",
            "crop_scale": 1.0,
            "duration": meta["duration_us"],
            "height": meta["height"],
            "has_audio": bool(meta["has_audio"]),
            "id": video_id,
            "local_material_id": local_material_id,
            "material_id": "",
            "material_name": abs_path.name,
            "media_path": "",
            "path": abs_path.as_posix(),
            "photo_duration": 5.0,
            "reverse_path": "",
            "type": "video",
            "width": meta["width"],
        }
    )
    materials["speeds"].append(
        {
            "curve_speed": None,
            "id": speed_id,
            "mode": 0,
            "speed": 1.0,
            "type": "speed",
        }
    )
    materials["canvases"].append(
        {
            "album_image": "",
            "blur": 0.0,
            "color": "",
            "id": canvas_id,
            "image": "",
            "image_id": "",
            "image_name": "",
            "source_platform": 0,
            "team_id": "",
            "type": "canvas",
        }
    )
    materials["sound_channel_mappings"].append(
        {
            "audio_channel_mapping": 0,
            "id": scm_id,
            "is_config_open": False,
            "type": "",
        }
    )
    materials["material_animations"].append(
        {
            "animations": [],
            "id": anim_id,
            "multifinish": False,
            "name": "",
            "type": "sticker_animation",
        }
    )
    return video_id, [speed_id, canvas_id, scm_id, anim_id]


def _build_video_segment(
    materials: dict[str, list[Any]],
    segment: dict[str, Any],
    meta: dict[str, Any],
    local_material_id: str,
    render_index: int,
    track_render_index: int,
) -> dict[str, Any]:
    raw_abs = segment.get("abs_path")
    if not raw_abs or not str(raw_abs).strip():
        raw_abs = meta.get("abs_path")
    material_abs = Path(str(raw_abs))
    if not str(raw_abs).strip():
        raise PlainDraftError("视频片段缺少素材绝对路径")

    video_id, extra_ids = _add_video_material_and_refs(
        materials, material_abs, meta, local_material_id
    )
    volume = float(segment.get("volume", 1.0))
    last_nonzero = volume if volume > 0 else 1.0
    return {
        "caption_info": None,
        "cartoon": False,
        "clip": base_clip(
            float(segment.get("scale_x", 1.0)),
            float(segment.get("scale_y", 1.0)),
            float(segment.get("transform_x", 0.0)),
            float(segment.get("transform_y", 0.0)),
        ),
        "common_keyframes": [],
        "enable_adjust": True,
        "enable_color_correct_adjust": False,
        "enable_color_curves": True,
        "enable_color_match_adjust": False,
        "enable_color_wheels": True,
        "enable_custom_color": True,
        "enable_lut": True,
        "enable_smart_color_adjust": False,
        "extra_material_refs": extra_ids,
        "group_id": "",
        "hdr_settings": {"intensity": 1.0, "mode": 1, "nits": 1000},
        "id": new_uuid(),
        "intensifies_audio": False,
        "is_placeholder": False,
        "is_tone_modify": False,
        "keyframe_refs": [],
        "last_nonzero_volume": last_nonzero,
        "material_id": video_id,
        "render_index": render_index,
        "responsive_layout": {
            "horizontal_pos_layout": 0,
            "size_layout": 0,
            "target_follow": "",
            "vertical_pos_layout": 0,
        },
        "reverse": False,
        "source_timerange": {
            "duration": int(segment["source_duration_us"]),
            "start": int(segment["source_start_us"]),
        },
        "speed": 1.0,
        "target_timerange": {
            "duration": int(segment["target_duration_us"]),
            "start": int(segment["target_start_us"]),
        },
        "template_id": "",
        "template_scene": "default",
        "track_attribute": 0,
        "track_render_index": track_render_index,
        "uniform_scale": {"on": True, "value": 1.0},
        "visible": bool(segment.get("visible", True)),
        "volume": volume,
    }


def _build_text_material_and_segment(
    materials: dict[str, list[Any]],
    subtitle: dict[str, Any],
    render_index: int,
    track_render_index: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    text_id = new_uuid()
    anim = _empty_material_animation()
    anim_id = anim["id"]
    materials["material_animations"].append(anim)

    text = subtitle["text"]
    font_size = float(subtitle.get("font_size", 8.0))
    text_color = subtitle.get("text_color", "#FFFFFF")
    border_color = subtitle.get("border_color", "#000000")
    border_width = float(subtitle.get("border_width", 0.08))
    content = build_rich_text_content(
        text,
        font_size=font_size,
        text_color=text_color,
        border_color=border_color,
        border_width=border_width,
    )
    material = {
        "add_type": 0,
        "alignment": 1,
        "background_color": "",
        "background_height": 0.14,
        "background_horizontal_offset": 0.0,
        "background_round_radius": 0.0,
        "background_style": 0,
        "background_vertical_offset": 0.0,
        "background_width": 0.14,
        "base_content": "",
        "bold_width": 0.0,
        "border_color": border_color,
        "border_ratio": 0.1,
        "border_width": border_width,
        "check_flag": 7,
        "combo_info": {"text_templates": []},
        "content": content,
        "fixed_width": -1.0,
        "font_category_id": "",
        "font_category_name": "",
        "font_id": "",
        "font_name": "",
        "font_path": "",
        "font_size": font_size,
        "font_title": "",
        "fonts": [],
        "force_apply_line_max_width": True,
        "global_alpha": 1.0,
        "group_id": "",
        "has_shadow": False,
        "id": text_id,
        "initial_scale": 1.0,
        "inner_padding": 0.0,
        "is_rich_text": True,
        "italic_degree": 0,
        "ktv_color": "",
        "language": "",
        "layer_width": 0.0,
        "letter_spacing": 0.0,
        "line_max_width": 0.82,
        "line_spacing": 0.02,
        "multi_language_current": "none",
        "name": "",
        "original_size": [],
        "preset_category": "",
        "preset_category_id": "",
        "preset_has_set_alignment": False,
        "preset_id": "",
        "preset_index": 0,
        "preset_name": "",
        "recognize_task_id": "",
        "recognize_type": 0,
        "relevance_segment": [],
        "shadow_alpha": 0.9,
        "shadow_angle": -45.0,
        "shadow_blur": 8.0,
        "shadow_color": "#000000",
        "shadow_distance": 5.0,
        "shadow_point": {"x": 0.6363961030678928, "y": -0.6363961030678928},
        "shadow_smoothing": 0.45,
        "shape_clip_x": False,
        "shape_clip_y": False,
        "source_input": "",
        "stroke_color": border_color,
        "stroke_width": border_width,
        "style_name": "",
        "sub_type": 0,
        "subtitle_keywords": None,
        "subtitle_template_name": "",
        "text_alpha": 1.0,
        "text_color": text_color,
        "text_curve": None,
        "text_preset_resource_id": "",
        "text_size": 30,
        "text_to_audio_ids": [],
        "type": "subtitle",
        "typesetting": 0,
        "underline": False,
        "underline_offset": 0.22,
        "underline_width": 0.05,
        "use_effect_default_color": False,
        "words": {"end_time": [], "start_time": [], "text": []},
    }
    duration_us = int(subtitle["target_duration_us"])
    segment = {
        "caption_info": None,
        "cartoon": False,
        "clip": base_clip(
            1.0,
            1.0,
            float(subtitle.get("transform_x", 0.0)),
            float(subtitle.get("transform_y", 0.0)),
        ),
        "common_keyframes": [],
        "enable_adjust": False,
        "enable_color_correct_adjust": False,
        "enable_color_curves": False,
        "enable_color_match_adjust": False,
        "enable_color_wheels": False,
        "enable_custom_color": False,
        "enable_lut": False,
        "enable_smart_color_adjust": False,
        "extra_material_refs": [anim_id],
        "group_id": "",
        "hdr_settings": {"intensity": 1.0, "mode": 1, "nits": 1000},
        "id": new_uuid(),
        "intensifies_audio": False,
        "is_placeholder": False,
        "is_tone_modify": False,
        "keyframe_refs": [],
        "last_nonzero_volume": 1.0,
        "material_id": text_id,
        "render_index": render_index,
        "responsive_layout": {
            "horizontal_pos_layout": 0,
            "size_layout": 0,
            "target_follow": "",
            "vertical_pos_layout": 0,
        },
        "reverse": False,
        "source_timerange": {"duration": duration_us, "start": 0},
        "speed": 1.0,
        "target_timerange": {
            "duration": duration_us,
            "start": int(subtitle["target_start_us"]),
        },
        "template_id": "",
        "template_scene": "default",
        "track_attribute": 0,
        "track_render_index": track_render_index,
        "uniform_scale": {"on": True, "value": 1.0},
        "visible": bool(subtitle.get("visible", True)),
        "volume": 1.0,
    }
    return material, segment


def _make_empty_track(track_type: str, segments: list[Any]) -> dict[str, Any]:
    return {
        "attribute": 0,
        "flag": 0,
        "id": new_uuid(),
        "is_default_name": True,
        "name": "",
        "segments": segments,
        "type": track_type,
    }


def build_draft_content(
    normalized_plan: dict[str, Any],
    media_info: dict[str, dict[str, Any]],
    draft_name: str,
    *,
    local_material_ids: Optional[dict[str, str]] = None,
    draft_id: Optional[str] = None,
    now_sec: Optional[int] = None,
) -> tuple[dict[str, Any], str]:
    """构造 draft_content.json 数据与草稿 ID，不做磁盘 IO。"""
    if local_material_ids is None:
        local_material_ids = build_local_material_ids(normalized_plan, media_info)
    if draft_id is None:
        draft_id = new_uuid()
    if now_sec is None:
        now_sec = int(time.time())
    else:
        now_sec = int(now_sec)

    materials = empty_materials()
    tracks: list[dict[str, Any]] = []

    video_tracks = normalized_plan.get("video_tracks") or []
    render_counter = 0
    for track_index, track in enumerate(video_tracks):
        if not isinstance(track, dict):
            continue
        segments = track.get("segments")
        if not isinstance(segments, list):
            segments = []
        # 跳过空叠轨（第 0 条主轨即使空也保留，校验层已保证其非空）
        if track_index > 0 and len(segments) == 0:
            continue
        render_index = render_counter
        render_counter += 1
        built_segments: list[dict[str, Any]] = []
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            abs_path = segment["abs_path"]
            meta = _lookup_media_meta(media_info, abs_path)
            key = _posix_key(abs_path)
            local_material_id = local_material_ids.get(key)
            if not local_material_id:
                raise PlainDraftError(
                    "缺少素材 local_material_id 映射: {}".format(key)
                )
            built_segments.append(
                _build_video_segment(
                    materials=materials,
                    segment=segment,
                    meta=meta,
                    local_material_id=local_material_id,
                    render_index=render_index,
                    track_render_index=render_index,
                )
            )
        track_obj = _make_empty_track("video", built_segments)
        track_obj["attribute"] = 0 if track.get("visible", True) else 2
        tracks.append(track_obj)

    subtitles = normalized_plan.get("subtitles") or []
    if isinstance(subtitles, list) and len(subtitles) > 0:
        text_segments: list[dict[str, Any]] = []
        for subtitle in subtitles:
            if not isinstance(subtitle, dict):
                continue
            material, segment = _build_text_material_and_segment(
                materials,
                subtitle,
                render_index=_SUBTITLE_RENDER_INDEX,
                track_render_index=0,
            )
            materials["texts"].append(material)
            text_segments.append(segment)
        if text_segments:
            text_track = _make_empty_track("text", text_segments)
            text_track["attribute"] = (
                0 if normalized_plan.get("subtitles_visible", True) else 2
            )
            tracks.append(text_track)

    canvas = normalized_plan.get("canvas") or {}
    draft_content = {
        "canvas_config": {
            "height": canvas.get("height"),
            "ratio": canvas.get("ratio"),
            "width": canvas.get("width"),
        },
        "color_space": 0,
        "config": {
            "adjust_max_duration": 18000000,
            "adjust_min_duration": 50000,
            "auto_cut_max_duration": 1800000,
            "auto_cut_min_duration": 50000,
            "caption_max_duration": 18000000,
            "caption_min_duration": 50000,
            "text_max_duration": 18000000,
            "text_min_duration": 50000,
        },
        "cover": None,
        "create_time": now_sec,
        "duration": int(normalized_plan["total_duration_us"]),
        "extra_info": None,
        "fps": float(normalized_plan["fps"]),
        "free_render_index_mode_on": False,
        "id": draft_id,
        "keyframe_graph_list": [],
        "keyframes": {
            "adjusts": [],
            "audios": [],
            "effects": [],
            "filters": [],
            "handwrites": [],
            "stickers": [],
            "texts": [],
            "videos": [],
        },
        "last_modified_platform": dict(PLATFORM_INFO),
        "materials": materials,
        "mutable_config": None,
        "name": draft_name,
        "new_version": "110.0.0",
        "platform": dict(PLATFORM_INFO),
        "project_id": draft_id,
        "render_index_track_mode_on": False,
        "retouch_cover": None,
        "source": "default",
        "static_cover_image_path": "",
        "time_marks": None,
        "tracks": tracks,
        "update_time": now_sec,
        "version": 360000,
    }
    export_range = normalized_plan.get("export_range")
    if isinstance(export_range, dict):
        draft_content["config"]["export_range"] = {
            "start": int(export_range["start_us"]),
            "duration": int(export_range["duration_us"]),
        }
    return draft_content, draft_id


def _unique_media_entries(
    normalized_plan: dict[str, Any],
    media_info: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """按原片路径首次出现顺序去重，返回 [(posix_path, meta), ...]。"""
    entries: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for segment in _iter_plan_segments(normalized_plan):
        raw_abs = segment.get("abs_path")
        if not isinstance(raw_abs, str) or not raw_abs.strip():
            continue
        key = _posix_key(raw_abs)
        if key in seen:
            continue
        seen.add(key)
        meta = _lookup_media_meta(media_info, raw_abs)
        entries.append((key, meta))
    return entries


def _resolve_material_size(meta: dict[str, Any], posix_path: str) -> int:
    """优先取探测到的 file_size_bytes，缺失时尝试 stat，仍失败则返回 0。"""
    raw_size = meta.get("file_size_bytes")
    if raw_size is not None and not isinstance(raw_size, bool):
        try:
            size = int(raw_size)
        except (TypeError, ValueError):
            size = -1
        if size >= 0:
            return size
    try:
        return int(Path(posix_path).stat().st_size)
    except OSError:
        return 0


def build_meta_info(
    output_dir: Any,
    draft_id: str,
    normalized_plan: dict[str, Any],
    media_info: dict[str, dict[str, Any]],
    draft_name: str,
    *,
    local_material_ids: Optional[dict[str, str]] = None,
    draft_root: Optional[Any] = None,
    now_sec: Optional[int] = None,
    now_us: Optional[int] = None,
) -> dict[str, Any]:
    """构造 draft_meta_info.json 数据，不做磁盘 IO。"""
    if local_material_ids is None:
        local_material_ids = build_local_material_ids(normalized_plan, media_info)
    if now_sec is None:
        now_sec = int(time.time())
    else:
        now_sec = int(now_sec)
    if now_us is None:
        now_us = int(time.time() * 1_000_000)
    else:
        now_us = int(now_us)

    total_material_size = 0
    video_meta_entries: list[dict[str, Any]] = []
    for posix_path, meta in _unique_media_entries(normalized_plan, media_info):
        file_path_obj = Path(posix_path)
        total_material_size += _resolve_material_size(meta, posix_path)
        video_meta_entries.append(
            {
                "create_time": now_sec,
                "duration": meta["duration_us"],
                "extra_info": file_path_obj.name,
                "file_Path": posix_path,
                "height": meta["height"],
                "id": local_material_ids[posix_path],
                "import_time": now_sec,
                "import_time_ms": now_us,
                "metetype": "video",
                "roughcut_time_range": {"duration": -1, "start": -1},
                "sub_time_range": {"duration": -1, "start": -1},
                "type": 0,
                "width": meta["width"],
            }
        )

    root = (
        Path(draft_root).resolve()
        if draft_root is not None
        else find_draft_root().resolve()
    )
    return {
        "cloud_package_completed_time": "",
        "draft_cloud_auto_build": False,
        "draft_cloud_auto_build_time": 0,
        "draft_cloud_capcut_purchase_info": "",
        "draft_cloud_last_action_download": False,
        "draft_cloud_materials": [],
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": "draft_cover.jpg",
        "draft_fold_path": Path(output_dir).resolve().as_posix(),
        "draft_id": draft_id,
        "draft_is_ai_shorts": False,
        "draft_is_invisible": False,
        "draft_json_file": "draft_content.json",
        "draft_materials": [
            {"type": 0, "value": video_meta_entries},
            {"type": 1, "value": []},
            {"type": 2, "value": []},
            {"type": 3, "value": []},
            {"type": 6, "value": []},
            {"type": 7, "value": []},
            {"type": 8, "value": []},
        ],
        "draft_name": draft_name,
        "draft_new_version": "",
        "draft_root_path": root.as_posix(),
        "draft_timeline_materials_size_": total_material_size,
        "draft_type": "",
        "draft_removable_storage_device": "",
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_modified": 0,
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_extra_info": None,
        "tm_duration": int(normalized_plan["total_duration_us"]),
    }


def build_virtual_store() -> dict[str, Any]:
    """构造 draft_virtual_store.json 数据。"""
    return {
        "draft_materials": [],
        "draft_materials_copied_info": [],
        "draft_segment_extra_info": [],
        "draft_track_extra_info": [],
    }


def build_agency_config(now_sec: Optional[int] = None) -> dict[str, Any]:
    """构造 draft_agency_config.json 数据。"""
    stamp = int(time.time()) if now_sec is None else int(now_sec)
    return {
        "is_auto_agency_enabled": False,
        "is_auto_agency_popup": False,
        "is_single_wing_agency": False,
        "is_video_agency_enabled": False,
        "last_modify_time": stamp,
        "material_agency_extra_info": {},
        "materials": [],
        "rotation": 0,
        "size": "",
        "version": 1,
    }


def build_draft_settings(now_sec: Optional[int] = None) -> str:
    """构造 draft_settings 文本内容。"""
    stamp = int(time.time()) if now_sec is None else int(now_sec)
    return (
        "[General]\n"
        "cloud_last_modify_platform=windows\n"
        "draft_create_time={0}\n"
        "draft_last_edit_time={0}\n"
        "real_edit_keys=0\n"
        "real_edit_seconds=0\n"
    ).format(stamp)


def _load_verifier():
    """延迟导入同包 verifier.verify_generated_draft；相对导入与同目录直接导入均失败时抛出 PlainDraftError。"""
    try:
        from .verifier import verify_generated_draft  # type: ignore
    except ImportError as exc:
        try:
            here = Path(__file__).resolve().parent
            if str(here) not in sys.path:
                sys.path.insert(0, str(here))
            from verifier import verify_generated_draft  # type: ignore
        except ImportError:
            raise PlainDraftError(
                "无法加载写后自校验模块 verifier.verify_generated_draft: {}".format(
                    exc
                )
            ) from exc
    return verify_generated_draft


def _collect_verifier_errors(result: Any) -> list[str]:
    if result is None:
        return []
    if isinstance(result, dict):
        errors = result.get("errors", [])
    elif hasattr(result, "errors"):
        errors = result.errors
    else:
        errors = result
    if errors is None:
        return []
    if isinstance(errors, str):
        return [errors]
    try:
        return [str(item) for item in errors]
    except TypeError:
        return [str(errors)]


def _is_nonempty_alert(value: Any) -> bool:
    """判断 exposure_alert 是否为非空/非 false 的命中值。"""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return False
        return value != 0
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return bool(value)


def _safe_finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def collect_pending_refinements(
    normalized_plan: dict[str, Any],
) -> list[dict[str, Any]]:
    """汇总需要用户授权后进入引擎 2 精修的片段清单。"""
    pending: list[dict[str, Any]] = []
    tracks = normalized_plan.get("video_tracks")
    if not isinstance(tracks, list):
        return pending
    export_range = normalized_plan.get("export_range")
    for track_index, track in enumerate(tracks):
        if not isinstance(track, dict):
            continue
        track_name = track.get("name")
        if not isinstance(track_name, str) or not track_name.strip():
            track_name = (
                "main" if track_index == 0 else "overlay_{}".format(track_index)
            )
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        for seg_index, segment in enumerate(segments):
            if not isinstance(segment, dict):
                continue
            if not _is_segment_in_visible_export_zone(
                track, segment, export_range
            ):
                continue
            reasons: list[str] = []
            if segment.get("needs_stabilize") is True:
                reasons.append("needs_stabilize: 疑似高频抖动，建议引擎 2 防抖精修")
            if _is_nonempty_alert(segment.get("exposure_alert")):
                reasons.append(
                    "exposure_alert={!r}: 命中曝光告警".format(
                        segment.get("exposure_alert")
                    )
                )
            delta_ev = _safe_finite_float(segment.get("exposure_delta_ev"))
            if delta_ev is not None and abs(delta_ev) >= 0.6:
                reasons.append(
                    "exposure_delta_ev={}: 曝光偏差超过 ±0.6EV".format(delta_ev)
                )
            exposure_ev = _safe_finite_float(segment.get("exposure_ev"))
            if exposure_ev is not None and abs(exposure_ev) >= 1.0:
                reasons.append(
                    "exposure_ev={}: 曝光偏差超过 ±1EV".format(exposure_ev)
                )
            if not reasons:
                continue
            raw_name = segment.get("name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                abs_path = segment.get("abs_path")
                raw_name = Path(str(abs_path)).name if abs_path else ""
            raw_start = segment.get("target_start_us")
            if isinstance(raw_start, (int, float)) and not isinstance(raw_start, bool):
                start_sec = round(float(raw_start) / 1000000.0, 3)
            else:
                start_sec = 0.0
            pending.append(
                {
                    "track": track_name,
                    "segment_index": seg_index,
                    "name": raw_name,
                    "target_start_sec": start_sec,
                    "reasons": reasons,
                }
            )
    return pending


def _handoff_role_is_backup(role: Any) -> bool:
    if isinstance(role, str):
        return role.strip().lower().replace(" ", "_") in _BACKUP_ROLE_KEYS
    return False


def _handoff_as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _handoff_sec(value_us: int) -> float:
    return round(float(value_us) / 1_000_000.0, 3)


def _zone_time_us(obj: Any, base: str) -> Optional[int]:
    """读取 {base}_us 或 {base}_sec 时间字段并统一换算为微秒。"""
    if not isinstance(obj, dict):
        return None
    raw_us = obj.get("{}_us".format(base))
    if isinstance(raw_us, int) and not isinstance(raw_us, bool):
        return raw_us
    raw_sec = obj.get("{}_sec".format(base))
    if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool):
        try:
            number = float(raw_sec)
        except (OverflowError, ValueError):
            return None
        if math.isfinite(number):
            return int(round(number * 1_000_000.0))
    return None


def _is_segment_in_visible_export_zone(
    track: Any,
    segment: Any,
    export_range: Any,
) -> bool:
    """判断片段是否属于正片可见导出选区（剔除隐藏轨/备胎/右侧备选池）。"""
    if not isinstance(track, dict) or not isinstance(segment, dict):
        return False
    if track.get("visible") is False:
        return False
    if _handoff_role_is_backup(track.get("role")):
        return False
    track_name = track.get("name")
    if isinstance(track_name, str) and track_name.strip().lower() == "backup_pool":
        return False
    if segment.get("visible") is False:
        return False
    if _handoff_role_is_backup(segment.get("role")):
        return False
    if isinstance(export_range, dict):
        er_start = _zone_time_us(export_range, "start")
        er_duration = _zone_time_us(export_range, "duration")
        if er_duration is None:
            er_end_raw = _zone_time_us(export_range, "end")
            if (
                er_start is not None
                and er_end_raw is not None
                and er_end_raw > er_start
            ):
                er_duration = er_end_raw - er_start
        if (
            er_start is not None
            and er_start >= 0
            and er_duration is not None
            and er_duration > 0
        ):
            er_end = er_start + er_duration
            seg_start = _zone_time_us(segment, "target_start")
            if seg_start is None:
                seg_start = 0
            seg_duration = _zone_time_us(segment, "target_duration")
            if seg_duration is None:
                seg_duration = _zone_time_us(segment, "source_duration")
            if seg_duration is None:
                seg_duration = 0
            seg_end = seg_start + seg_duration
            if not (seg_start < er_end and seg_end > er_start):
                return False
    return True


def build_handoff_map(
    draft_content: dict[str, Any],
    normalized_plan: dict[str, Any],
    output_dir: Any,
    *,
    pending_refinements: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """构造明文交接地图（纯函数，不做磁盘 IO），供草稿转密文后精准定位。"""
    export_range = normalized_plan.get("export_range")
    export_range_info: Optional[dict[str, float]] = None
    export_end_us: Optional[int] = None
    if isinstance(export_range, dict):
        er_start = _handoff_as_int(export_range.get("start_us"))
        er_duration = _handoff_as_int(export_range.get("duration_us"))
        if er_duration > 0:
            export_end_us = er_start + er_duration
            export_range_info = {
                "start_sec": _handoff_sec(er_start),
                "duration_sec": _handoff_sec(er_duration),
                "end_sec": _handoff_sec(er_start + er_duration),
            }

    materials = draft_content.get("materials")
    materials_dict = materials if isinstance(materials, dict) else {}
    video_materials_by_id: dict[str, dict[str, Any]] = {}
    for item in materials_dict.get("videos") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            video_materials_by_id[item["id"]] = item
    text_materials_by_id: dict[str, dict[str, Any]] = {}
    for item in materials_dict.get("texts") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            text_materials_by_id[item["id"]] = item

    draft_tracks_raw = draft_content.get("tracks")
    draft_tracks = draft_tracks_raw if isinstance(draft_tracks_raw, list) else []
    draft_video_tracks = [
        track
        for track in draft_tracks
        if isinstance(track, dict) and track.get("type") == "video"
    ]

    plan_tracks = normalized_plan.get("video_tracks")
    plan_entries: list[tuple[int, dict[str, Any], list[Any]]] = []
    if isinstance(plan_tracks, list):
        for track_index, track in enumerate(plan_tracks):
            if not isinstance(track, dict):
                continue
            segments = track.get("segments")
            if not isinstance(segments, list):
                segments = []
            if track_index > 0 and len(segments) == 0:
                continue
            plan_entries.append((track_index, track, segments))

    video_tracks_out: list[dict[str, Any]] = []
    backup_segments: list[dict[str, Any]] = []
    for pos, (track_index, plan_track, plan_segments) in enumerate(plan_entries):
        draft_track = (
            draft_video_tracks[pos]
            if pos < len(draft_video_tracks)
            else {}
        )
        draft_segments_raw = draft_track.get("segments")
        draft_segments = (
            draft_segments_raw if isinstance(draft_segments_raw, list) else []
        )
        raw_track_name = plan_track.get("name")
        if isinstance(raw_track_name, str) and raw_track_name.strip():
            track_name = raw_track_name
        else:
            raw_draft_name = draft_track.get("name")
            if isinstance(raw_draft_name, str) and raw_draft_name.strip():
                track_name = raw_draft_name
            else:
                track_name = "main" if track_index == 0 else "overlay_{}".format(track_index)
        track_visible = plan_track.get("visible") is not False

        segments_out: list[dict[str, Any]] = []
        for seg_index, plan_seg in enumerate(plan_segments):
            if not isinstance(plan_seg, dict):
                continue
            draft_seg = (
                draft_segments[seg_index]
                if seg_index < len(draft_segments)
                and isinstance(draft_segments[seg_index], dict)
                else {}
            )
            material_id = draft_seg.get("material_id")
            if not isinstance(material_id, str):
                material_id = None
            material = video_materials_by_id.get(material_id, {}) if material_id else {}

            raw_abs = plan_seg.get("abs_path")
            if not isinstance(raw_abs, str) or not raw_abs.strip():
                raw_abs = material.get("path")
            path_posix = (
                _posix_key(raw_abs)
                if isinstance(raw_abs, str) and raw_abs.strip()
                else ""
            )
            seg_name = plan_seg.get("name")
            if not isinstance(seg_name, str) or not seg_name.strip():
                material_name = material.get("material_name")
                seg_name = (
                    material_name
                    if isinstance(material_name, str) and material_name.strip()
                    else (Path(path_posix).name if path_posix else "片段#{}".format(seg_index))
                )
            role = plan_seg.get("role")
            if not isinstance(role, str) or not role.strip():
                role = "main" if track_index == 0 else "overlay"

            src_range = (
                draft_seg.get("source_timerange")
                if isinstance(draft_seg.get("source_timerange"), dict)
                else {}
            )
            tgt_range = (
                draft_seg.get("target_timerange")
                if isinstance(draft_seg.get("target_timerange"), dict)
                else {}
            )
            source_start_us = _handoff_as_int(
                plan_seg.get("source_start_us"),
                _handoff_as_int(src_range.get("start")),
            )
            source_duration_us = _handoff_as_int(
                plan_seg.get("source_duration_us"),
                _handoff_as_int(src_range.get("duration")),
            )
            target_start_us = _handoff_as_int(
                plan_seg.get("target_start_us"),
                _handoff_as_int(tgt_range.get("start")),
            )
            target_duration_us = _handoff_as_int(
                plan_seg.get("target_duration_us"),
                _handoff_as_int(tgt_range.get("duration")),
            )
            is_backup = _handoff_role_is_backup(role) or (
                export_end_us is not None and target_start_us >= export_end_us
            )
            volume_raw = plan_seg.get("volume", 1.0)
            volume = (
                float(volume_raw)
                if isinstance(volume_raw, (int, float))
                and not isinstance(volume_raw, bool)
                else 1.0
            )
            bucket = plan_seg.get("bucket")
            seg_out = {
                "segment_index": seg_index,
                "segment_id": draft_seg.get("id"),
                "material_id": material_id,
                "name": seg_name,
                "path": path_posix,
                "role": role,
                "bucket": bucket,
                "visible": bool(plan_seg.get("visible", True)),
                "mute": bool(plan_seg.get("mute", False)),
                "volume": volume,
                "is_backup": bool(is_backup),
                "source_start_sec": _handoff_sec(source_start_us),
                "source_duration_sec": _handoff_sec(source_duration_us),
                "source_end_sec": _handoff_sec(source_start_us + source_duration_us),
                "target_start_sec": _handoff_sec(target_start_us),
                "target_duration_sec": _handoff_sec(target_duration_us),
                "target_end_sec": _handoff_sec(target_start_us + target_duration_us),
            }
            segments_out.append(seg_out)
            if is_backup:
                backup_segments.append(
                    {
                        "track_index": track_index,
                        "track_name": track_name,
                        "segment_index": seg_index,
                        "segment_id": draft_seg.get("id"),
                        "name": seg_name,
                        "path": path_posix,
                        "bucket": bucket,
                        "target_start_sec": seg_out["target_start_sec"],
                        "target_duration_sec": seg_out["target_duration_sec"],
                    }
                )
        video_tracks_out.append(
            {
                "track_index": track_index,
                "name": track_name,
                "visible": track_visible,
                "segments": segments_out,
            }
        )

    subtitles_out: list[dict[str, Any]] = []
    plan_subtitles_raw = normalized_plan.get("subtitles")
    plan_subtitles = (
        plan_subtitles_raw if isinstance(plan_subtitles_raw, list) else []
    )
    text_track_segments: list[dict[str, Any]] = []
    for track in draft_tracks:
        if isinstance(track, dict) and track.get("type") == "text":
            raw_segments = track.get("segments")
            if isinstance(raw_segments, list):
                text_track_segments = [
                    seg for seg in raw_segments if isinstance(seg, dict)
                ]
            break
    for sub_index, draft_seg in enumerate(text_track_segments):
        plan_sub = (
            plan_subtitles[sub_index]
            if sub_index < len(plan_subtitles)
            and isinstance(plan_subtitles[sub_index], dict)
            else {}
        )
        text = plan_sub.get("text")
        if not isinstance(text, str) or not text:
            material = text_materials_by_id.get(draft_seg.get("material_id"), {})
            content = material.get("content")
            if isinstance(content, str):
                try:
                    parsed_content = json.loads(content)
                except (TypeError, ValueError):
                    parsed_content = None
                if (
                    isinstance(parsed_content, dict)
                    and isinstance(parsed_content.get("text"), str)
                ):
                    text = parsed_content["text"]
        if not isinstance(text, str):
            text = ""
        tgt_range = (
            draft_seg.get("target_timerange")
            if isinstance(draft_seg.get("target_timerange"), dict)
            else {}
        )
        start_us = _handoff_as_int(
            tgt_range.get("start"),
            _handoff_as_int(plan_sub.get("target_start_us")),
        )
        duration_us = _handoff_as_int(
            tgt_range.get("duration"),
            _handoff_as_int(plan_sub.get("target_duration_us")),
        )
        subtitles_out.append(
            {
                "subtitle_index": sub_index,
                "segment_id": draft_seg.get("id"),
                "text": text,
                "visible": bool(
                    plan_sub.get("visible", draft_seg.get("visible", True))
                ),
                "target_start_sec": _handoff_sec(start_us),
                "target_duration_sec": _handoff_sec(duration_us),
                "target_end_sec": _handoff_sec(start_us + duration_us),
            }
        )

    canvas_config = draft_content.get("canvas_config")
    canvas_raw = (
        canvas_config if isinstance(canvas_config, dict) else {}
    )
    plan_canvas = normalized_plan.get("canvas")
    plan_canvas_dict = plan_canvas if isinstance(plan_canvas, dict) else {}
    canvas_out = {
        "width": canvas_raw.get("width", plan_canvas_dict.get("width")),
        "height": canvas_raw.get("height", plan_canvas_dict.get("height")),
        "ratio": canvas_raw.get("ratio", plan_canvas_dict.get("ratio")),
    }

    raw_fps = draft_content.get("fps")
    if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)):
        raw_fps = normalized_plan.get("fps", 0.0)
    total_duration_us = _handoff_as_int(
        draft_content.get("duration"),
        _handoff_as_int(normalized_plan.get("total_duration_us")),
    )
    if pending_refinements is None:
        pending_out = collect_pending_refinements(normalized_plan)
    else:
        pending_out = [
            dict(item) for item in pending_refinements if isinstance(item, dict)
        ]

    return {
        "schema_version": "1.0",
        "draft_name": draft_content.get("name"),
        "draft_id": draft_content.get("id"),
        "output_dir": Path(output_dir).resolve().as_posix(),
        "canvas": canvas_out,
        "fps": float(raw_fps),
        "total_duration_sec": _handoff_sec(total_duration_us),
        "export_range": export_range_info,
        "video_tracks": video_tracks_out,
        "subtitles": subtitles_out,
        "backup_segments": backup_segments,
        "pending_refinements": pending_out,
    }


def build_and_write_draft(
    plan: Any,
    *,
    draft_root: Optional[Any] = None,
    output_parent: Optional[Any] = None,
    media_prober: Any = None,
    base_dir: Optional[Any] = None,
    now: Any = None,
    verify: bool = True,
) -> DraftBuildResult:
    """校验计划 → 新建唯一草稿目录 → 写入 5 个明文草稿文件 → 可选自校验。"""
    # ① 前置校验：不通过直接抛 PlanValidationError，绝不创建任何目录
    normalized_plan, media_info = validate_or_raise(
        plan, media_prober=media_prober, base_dir=base_dir
    )

    # ② 确定草稿根目录与输出父目录
    root = Path(draft_root).resolve() if draft_root is not None else find_draft_root().resolve()
    parent = Path(output_parent).resolve() if output_parent is not None else root

    # ③ 生成带唯一时间戳后缀的草稿名
    unique_name = make_unique_draft_name(
        normalized_plan["draft_name"], parent_dir=parent, now=now
    )

    # ④ 创建全新草稿目录（永不覆盖、永不触碰 root_meta_info.json）
    output_dir = prepare_new_draft_dir(parent / unique_name, draft_root=root)

    # ⑤ 构造并写入 5 个标准文件
    local_material_ids = build_local_material_ids(normalized_plan, media_info)
    stamp_sec = int(time.time())
    draft_content, draft_id = build_draft_content(
        normalized_plan,
        media_info,
        unique_name,
        local_material_ids=local_material_ids,
        now_sec=stamp_sec,
    )
    meta_info = build_meta_info(
        output_dir,
        draft_id,
        normalized_plan,
        media_info,
        unique_name,
        local_material_ids=local_material_ids,
        draft_root=root,
        now_sec=stamp_sec,
    )

    files = list(GENERATED_FILES)
    for filename in files:
        target = output_dir / filename
        if filename == "draft_content.json":
            payload: Any = draft_content
        elif filename == "draft_meta_info.json":
            payload = meta_info
        elif filename == "draft_virtual_store.json":
            payload = build_virtual_store()
        elif filename == "draft_agency_config.json":
            payload = build_agency_config(now_sec=stamp_sec)
        elif filename == "draft_settings":
            payload = build_draft_settings(now_sec=stamp_sec)
        else:  # pragma: no cover - GENERATED_FILES 固定为 5 个文件
            raise PlainDraftError("未知的草稿标准文件: {}".format(filename))
        if filename == "draft_settings":
            write_utf8_no_bom(target, payload)
        else:
            write_json(target, payload)

    video_tracks_written = [
        track for track in draft_content["tracks"] if track.get("type") == "video"
    ]
    video_segment_count = sum(
        len(track.get("segments") or []) for track in video_tracks_written
    )
    subtitle_count = len(
        [
            item
            for item in (normalized_plan.get("subtitles") or [])
            if isinstance(item, dict)
        ]
    )

    # ⑥ 可选校验
    verified = False
    if verify:
        verifier = _load_verifier()
        if verifier is None:
            raise PlainDraftError(
                "启用写后自校验但未能加载 verifier.verify_generated_draft"
            )
        result = verifier(
            output_dir,
            normalized_plan=normalized_plan,
            media_info=media_info,
            expected_draft_name=unique_name,
        )
        errors = _collect_verifier_errors(result)
        if errors:
            details = "\n".join(
                "  {}. {}".format(index, message)
                for index, message in enumerate(errors, start=1)
            )
            raise PlainDraftError(
                "生成后草稿自校验失败（共 {} 项错误）：\n{}".format(
                    len(errors), details
                )
            )
        verified = True

    handoff_map = build_handoff_map(draft_content, normalized_plan, output_dir)
    handoff_map_path = output_dir / HANDOFF_MAP_FILENAME
    write_json(handoff_map_path, handoff_map)

    return DraftBuildResult(
        draft_name=unique_name,
        draft_id=draft_id,
        output_dir=output_dir,
        files=files,
        video_track_count=len(video_tracks_written),
        video_segment_count=video_segment_count,
        subtitle_count=subtitle_count,
        total_duration_us=int(normalized_plan["total_duration_us"]),
        fps=float(normalized_plan["fps"]),
        unique_media_count=len(local_material_ids),
        verified=verified,
        pending_refinements=collect_pending_refinements(normalized_plan),
        handoff_map_path=handoff_map_path,
    )
