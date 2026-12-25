#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""明文草稿结构与 P0-8 防拒连双 JSON 一致性校验器（100% Python 标准库）。

verify_generated_draft(...) 返回错误消息列表，空列表代表全部校验通过。
本模块只做只读校验，不修改任何草稿文件。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

try:
    from .guards import (
        DRAFT_PLAINTEXT,
        GENERATED_FILES,
        inspect_draft_state,
        read_utf8_no_bom,
    )
    from .engine import REQUIRED_MATERIAL_KEYS, REQUIRED_TOP_LEVEL_KEYS
except ImportError:  # 兼容直接脚本/单文件导入
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from guards import (  # type: ignore
        DRAFT_PLAINTEXT,
        GENERATED_FILES,
        inspect_draft_state,
        read_utf8_no_bom,
    )
    from engine import (  # type: ignore
        REQUIRED_MATERIAL_KEYS,
        REQUIRED_TOP_LEVEL_KEYS,
    )

__all__ = [
    "UPPER_UUID_RE",
    "verify_generated_draft",
]

UPPER_UUID_RE = re.compile(
    r"^[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}$"
)

_ELEMENT_ARRAYS = (
    "videos",
    "speeds",
    "canvases",
    "sound_channel_mappings",
    "material_animations",
    "texts",
)
_VIDEO_REF_KINDS = (
    "speeds",
    "canvases",
    "sound_channel_mappings",
    "material_animations",
)
_VIRTUAL_STORE_ARRAYS = (
    "draft_materials",
    "draft_materials_copied_info",
    "draft_segment_extra_info",
    "draft_track_extra_info",
)


def _is_upper_uuid(value: Any) -> bool:
    return isinstance(value, str) and bool(UPPER_UUID_RE.match(value))


def _num_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    try:
        return float(left) == float(right)
    except (TypeError, ValueError, OverflowError):
        return False


def _lookup_media_info(
    media_info: Any, raw_path: str
) -> Optional[dict[str, Any]]:
    if not isinstance(media_info, dict):
        return None
    direct = media_info.get(raw_path)
    if isinstance(direct, dict):
        return direct
    try:
        target = Path(raw_path).as_posix()
    except (TypeError, ValueError):
        return None
    for key, value in media_info.items():
        if not isinstance(value, dict):
            continue
        try:
            key_posix = Path(str(key)).as_posix()
        except (TypeError, ValueError):
            continue
        if key_posix == target:
            return value
    return None


def _check_timerange(
    segment: dict[str, Any],
    field: str,
    plan: dict[str, Any],
    start_key: str,
    duration_key: str,
    label: str,
    errors: list[str],
) -> None:
    timerange = segment.get(field)
    if not isinstance(timerange, dict):
        errors.append("{} 缺少 {} 对象".format(label, field))
        return
    if not _num_equal(timerange.get("start"), plan.get(start_key)):
        errors.append(
            "{} 的 {}.start={!r} 与计划 {}={!r} 不一致".format(
                label, field, timerange.get("start"), start_key, plan.get(start_key)
            )
        )
    if not _num_equal(timerange.get("duration"), plan.get(duration_key)):
        errors.append(
            "{} 的 {}.duration={!r} 与计划 {}={!r} 不一致".format(
                label,
                field,
                timerange.get("duration"),
                duration_key,
                plan.get(duration_key),
            )
        )


def verify_generated_draft(
    output_dir: Any,
    *,
    normalized_plan: Optional[dict[str, Any]] = None,
    media_info: Optional[dict[str, dict[str, Any]]] = None,
    expected_draft_name: Optional[str] = None,
) -> list[str]:
    """校验生成的 5 个明文草稿文件；返回错误消息列表，空列表代表 100% 通过。"""
    errors: list[str] = []
    output_path = Path(output_dir)

    # ------------------------------------------------------------ a) 文件存在 / 无 BOM / JSON / 明文状态
    try:
        state_obj = inspect_draft_state(output_dir)
        state = getattr(state_obj, "state", None)
    except Exception as exc:  # noqa: BLE001
        state = None
        errors.append(
            "无法判定草稿明文状态：{}: {}".format(type(exc).__name__, exc)
        )
    if state is not None and state != DRAFT_PLAINTEXT:
        errors.append(
            "草稿状态不是明文（期望 {}，实际 {}）".format(DRAFT_PLAINTEXT, state)
        )

    loaded_texts: dict[str, str] = {}
    parsed_json: dict[str, dict[str, Any]] = {}
    for filename in GENERATED_FILES:
        file_path = output_path / filename
        try:
            is_file = file_path.is_file()
        except OSError:
            is_file = False
        if not is_file:
            errors.append("缺少标准草稿文件: {}".format(filename))
            continue
        try:
            text = read_utf8_no_bom(file_path)
        except ValueError as exc:
            errors.append("{} 不是 UTF-8 无 BOM 文本: {}".format(filename, exc))
            continue
        except OSError as exc:
            errors.append(
                "无法读取 {}：{}: {}".format(filename, type(exc).__name__, exc)
            )
            continue
        loaded_texts[filename] = text
        if filename.endswith(".json"):
            try:
                data = json.loads(text)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append("{} 不是合法 JSON: {}".format(filename, exc))
                continue
            if not isinstance(data, dict):
                errors.append(
                    "{} 顶层必须是 JSON 对象，当前为 {}".format(
                        filename, type(data).__name__
                    )
                )
                continue
            parsed_json[filename] = data

    draft_content = parsed_json.get("draft_content.json")
    draft_meta = parsed_json.get("draft_meta_info.json")
    virtual_store = parsed_json.get("draft_virtual_store.json")
    agency_config = parsed_json.get("draft_agency_config.json")
    settings_text = loaded_texts.get("draft_settings")

    # ------------------------------------------------------------ b) 顶层与 materials 必填键
    materials: dict[str, Any] = {}
    if draft_content is not None:
        missing_top = [
            key for key in REQUIRED_TOP_LEVEL_KEYS if key not in draft_content
        ]
        if missing_top:
            errors.append(
                "draft_content.json 缺少顶层字段: {}".format(
                    ", ".join(missing_top)
                )
            )
        raw_materials = draft_content.get("materials")
        if not isinstance(raw_materials, dict):
            errors.append("draft_content.json 的 materials 必须是对象（dict）")
        else:
            materials = raw_materials
            for key in REQUIRED_MATERIAL_KEYS:
                if key not in materials:
                    errors.append(
                        "draft_content.json 的 materials 缺少字段: {}".format(key)
                    )
                elif not isinstance(materials[key], list):
                    errors.append(
                        "draft_content.json 的 materials.{} 必须是列表（list）".format(
                            key
                        )
                    )
    else:
        errors.append("无法校验 draft_content.json（文件缺失或不可解析）")

    # ------------------------------------------------------------ c) 素材数组 id 大写 UUID 且组内唯一
    group_ids: dict[str, set[str]] = {name: set() for name in _ELEMENT_ARRAYS}
    group_by_id: dict[str, dict[str, dict[str, Any]]] = {
        name: {} for name in _ELEMENT_ARRAYS
    }
    for array_name in _ELEMENT_ARRAYS:
        array = materials.get(array_name) if isinstance(materials, dict) else None
        if not isinstance(array, list):
            continue
        seen_ids: set[str] = set()
        for index, item in enumerate(array):
            label = "materials.{}[{}]".format(array_name, index)
            if not isinstance(item, dict):
                errors.append("{} 必须是对象（dict）".format(label))
                continue
            item_id = item.get("id")
            if not _is_upper_uuid(item_id):
                errors.append(
                    "{} 的 id 必须是大写 UUID（当前值：{!r}）".format(label, item_id)
                )
                continue
            if item_id in seen_ids:
                errors.append("{} 的 id 组内重复: {}".format(label, item_id))
                continue
            seen_ids.add(item_id)
            group_ids[array_name].add(item_id)
            group_by_id[array_name][item_id] = item

    videos_list = materials.get("videos") if isinstance(materials, dict) else None
    if isinstance(materials, dict) and not isinstance(videos_list, list):
        videos_list = []

    # ------------------------------------------------------------ d) P0-8 防拒连双 JSON 强一致
    meta_by_path: dict[str, dict[str, Any]] = {}
    meta_ids: set[str] = set()
    if draft_meta is not None:
        draft_materials = draft_meta.get("draft_materials")
        if not isinstance(draft_materials, list):
            errors.append("draft_meta_info.json 的 draft_materials 必须是列表")
        else:
            if draft_materials:
                first = draft_materials[0]
                if not isinstance(first, dict) or first.get("type") != 0:
                    errors.append(
                        "draft_meta_info.json 的 draft_materials[0] 必须是 type==0 的素材条目"
                    )
            type0_entry: Optional[dict[str, Any]] = None
            for entry in draft_materials:
                if isinstance(entry, dict) and entry.get("type") == 0:
                    type0_entry = entry
                    break
            if type0_entry is None:
                errors.append(
                    "draft_meta_info.json 的 draft_materials 缺少 type==0 条目"
                )
            else:
                meta_value = type0_entry.get("value")
                if not isinstance(meta_value, list):
                    errors.append(
                        "draft_meta_info.json 的 draft_materials[type==0].value 必须是列表"
                    )
                else:
                    for index, entry in enumerate(meta_value):
                        label = "draft_meta_info.draft_materials[0].value[{}]".format(
                            index
                        )
                        if not isinstance(entry, dict):
                            errors.append("{} 必须是对象（dict）".format(label))
                            continue
                        file_path = entry.get("file_Path")
                        path_key: Optional[str] = None
                        if not isinstance(file_path, str) or not file_path.strip():
                            errors.append(
                                "{} 的 file_Path 必须是非空字符串".format(label)
                            )
                        else:
                            path_key = Path(file_path).as_posix()
                            if path_key in meta_by_path:
                                errors.append(
                                    "{} 的 file_Path 重复: {}".format(label, file_path)
                                )
                            else:
                                meta_by_path[path_key] = entry
                            expected_extra = Path(file_path).name
                            if entry.get("extra_info") != expected_extra:
                                errors.append(
                                    "{} 的 extra_info={!r} 必须等于 Path(file_Path).name={!r}".format(
                                        label,
                                        entry.get("extra_info"),
                                        expected_extra,
                                    )
                                )
                        entry_id = entry.get("id")
                        if not _is_upper_uuid(entry_id):
                            errors.append(
                                "{} 的 id 必须是大写 UUID（当前值：{!r}）".format(
                                    label, entry_id
                                )
                            )
                        elif entry_id in meta_ids:
                            errors.append(
                                "{} 的 id 重复: {}".format(label, entry_id)
                            )
                        else:
                            meta_ids.add(entry_id)

    video_paths: set[str] = set()
    if draft_content is not None and isinstance(videos_list, list):
        for index, video in enumerate(videos_list):
            label = "materials.videos[{}]".format(index)
            if not isinstance(video, dict):
                errors.append("{} 必须是对象（dict）".format(label))
                continue
            raw_path = video.get("path")
            path_key: Optional[str] = None
            meta_entry: Optional[dict[str, Any]] = None
            if not isinstance(raw_path, str) or not raw_path.strip():
                errors.append("{} 的 path 必须是非空字符串".format(label))
            else:
                path_key = Path(raw_path).as_posix()
                video_paths.add(path_key)
                meta_entry = meta_by_path.get(path_key)
                if draft_meta is not None and meta_entry is None:
                    errors.append(
                        "{} 的 path 未在 draft_meta_info 的 type==0 素材表中找到: {}".format(
                            label, raw_path
                        )
                    )

            if meta_entry is not None:
                for field in ("duration", "width", "height"):
                    if video.get(field) != meta_entry.get(field):
                        errors.append(
                            "{} 的 {}={!r} 与 meta 条目 {}={!r} 不一致".format(
                                label,
                                field,
                                video.get(field),
                                field,
                                meta_entry.get(field),
                            )
                        )
                if video.get("path") != meta_entry.get("file_Path"):
                    errors.append(
                        "{} 的 path={!r} 与 meta 条目 file_Path={!r} 不一致".format(
                            label, video.get("path"), meta_entry.get("file_Path")
                        )
                    )
                if video.get("material_name") != meta_entry.get("extra_info"):
                    errors.append(
                        "{} 的 material_name={!r} 与 meta 条目 extra_info={!r} 不一致".format(
                            label,
                            video.get("material_name"),
                            meta_entry.get("extra_info"),
                        )
                    )

            local_material_id = video.get("local_material_id")
            if not _is_upper_uuid(local_material_id):
                errors.append(
                    "{} 的 local_material_id 必须是大写 UUID（当前值：{!r}）".format(
                        label, local_material_id
                    )
                )
            elif meta_entry is not None and local_material_id != meta_entry.get("id"):
                errors.append(
                    "{} 的 local_material_id={!r} 必须严格等于对应 meta 条目 id={!r}".format(
                        label, local_material_id, meta_entry.get("id")
                    )
                )

            has_audio = video.get("has_audio")
            if not isinstance(has_audio, bool):
                errors.append(
                    "{} 的 has_audio 必须是 bool（当前值：{!r}）".format(
                        label, has_audio
                    )
                )

            if media_info is not None and isinstance(raw_path, str) and raw_path.strip():
                probed = _lookup_media_info(media_info, raw_path)
                if probed is None:
                    errors.append(
                        "{} 在 media_info 中缺少对应探测信息: {}".format(
                            label, raw_path
                        )
                    )
                else:
                    if not _num_equal(video.get("duration"), probed.get("duration_us")):
                        errors.append(
                            "{} 的 duration={!r} 与探测 duration_us={!r} 不一致".format(
                                label, video.get("duration"), probed.get("duration_us")
                            )
                        )
                    if not _num_equal(video.get("width"), probed.get("width")):
                        errors.append(
                            "{} 的 width={!r} 与探测显示宽度={!r} 不一致".format(
                                label, video.get("width"), probed.get("width")
                            )
                        )
                    if not _num_equal(video.get("height"), probed.get("height")):
                        errors.append(
                            "{} 的 height={!r} 与探测显示高度={!r} 不一致".format(
                                label, video.get("height"), probed.get("height")
                            )
                        )
                    if video.get("has_audio") is not bool(probed.get("has_audio")):
                        errors.append(
                            "{} 的 has_audio={!r} 与真实探测值={!r} 不一致".format(
                                label,
                                video.get("has_audio"),
                                bool(probed.get("has_audio")),
                            )
                        )

        if draft_meta is not None and isinstance(videos_list, list):
            meta_paths = set(meta_by_path.keys())
            only_in_meta = sorted(meta_paths - video_paths)
            only_in_videos = sorted(video_paths - meta_paths)
            if only_in_meta:
                errors.append(
                    "meta 素材表存在但 materials.videos 缺失的路径: {}".format(
                        ", ".join(only_in_meta)
                    )
                )
            if only_in_videos:
                errors.append(
                    "materials.videos 存在但 meta 素材表缺失的路径: {}".format(
                        ", ".join(only_in_videos)
                    )
                )

    # ------------------------------------------------------------ e) 轨道与片段引用完整性
    tracks = draft_content.get("tracks") if draft_content is not None else None
    if draft_content is not None and not isinstance(tracks, list):
        errors.append("draft_content.json 的 tracks 必须是列表")
    track_list: list[Any] = tracks if isinstance(tracks, list) else []

    ref_usage: dict[str, str] = {}

    def _track_ref_use(ref: str, owner: str) -> None:
        if not isinstance(ref, str):
            return
        previous = ref_usage.get(ref)
        if previous is None:
            ref_usage[ref] = owner
        elif previous != owner:
            errors.append(
                "引用 ID {} 被多个片段共用（{} 与 {}）".format(ref, previous, owner)
            )

    video_track_total = 0
    for track_index, track in enumerate(track_list):
        if not isinstance(track, dict):
            errors.append("tracks[{}] 必须是对象（dict）".format(track_index))
            continue
        track_type = track.get("type")
        segments = track.get("segments")
        if not isinstance(segments, list):
            errors.append(
                "tracks[{}] 的 segments 必须是列表".format(track_index)
            )
            segments = []
        if track_type == "video":
            video_track_total += 1
            for seg_index, segment in enumerate(segments):
                label = "tracks[{}].segments[{}]".format(track_index, seg_index)
                if not isinstance(segment, dict):
                    errors.append("{} 必须是对象（dict）".format(label))
                    continue
                material_id = segment.get("material_id")
                if not isinstance(material_id, str) or material_id not in group_ids["videos"]:
                    errors.append(
                        "{} 的 material_id={!r} 未指向存在的 videos 素材".format(
                            label, material_id
                        )
                    )
                refs = segment.get("extra_material_refs")
                if not isinstance(refs, list):
                    errors.append(
                        "{} 的 extra_material_refs 必须是列表".format(label)
                    )
                    continue
                if len(refs) != 4:
                    errors.append(
                        "{} 的 extra_material_refs 必须恰好 4 个（当前 {} 个）".format(
                            label, len(refs)
                        )
                    )
                if not all(isinstance(ref, str) for ref in refs):
                    errors.append(
                        "{} 的 extra_material_refs 必须全部是字符串 ID".format(label)
                    )
                if len(set(ref for ref in refs if isinstance(ref, str))) != len(
                    [ref for ref in refs if isinstance(ref, str)]
                ):
                    errors.append(
                        "{} 的 extra_material_refs 存在重复 ID".format(label)
                    )
                matched_kinds: dict[str, str] = {}
                for ref in refs:
                    if not isinstance(ref, str):
                        continue
                    kinds = [
                        kind for kind in _VIDEO_REF_KINDS if ref in group_ids[kind]
                    ]
                    if not kinds:
                        errors.append(
                            "{} 的 extra_material_refs 中 {} 未命中 speed/canvas/"
                            "sound_channel_mapping/material_animation 任一素材".format(
                                label, ref
                            )
                        )
                    elif len(kinds) > 1:
                        errors.append(
                            "{} 的 extra_material_refs 中 {} 同时命中多个素材类别: {}".format(
                                label, ref, ", ".join(kinds)
                            )
                        )
                    else:
                        kind = kinds[0]
                        if kind in matched_kinds:
                            errors.append(
                                "{} 的 extra_material_refs 命中多个 {} 素材".format(
                                    label, kind
                                )
                            )
                        else:
                            matched_kinds[kind] = ref
                    _track_ref_use(ref, label)
                for kind in _VIDEO_REF_KINDS:
                    if kind not in matched_kinds:
                        errors.append(
                            "{} 的 extra_material_refs 缺少 {} 素材引用".format(
                                label, kind
                            )
                        )
        elif track_type == "text":
            used_text_materials: set[str] = set()
            for seg_index, segment in enumerate(segments):
                label = "tracks[{}].segments[{}]".format(track_index, seg_index)
                if not isinstance(segment, dict):
                    errors.append("{} 必须是对象（dict）".format(label))
                    continue
                material_id = segment.get("material_id")
                material: Optional[dict[str, Any]] = None
                if not isinstance(material_id, str):
                    errors.append(
                        "{} 的 material_id 必须是指向 texts 的字符串 ID".format(label)
                    )
                else:
                    material = group_by_id["texts"].get(material_id)
                    if material is None:
                        errors.append(
                            "{} 的 material_id={!r} 未指向存在的 texts 素材".format(
                                label, material_id
                            )
                        )
                    elif material_id in used_text_materials:
                        errors.append(
                            "{} 的 material_id={!r} 与其它字幕片段复用了同一 texts 素材".format(
                                label, material_id
                            )
                        )
                    else:
                        used_text_materials.add(material_id)

                if material is not None:
                    if material.get("type") != "subtitle":
                        errors.append(
                            "{} 指向的 texts 素材 type={!r} 必须为 subtitle".format(
                                label, material.get("type")
                            )
                        )
                    if material.get("is_rich_text") is not True:
                        errors.append(
                            "{} 指向的 texts 素材 is_rich_text 必须为 True（当前 {!r}）".format(
                                label, material.get("is_rich_text")
                            )
                        )
                    content_raw = material.get("content")
                    parsed_content: Any = None
                    if not isinstance(content_raw, str):
                        errors.append(
                            "{} 指向的 texts 素材 content 必须是 JSON 字符串".format(
                                label
                            )
                        )
                    else:
                        try:
                            parsed_content = json.loads(content_raw)
                        except (json.JSONDecodeError, ValueError) as exc:
                            errors.append(
                                "{} 指向的 texts 素材 content 不是合法 JSON: {}".format(
                                    label, exc
                                )
                            )
                    if parsed_content is not None and not isinstance(
                        parsed_content, dict
                    ):
                        errors.append(
                            "{} 指向的 texts 素材 content 顶层必须是 JSON 对象".format(
                                label
                            )
                        )
                        parsed_content = None
                    if isinstance(parsed_content, dict):
                        text_value = parsed_content.get("text")
                        styles = parsed_content.get("styles")
                        if not isinstance(text_value, str):
                            errors.append(
                                "{} 指向的 texts 素材 content.text 必须是字符串".format(
                                    label
                                )
                            )
                        if not isinstance(styles, list) or not styles:
                            errors.append(
                                "{} 指向的 texts 素材 content.styles 必须是非空列表".format(
                                    label
                                )
                            )
                        elif not isinstance(styles[0], dict):
                            errors.append(
                                "{} 指向的 texts 素材 content.styles[0] 必须是对象".format(
                                    label
                                )
                            )
                        elif isinstance(text_value, str):
                            expected_range = [0, len(text_value)]
                            if styles[0].get("range") != expected_range:
                                errors.append(
                                    "{} 指向的 texts 素材 content.styles[0].range={!r} "
                                    "必须等于 [0, len(text)]={!r}".format(
                                        label,
                                        styles[0].get("range"),
                                        expected_range,
                                    )
                                )

                refs = segment.get("extra_material_refs")
                if not isinstance(refs, list) or len(refs) != 1:
                    errors.append(
                        "{} 的 extra_material_refs 必须恰好包含 1 个 material_animation ID".format(
                            label
                        )
                    )
                    if isinstance(refs, list):
                        for ref in refs:
                            _track_ref_use(ref, label)
                    continue
                ref = refs[0]
                if not isinstance(ref, str) or ref not in group_ids["material_animations"]:
                    errors.append(
                        "{} 的 extra_material_refs[0]={!r} 未命中 material_animations 素材".format(
                            label, ref
                        )
                    )
                _track_ref_use(ref, label)

    if draft_content is not None and video_track_total < 1:
        errors.append("draft_content.json 至少需要 1 条 video 轨")

    # ------------------------------------------------------------ f) 其余元文件
    if draft_content is not None and draft_meta is not None:
        if draft_meta.get("draft_id") != draft_content.get("id"):
            errors.append(
                "draft_meta_info.draft_id={!r} 与 draft_content.id={!r} 不一致".format(
                    draft_meta.get("draft_id"), draft_content.get("id")
                )
            )
        if draft_meta.get("draft_json_file") != "draft_content.json":
            errors.append(
                "draft_meta_info.draft_json_file={!r} 必须为 'draft_content.json'".format(
                    draft_meta.get("draft_json_file")
                )
            )
        if draft_meta.get("draft_name") != draft_content.get("name"):
            errors.append(
                "draft_meta_info.draft_name={!r} 与 draft_content.name={!r} 不一致".format(
                    draft_meta.get("draft_name"), draft_content.get("name")
                )
            )
        if draft_meta.get("tm_duration") != draft_content.get("duration"):
            errors.append(
                "draft_meta_info.tm_duration={!r} 与 draft_content.duration={!r} 不一致".format(
                    draft_meta.get("tm_duration"), draft_content.get("duration")
                )
            )
        fold_path = draft_meta.get("draft_fold_path")
        if not isinstance(fold_path, str) or not fold_path.strip():
            errors.append(
                "draft_meta_info.draft_fold_path 必须是非空路径字符串（当前 {!r}）".format(
                    fold_path
                )
            )
        else:
            try:
                fold_equal = Path(fold_path) == Path(output_dir).resolve()
            except (OSError, ValueError) as exc:
                fold_equal = False
                errors.append(
                    "无法比较 draft_fold_path 与输出目录：{}".format(exc)
                )
            if not fold_equal and not any(
                "draft_fold_path" in message for message in errors
            ):
                errors.append(
                    "draft_meta_info.draft_fold_path={!r} 与输出目录 {} 不一致".format(
                        fold_path, Path(output_dir).resolve()
                    )
                )

    if virtual_store is not None:
        for key in _VIRTUAL_STORE_ARRAYS:
            if key not in virtual_store:
                errors.append(
                    "draft_virtual_store.json 缺少数组字段: {}".format(key)
                )
            elif not isinstance(virtual_store[key], list):
                errors.append(
                    "draft_virtual_store.json 的 {} 必须是数组（list）".format(key)
                )

    if agency_config is not None and "materials" not in agency_config:
        errors.append("draft_agency_config.json 缺少 materials 字段")

    if settings_text is not None and "[General]" not in settings_text:
        errors.append("draft_settings 缺少 [General] 段")

    # ------------------------------------------------------------ g) expected_draft_name
    if expected_draft_name is not None:
        if draft_content is not None and draft_content.get("name") != expected_draft_name:
            errors.append(
                "draft_content.name={!r} 与期望草稿名 {!r} 不一致".format(
                    draft_content.get("name"), expected_draft_name
                )
            )
        if draft_meta is not None and draft_meta.get("draft_name") != expected_draft_name:
            errors.append(
                "draft_meta_info.draft_name={!r} 与期望草稿名 {!r} 不一致".format(
                    draft_meta.get("draft_name"), expected_draft_name
                )
            )

    # ------------------------------------------------------------ h) normalized_plan 深度核对
    if normalized_plan is not None and draft_content is not None:
        if not isinstance(normalized_plan, dict):
            errors.append("normalized_plan 必须是对象（dict）")
            normalized_plan = {}

        plan_canvas = normalized_plan.get("canvas")
        content_canvas = draft_content.get("canvas_config")
        if not isinstance(plan_canvas, dict):
            errors.append("normalized_plan.canvas 必须是对象（dict）")
        elif not isinstance(content_canvas, dict):
            errors.append("draft_content.canvas_config 必须是对象（dict）")
        else:
            for field in ("width", "height"):
                if not _num_equal(content_canvas.get(field), plan_canvas.get(field)):
                    errors.append(
                        "canvas_config.{}={!r} 与计划 canvas.{}={!r} 不一致".format(
                            field,
                            content_canvas.get(field),
                            field,
                            plan_canvas.get(field),
                        )
                    )
            if content_canvas.get("ratio") != plan_canvas.get("ratio"):
                errors.append(
                    "canvas_config.ratio={!r} 与计划 canvas.ratio={!r} 不一致".format(
                        content_canvas.get("ratio"), plan_canvas.get("ratio")
                    )
                )

        if not _num_equal(draft_content.get("fps"), normalized_plan.get("fps")):
            errors.append(
                "draft_content.fps={!r} 与计划 fps={!r} 不一致".format(
                    draft_content.get("fps"), normalized_plan.get("fps")
                )
            )

        if not _num_equal(
            draft_content.get("duration"), normalized_plan.get("total_duration_us")
        ):
            errors.append(
                "draft_content.duration={!r} 与计划 total_duration_us={!r} 不一致".format(
                    draft_content.get("duration"),
                    normalized_plan.get("total_duration_us"),
                )
            )

        plan_tracks_raw = normalized_plan.get("video_tracks")
        if not isinstance(plan_tracks_raw, list):
            errors.append("normalized_plan.video_tracks 必须是列表")
            plan_tracks_raw = []

        plan_nonempty_tracks: list[dict[str, Any]] = []
        for pt_index, plan_track in enumerate(plan_tracks_raw):
            if not isinstance(plan_track, dict):
                errors.append(
                    "normalized_plan.video_tracks[{}] 必须是对象（dict）".format(
                        pt_index
                    )
                )
                continue
            plan_segments = plan_track.get("segments")
            if isinstance(plan_segments, list) and len(plan_segments) > 0:
                plan_nonempty_tracks.append(plan_track)

        draft_video_tracks: list[dict[str, Any]] = [
            track
            for track in track_list
            if isinstance(track, dict) and track.get("type") == "video"
        ]
        draft_nonempty_tracks = [
            track
            for track in draft_video_tracks
            if isinstance(track.get("segments"), list) and len(track["segments"]) > 0
        ]
        if len(draft_nonempty_tracks) != len(plan_nonempty_tracks):
            errors.append(
                "非空视频轨数不一致（草稿 {} 条，计划 {} 条）".format(
                    len(draft_nonempty_tracks), len(plan_nonempty_tracks)
                )
            )
        paired_tracks = min(len(draft_nonempty_tracks), len(plan_nonempty_tracks))
        for pair_index in range(paired_tracks):
            draft_track = draft_nonempty_tracks[pair_index]
            plan_track = plan_nonempty_tracks[pair_index]
            expected_attribute = 0 if plan_track.get("visible", True) else 2
            actual_attribute = draft_track.get("attribute")
            if isinstance(actual_attribute, bool) or not isinstance(
                actual_attribute, int
            ):
                errors.append(
                    "第 {} 条非空视频轨的 attribute 必须是整数（当前值：{!r}）".format(
                        pair_index + 1, actual_attribute
                    )
                )
            elif actual_attribute != expected_attribute:
                errors.append(
                    "第 {} 条非空视频轨的 attribute={!r} 与计划 visible={!r} "
                    "期望值 {} 不一致".format(
                        pair_index + 1,
                        actual_attribute,
                        plan_track.get("visible", True),
                        expected_attribute,
                    )
                )
            draft_segments = draft_track.get("segments") or []
            plan_segments = plan_track.get("segments") or []
            if len(draft_segments) != len(plan_segments):
                errors.append(
                    "第 {} 条非空视频轨片段数不一致（草稿 {} 段，计划 {} 段）".format(
                        pair_index + 1, len(draft_segments), len(plan_segments)
                    )
                )
            for seg_index in range(min(len(draft_segments), len(plan_segments))):
                draft_segment = draft_segments[seg_index]
                plan_segment = plan_segments[seg_index]
                label = "非空视频轨[{}].segments[{}]".format(
                    pair_index + 1, seg_index
                )
                if not isinstance(draft_segment, dict):
                    errors.append("{} 必须是对象（dict）".format(label))
                    continue
                if not isinstance(plan_segment, dict):
                    errors.append("{} 对应的计划片段必须是对象（dict）".format(label))
                    continue
                _check_timerange(
                    draft_segment,
                    "source_timerange",
                    plan_segment,
                    "source_start_us",
                    "source_duration_us",
                    label,
                    errors,
                )
                _check_timerange(
                    draft_segment,
                    "target_timerange",
                    plan_segment,
                    "target_start_us",
                    "target_duration_us",
                    label,
                    errors,
                )
                if not _num_equal(draft_segment.get("volume"), plan_segment.get("volume")):
                    errors.append(
                        "{} 的 volume={!r} 与计划 volume={!r} 不一致".format(
                            label,
                            draft_segment.get("volume"),
                            plan_segment.get("volume"),
                        )
                    )
                if "visible" in plan_segment:
                    expected_visible = bool(plan_segment.get("visible"))
                    actual_visible = draft_segment.get("visible")
                    if (
                        not isinstance(actual_visible, bool)
                        or actual_visible != expected_visible
                    ):
                        errors.append(
                            "{} 的 visible={!r} 与计划 visible={!r} 不一致".format(
                                label, actual_visible, expected_visible
                            )
                        )
                clip = draft_segment.get("clip")
                if not isinstance(clip, dict):
                    errors.append("{} 缺少 clip 对象".format(label))
                else:
                    scale = clip.get("scale")
                    if not isinstance(scale, dict):
                        errors.append("{} 的 clip.scale 必须是对象".format(label))
                    else:
                        if not _num_equal(scale.get("x"), plan_segment.get("scale_x")):
                            errors.append(
                                "{} 的 clip.scale.x={!r} 与计划 scale_x={!r} 不一致".format(
                                    label,
                                    scale.get("x"),
                                    plan_segment.get("scale_x"),
                                )
                            )
                        if not _num_equal(scale.get("y"), plan_segment.get("scale_y")):
                            errors.append(
                                "{} 的 clip.scale.y={!r} 与计划 scale_y={!r} 不一致".format(
                                    label,
                                    scale.get("y"),
                                    plan_segment.get("scale_y"),
                                )
                            )
                    transform = clip.get("transform")
                    if not isinstance(transform, dict):
                        errors.append("{} 的 clip.transform 必须是对象".format(label))
                    else:
                        if not _num_equal(
                            transform.get("x"), plan_segment.get("transform_x")
                        ):
                            errors.append(
                                "{} 的 clip.transform.x={!r} 与计划 transform_x={!r} 不一致".format(
                                    label,
                                    transform.get("x"),
                                    plan_segment.get("transform_x"),
                                )
                            )
                        if not _num_equal(
                            transform.get("y"), plan_segment.get("transform_y")
                        ):
                            errors.append(
                                "{} 的 clip.transform.y={!r} 与计划 transform_y={!r} 不一致".format(
                                    label,
                                    transform.get("y"),
                                    plan_segment.get("transform_y"),
                                )
                            )

        plan_subtitles = normalized_plan.get("subtitles", [])
        if not isinstance(plan_subtitles, list):
            errors.append("normalized_plan.subtitles 必须是列表")
            plan_subtitles = []
        draft_text_segments: list[tuple[str, Any]] = []
        for track_index, track in enumerate(track_list):
            if not isinstance(track, dict) or track.get("type") != "text":
                continue
            segments = track.get("segments")
            if not isinstance(segments, list):
                continue
            for seg_index, segment in enumerate(segments):
                draft_text_segments.append(
                    (
                        "tracks[{}].segments[{}]".format(track_index, seg_index),
                        segment,
                    )
                )
        if len(draft_text_segments) != len(plan_subtitles):
            errors.append(
                "字幕片段数不一致（草稿 {} 段，计划 {} 段）".format(
                    len(draft_text_segments), len(plan_subtitles)
                )
            )
        for sub_index in range(min(len(draft_text_segments), len(plan_subtitles))):
            label, draft_segment = draft_text_segments[sub_index]
            plan_sub = plan_subtitles[sub_index]
            if not isinstance(draft_segment, dict):
                errors.append("{} 必须是对象（dict）".format(label))
                continue
            if not isinstance(plan_sub, dict):
                errors.append("{} 对应的计划字幕必须是对象（dict）".format(label))
                continue
            _check_timerange(
                draft_segment,
                "target_timerange",
                plan_sub,
                "target_start_us",
                "target_duration_us",
                label,
                errors,
            )
            material_id = draft_segment.get("material_id")
            material = (
                group_by_id["texts"].get(material_id)
                if isinstance(material_id, str)
                else None
            )
            if material is None:
                errors.append(
                    "{} 的 material_id={!r} 无法定位字幕 texts 素材".format(
                        label, material_id
                    )
                )
                continue
            content_raw = material.get("content")
            text_value: Any = None
            if isinstance(content_raw, str):
                try:
                    parsed_content = json.loads(content_raw)
                except (json.JSONDecodeError, ValueError):
                    parsed_content = None
                if isinstance(parsed_content, dict):
                    text_value = parsed_content.get("text")
            if text_value != plan_sub.get("text"):
                errors.append(
                    "{} 的字幕文本={!r} 与计划字幕文本={!r} 不一致".format(
                        label, text_value, plan_sub.get("text")
                    )
                )

        plan_export_range = normalized_plan.get("export_range")
        if isinstance(plan_export_range, dict):
            content_config = draft_content.get("config")
            content_export_range = (
                content_config.get("export_range")
                if isinstance(content_config, dict)
                else None
            )
            if not isinstance(content_export_range, dict):
                errors.append("draft_content.config.export_range 缺少对象")
            else:
                expected_start = int(plan_export_range["start_us"])
                expected_duration = int(plan_export_range["duration_us"])
                if not _num_equal(content_export_range.get("start"), expected_start):
                    errors.append(
                        "config.export_range.start={!r} 与计划 export_range.start_us={!r} 不一致".format(
                            content_export_range.get("start"), expected_start
                        )
                    )
                if not _num_equal(
                    content_export_range.get("duration"), expected_duration
                ):
                    errors.append(
                        "config.export_range.duration={!r} 与计划 export_range.duration_us={!r} 不一致".format(
                            content_export_range.get("duration"), expected_duration
                        )
                    )

    return errors
