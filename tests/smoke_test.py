#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯自研明文草稿引擎 1 秒级常驻冒烟测试（护栏①②③④ + 核心引擎 + P0-8 双 JSON）。

100% Python 标准库，0 积分，不依赖 temp_media，全部在临时目录内运行。
用法：python tests/smoke_test.py
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from plain_draft.cli import build_parser  # noqa: E402
from plain_draft.engine import build_and_write_draft  # noqa: E402
from plain_draft.guards import (  # noqa: E402
    DRAFT_PLAINTEXT,
    DraftGuardError,
    assert_jianying_not_running,
    ensure_utf8_stdio,
    inspect_draft_state,
    parse_ffprobe_payload,
    prepare_new_draft_dir,
)
from plain_draft.plan import validate_edit_plan, validate_or_raise  # noqa: E402
from plain_draft.verifier import verify_generated_draft  # noqa: E402


def _make_ffprobe_payload(
    width: int,
    height: int,
    *,
    rotation: Any = None,
    via: str = "side",
    duration: str = "5.0",
    audio: bool = False,
    attached_cover: bool = False,
    fps: str = "60/1",
) -> dict[str, Any]:
    streams: list[dict[str, Any]] = []
    if attached_cover:
        streams.append(
            {
                "codec_type": "video",
                "width": 800,
                "height": 600,
                "disposition": {"attached_pic": 1},
                "tags": {"rotate": "0"},
            }
        )
    video_stream: dict[str, Any] = {
        "codec_type": "video",
        "width": width,
        "height": height,
        "avg_frame_rate": fps,
    }
    if rotation is not None:
        if via == "side":
            video_stream["side_data_list"] = [{"rotation": rotation}]
        elif via == "tags":
            video_stream["tags"] = {"rotate": str(rotation)}
        else:
            raise ValueError("未知 rotation 载体: {}".format(via))
    streams.append(video_stream)
    if audio:
        streams.append({"codec_type": "audio", "channels": 2})
    return {"streams": streams, "format": {"duration": duration}}


def _check_guard1_rotation_and_cover() -> None:
    with tempfile.TemporaryDirectory():
        cases = [
            (90, "side", (1080, 1920)),
            (-90, "side", (1080, 1920)),
            (270, "side", (1080, 1920)),
            (90, "tags", (1080, 1920)),
            (-90, "tags", (1080, 1920)),
            (270, "tags", (1080, 1920)),
            (180, "side", (1920, 1080)),
            (180, "tags", (1920, 1080)),
            (0, "side", (1920, 1080)),
            (0, "tags", (1920, 1080)),
        ]
        for rotation, via, expected in cases:
            payload = _make_ffprobe_payload(
                1920, 1080, rotation=rotation, via=via
            )
            parsed = parse_ffprobe_payload(payload, "旋转测试.mp4")
            assert (parsed["width"], parsed["height"]) == expected, (
                "rotation={} via={} 显示宽高应为 {}，实际 {}x{}".format(
                    rotation,
                    via,
                    expected,
                    parsed["width"],
                    parsed["height"],
                )
            )
            assert float(parsed["rotation"]) == float(rotation)
            assert parsed["duration_us"] == 5_000_000

        covered = parse_ffprobe_payload(
            _make_ffprobe_payload(
                1920,
                1080,
                rotation=90,
                via="side",
                duration="12.5",
                audio=True,
                attached_cover=True,
            ),
            "带封面流素材.mp4",
        )
        assert (covered["width"], covered["height"]) == (1080, 1920), (
            "应过滤 attached_pic==1 封面流并采用真实视频流"
        )
        assert covered["rotation"] == 90.0
        assert covered["has_audio"] is True
        assert covered["duration_us"] == 12_500_000

        silent = parse_ffprobe_payload(
            _make_ffprobe_payload(1080, 1920, rotation=0, audio=False),
            "静音素材.mp4",
        )
        assert silent["has_audio"] is False
        assert (silent["width"], silent["height"]) == (1080, 1920)


def _check_guard2_no_overwrite_and_process() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        existing_dir = root / "已存在的草稿"
        existing_dir.mkdir()
        timelines_dir = root / "含Timelines旧草稿"
        (timelines_dir / "Timelines").mkdir(parents=True)

        for target in (existing_dir, timelines_dir):
            try:
                prepare_new_draft_dir(target, draft_root=root)
            except FileExistsError as exc:
                if target is timelines_dir:
                    assert "Timelines" in str(exc) or "覆盖" in str(exc)
            else:
                raise AssertionError(
                    "prepare_new_draft_dir 未拒绝已存在目录: {}".format(target)
                )

        for running_name in ("JianyingPro.exe", "JianyingProTray.exe"):
            try:
                assert_jianying_not_running(
                    process_lister=lambda name=running_name: [name]
                )
            except DraftGuardError as exc:
                assert running_name in str(exc)
            else:
                raise AssertionError(
                    "assert_jianying_not_running 未拦截进程: {}".format(running_name)
                )
        assert_jianying_not_running(
            process_lister=lambda: ["explorer.exe", "python.exe"]
        )

        try:
            with contextlib.redirect_stderr(io.StringIO()):
                build_parser().parse_args(["build", "--force", "x.json"])
        except SystemExit as exc:
            assert exc.code == 2, "cli 对 --force 应以退出码 2 拒绝"
        else:
            raise AssertionError("cli.build_parser 未拒绝 --force 参数")


def _check_guard3_plan_validator() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clip = root / "基础素材.mp4"
        clip.write_bytes(b"placeholder")

        def prober(abs_path: Any) -> dict[str, Any]:
            return {
                "duration_us": 5_000_000,
                "width": 1920,
                "height": 1080,
                "has_audio": True,
            }

        def make_segment(
            path: str,
            *,
            source_start_us: int = 0,
            source_duration_us: int = 1_000_000,
            target_start_us: int = 0,
        ) -> dict[str, Any]:
            return {
                "path": path,
                "source_start_us": source_start_us,
                "source_duration_us": source_duration_us,
                "target_start_us": target_start_us,
            }

        base_plan: dict[str, Any] = {
            "schema_version": "1.0",
            "draft_name": "护栏三校验测试",
            "canvas": {"width": 1080, "height": 1920, "ratio": "9:16"},
            "fps": 60,
            "video_tracks": [
                {
                    "name": "main",
                    "segments": [make_segment(str(clip.resolve()))],
                }
            ],
        }
        baseline = validate_edit_plan(base_plan, media_prober=prober)
        assert baseline.ok is True, "基线计划应通过：{}".format(baseline.errors)

        missing_plan = copy.deepcopy(base_plan)
        missing_plan["video_tracks"][0]["segments"][0]["path"] = str(
            (root / "不存在的素材.mp4").resolve()
        )
        missing_result = validate_edit_plan(missing_plan, media_prober=prober)
        assert missing_result.ok is False
        assert any("不存在" in err for err in missing_result.errors)

        range_plan = copy.deepcopy(base_plan)
        range_segment = range_plan["video_tracks"][0]["segments"][0]
        range_segment["source_start_us"] = 4_800_000
        range_segment["source_duration_us"] = 1_000_000
        range_result = validate_edit_plan(range_plan, media_prober=prober)
        assert range_result.ok is False
        assert any("越界" in err for err in range_result.errors)

        overlap_plan = copy.deepcopy(base_plan)
        overlap_plan["video_tracks"][0]["segments"] = [
            make_segment(str(clip.resolve()), target_start_us=0),
            make_segment(str(clip.resolve()), target_start_us=500_000),
        ]
        overlap_result = validate_edit_plan(overlap_plan, media_prober=prober)
        assert overlap_result.ok is False
        assert any("重叠" in err for err in overlap_result.errors)

        loud_plan = copy.deepcopy(base_plan)
        loud_plan["video_tracks"][0]["segments"][0]["volume_db"] = 30.0
        loud_result = validate_edit_plan(loud_plan, media_prober=prober)
        assert loud_result.ok is False
        assert any("volume_db" in err for err in loud_result.errors)


_MEDIA_SPECS: dict[str, dict[str, Any]] = {
    "手机竖拍旋转90.mp4": {
        "width": 1920,
        "height": 1080,
        "rotation": 90,
        "audio": True,
        "duration": "6.0",
        "duration_us": 6_000_000,
        "display": (1080, 1920),
    },
    "横屏素材.mp4": {
        "width": 1920,
        "height": 1080,
        "rotation": 0,
        "audio": True,
        "duration": "5.0",
        "duration_us": 5_000_000,
        "display": (1920, 1080),
    },
    "口播采访.mp4": {
        "width": 1080,
        "height": 1920,
        "rotation": 0,
        "audio": True,
        "duration": "8.0",
        "duration_us": 8_000_000,
        "display": (1080, 1920),
    },
    "静音空镜.mp4": {
        "width": 1080,
        "height": 1920,
        "rotation": 0,
        "audio": False,
        "duration": "4.0",
        "duration_us": 4_000_000,
        "display": (1080, 1920),
    },
    "Broll叠轨.mp4": {
        "width": 1080,
        "height": 1920,
        "rotation": 0,
        "audio": False,
        "duration": "6.0",
        "duration_us": 6_000_000,
        "display": (1080, 1920),
    },
}


def _make_mock_media_prober():
    def mock_prober(abs_path: Any) -> dict[str, Any]:
        path_obj = Path(str(abs_path))
        spec = _MEDIA_SPECS[path_obj.name]
        payload = _make_ffprobe_payload(
            spec["width"],
            spec["height"],
            rotation=spec["rotation"] or None,
            via="side",
            duration=spec["duration"],
            audio=spec["audio"],
        )
        info = parse_ffprobe_payload(payload, str(path_obj))
        assert (info["width"], info["height"]) == spec["display"], (
            "mock 探测显示宽高不符合夹具: {} {}x{}".format(
                path_obj.name, info["width"], info["height"]
            )
        )
        assert info["duration_us"] == spec["duration_us"]
        assert info["has_audio"] is spec["audio"]
        info["abs_path"] = path_obj.as_posix()
        info["file_size_bytes"] = int(path_obj.stat().st_size)
        return info

    return mock_prober


def _check_engine_and_dual_json() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        rel_paths = {
            "手机竖拍旋转90.mp4": "中文路径测试/手机竖拍旋转90.mp4",
            "横屏素材.mp4": "横屏素材.mp4",
            "口播采访.mp4": "口播采访.mp4",
            "静音空镜.mp4": "静音空镜.mp4",
            "Broll叠轨.mp4": "Broll叠轨.mp4",
        }
        paths: dict[str, str] = {}
        for name, relative in rel_paths.items():
            file_path = tmp_root / relative
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(("占位素材-" + name).encode("utf-8"))
            assert file_path.is_file()
            paths[name] = str(file_path.resolve())

        mock_prober = _make_mock_media_prober()
        vertical_probe = mock_prober(paths["手机竖拍旋转90.mp4"])
        assert (vertical_probe["width"], vertical_probe["height"]) == (1080, 1920)
        silent_probe = mock_prober(paths["静音空镜.mp4"])
        assert silent_probe["has_audio"] is False

        def seg(
            name: str,
            source_start: float,
            source_duration: float,
            target_start: float,
            **extra: Any,
        ) -> dict[str, Any]:
            segment: dict[str, Any] = {
                "path": paths[name],
                "source_start_us": int(round(source_start * 1_000_000)),
                "source_duration_us": int(round(source_duration * 1_000_000)),
                "target_start_us": int(round(target_start * 1_000_000)),
            }
            segment.update(extra)
            return segment

        main_segments = [
            seg("手机竖拍旋转90.mp4", 0.0, 1.0, 0.0),
            seg("手机竖拍旋转90.mp4", 1.0, 1.0, 1.0, volume_db=12.0),
            seg("口播采访.mp4", 0.0, 1.0, 2.0, volume_db=12.0),
            seg("口播采访.mp4", 1.0, 1.0, 3.0, mute=True),
            seg("横屏素材.mp4", 0.0, 1.0, 4.0, auto_landscape_fill=True),
            seg(
                "口播采访.mp4",
                2.0,
                1.0,
                5.0,
                scale_x=1.25,
                scale_y=0.8,
                transform_x=0.15,
                transform_y=-0.25,
            ),
            seg(
                "手机竖拍旋转90.mp4",
                2.0,
                1.0,
                6.0,
                scale_x=1.1,
                scale_y=1.1,
                transform_x=-0.1,
                transform_y=0.2,
            ),
            seg("静音空镜.mp4", 0.0, 1.0, 7.0),
            seg("静音空镜.mp4", 1.0, 1.0, 8.0),
            seg("口播采访.mp4", 3.0, 1.0, 9.0, volume_db=12.0),
            seg("手机竖拍旋转90.mp4", 3.0, 1.0, 10.0, mute=True),
            seg("横屏素材.mp4", 1.0, 1.0, 11.0, auto_landscape_fill=True),
        ]
        overlay_segments_1 = [
            seg("Broll叠轨.mp4", 0.0, 1.5, 1.0, mute=True),
            seg("Broll叠轨.mp4", 1.5, 1.5, 5.0, mute=True),
        ]
        overlay_segments_2 = [
            seg("静音空镜.mp4", 0.0, 1.0, 2.5, mute=True),
            seg("静音空镜.mp4", 1.0, 1.0, 7.5, mute=True),
        ]
        subtitle_texts = [
            "这是底部安全区可编辑中文字幕第一条",
            "这是底部安全区可编辑中文字幕第二条",
        ]
        plan: dict[str, Any] = {
            "schema_version": "1.0",
            "draft_name": "冒烟测试竖屏草稿",
            "canvas": {"width": 1080, "height": 1920, "ratio": "9:16"},
            "fps": 60,
            "video_tracks": [
                {
                    "name": "主轨",
                    "is_overlay": False,
                    "segments": main_segments,
                },
                {
                    "name": "上方Broll叠轨1",
                    "is_overlay": True,
                    "segments": overlay_segments_1,
                },
                {
                    "name": "上方Broll叠轨2",
                    "is_overlay": True,
                    "segments": overlay_segments_2,
                },
            ],
            "subtitles": [
                {
                    "text": subtitle_texts[0],
                    "target_start_us": 0,
                    "target_duration_us": 6_000_000,
                    "transform_x": 0.0,
                    "transform_y": -0.78,
                    "font_size": 8.0,
                    "text_color": "#FFFFFF",
                    "border_color": "#000000",
                    "border_width": 0.08,
                },
                {
                    "text": subtitle_texts[1],
                    "target_start_us": 6_000_000,
                    "target_duration_us": 6_000_000,
                    "transform_x": 0.0,
                    "transform_y": -0.78,
                    "font_size": 8.0,
                    "text_color": "#FFFF00",
                    "border_color": "#000000",
                    "border_width": 0.08,
                },
            ],
        }

        result = build_and_write_draft(
            plan,
            output_parent=tmp_root,
            draft_root=tmp_root,
            media_prober=mock_prober,
            verify=True,
        )
        assert result.verified is True
        assert result.draft_name.startswith("冒烟测试竖屏草稿_")
        assert re.search(r"_\d{8}_\d{6}$", result.draft_name) is not None, (
            "草稿名应带 _YYYYMMDD_HHMMSS 时间戳后缀，实际 {}".format(result.draft_name)
        )
        assert result.video_track_count == 3
        assert result.video_segment_count == 16
        assert result.subtitle_count == 2
        assert result.total_duration_us == 12_000_000
        assert result.fps == 60.0
        assert result.unique_media_count == 5
        assert Path(result.output_dir).resolve() == (
            tmp_root / result.draft_name
        ).resolve()

        state = inspect_draft_state(result.output_dir)
        assert state.state == DRAFT_PLAINTEXT, (
            "草稿应为明文状态，实际 {}".format(state.state)
        )
        assert not (result.output_dir / "root_meta_info.json").exists()
        assert not (tmp_root / "root_meta_info.json").exists()
        assert verify_generated_draft(result.output_dir) == []

        normalized_plan, media_info = validate_or_raise(
            plan, media_prober=mock_prober
        )
        assert (
            verify_generated_draft(
                result.output_dir,
                normalized_plan=normalized_plan,
                media_info=media_info,
                expected_draft_name=result.draft_name,
            )
            == []
        )

        content_bytes = (result.output_dir / "draft_content.json").read_bytes()
        meta_bytes = (result.output_dir / "draft_meta_info.json").read_bytes()
        assert not content_bytes.startswith(b"\xef\xbb\xbf")
        assert not meta_bytes.startswith(b"\xef\xbb\xbf")
        draft_content = json.loads(content_bytes.decode("utf-8"))
        draft_meta = json.loads(meta_bytes.decode("utf-8"))

        tracks = draft_content["tracks"]
        video_tracks = [track for track in tracks if track.get("type") == "video"]
        text_tracks = [track for track in tracks if track.get("type") == "text"]
        assert len(video_tracks) == 3
        assert [len(track["segments"]) for track in video_tracks] == [12, 2, 2]
        assert len(text_tracks) == 1
        assert len(text_tracks[0]["segments"]) == 2

        assert draft_content["fps"] == 60.0
        assert draft_content["duration"] == 12_000_000
        assert draft_content["canvas_config"] == {
            "width": 1080,
            "height": 1920,
            "ratio": "9:16",
        }
        assert draft_content["name"] == draft_meta["draft_name"] == result.draft_name
        assert draft_content["id"] == draft_meta["draft_id"] == result.draft_id
        assert draft_meta["tm_duration"] == draft_content["duration"] == 12_000_000
        assert (
            Path(draft_meta["draft_fold_path"]).resolve()
            == Path(result.output_dir).resolve()
        )

        materials = draft_content["materials"]
        videos = materials["videos"]
        assert len(videos) == 16
        type0_entries = [
            entry
            for entry in draft_meta["draft_materials"]
            if isinstance(entry, dict) and entry.get("type") == 0
        ]
        assert len(type0_entries) == 1
        meta_entries = type0_entries[0]["value"]
        assert len(meta_entries) == 5
        meta_by_path = {
            Path(entry["file_Path"]).as_posix(): entry for entry in meta_entries
        }
        assert len(meta_by_path) == 5

        videos_by_path: dict[str, list[dict[str, Any]]] = {}
        for video in videos:
            video_path_key = Path(video["path"]).as_posix()
            assert video_path_key in meta_by_path
            meta_entry = meta_by_path[video_path_key]
            assert video["duration"] == meta_entry["duration"]
            assert video["width"] == meta_entry["width"]
            assert video["height"] == meta_entry["height"]
            assert video["path"] == meta_entry["file_Path"]
            assert video["local_material_id"] == meta_entry["id"]
            assert (
                video["material_name"]
                == meta_entry["extra_info"]
                == Path(video["path"]).name
            )
            videos_by_path.setdefault(video_path_key, []).append(video)

        for name, spec in _MEDIA_SPECS.items():
            path_key = Path(paths[name]).as_posix()
            meta_entry = meta_by_path[path_key]
            assert meta_entry["duration"] == spec["duration_us"]
            assert (meta_entry["width"], meta_entry["height"]) == spec["display"]
            assert meta_entry["extra_info"] == name
            assert videos_by_path[path_key][0]["local_material_id"] == meta_entry["id"]

        assert set(videos_by_path) == {
            Path(paths[name]).as_posix() for name in _MEDIA_SPECS
        }
        for path_key, items in videos_by_path.items():
            shared_ids = {item["local_material_id"] for item in items}
            assert len(shared_ids) == 1, (
                "同一原片 {} 的各片段必须共享同一 local_material_id".format(path_key)
            )
        assert len({video["local_material_id"] for video in videos}) == 5

        reuses = videos_by_path[Path(paths["口播采访.mp4"]).as_posix()]
        assert len(reuses) >= 3
        assert len({item["local_material_id"] for item in reuses}) == 1
        assert len({item["id"] for item in reuses}) == len(reuses)

        vertical_items = videos_by_path[Path(paths["手机竖拍旋转90.mp4"]).as_posix()]
        assert len(vertical_items) >= 2
        assert all(
            item["has_audio"] is True
            and (item["width"], item["height"]) == (1080, 1920)
            for item in vertical_items
        )
        silent_items = videos_by_path[Path(paths["静音空镜.mp4"]).as_posix()]
        assert all(item["has_audio"] is False for item in silent_items)
        broll_items = videos_by_path[Path(paths["Broll叠轨.mp4"]).as_posix()]
        assert all(item["has_audio"] is False for item in broll_items)

        video_by_id = {video["id"]: video for video in videos}
        for overlay_track in video_tracks[1:]:
            for segment in overlay_track["segments"]:
                material = video_by_id[segment["material_id"]]
                assert material["has_audio"] is False
                assert segment["volume"] == 0.0

        main_norm_segments = normalized_plan["video_tracks"][0]["segments"]
        main_draft_segments = video_tracks[0]["segments"]
        assert len(main_norm_segments) == len(main_draft_segments) == 12
        expected_gain_volume = round(10.0 ** (12.0 / 20.0), 6)
        assert expected_gain_volume == 3.981072
        assert main_norm_segments[1]["volume"] == expected_gain_volume
        assert sum(
            1 for segment in main_draft_segments
            if segment["volume"] == expected_gain_volume
        ) == 3
        assert main_norm_segments[3]["mute"] is True
        assert main_norm_segments[3]["volume"] == 0.0
        assert sum(
            1 for segment in main_draft_segments if segment["volume"] == 0.0
        ) == 2

        horizontal_indices = [
            index
            for index, segment in enumerate(main_norm_segments)
            if Path(segment["abs_path"]).name == "横屏素材.mp4"
        ]
        assert len(horizontal_indices) == 2
        for index in horizontal_indices:
            norm_segment = main_norm_segments[index]
            draft_clip = main_draft_segments[index]["clip"]
            assert norm_segment["scale_x"] == 3.160494
            assert norm_segment["scale_y"] == 3.160494
            assert draft_clip["scale"]["x"] == 3.160494
            assert draft_clip["scale"]["y"] == 3.160494

        custom_clip = main_draft_segments[5]["clip"]
        assert main_norm_segments[5]["scale_x"] == 1.25
        assert main_norm_segments[5]["scale_y"] == 0.8
        assert custom_clip["scale"] == {"x": 1.25, "y": 0.8}
        assert custom_clip["transform"] == {"x": 0.15, "y": -0.25}

        texts = materials["texts"]
        assert len(texts) == 2
        text_materials_by_id = {
            material["id"]: material for material in texts
        }
        text_segments = text_tracks[0]["segments"]
        assert len(text_segments) == 2
        for index, (segment, expected_text) in enumerate(
            zip(text_segments, subtitle_texts)
        ):
            material = text_materials_by_id[segment["material_id"]]
            assert material["type"] == "subtitle"
            assert material["is_rich_text"] is True
            rich_content = json.loads(material["content"])
            assert rich_content["text"] == expected_text
            assert rich_content["styles"][0]["range"] == [0, len(expected_text)]
            assert segment["clip"]["transform"]["y"] == -0.78
            assert segment["target_timerange"] == {
                "duration": 6_000_000,
                "start": index * 6_000_000,
            }


def run_smoke_test() -> int:
    ensure_utf8_stdio()
    started = time.perf_counter()
    checks = [
        ("护栏① 旋转角与封面流自检", _check_guard1_rotation_and_cover),
        ("护栏② 防覆盖与进程护栏自检", _check_guard2_no_overwrite_and_process),
        ("护栏③ 前置校验器自检", _check_guard3_plan_validator),
        ("护栏④+核心引擎+P0-8 双 JSON 全量生成自检", _check_engine_and_dual_json),
    ]
    passed = 0
    for index, (title, check) in enumerate(checks, start=1):
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - 冒烟测试汇总失败原因
            print(
                "[失败] {}. {} -> {}: {}".format(
                    index, title, type(exc).__name__, exc
                )
            )
        else:
            passed += 1
            print("[通过] {}. {}".format(index, title))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(
        "冒烟测试结果：{}/{} 项通过，总耗时 {:.1f} 毫秒".format(
            passed, len(checks), elapsed_ms
        )
    )
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(run_smoke_test())
