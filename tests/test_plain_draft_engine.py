#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/plain_draft 明文草稿引擎 / 校验器 / 命令行离线全链路单测。

全部用例离线运行、0 积分、使用 tempfile.TemporaryDirectory 隔离，
不依赖真实 ffprobe，也不触碰任何真实剪映草稿目录。
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plain_draft import cli  # noqa: E402
from scripts.plain_draft import engine  # noqa: E402
from scripts.plain_draft import guards  # noqa: E402
from scripts.plain_draft import plan as pm  # noqa: E402
from scripts.plain_draft import verifier  # noqa: E402


def make_segment(
    rel_path: str,
    source_start_us: int = 0,
    source_duration_us: int = 1_000_000,
    target_start_us: int = 0,
    **extra: object,
) -> dict[str, object]:
    segment: dict[str, object] = {
        "path": rel_path,
        "source_start_us": int(source_start_us),
        "source_duration_us": int(source_duration_us),
        "target_start_us": int(target_start_us),
    }
    segment.update(extra)
    return segment


def make_plan(
    *,
    tracks: list[dict[str, object]],
    subtitles: list[dict[str, object]] | None = None,
    draft_name: str = "测试草稿",
    canvas: tuple[int, int] = (1080, 1920),
    fps: float = 60.0,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "draft_name": draft_name,
        "canvas": {"width": canvas[0], "height": canvas[1]},
        "fps": fps,
        "video_tracks": tracks,
        "subtitles": subtitles or [],
    }


def read_json_file(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise AssertionError("生成的 JSON 文件不能带 UTF-8 BOM: {}".format(path))
    return json.loads(raw.decode("utf-8"))


class _MediaFixtureMixin:
    """所有测试共用的临时目录与离线素材探测桩。"""

    def setup_fixture(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)
        self.infos: dict[str, dict[str, object]] = {}
        self.probe_calls: list[str] = []

    def add_media(
        self,
        rel_path: str,
        *,
        duration_us: int,
        width: int,
        height: int,
        has_audio: bool,
        content: bytes = b"fake-video-bytes",
    ) -> Path:
        path = self.tmp / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        resolved = path.resolve()
        self.infos[str(resolved)] = {
            "duration_us": int(duration_us),
            "width": int(width),
            "height": int(height),
            "has_audio": bool(has_audio),
            "file_size_bytes": len(content),
        }
        return resolved

    def register_probe_payload(
        self, rel_path: str, payload: dict[str, object], content: bytes
    ) -> Path:
        path = self.tmp / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        resolved = path.resolve()
        info = guards.parse_ffprobe_payload(payload, str(resolved))
        info["file_size_bytes"] = len(content)
        self.infos[str(resolved)] = dict(info)
        return resolved

    def prober(self, abs_path: str) -> dict[str, object]:
        key = str(Path(abs_path).resolve())
        self.probe_calls.append(key)
        if key not in self.infos:
            raise guards.MediaProbeError("未配置模拟探测信息: {}".format(abs_path))
        return dict(self.infos[key])

    def build_draft(
        self,
        plan: object,
        *,
        now: datetime | None = None,
        out_name: str = "out",
        root_name: str = "draft_root",
    ) -> tuple[engine.DraftBuildResult, Path, Path]:
        root = self.tmp / root_name
        root.mkdir(parents=True, exist_ok=True)
        parent = self.tmp / out_name
        parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, object] = {
            "draft_root": root,
            "output_parent": parent,
            "media_prober": self.prober,
            "base_dir": self.tmp,
        }
        if now is not None:
            kwargs["now"] = now
        result = engine.build_and_write_draft(plan, **kwargs)
        return result, parent, root


class TestEngineCoreAndAntiRelink(_MediaFixtureMixin, unittest.TestCase):
    """engine.py 核心能力与 P0-8 防拒连铁律。"""

    def setUp(self) -> None:
        self.setup_fixture()

    def test_full_15_main_segments_2_broll_tracks_3_subtitles(self) -> None:
        rel_paths: list[str] = []
        has_audio_by_name: dict[str, bool] = {}
        for index in range(1, 16):
            rel = "素材库/视频片段/clip_{:02d}.mp4".format(index)
            has_audio = index % 2 == 0
            self.add_media(
                rel,
                duration_us=1_500_000,
                width=1080,
                height=1920,
                has_audio=has_audio,
            )
            rel_paths.append(rel)
            has_audio_by_name[Path(rel).name] = has_audio

        main_segments = [
            make_segment(
                rel,
                source_start_us=0,
                source_duration_us=1_000_000,
                target_start_us=index * 1_000_000,
            )
            for index, rel in enumerate(rel_paths)
        ]
        overlay_tracks = [
            {
                "name": "broll_1",
                "is_overlay": True,
                "segments": [
                    make_segment(
                        rel_paths[0],
                        source_start_us=0,
                        source_duration_us=1_000_000,
                        target_start_us=0,
                        mute=True,
                    )
                ],
            },
            {
                "name": "broll_2",
                "is_overlay": True,
                "segments": [
                    make_segment(
                        rel_paths[1],
                        source_start_us=0,
                        source_duration_us=1_000_000,
                        target_start_us=2_000_000,
                        mute=True,
                    )
                ],
            },
        ]
        subtitles = [
            {
                "text": "第一句中文字幕",
                "target_start_us": 0,
                "target_duration_us": 2_000_000,
            },
            {
                "text": "第二句可编辑字幕",
                "target_start_us": 5_000_000,
                "target_duration_us": 2_000_000,
            },
            {
                "text": "第三句结尾字幕",
                "target_start_us": 10_000_000,
                "target_duration_us": 3_000_000,
            },
        ]
        plan = make_plan(
            tracks=[{"name": "main", "segments": main_segments}] + overlay_tracks,
            subtitles=subtitles,
            draft_name="突破十素材上限",
            canvas=(1080, 1920),
            fps=60,
        )

        result, _, _ = self.build_draft(plan)
        self.assertTrue(result.verified)
        self.assertEqual(result.files, list(guards.GENERATED_FILES))
        self.assertEqual(result.video_track_count, 3)
        self.assertEqual(result.video_segment_count, 17)
        self.assertEqual(result.subtitle_count, 3)
        self.assertEqual(result.unique_media_count, 15)
        self.assertEqual(result.total_duration_us, 15_000_000)
        self.assertEqual(result.fps, 60.0)
        self.assertTrue(result.output_dir.is_dir())
        for filename in guards.GENERATED_FILES:
            self.assertTrue(
                (result.output_dir / filename).is_file(),
                "应写入标准文件 {}".format(filename),
            )

        draft_content = read_json_file(result.output_dir / "draft_content.json")
        self.assertEqual(draft_content["duration"], 15_000_000)
        self.assertEqual(draft_content["fps"], 60.0)
        self.assertEqual(
            draft_content["canvas_config"],
            {"height": 1920, "ratio": "9:16", "width": 1080},
        )
        video_tracks = [
            track for track in draft_content["tracks"] if track["type"] == "video"
        ]
        self.assertEqual(len(video_tracks), 3)
        self.assertEqual(len(video_tracks[0]["segments"]), 15)
        self.assertEqual(len(video_tracks[1]["segments"]), 1)
        self.assertEqual(len(video_tracks[2]["segments"]), 1)
        for overlay_track in video_tracks[1:]:
            overlay_segment = overlay_track["segments"][0]
            self.assertEqual(overlay_segment["volume"], 0.0)
            self.assertEqual(overlay_segment["last_nonzero_volume"], 1.0)

        materials = draft_content["materials"]
        self.assertEqual(len(materials["videos"]), 17)
        self.assertEqual(len(materials["texts"]), 3)
        self.assertIn(True, [item["has_audio"] for item in materials["videos"]])
        self.assertIn(False, [item["has_audio"] for item in materials["videos"]])
        for video in materials["videos"]:
            name = Path(video["path"]).name
            self.assertIs(video["has_audio"], has_audio_by_name[name])
            self.assertEqual(video["duration"], 1_500_000)

        text_tracks = [
            track for track in draft_content["tracks"] if track["type"] == "text"
        ]
        self.assertEqual(len(text_tracks), 1)
        self.assertEqual(len(text_tracks[0]["segments"]), 3)
        self.assertEqual(list(self.tmp.rglob("root_meta_info.json")), [])

    def test_shared_local_material_id_and_dual_json_consistency(self) -> None:
        chinese_rel = "中文素材/夏日旅行_测试视频.mp4"
        chinese_bytes = b"chinese-video-payload"
        chinese_payload = {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "side_data_list": [{"rotation": 90}],
                    "avg_frame_rate": "60/1",
                },
                {"codec_type": "audio"},
            ],
            "format": {"duration": "5.0"},
        }
        resolved_chinese = self.register_probe_payload(
            chinese_rel, chinese_payload, chinese_bytes
        )
        self.add_media(
            "静音/无音轨素材.mp4",
            duration_us=4_000_000,
            width=1080,
            height=1920,
            has_audio=False,
        )

        main_segments = [
            make_segment(
                chinese_rel,
                source_start_us=0,
                source_duration_us=1_000_000,
                target_start_us=index * 1_000_000,
            )
            for index in range(3)
        ]
        overlay_track = {
            "name": "silent_broll",
            "is_overlay": True,
            "segments": [
                make_segment(
                    "静音/无音轨素材.mp4",
                    source_start_us=0,
                    source_duration_us=1_000_000,
                    target_start_us=0,
                )
            ],
        }
        plan = make_plan(
            tracks=[{"name": "main", "segments": main_segments}, overlay_track],
            draft_name="中文路径复用测试",
            canvas=(1080, 1920),
            fps=60,
        )

        result, _, _ = self.build_draft(plan)
        self.assertTrue(result.verified)
        self.assertEqual(result.unique_media_count, 2)

        draft_content = read_json_file(result.output_dir / "draft_content.json")
        draft_meta = read_json_file(result.output_dir / "draft_meta_info.json")
        self.assertEqual(draft_content["duration"], 3_000_000)
        self.assertEqual(draft_meta["tm_duration"], 3_000_000)
        self.assertEqual(
            draft_content["canvas_config"],
            {"height": 1920, "ratio": "9:16", "width": 1080},
        )

        type0_values = [
            entry["value"]
            for entry in draft_meta["draft_materials"]
            if entry.get("type") == 0
        ]
        self.assertEqual(len(type0_values), 1)
        meta_values = type0_values[0]
        self.assertEqual(len(meta_values), 2)

        expected_posix = resolved_chinese.as_posix()
        matching_meta = [
            entry for entry in meta_values if entry["file_Path"] == expected_posix
        ]
        self.assertEqual(len(matching_meta), 1)
        meta_entry = matching_meta[0]
        self.assertNotIn("\\", meta_entry["file_Path"])
        self.assertIn("中文素材", meta_entry["file_Path"])
        self.assertIn("夏日旅行_测试视频.mp4", meta_entry["file_Path"])
        self.assertEqual(
            json.dumps(meta_values, ensure_ascii=False).count(expected_posix), 1
        )
        self.assertEqual(
            meta_entry["extra_info"], "夏日旅行_测试视频.mp4"
        )
        self.assertEqual(meta_entry["width"], 1080)
        self.assertEqual(meta_entry["height"], 1920)
        self.assertEqual(meta_entry["duration"], 5_000_000)

        videos = draft_content["materials"]["videos"]
        chinese_videos = [
            video for video in videos if video["path"] == meta_entry["file_Path"]
        ]
        self.assertEqual(len(chinese_videos), 3)
        for video in chinese_videos:
            self.assertEqual(video["local_material_id"], meta_entry["id"])
            self.assertEqual(video["path"], meta_entry["file_Path"])
            self.assertEqual(video["material_name"], meta_entry["extra_info"])
            self.assertEqual(video["material_name"], "夏日旅行_测试视频.mp4")
            self.assertEqual(video["duration"], 5_000_000)
            self.assertEqual(video["width"], 1080)
            self.assertEqual(video["height"], 1920)
            self.assertIs(video["has_audio"], True)

        sharing_ids = {video["local_material_id"] for video in chinese_videos}
        self.assertEqual(sharing_ids, {meta_entry["id"]})

        silent_videos = [
            video for video in videos if video["path"] != meta_entry["file_Path"]
        ]
        self.assertEqual(len(silent_videos), 1)
        silent_video = silent_videos[0]
        self.assertIs(silent_video["has_audio"], False)
        self.assertEqual(silent_video["duration"], 4_000_000)
        self.assertEqual(silent_video["width"], 1080)
        self.assertEqual(silent_video["height"], 1920)
        self.assertEqual(silent_video["material_name"], "无音轨素材.mp4")
        meta_ids = {entry["id"] for entry in meta_values}
        self.assertEqual(len(meta_ids), 2)
        for video in videos:
            self.assertIn(video["local_material_id"], meta_ids)

    def test_auto_landscape_fill_and_custom_frame(self) -> None:
        rel = "横屏素材/landscape.mp4"
        resolved = self.add_media(
            rel,
            duration_us=5_000_000,
            width=1920,
            height=1080,
            has_audio=True,
        )
        self.assertEqual(resolved, (self.tmp / rel).resolve())
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            rel,
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                            auto_landscape_fill=True,
                        ),
                        make_segment(
                            rel,
                            source_start_us=1_000_000,
                            source_duration_us=1_000_000,
                            target_start_us=1_000_000,
                            scale_x=1.25,
                            scale_y=0.8,
                            transform_x=0.15,
                            transform_y=-0.35,
                        ),
                    ],
                }
            ],
            draft_name="横转竖铺满测试",
            canvas=(1080, 1920),
            fps=60,
        )

        normalized, _ = pm.validate_or_raise(
            plan, media_prober=self.prober, base_dir=self.tmp
        )
        normalized_segments = normalized["video_tracks"][0]["segments"]
        self.assertEqual(normalized_segments[0]["scale_x"], 3.160494)
        self.assertEqual(normalized_segments[0]["scale_y"], 3.160494)

        result, _, _ = self.build_draft(plan)
        self.assertTrue(result.verified)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        segments = draft_content["tracks"][0]["segments"]
        self.assertEqual(segments[0]["clip"]["scale"]["x"], 3.160494)
        self.assertEqual(segments[0]["clip"]["scale"]["y"], 3.160494)
        self.assertEqual(segments[1]["clip"]["scale"]["x"], 1.25)
        self.assertEqual(segments[1]["clip"]["scale"]["y"], 0.8)
        self.assertEqual(segments[1]["clip"]["transform"]["x"], 0.15)
        self.assertEqual(segments[1]["clip"]["transform"]["y"], -0.35)

    def test_volume_db_and_mute_controls(self) -> None:
        rel = "音频控制/voice.mp4"
        self.add_media(
            rel,
            duration_us=5_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            rel,
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                            volume_db=12.0,
                        ),
                        make_segment(
                            rel,
                            source_start_us=1_000_000,
                            source_duration_us=1_000_000,
                            target_start_us=1_000_000,
                            volume_db=12.0,
                            mute=True,
                        ),
                    ],
                }
            ],
            draft_name="音频增益静音测试",
        )

        result, _, _ = self.build_draft(plan)
        self.assertTrue(result.verified)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        segments = draft_content["tracks"][0]["segments"]
        self.assertEqual(segments[0]["volume"], 3.981072)
        self.assertEqual(segments[0]["last_nonzero_volume"], 3.981072)
        self.assertEqual(segments[1]["volume"], 0.0)
        self.assertEqual(segments[1]["last_nonzero_volume"], 1.0)
        self.assertIs(draft_content["materials"]["videos"][0]["has_audio"], True)

    def test_subtitle_rich_text_style_and_position(self) -> None:
        rel = "字幕/background.mp4"
        self.add_media(
            rel,
            duration_us=6_000_000,
            width=1080,
            height=1920,
            has_audio=False,
        )
        subtitle_texts = ["你好剪映世界", "第二句中文字幕", "第三条收尾字幕"]
        subtitles = [
            {
                "text": subtitle_texts[0],
                "target_start_us": 0,
                "target_duration_us": 1_000_000,
            },
            {
                "text": subtitle_texts[1],
                "target_start_us": 1_500_000,
                "target_duration_us": 1_000_000,
            },
            {
                "text": subtitle_texts[2],
                "target_start_us": 3_000_000,
                "target_duration_us": 1_500_000,
            },
        ]
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            rel,
                            source_start_us=0,
                            source_duration_us=5_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ],
            subtitles=subtitles,
            draft_name="字幕富文本测试",
            canvas=(1080, 1920),
            fps=60,
        )

        result, _, _ = self.build_draft(plan)
        self.assertTrue(result.verified)
        self.assertEqual(result.subtitle_count, 3)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        texts = draft_content["materials"]["texts"]
        self.assertEqual(len(texts), 3)
        text_tracks = [
            track for track in draft_content["tracks"] if track["type"] == "text"
        ]
        self.assertEqual(len(text_tracks), 1)
        text_segments = text_tracks[0]["segments"]
        self.assertEqual(len(text_segments), 3)

        for index, text_value in enumerate(subtitle_texts):
            material = texts[index]
            self.assertEqual(material["type"], "subtitle")
            self.assertIs(material["is_rich_text"], True)
            self.assertEqual(material["text_color"], "#FFFFFF")
            self.assertEqual(material["border_color"], "#000000")
            self.assertEqual(material["stroke_color"], "#000000")
            content = json.loads(material["content"])
            self.assertEqual(content["text"], text_value)
            style = content["styles"][0]
            self.assertEqual(style["range"], [0, len(text_value)])
            self.assertEqual(
                style["fill"]["content"]["solid"]["color"], [1.0, 1.0, 1.0]
            )
            self.assertEqual(
                style["strokes"][0]["content"]["solid"]["color"], [0.0, 0.0, 0.0]
            )
            segment = text_segments[index]
            self.assertEqual(segment["material_id"], material["id"])
            self.assertEqual(segment["clip"]["transform"]["x"], 0.0)
            self.assertEqual(segment["clip"]["transform"]["y"], -0.78)
            self.assertEqual(
                segment["target_timerange"],
                {"duration": subtitles[index]["target_duration_us"], "start": subtitles[index]["target_start_us"]},
            )

    def test_unique_suffix_prevents_overwrite_and_no_root_meta(self) -> None:
        rel = "唯一/unique.mp4"
        self.add_media(
            rel,
            duration_us=2_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            rel,
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ],
            draft_name="定时唯一测试",
        )
        fixed_now = datetime(2026, 1, 2, 3, 4, 5)

        first, parent, root = self.build_draft(plan, now=fixed_now)
        self.assertTrue(first.verified)
        self.assertEqual(first.draft_name, "定时唯一测试_20260102_030405")
        snapshot = {
            filename: (first.output_dir / filename).read_bytes()
            for filename in guards.GENERATED_FILES
        }

        second, _, _ = self.build_draft(plan, now=fixed_now)
        self.assertTrue(second.verified)
        self.assertEqual(second.draft_name, "定时唯一测试_20260102_030405_01")
        self.assertNotEqual(first.output_dir, second.output_dir)
        self.assertTrue(first.output_dir.is_dir())
        self.assertTrue(second.output_dir.is_dir())
        for filename, before_bytes in snapshot.items():
            self.assertEqual(
                (first.output_dir / filename).read_bytes(),
                before_bytes,
                "第 2 次生成不得覆盖第 1 次的 {}".format(filename),
            )
        second_content = read_json_file(second.output_dir / "draft_content.json")
        self.assertEqual(second_content["name"], second.draft_name)
        first_content = read_json_file(first.output_dir / "draft_content.json")
        self.assertEqual(first_content["name"], first.draft_name)

        self.assertFalse((root / "root_meta_info.json").exists())
        self.assertFalse((parent / "root_meta_info.json").exists())
        self.assertEqual(list(self.tmp.rglob("root_meta_info.json")), [])

    def test_invalid_plan_blocks_disk_write(self) -> None:
        root = self.tmp / "draft_root"
        root.mkdir()
        parent = self.tmp / "empty_parent"
        parent.mkdir()
        self.assertEqual(list(parent.iterdir()), [])

        missing_plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [make_segment("not_exists/缺失素材.mp4")],
                }
            ],
            draft_name="缺文件阻断",
        )
        with self.assertRaises(pm.PlanValidationError):
            engine.build_and_write_draft(
                missing_plan,
                draft_root=root,
                output_parent=parent,
                media_prober=self.prober,
                base_dir=self.tmp,
            )
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(list(root.iterdir()), [])

        rel = "短素材/short.mp4"
        self.add_media(
            rel,
            duration_us=2_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )
        out_of_range_plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            rel,
                            source_start_us=1_500_000,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ],
            draft_name="越界阻断",
        )
        with self.assertRaises(pm.PlanValidationError):
            engine.build_and_write_draft(
                out_of_range_plan,
                draft_root=root,
                output_parent=parent,
                media_prober=self.prober,
                base_dir=self.tmp,
            )
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(list(root.iterdir()), [])

    def test_load_verifier_import_failure_raises_plain_draft_error(self) -> None:
        with mock.patch.dict(
            sys.modules,
            {"scripts.plain_draft.verifier": None, "verifier": None},
        ):
            with self.assertRaises(guards.PlainDraftError) as ctx:
                engine._load_verifier()
        message = str(ctx.exception)
        self.assertIn("无法加载写后自校验模块", message)
        self.assertIn("verifier", message)

    def test_build_with_verify_true_and_none_verifier_raises(self) -> None:
        rel = "校验缺失/verify_none.mp4"
        self.add_media(
            rel,
            duration_us=2_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            rel,
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ],
            draft_name="校验缺失测试",
        )
        root = self.tmp / "draft_root"
        root.mkdir(parents=True, exist_ok=True)
        parent = self.tmp / "verify_none_out"
        parent.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(engine, "_load_verifier", return_value=None):
            with self.assertRaises(guards.PlainDraftError) as ctx:
                engine.build_and_write_draft(
                    plan,
                    draft_root=root,
                    output_parent=parent,
                    media_prober=self.prober,
                    base_dir=self.tmp,
                    verify=True,
                )
        message = str(ctx.exception)
        self.assertIn("启用写后自校验但未能加载", message)
        self.assertIn("verifier", message)


class TestEngineV02H2Fields(_MediaFixtureMixin, unittest.TestCase):
    """V0.2-H2 step1：字幕默认颜色、片段/轨道显隐与 export_range 落盘及校验。"""

    def setUp(self) -> None:
        self.setup_fixture()
        self.add_media(
            "clip.mp4",
            duration_us=5_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )

    def _plan(
        self,
        *,
        tracks: list[dict[str, object]] | None = None,
        subtitles: list[dict[str, object]] | None = None,
        export_range: object = ...,
        draft_name: str = "H2字段测试",
    ) -> dict[str, object]:
        if tracks is None:
            tracks = [
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=5_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ]
        plan = make_plan(
            tracks=tracks,
            subtitles=subtitles,
            draft_name=draft_name,
            canvas=(1080, 1920),
            fps=60,
        )
        if export_range is not ...:
            plan["export_range"] = export_range
        return plan

    def test_use_effect_default_color_is_false(self) -> None:
        plan = self._plan(
            subtitles=[
                {
                    "text": "默认颜色标记",
                    "target_start_us": 0,
                    "target_duration_us": 1_000_000,
                }
            ],
            draft_name="默认颜色标记测试",
        )
        result, _, _ = self.build_draft(plan, out_name="default_color")
        self.assertTrue(result.verified)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        material = draft_content["materials"]["texts"][0]
        self.assertIs(material["use_effect_default_color"], False)

    def test_segment_visible_written_to_draft_content(self) -> None:
        plan = self._plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                            visible=False,
                        ),
                        make_segment(
                            "clip.mp4",
                            source_start_us=1_000_000,
                            source_duration_us=1_000_000,
                            target_start_us=1_000_000,
                        ),
                    ],
                }
            ],
            draft_name="片段显隐测试",
        )
        result, _, _ = self.build_draft(plan, out_name="segment_visible")
        self.assertTrue(result.verified)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        video_track = [
            track for track in draft_content["tracks"] if track["type"] == "video"
        ][0]
        segments = video_track["segments"]
        self.assertIs(segments[0]["visible"], False)
        self.assertIs(segments[1]["visible"], True)

    def test_video_track_visible_writes_attribute_0_or_2(self) -> None:
        plan = self._plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                },
                {
                    "name": "hidden_overlay",
                    "is_overlay": True,
                    "visible": False,
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=1_000_000,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                },
            ],
            draft_name="轨道显隐测试",
        )
        result, _, _ = self.build_draft(plan, out_name="track_visible")
        self.assertTrue(result.verified)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        video_tracks = [
            track for track in draft_content["tracks"] if track["type"] == "video"
        ]
        self.assertEqual(len(video_tracks), 2)
        self.assertEqual(video_tracks[0]["attribute"], 0)
        self.assertEqual(video_tracks[1]["attribute"], 2)
        self.assertNotEqual(video_tracks[1]["attribute"], 1)

    def test_export_range_written_to_config_in_us(self) -> None:
        cases = (
            (
                "export_sec",
                {"start_sec": 0.5, "duration_sec": 1.5},
                {"start": 500_000, "duration": 1_500_000},
            ),
            (
                "export_us",
                {"start_us": 1_000_000, "end_us": 3_000_000},
                {"start": 1_000_000, "duration": 2_000_000},
            ),
        )
        for out_name, export_range, expected in cases:
            with self.subTest(export_range=export_range):
                plan = self._plan(
                    export_range=export_range,
                    draft_name="导出区间测试",
                )
                result, _, _ = self.build_draft(plan, out_name=out_name)
                self.assertTrue(result.verified)
                draft_content = read_json_file(
                    result.output_dir / "draft_content.json"
                )
                actual = draft_content["config"]["export_range"]
                self.assertEqual(actual, expected)
                self.assertEqual(set(actual), {"start", "duration"})

        for out_name, export_range in (
            ("export_omitted", ...),
            ("export_none", None),
        ):
            with self.subTest(export_range=export_range):
                plan = self._plan(
                    export_range=export_range,
                    draft_name="无导出区间测试",
                )
                result, _, _ = self.build_draft(plan, out_name=out_name)
                self.assertTrue(result.verified)
                draft_content = read_json_file(
                    result.output_dir / "draft_content.json"
                )
                self.assertNotIn("export_range", draft_content["config"])

    def _build_h2_draft(self, case_name: str) -> tuple[
        engine.DraftBuildResult,
        dict[str, object],
        dict[str, dict[str, object]],
    ]:
        plan = self._plan(
            tracks=[
                {
                    "name": "main",
                    "visible": False,
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=5_000_000,
                            target_start_us=0,
                            visible=False,
                        )
                    ],
                }
            ],
            export_range={"start_sec": 0.5, "duration_sec": 1.5},
            draft_name="H2篡改检测",
        )
        normalized, media_info = pm.validate_or_raise(
            plan, media_prober=self.prober, base_dir=self.tmp
        )
        result, _, _ = self.build_draft(plan, out_name=case_name)
        self.assertTrue(result.verified)
        errors = verifier.verify_generated_draft(
            result.output_dir,
            normalized_plan=normalized,
            media_info=media_info,
            expected_draft_name=result.draft_name,
        )
        self.assertEqual(errors, [])
        return result, normalized, media_info

    def test_verifier_catches_segment_visible_mismatch(self) -> None:
        result, normalized, media_info = self._build_h2_draft("tamper_visible")
        content_path = result.output_dir / "draft_content.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        video_track = [
            track for track in data["tracks"] if track["type"] == "video"
        ][0]
        video_track["segments"][0]["visible"] = True
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(
            result.output_dir,
            normalized_plan=normalized,
            media_info=media_info,
            expected_draft_name=result.draft_name,
        )
        self.assertTrue(errors)
        self.assertTrue(
            any("visible" in message and "不一致" in message for message in errors),
            "应精准报片段 visible 与计划不一致：{}".format(errors),
        )

    def test_verifier_catches_track_attribute_1_instead_of_2(self) -> None:
        result, normalized, media_info = self._build_h2_draft("tamper_attribute")
        content_path = result.output_dir / "draft_content.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        video_track = [
            track for track in data["tracks"] if track["type"] == "video"
        ][0]
        video_track["attribute"] = 1
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(
            result.output_dir,
            normalized_plan=normalized,
            media_info=media_info,
            expected_draft_name=result.draft_name,
        )
        self.assertTrue(errors)
        self.assertTrue(
            any("attribute" in message and "期望值 2" in message for message in errors),
            "应精准报轨道 attribute=1 与 visible=False 期望值 2 不一致：{}".format(
                errors
            ),
        )

    def test_verifier_catches_missing_and_mismatched_export_range(self) -> None:
        result, normalized, media_info = self._build_h2_draft("tamper_missing_er")
        content_path = result.output_dir / "draft_content.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        del data["config"]["export_range"]
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(
            result.output_dir,
            normalized_plan=normalized,
            media_info=media_info,
            expected_draft_name=result.draft_name,
        )
        self.assertTrue(errors)
        self.assertTrue(
            any("export_range" in message and "缺少" in message for message in errors),
            "应精准报 config.export_range 缺失：{}".format(errors),
        )

        for field, bad_value in (("start", 999_999), ("duration", 1)):
            with self.subTest(field=field):
                result, normalized, media_info = self._build_h2_draft(
                    "tamper_er_{}".format(field)
                )
                content_path = result.output_dir / "draft_content.json"
                data = json.loads(content_path.read_text(encoding="utf-8"))
                data["config"]["export_range"][field] = bad_value
                guards.write_json(content_path, data)

                errors = verifier.verify_generated_draft(
                    result.output_dir,
                    normalized_plan=normalized,
                    media_info=media_info,
                    expected_draft_name=result.draft_name,
                )
                self.assertTrue(errors)
                self.assertTrue(
                    any(
                        "config.export_range.{}".format(field) in message
                        and "不一致" in message
                        for message in errors
                    ),
                    "应精准报 config.export_range.{} 不一致：{}".format(
                        field, errors
                    ),
                )

    def test_backward_compatibility_without_visible_or_export_range(self) -> None:
        plan = self._plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ],
            draft_name="旧计划兼容测试",
        )
        self.assertNotIn("export_range", plan)
        normalized, media_info = pm.validate_or_raise(
            plan, media_prober=self.prober, base_dir=self.tmp
        )
        self.assertIs(normalized["video_tracks"][0]["visible"], True)
        self.assertIs(normalized["video_tracks"][0]["segments"][0]["visible"], True)
        self.assertIsNone(normalized["export_range"])

        result, _, _ = self.build_draft(plan, out_name="backward_compat")
        self.assertTrue(result.verified)
        draft_content = read_json_file(result.output_dir / "draft_content.json")
        video_track = [
            track for track in draft_content["tracks"] if track["type"] == "video"
        ][0]
        self.assertEqual(video_track["attribute"], 0)
        self.assertIs(video_track["segments"][0]["visible"], True)
        self.assertNotIn("export_range", draft_content["config"])

        errors = verifier.verify_generated_draft(
            result.output_dir,
            normalized_plan=normalized,
            media_info=media_info,
            expected_draft_name=result.draft_name,
        )
        self.assertEqual(errors, [])


class TestVerifierTamperDetection(_MediaFixtureMixin, unittest.TestCase):
    """verifier.py 防拒连双 JSON 一致性篡改拦截。"""

    def setUp(self) -> None:
        self.setup_fixture()
        self.add_media(
            "clip.mp4",
            duration_us=5_000_000,
            width=1920,
            height=1080,
            has_audio=True,
        )

    def _plan(self) -> dict[str, object]:
        return make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        ),
                        make_segment(
                            "clip.mp4",
                            source_start_us=1_000_000,
                            source_duration_us=1_000_000,
                            target_start_us=1_000_000,
                        ),
                    ],
                }
            ],
            draft_name="篡改检测测试",
            canvas=(1080, 1920),
            fps=60,
        )

    def _make_draft(self, case_name: str) -> engine.DraftBuildResult:
        result, _, _ = self.build_draft(
            self._plan(), out_name=case_name
        )
        self.assertTrue(result.verified)
        return result

    def test_valid_generated_draft_passes(self) -> None:
        result = self._make_draft("valid")
        normalized, media_info = pm.validate_or_raise(
            self._plan(), media_prober=self.prober, base_dir=self.tmp
        )
        errors = verifier.verify_generated_draft(
            result.output_dir,
            normalized_plan=normalized,
            media_info=media_info,
            expected_draft_name=result.draft_name,
        )
        self.assertEqual(errors, [])

    def test_tamper_empty_local_material_id(self) -> None:
        result = self._make_draft("tamper_local_id")
        content_path = result.output_dir / "draft_content.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        data["materials"]["videos"][0]["local_material_id"] = ""
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(result.output_dir)
        self.assertTrue(errors)
        self.assertTrue(
            any("local_material_id" in message for message in errors),
            "应精准报 local_material_id 非法：{}".format(errors),
        )

    def test_tamper_video_duration_mismatch_with_meta(self) -> None:
        result = self._make_draft("tamper_duration")
        content_path = result.output_dir / "draft_content.json"
        meta_path = result.output_dir / "draft_meta_info.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_duration = meta["draft_materials"][0]["value"][0]["duration"]
        data["materials"]["videos"][0]["duration"] = meta_duration - 123456
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(result.output_dir)
        self.assertTrue(errors)
        self.assertTrue(
            any(
                "duration" in message and "不一致" in message
                for message in errors
            ),
            "应精准报 duration 与 meta 不一致：{}".format(errors),
        )

    def test_tamper_width_height_mismatch_with_meta(self) -> None:
        result = self._make_draft("tamper_size")
        content_path = result.output_dir / "draft_content.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        data["materials"]["videos"][0]["width"] = 1280
        data["materials"]["videos"][0]["height"] = 720
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(result.output_dir)
        self.assertTrue(errors)
        self.assertTrue(
            any(
                "width" in message and "不一致" in message
                for message in errors
            ),
            "应精准报 width 与 meta 不一致：{}".format(errors),
        )
        self.assertTrue(
            any(
                "height" in message and "不一致" in message
                for message in errors
            ),
            "应精准报 height 与 meta 不一致：{}".format(errors),
        )

    def test_tamper_shared_extra_material_ref_id(self) -> None:
        result = self._make_draft("tamper_shared_ref")
        content_path = result.output_dir / "draft_content.json"
        data = json.loads(content_path.read_text(encoding="utf-8"))
        video_tracks = [
            track for track in data["tracks"] if track["type"] == "video"
        ]
        segments = video_tracks[0]["segments"]
        self.assertGreaterEqual(len(segments), 2)
        segments[1]["extra_material_refs"][0] = segments[0][
            "extra_material_refs"
        ][0]
        guards.write_json(content_path, data)

        errors = verifier.verify_generated_draft(result.output_dir)
        self.assertTrue(errors)
        self.assertTrue(
            any("共用" in message for message in errors),
            "应精准报 extra_material_refs 引用 ID 共用：{}".format(errors),
        )

    def test_tamper_delete_draft_settings(self) -> None:
        result = self._make_draft("tamper_missing_settings")
        (result.output_dir / "draft_settings").unlink()

        errors = verifier.verify_generated_draft(result.output_dir)
        self.assertTrue(errors)
        self.assertTrue(
            any(
                "缺少标准草稿文件" in message and "draft_settings" in message
                for message in errors
            ),
            "应精准报 draft_settings 缺失：{}".format(errors),
        )
        self.assertTrue(
            any("draft_settings" in message for message in errors),
            errors,
        )

    def test_tamper_draft_content_with_utf8_bom(self) -> None:
        result = self._make_draft("tamper_bom")
        content_path = result.output_dir / "draft_content.json"
        raw = content_path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        content_path.write_bytes(b"\xef\xbb\xbf" + raw)

        errors = verifier.verify_generated_draft(result.output_dir)
        self.assertTrue(errors)
        self.assertTrue(
            any("BOM" in message for message in errors),
            "应精准报 draft_content.json 带 BOM：{}".format(errors),
        )
        self.assertTrue(
            any(
                "draft_content.json" in message and "BOM" in message
                for message in errors
            ),
            errors,
        )


class TestCliEndToEnd(_MediaFixtureMixin, unittest.TestCase):
    """cli.py 命令行 validate / build / inspect 端到端离线行为。"""

    def setUp(self) -> None:
        self.setup_fixture()
        self.add_media(
            "clip.mp4",
            duration_us=5_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )

    def _valid_plan(self) -> dict[str, object]:
        return make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                        )
                    ],
                }
            ],
            draft_name="cli测试草稿",
            canvas=(1080, 1920),
            fps=60,
        )

    def _write_plan(self, name: str, plan: dict[str, object]) -> Path:
        path = self.tmp / name
        path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_validate_legal_and_illegal_plan(self) -> None:
        valid_path = self._write_plan("valid_plan.json", self._valid_plan())

        code, out, _ = self._run_cli(
            ["validate", str(valid_path), "--base-dir", str(self.tmp)]
        )
        self.assertEqual(code, 0)
        self.assertIn("剪辑计划校验通过", out)

        code, out, _ = self._run_cli(
            ["validate", str(valid_path), "--base-dir", str(self.tmp), "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["errors"], [])
        self.assertEqual(payload["summary"]["draft_name"], "cli测试草稿")
        self.assertEqual(payload["summary"]["video_segments"], 1)

        invalid_plan = self._valid_plan()
        invalid_plan["video_tracks"][0]["segments"][0]["path"] = "不存在.mp4"
        invalid_path = self._write_plan("invalid_plan.json", invalid_plan)

        code, out, err = self._run_cli(
            ["validate", str(invalid_path), "--base-dir", str(self.tmp)]
        )
        self.assertEqual(code, 1)
        self.assertIn("剪辑计划校验失败", err)

        code, out, _ = self._run_cli(
            ["validate", str(invalid_path), "--base-dir", str(self.tmp), "--json"]
        )
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertIs(payload["ok"], False)
        self.assertTrue(payload["errors"])

    def test_build_rejects_force_option(self) -> None:
        plan_path = self._write_plan("valid_plan.json", self._valid_plan())
        out_dir = self.tmp / "force_out"
        out_dir.mkdir()

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
            stderr
        ):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["build", str(plan_path), "--force"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--force", stderr.getvalue())
        self.assertEqual(list(out_dir.iterdir()), [])

    def test_build_json_unique_suffix_and_verified(self) -> None:
        plan_path = self._write_plan("valid_plan.json", self._valid_plan())
        out_dir = self.tmp / "cli_out"
        out_dir.mkdir()
        root_dir = self.tmp / "cli_root"
        root_dir.mkdir()
        argv = [
            "build",
            str(plan_path),
            "--base-dir",
            str(self.tmp),
            "--output-parent",
            str(out_dir),
            "--draft-root",
            str(root_dir),
            "--json",
        ]

        code, out, _ = self._run_cli(argv)
        self.assertEqual(code, 0)
        first = json.loads(out)
        self.assertIs(first["ok"], True)
        self.assertIs(first["verified"], True)
        self.assertTrue(first["draft_name"].startswith("cli测试草稿_"))
        self.assertEqual(first["files"], list(guards.GENERATED_FILES))
        first_dir = Path(first["output_dir"])
        self.assertTrue(first_dir.is_dir())
        for filename in guards.GENERATED_FILES:
            self.assertTrue((first_dir / filename).is_file())

        code, out, _ = self._run_cli(argv)
        self.assertEqual(code, 0)
        second = json.loads(out)
        self.assertIs(second["ok"], True)
        self.assertIs(second["verified"], True)
        self.assertNotEqual(second["draft_name"], first["draft_name"])
        self.assertNotEqual(second["output_dir"], first["output_dir"])
        second_dir = Path(second["output_dir"])
        self.assertTrue(first_dir.is_dir())
        self.assertTrue(second_dir.is_dir())
        self.assertEqual(
            list((out_dir / "..").resolve().rglob("root_meta_info.json")), []
        )

    def test_inspect_plaintext_and_encrypted_readonly(self) -> None:
        plan_path = self._write_plan("valid_plan.json", self._valid_plan())
        out_dir = self.tmp / "inspect_out"
        out_dir.mkdir()
        root_dir = self.tmp / "inspect_root"
        root_dir.mkdir()
        code, out, _ = self._run_cli(
            [
                "build",
                str(plan_path),
                "--base-dir",
                str(self.tmp),
                "--output-parent",
                str(out_dir),
                "--draft-root",
                str(root_dir),
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        draft_dir = Path(json.loads(out)["output_dir"])

        code, out, _ = self._run_cli(["inspect", str(draft_dir), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["state"], "plaintext")

        encrypted_dir = self.tmp / "encrypted_draft"
        encrypted_dir.mkdir()
        encrypted_file = encrypted_dir / "draft_content.json"
        cipher_bytes = b"\xff\xfe\x00\x01\x02cipher-bytes-should-not-change"
        encrypted_file.write_bytes(cipher_bytes)
        before = encrypted_file.read_bytes()

        code, out, _ = self._run_cli(
            ["inspect", str(encrypted_file), "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["state"], "encrypted")
        self.assertEqual(encrypted_file.read_bytes(), before)

    def test_v03_h2_text_track_and_segment_visible_and_no_audio_fades(self) -> None:
        plan = self._valid_plan()
        plan["subtitles_visible"] = False
        plan["subtitles"] = [
            {
                "text": "结构条一",
                "target_start_us": 0,
                "target_duration_us": 500_000,
                "visible": False,
            },
            {
                "text": "结构条二",
                "target_start_us": 500_000,
                "target_duration_us": 500_000,
            },
        ]
        result, _, _ = self.build_draft(plan, out_name="text_visible_h2")
        self.assertTrue(result.verified)
        content = read_json_file(result.output_dir / "draft_content.json")
        text_tracks = [t for t in content["tracks"] if t["type"] == "text"]
        self.assertEqual(len(text_tracks), 1)
        self.assertEqual(text_tracks[0]["attribute"], 2)
        self.assertIs(text_tracks[0]["segments"][0]["visible"], False)
        self.assertIs(text_tracks[0]["segments"][1]["visible"], True)
        self.assertEqual(content["materials"]["audio_fades"], [])
        video_tracks = [t for t in content["tracks"] if t["type"] == "video"]
        self.assertEqual(len(video_tracks[0]["segments"][0]["extra_material_refs"]), 4)


class TestHandoffMap(_MediaFixtureMixin, unittest.TestCase):
    """明文交接地图 build_handoff_map 与 build_and_write_draft 自动落盘。"""

    def setUp(self) -> None:
        self.setup_fixture()
        self.add_media(
            "clip.mp4",
            duration_us=5_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )

    def _plan(self) -> dict[str, object]:
        return make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=0,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                            name="主镜头",
                            bucket="A",
                            needs_stabilize=True,
                        )
                    ],
                },
                {
                    "name": "V2_Broll",
                    "segments": [
                        make_segment(
                            "clip.mp4",
                            source_start_us=1_000_000,
                            source_duration_us=1_000_000,
                            target_start_us=0,
                            role="backup_pool",
                            bucket="B",
                        )
                    ],
                },
            ],
            subtitles=[
                {
                    "text": "字幕一",
                    "target_start_us": 0,
                    "target_duration_us": 1_000_000,
                }
            ],
            draft_name="交接测试",
            canvas=(1080, 1920),
            fps=60,
        )

    def test_build_handoff_map_pure_function(self) -> None:
        normalized, media_info = pm.validate_or_raise(
            self._plan(), media_prober=self.prober, base_dir=self.tmp
        )
        draft_content, _draft_id = engine.build_draft_content(
            normalized, media_info, "交接测试草稿"
        )
        handoff = engine.build_handoff_map(
            draft_content, normalized, self.tmp
        )
        self.assertEqual(handoff["schema_version"], "1.0")
        self.assertEqual(handoff["draft_name"], draft_content["name"])
        self.assertEqual(handoff["draft_id"], draft_content["id"])
        self.assertEqual(
            handoff["output_dir"], self.tmp.resolve().as_posix()
        )
        self.assertEqual(
            handoff["canvas"],
            {"width": 1080, "height": 1920, "ratio": "9:16"},
        )
        self.assertEqual(handoff["fps"], 60.0)
        self.assertEqual(handoff["total_duration_sec"], 1.0)
        self.assertIsNone(handoff["export_range"])

        video_tracks = handoff["video_tracks"]
        self.assertEqual(len(video_tracks), 2)
        self.assertEqual(video_tracks[0]["track_index"], 0)
        self.assertEqual(video_tracks[0]["name"], "main")
        self.assertIs(video_tracks[0]["visible"], True)
        draft_video_tracks = [
            t for t in draft_content["tracks"] if t["type"] == "video"
        ]
        draft_seg0 = draft_video_tracks[0]["segments"][0]
        seg0 = video_tracks[0]["segments"][0]
        self.assertEqual(seg0["segment_index"], 0)
        self.assertEqual(seg0["segment_id"], draft_seg0["id"])
        self.assertEqual(seg0["material_id"], draft_seg0["material_id"])
        self.assertEqual(seg0["name"], "主镜头")
        self.assertTrue(seg0["path"].endswith("/clip.mp4"))
        self.assertEqual(seg0["role"], "main")
        self.assertEqual(seg0["bucket"], "A")
        self.assertIs(seg0["visible"], True)
        self.assertIs(seg0["mute"], False)
        self.assertEqual(seg0["volume"], 1.0)
        self.assertIs(seg0["is_backup"], False)
        self.assertEqual(seg0["source_start_sec"], 0.0)
        self.assertEqual(seg0["source_duration_sec"], 1.0)
        self.assertEqual(seg0["source_end_sec"], 1.0)
        self.assertEqual(seg0["target_start_sec"], 0.0)
        self.assertEqual(seg0["target_duration_sec"], 1.0)
        self.assertEqual(seg0["target_end_sec"], 1.0)

        seg1 = video_tracks[1]["segments"][0]
        self.assertEqual(video_tracks[1]["track_index"], 1)
        self.assertEqual(video_tracks[1]["name"], "V2_Broll")
        self.assertEqual(seg1["role"], "backup_pool")
        self.assertEqual(seg1["bucket"], "B")
        self.assertIs(seg1["is_backup"], True)

        self.assertEqual(len(handoff["backup_segments"]), 1)
        backup = handoff["backup_segments"][0]
        self.assertEqual(backup["track_index"], 1)
        self.assertEqual(backup["track_name"], "V2_Broll")
        self.assertEqual(backup["segment_index"], 0)
        self.assertEqual(backup["segment_id"], seg1["segment_id"])
        self.assertEqual(backup["name"], seg1["name"])
        self.assertEqual(backup["bucket"], "B")
        self.assertEqual(backup["target_start_sec"], 0.0)
        self.assertEqual(backup["target_duration_sec"], 1.0)

        self.assertEqual(len(handoff["subtitles"]), 1)
        sub = handoff["subtitles"][0]
        draft_text_tracks = [
            t for t in draft_content["tracks"] if t["type"] == "text"
        ]
        self.assertEqual(
            sub["segment_id"],
            draft_text_tracks[0]["segments"][0]["id"],
        )
        self.assertEqual(sub["text"], "字幕一")
        self.assertIs(sub["visible"], True)
        self.assertEqual(sub["target_start_sec"], 0.0)
        self.assertEqual(sub["target_duration_sec"], 1.0)
        self.assertEqual(sub["target_end_sec"], 1.0)

        self.assertEqual(len(handoff["pending_refinements"]), 1)
        self.assertIn(
            "needs_stabilize",
            " ".join(handoff["pending_refinements"][0]["reasons"]),
        )

    def test_handoff_map_export_range_marks_backup(self) -> None:
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment("clip.mp4", 0, 1_000_000, 0),
                        make_segment("clip.mp4", 1_000_000, 1_000_000, 1_000_000),
                    ],
                }
            ],
            draft_name="导出区间测试",
        )
        plan["export_range"] = {"start_us": 0, "duration_us": 1_000_000}
        normalized, media_info = pm.validate_or_raise(
            plan, media_prober=self.prober, base_dir=self.tmp
        )
        draft_content, _draft_id = engine.build_draft_content(
            normalized, media_info, "导出区间测试草稿"
        )
        handoff = engine.build_handoff_map(
            draft_content, normalized, self.tmp
        )
        self.assertEqual(
            handoff["export_range"],
            {"start_sec": 0.0, "duration_sec": 1.0, "end_sec": 1.0},
        )
        segs = handoff["video_tracks"][0]["segments"]
        self.assertIs(segs[0]["is_backup"], False)
        self.assertIs(segs[1]["is_backup"], True)
        self.assertEqual(len(handoff["backup_segments"]), 1)
        self.assertEqual(handoff["backup_segments"][0]["segment_index"], 1)

    def test_build_and_write_draft_writes_handoff_map(self) -> None:
        result, _parent, _root = self.build_draft(self._plan())
        self.assertTrue(result.verified)
        self.assertEqual(result.files, list(guards.GENERATED_FILES))
        self.assertEqual(
            result.handoff_map_path,
            result.output_dir / engine.HANDOFF_MAP_FILENAME,
        )
        handoff_file = result.output_dir / engine.HANDOFF_MAP_FILENAME
        self.assertTrue(handoff_file.is_file())
        raw = handoff_file.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r\n", raw)
        handoff = json.loads(raw.decode("utf-8"))
        draft = read_json_file(result.output_dir / "draft_content.json")
        draft_video = [t for t in draft["tracks"] if t["type"] == "video"][0]
        seg = handoff["video_tracks"][0]["segments"][0]
        self.assertEqual(seg["segment_id"], draft_video["segments"][0]["id"])
        self.assertEqual(
            seg["material_id"], draft_video["segments"][0]["material_id"]
        )
        self.assertEqual(
            handoff["pending_refinements"], result.pending_refinements
        )
        self.assertEqual(len(handoff["backup_segments"]), 1)
        for filename in guards.GENERATED_FILES:
            self.assertTrue((result.output_dir / filename).is_file())


class TestPendingRefinementsVisibleExportZone(_MediaFixtureMixin, unittest.TestCase):
    """pending_refinements / handoff_map 仅统计正片可见导出选区内片段。"""

    def setUp(self) -> None:
        self.setup_fixture()
        self.add_media(
            "clip.mp4",
            duration_us=5_000_000,
            width=1080,
            height=1920,
            has_audio=True,
        )

    def _plan(self) -> dict[str, object]:
        plan = make_plan(
            tracks=[
                {
                    "name": "main",
                    "segments": [
                        make_segment(
                            "clip.mp4", 0, 1_000_000, 0,
                            name="正片主镜", needs_stabilize=True,
                        ),
                        make_segment(
                            "clip.mp4", 0, 1_000_000, 1_000_000,
                            name="同轨隐藏备胎", visible=False, needs_stabilize=True,
                        ),
                        make_segment(
                            "clip.mp4", 0, 1_000_000, 2_000_000,
                            name="右侧备选池", needs_stabilize=True,
                        ),
                    ],
                },
                {
                    "name": "hidden_overlay",
                    "visible": False,
                    "segments": [
                        make_segment(
                            "clip.mp4", 0, 1_000_000, 0,
                            name="隐藏轨备胎", needs_stabilize=True,
                        )
                    ],
                },
                {
                    "name": "backup_pool",
                    "role": "backup_pool",
                    "segments": [
                        make_segment(
                            "clip.mp4", 0, 1_000_000, 0,
                            name="备选池轨片段", needs_stabilize=True,
                        )
                    ],
                },
            ],
            draft_name="可见导出选区过滤",
            canvas=(1080, 1920),
            fps=60,
        )
        plan["export_range"] = {"start_sec": 0, "duration_sec": 2}
        return plan

    def test_pending_refinements_and_handoff_exclude_hidden_and_backup(self) -> None:
        normalized, media_info = pm.validate_or_raise(
            self._plan(), media_prober=self.prober, base_dir=self.tmp
        )
        self.assertEqual(
            normalized["video_tracks"][2].get("role"), "backup_pool"
        )

        pending = engine.collect_pending_refinements(normalized)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["track"], "main")
        self.assertEqual(pending[0]["segment_index"], 0)
        self.assertEqual(pending[0]["name"], "正片主镜")

        draft_content, _draft_id = engine.build_draft_content(
            normalized, media_info, "可见导出选区过滤草稿"
        )
        handoff = engine.build_handoff_map(
            draft_content, normalized, self.tmp
        )
        self.assertEqual(handoff["pending_refinements"], pending)
        # 交接地图仍完整保留全部轨道与备选标记
        self.assertEqual(len(handoff["video_tracks"]), 3)
        self.assertEqual(len(handoff["backup_segments"]), 1)

        result, _, _ = self.build_draft(self._plan(), out_name="visible_zone_out")
        self.assertEqual(result.pending_refinements, pending)


if __name__ == "__main__":
    unittest.main()
