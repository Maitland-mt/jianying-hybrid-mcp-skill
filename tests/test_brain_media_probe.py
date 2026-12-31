#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V0.3-H1 media.py creation_time 离线单元测试。

覆盖：
1. `_extract_creation_time` 优先级：format.tags creation_time（键名大小写不敏感）
   > format.tags com.apple.quicktime.creationdate > video.tags > audio.tags；
2. 去除首尾空白，缺失 / 空串 / 纯空白返回 None；
3. `parse_probe_json`、`probe` 与 `probe_dir` 输出均包含 `creation_time`，
   且既有字段保持向后兼容。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import media  # noqa: E402


def _payload(
    fmt_tags=None,
    video_tags=None,
    audio_tags=None,
) -> dict:
    fmt: dict = {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration": "10.0",
        "size": "1024",
        "bit_rate": "800000",
    }
    if fmt_tags is not None:
        fmt["tags"] = fmt_tags
    video: dict = {
        "index": 0,
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1920,
        "height": 1080,
        "avg_frame_rate": "30/1",
        "pix_fmt": "yuv420p",
    }
    if video_tags is not None:
        video["tags"] = video_tags
    audio: dict = {
        "index": 1,
        "codec_type": "audio",
        "codec_name": "aac",
        "sample_rate": "48000",
        "channels": 2,
    }
    if audio_tags is not None:
        audio["tags"] = audio_tags
    return {"streams": [video, audio], "format": fmt}


class ExtractCreationTimeTests(unittest.TestCase):
    """`_extract_creation_time` 优先级与清洗测试。"""

    def test_format_creation_time_wins_and_is_trimmed(self):
        fmt = {"tags": {"creation_time": "  2024-05-01T08:00:00.000000Z  "}}
        video = {"tags": {"creation_time": "2020-01-01T00:00:00Z"}}
        audio = {"tags": {"creation_time": "2021-01-01T00:00:00Z"}}
        self.assertEqual(
            media._extract_creation_time(fmt, video, audio),
            "2024-05-01T08:00:00.000000Z",
        )

    def test_format_creation_time_key_is_case_insensitive(self):
        fmt = {"tags": {"Creation_Time": " 2023-12-31T23:59:59Z "}}
        self.assertEqual(
            media._extract_creation_time(fmt, None, None),
            "2023-12-31T23:59:59Z",
        )

    def test_format_creation_time_beats_quicktime_creationdate(self):
        fmt = {
            "tags": {
                "com.apple.quicktime.creationdate": "2022-02-02T02:02:02+0800",
                "creation_time": "2022-01-01T00:00:00Z",
            }
        }
        self.assertEqual(
            media._extract_creation_time(fmt, None, None),
            "2022-01-01T00:00:00Z",
        )

    def test_fallback_to_quicktime_creationdate(self):
        fmt = {"tags": {"com.apple.quicktime.creationdate": " 2022-02-02T02:02:02+0800 "}}
        video = {"tags": {"creation_time": "2020-01-01T00:00:00Z"}}
        self.assertEqual(
            media._extract_creation_time(fmt, video, None),
            "2022-02-02T02:02:02+0800",
        )

    def test_fallback_to_video_then_audio_tags(self):
        video = {"tags": {"creation_time": " 2021-06-01T10:00:00Z "}}
        audio = {"tags": {"creation_time": "2021-07-01T10:00:00Z"}}
        self.assertEqual(
            media._extract_creation_time({}, video, audio),
            "2021-06-01T10:00:00Z",
        )
        self.assertEqual(
            media._extract_creation_time({}, None, audio),
            "2021-07-01T10:00:00Z",
        )

    def test_missing_or_blank_returns_none(self):
        self.assertIsNone(media._extract_creation_time({}, None, None))
        self.assertIsNone(media._extract_creation_time(None, None, None))
        self.assertIsNone(
            media._extract_creation_time(
                {"tags": {"creation_time": "   "}},
                {"tags": {"creation_time": ""}},
                {"tags": {}},
            )
        )
        # 空 format 值回退到有效 video 值
        self.assertEqual(
            media._extract_creation_time(
                {"tags": {"creation_time": "  ", "com.apple.quicktime.creationdate": ""}},
                {"tags": {"creation_time": "2020-03-03T03:03:03Z"}},
                None,
            ),
            "2020-03-03T03:03:03Z",
        )


class ParseProbeCreationTimeTests(unittest.TestCase):
    """`parse_probe_json` / `probe` / `probe_dir` 输出包含 creation_time。"""

    def test_parse_probe_json_contains_creation_time_and_keeps_existing_fields(self):
        info = media.parse_probe_json(
            _payload(fmt_tags={"creation_time": "2024-01-02T03:04:05Z"})
        )
        self.assertEqual(info["creation_time"], "2024-01-02T03:04:05Z")
        # 既有核心字段保持向后兼容
        self.assertEqual(info["width"], 1920)
        self.assertEqual(info["height"], 1080)
        self.assertEqual(info["duration"], 10.0)
        self.assertTrue(info["has_video"])
        self.assertTrue(info["has_audio"])
        self.assertEqual(info["video_codec"], "h264")

    def test_parse_probe_json_missing_creation_time_is_none(self):
        info = media.parse_probe_json(_payload())
        self.assertIn("creation_time", info)
        self.assertIsNone(info["creation_time"])

    def test_probe_output_includes_creation_time(self):
        payload = _payload(fmt_tags={"creation_time": "2023-08-09T10:11:12Z"})
        completed = SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr=""
        )
        with tempfile.TemporaryDirectory(prefix="brain_media_ct_") as tmp:
            source = Path(tmp) / "中文素材.mp4"
            source.write_bytes(b"fake-video")
            with mock.patch.object(
                media._common, "run_command", return_value=completed
            ):
                info = media.probe(source, ffprobe="ffprobe")
        self.assertEqual(info["creation_time"], "2023-08-09T10:11:12Z")

    def test_probe_dir_files_include_creation_time(self):
        payload = _payload(
            fmt_tags={"creation_time": " 2024-09-10T11:12:13Z "}
        )
        completed = SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr=""
        )
        with tempfile.TemporaryDirectory(prefix="brain_media_ct_dir_") as tmp:
            root = Path(tmp)
            (root / "片段甲.mp4").write_bytes(b"fake-a")
            (root / "片段乙.mov").write_bytes(b"fake-b")
            with mock.patch.object(
                media._common, "run_command", return_value=completed
            ):
                result = media.probe_dir(root, ffprobe="ffprobe")
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["error_count"], 0)
        for record in result["files"]:
            self.assertIn("creation_time", record)
            self.assertEqual(record["creation_time"], "2024-09-10T11:12:13Z")


def _camera_payload(
    *,
    fmt_tags=None,
    video_tags=None,
    include_djmd: bool = False,
) -> dict:
    fmt: dict = {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration": "10.0",
        "size": "1024",
        "bit_rate": "800000",
    }
    if fmt_tags is not None:
        fmt["tags"] = fmt_tags
    streams: list[dict] = [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
            "avg_frame_rate": "30/1",
            "pix_fmt": "yuv420p",
            **({"tags": video_tags} if video_tags is not None else {}),
        },
        {
            "index": 1,
            "codec_type": "audio",
            "codec_name": "aac",
            "sample_rate": "48000",
            "channels": 2,
        },
    ]
    if include_djmd:
        streams.append(
            {
                "index": 2,
                "codec_type": "data",
                "codec_tag_string": "djmd",
                "tags": {"handler_name": "DJI meta"},
            }
        )
    return {"streams": streams, "format": fmt}


class CameraMetadataExtractionTests(unittest.TestCase):
    """V0.3.2 明确机型元数据提取与设备类别分类（纯离线）。"""

    def test_osmo_pocket_encoder_with_djmd_is_handheld_ground(self):
        info = media.parse_probe_json(
            _camera_payload(
                fmt_tags={"encoder": "DJI OsmoPocket3"},
                include_djmd=True,
            ),
            path="DJI_0209.MP4",
        )
        self.assertEqual(info["camera_encoder"], "DJI OsmoPocket3")
        self.assertIsNone(info["camera_model"])
        self.assertEqual(info["camera_device_class"], "handheld_ground")
        # 既有字段保持向后兼容
        self.assertEqual(info["width"], 1920)
        self.assertEqual(info["height"], 1080)

    def test_handheld_and_phone_models(self):
        cases = [
            ("com.apple.quicktime.model", "iPhone 15 Pro"),
            ("encoder", "GoPro HERO12"),
            ("encoder", "OsmoAction4"),
            ("encoder", "DJI OsmoAction4"),
            ("com.apple.quicktime.model", "Pixel 8"),
        ]
        for key, value in cases:
            with self.subTest(value=value):
                info = media.parse_probe_json(
                    _camera_payload(fmt_tags={key: value})
                )
                self.assertEqual(info["camera_device_class"], "handheld_ground")
                if key == "encoder":
                    self.assertIsNone(info["camera_model"])

    def test_explicit_drone_models(self):
        cases = [
            "DJI Mavic 3 Pro",
            "DJI Mini 4 Pro",
            "DJI Air 3",
            "DJI Avata 2",
        ]
        for value in cases:
            with self.subTest(value=value):
                info = media.parse_probe_json(
                    _camera_payload(fmt_tags={"com.apple.quicktime.model": value})
                )
                self.assertEqual(info["camera_model"], value)
                self.assertEqual(info["camera_device_class"], "drone")

    def test_generic_or_missing_metadata_is_unknown_even_with_dji_filename_and_djmd(self):
        cases = [
            ({}, {}),
            ({"encoder": "Lavf60.16.100"}, {}),
            ({"encoder": "FFmpeg"}, {}),
            ({"encoder": "  "}, {"model": "   "}),
            ({"encoder": "DJI"}, {}),
            ({"encoder": "HandBrake"}, {}),
            ({"encoder": "CapCut"}, {}),
            ({"encoder": "Adobe Premiere"}, {}),
            ({"encoder": "DaVinci Resolve"}, {}),
            ({"encoder": "Lavf60.16.100"}, {"com.apple.quicktime.model": "DJI"}),
        ]
        for fmt_tags, video_tags in cases:
            with self.subTest(fmt_tags=fmt_tags, video_tags=video_tags):
                info = media.parse_probe_json(
                    _camera_payload(
                        fmt_tags=fmt_tags,
                        video_tags=video_tags,
                        include_djmd=True,
                    ),
                    path="DJI_20261231_0209.MP4",
                )
                self.assertEqual(info["camera_device_class"], "unknown")

    def test_model_tag_priority_and_trimming(self):
        info = media.parse_probe_json(
            _camera_payload(
                fmt_tags={"MODEL": "  DJI Mini 4 Pro  "},
                video_tags={"com.apple.quicktime.model": "iPhone 15 Pro"},
            )
        )
        self.assertEqual(info["camera_model"], "iPhone 15 Pro")
        self.assertEqual(info["camera_device_class"], "handheld_ground")
        self.assertEqual(info["camera_encoder"], None)

    def test_encoder_falls_back_to_video_tags_and_is_case_insensitive(self):
        info = media.parse_probe_json(
            _camera_payload(
                fmt_tags={"Encoder": "   "},
                video_tags={"Encoder": " DJI OsmoPocket3 "},
            )
        )
        self.assertEqual(info["camera_encoder"], "DJI OsmoPocket3")
        self.assertEqual(info["camera_device_class"], "handheld_ground")


class ProbeDirCameraManifestTests(unittest.TestCase):
    """probe_dir 自动生成的 clip_manifest.json 正确落盘机型字段并兼容人工槽位。"""

    def test_manifest_includes_camera_fields_for_success_and_failure(self):
        ok_payload = _camera_payload(
            fmt_tags={"encoder": "DJI OsmoPocket3"},
            include_djmd=True,
        )
        completed_ok = SimpleNamespace(
            returncode=0, stdout=json.dumps(ok_payload), stderr=""
        )
        completed_bad = SimpleNamespace(returncode=1, stdout="", stderr="boom")

        def fake_run(command, timeout=None):
            if str(command[-1]).endswith("DJI_bad.mp4"):
                return completed_bad
            return completed_ok

        with tempfile.TemporaryDirectory(prefix="brain_media_cam_dir_") as tmp:
            root = Path(tmp)
            good = root / "DJI_0209.MP4"
            bad = root / "DJI_bad.mp4"
            good.write_bytes(b"fake-good")
            bad.write_bytes(b"fake-bad")
            manifest_path = root / "clip_manifest.json"
            # 预置人工槽位，验证不被覆盖
            existing = {
                "schema_version": "1.0",
                "clips": [
                    {
                        "norm_path": media._manifest_match_key(str(good)),
                        "content_summary": "人工写的画面摘要",
                        "shot_type": "hero",
                        "decision": "keep",
                        "decision_reason": "人工已选",
                    }
                ],
            }
            manifest_path.write_text(
                json.dumps(existing, ensure_ascii=False), encoding="utf-8"
            )
            with mock.patch.object(
                media._common, "run_command", side_effect=fake_run
            ):
                result = media.probe_dir(
                    root,
                    ffprobe="ffprobe",
                    manifest_path=manifest_path,
                )
                self.assertEqual(result["count"], 1)
                self.assertEqual(result["error_count"], 1)
                # 末尾 next_step_hint 键顺序不变
                self.assertEqual(list(result.keys())[-1], "next_step_hint")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                # 幂等二次运行
                media.probe_dir(
                    root,
                    ffprobe="ffprobe",
                    manifest_path=manifest_path,
                )
                manifest_again = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(len(manifest["clips"]), 2)
        by_name = {clip["name"]: clip for clip in manifest["clips"]}
        good_clip = by_name["DJI_0209.MP4"]
        self.assertEqual(good_clip["camera_encoder"], "DJI OsmoPocket3")
        self.assertIsNone(good_clip["camera_model"])
        self.assertEqual(good_clip["camera_device_class"], "handheld_ground")
        self.assertEqual(good_clip["content_summary"], "人工写的画面摘要")
        self.assertEqual(good_clip["shot_type"], "hero")
        self.assertEqual(good_clip["decision"], "keep")
        self.assertEqual(good_clip["decision_reason"], "人工已选")
        self.assertTrue(good_clip["probe_ok"])

        bad_clip = by_name["DJI_bad.mp4"]
        self.assertIsNone(bad_clip["camera_encoder"])
        self.assertIsNone(bad_clip["camera_model"])
        self.assertEqual(bad_clip["camera_device_class"], "unknown")
        self.assertFalse(bad_clip["probe_ok"])

        # 幂等：人工槽位与机型字段二次运行保持一致
        by_name_again = {clip["name"]: clip for clip in manifest_again["clips"]}
        self.assertEqual(by_name_again["DJI_0209.MP4"], good_clip)
        self.assertEqual(by_name_again["DJI_bad.mp4"], bad_clip)

    def test_media_index_payload_passes_through_camera_fields(self):
        records = [
            {
                "path": "C:/media/DJI_0209.MP4",
                "width": 1920,
                "height": 1080,
                "camera_encoder": "DJI OsmoPocket3",
                "camera_model": None,
                "camera_device_class": "handheld_ground",
            },
            {"path": "C:/media/unknown.mp4", "width": 1280, "height": 720},
        ]
        payload = media.build_media_index_payload("C:/media", records)
        self.assertEqual(payload["files"][0]["camera_encoder"], "DJI OsmoPocket3")
        self.assertIsNone(payload["files"][0]["camera_model"])
        self.assertEqual(
            payload["files"][0]["camera_device_class"], "handheld_ground"
        )
        self.assertIsNone(payload["files"][1]["camera_encoder"])
        self.assertIsNone(payload["files"][1]["camera_model"])
        self.assertEqual(payload["files"][1]["camera_device_class"], "unknown")


if __name__ == "__main__":
    unittest.main()
