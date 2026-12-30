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


if __name__ == "__main__":
    unittest.main()
