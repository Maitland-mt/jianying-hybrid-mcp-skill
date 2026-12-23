#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/brain 本地 0 积分大脑层离线单元测试。

覆盖：
1. _common.py：UTF-8 终端、独立工具定位护栏、UTF-8 无 BOM JSON 读写；
2. media.py：护栏 ① 探测解析、旋转交换显示宽高、帧率解析、has_audio、
   build_sheet / build_strip 中文路径内存抽帧拼图且零整片拷贝；
3. loudness.py：扫描输出解析、-14 LUFS 精确增益与削顶告警、非采访静音判定；
4. 静态红线：scripts/brain/*.py 零旧灰色通道引用、无整片视频拷贝 TEMP 代码。

完全离线：不调用真实 ffmpeg/ffprobe，不依赖 temp_media 真实大视频。
"""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import _common, loudness, media  # noqa: E402

BRAIN_DIR = REPO_ROOT / "scripts" / "brain"

# ffmpeg volumedetect + ebur128=peak=true 的典型 stderr 输出样例
EBUR128_0770_STDERR = """\
[Parsed_volumedetect_0 @ 000001] mean_volume: -26.2 dB
[Parsed_volumedetect_0 @ 000001] max_volume: -3.1 dB
[Parsed_ebur128_0 @ 000002] Summary:

  Integrated loudness:
    I:         -26.2 LUFS
    Threshold: -36.5 LUFS

  Loudness range:
    LRA:         3.4 LU
    Threshold: -46.5 LUFS
    LRA low:   -29.5 LUFS
    LRA high:  -26.1 LUFS

  True peak:
    Peak:       -1.2 dBFS
"""

EBUR128_SILENT_STDERR = """\
[Parsed_volumedetect_0 @ 000001] mean_volume: -91.0 dB
[Parsed_volumedetect_0 @ 000001] max_volume: -91.0 dB
[Parsed_ebur128_0 @ 000002] Summary:

  Integrated loudness:
    I:         -70.0 LUFS
    Threshold: -80.0 LUFS

  Loudness range:
    LRA:         0.0 LU
    Threshold: -80.0 LUFS

  True peak:
    Peak:       -91.0 dBFS
"""


def _png_bytes(width: int = 160, height: int = 90, color=(30, 120, 200)) -> bytes:
    """用内存 Pillow 生成一张 PNG 字节流（模拟独立版 ffmpeg 抽帧输出）。"""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _base_probe_payload(
    *,
    width: int = 1920,
    height: int = 1080,
    video_extra: dict | None = None,
    include_audio: bool = True,
    include_video: bool = True,
) -> dict:
    streams: list[dict] = []
    index = 0
    if include_video:
        video = {
            "index": index,
            "codec_type": "video",
            "codec_name": "h264",
            "codec_long_name": "H.264 / AVC",
            "width": width,
            "height": height,
            "avg_frame_rate": "30000/1001",
            "r_frame_rate": "30/1",
            "pix_fmt": "yuv420p",
            "duration": "12.500000",
            "nb_frames": "375",
            "tags": {"rotate": "0"},
        }
        if video_extra:
            video.update(video_extra)
        streams.append(video)
        index += 1
    if include_audio:
        streams.append(
            {
                "index": index,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "channel_layout": "stereo",
                "duration": "12.500000",
            }
        )
        index += 1
    return {
        "streams": streams,
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "format_long_name": "QuickTime / MOV",
            "duration": "12.500000",
            "size": "1048576",
            "bit_rate": "671088",
        },
    }


class CommonTests(unittest.TestCase):
    """_common.py 基础设施测试。"""

    def test_ensure_utf8_stdio_reconfigures_stdout_and_stderr(self):
        calls = []

        class FakeStream:
            def __init__(self, tag):
                self.tag = tag

            def reconfigure(self, **kwargs):
                calls.append((self.tag, kwargs))

        fake_out = FakeStream("out")
        fake_err = FakeStream("err")
        with mock.patch.object(_common.sys, "stdout", fake_out), mock.patch.object(
            _common.sys, "stderr", fake_err
        ):
            _common.ensure_utf8_stdio()

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "out")
        self.assertEqual(calls[1][0], "err")
        for _, kwargs in calls:
            self.assertEqual(kwargs.get("encoding"), "utf-8")
            self.assertEqual(kwargs.get("errors"), "replace")

    def test_ensure_utf8_stdio_ignores_streams_without_reconfigure(self):
        class PlainStream:
            pass

        with mock.patch.object(_common.sys, "stdout", PlainStream()), mock.patch.object(
            _common.sys, "stderr", PlainStream()
        ):
            _common.ensure_utf8_stdio()  # 不应抛异常

    def test_ensure_utf8_stdio_swallows_reconfigure_errors(self):
        class BrokenStream:
            def reconfigure(self, **kwargs):
                raise RuntimeError("stream closed")

        with mock.patch.object(_common.sys, "stdout", BrokenStream()), mock.patch.object(
            _common.sys, "stderr", BrokenStream()
        ):
            _common.ensure_utf8_stdio()  # 应静默跳过

    def test_resolve_tool_rejects_jianying_builtin_path(self):
        builtin = r"C:\Users\me\AppData\Local\JianyingPro\Apps\ffmpeg.exe"
        with mock.patch.object(_common.shutil, "which", return_value=builtin):
            with self.assertRaises(_common.ToolNotFoundError) as ctx:
                _common.resolve_tool("ffmpeg")
        self.assertIn("剪映内置目录", str(ctx.exception))

    def test_resolve_tool_rejects_forward_slash_jianying_path(self):
        builtin = "/opt/JianyingPro/ffprobe"
        with mock.patch.object(_common.shutil, "which", return_value=builtin):
            with self.assertRaises(_common.ToolNotFoundError):
                _common.resolve_tool("ffprobe")

    def test_resolve_tool_missing_in_path_raises(self):
        with mock.patch.object(_common.shutil, "which", return_value=None):
            with self.assertRaises(_common.ToolNotFoundError) as ctx:
                _common.resolve_tool("ffmpeg")
        self.assertIn("全局 PATH", str(ctx.exception))
        self.assertIn("ffmpeg", str(ctx.exception))

    def test_resolve_tool_accepts_independent_path(self):
        independent = r"C:\Program Files\FFmpeg\bin\ffmpeg.exe"
        with mock.patch.object(_common.shutil, "which", return_value=independent):
            resolved = _common.resolve_tool("ffmpeg")
        self.assertEqual(resolved, str(Path(independent)))

    def test_find_ffmpeg_and_ffprobe_delegate_to_resolve(self):
        with mock.patch.object(
            _common.shutil, "which", return_value=r"C:\Tools\ffmpeg\bin\ffprobe.exe"
        ) as which_mock:
            resolved = _common.find_ffprobe(path_env="X")
        which_mock.assert_called_once_with("ffprobe", path="X")
        self.assertTrue(resolved.lower().endswith("ffprobe.exe"))

    def test_write_json_utf8_no_bom_lf_and_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="brain_common_") as tmp:
            target = Path(tmp) / "子目录" / "结果.json"
            data = {"标题": "剪辑测试", "数值": 12.5, "列表": ["甲", "乙"]}
            written = _common.write_json(target, data)

            self.assertEqual(written, target)
            self.assertTrue(target.is_file())
            raw = target.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "JSON 不应带 UTF-8 BOM")
            self.assertNotIn(b"\r\n", raw, "JSON 必须使用 LF 换行")
            self.assertTrue(raw.endswith(b"\n"))
            self.assertIn("剪辑测试".encode("utf-8"), raw)
            self.assertEqual(_common.read_json(target), data)

    def test_read_json_accepts_legacy_bom(self):
        with tempfile.TemporaryDirectory(prefix="brain_common_bom_") as tmp:
            target = Path(tmp) / "旧文件.json"
            target.write_bytes(b"\xef\xbb\xbf" + '{"ok": "中文"}'.encode("utf-8"))
            self.assertEqual(_common.read_json(target), {"ok": "中文"})


class MediaProbeTests(unittest.TestCase):
    """media.py 护栏 ① 探测解析测试。"""

    def test_attached_pic_cover_stream_is_filtered_from_main_video(self):
        payload = {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "width": 600,
                    "height": 600,
                    "avg_frame_rate": "0/0",
                    "disposition": {"attached_pic": 1},
                },
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "mp3",
                    "sample_rate": "44100",
                    "channels": 2,
                },
            ],
            "format": {"duration": "180.0", "size": "4096"},
        }
        result = media.parse_probe_json(payload, path="歌曲.mp3")
        self.assertFalse(result["has_video"])
        self.assertTrue(result["has_audio"])
        self.assertEqual(result["attached_pic_count"], 1)
        self.assertEqual(len(result["attached_pic_streams"]), 1)
        self.assertEqual(len(result["video_streams"]), 0)
        self.assertIsNone(result["width"])
        self.assertIsNone(result["height"])
        self.assertIsNone(result["video_stream_index"])

    def test_real_video_preferred_over_attached_pic_cover(self):
        payload = _base_probe_payload(width=1280, height=720)
        payload["streams"].insert(
            0,
            {
                "index": 9,
                "codec_type": "video",
                "codec_name": "png",
                "width": 500,
                "height": 500,
                "disposition": {"attached_pic": 1},
            },
        )
        result = media.parse_probe_json(payload)
        self.assertTrue(result["has_video"])
        self.assertEqual(result["coded_width"], 1280)
        self.assertEqual(result["coded_height"], 720)
        self.assertEqual(result["width"], 1280)
        self.assertEqual(result["height"], 720)
        self.assertEqual(result["attached_pic_count"], 1)
        self.assertEqual(len(result["video_streams"]), 1)
        self.assertEqual(result["video_stream_index"], 0)

    def test_rotation_90_swaps_coded_to_display_dimensions(self):
        payload = _base_probe_payload(
            width=1920,
            height=1080,
            video_extra={"side_data_list": [{"rotation": 90}], "tags": {}},
        )
        result = media.parse_probe_json(payload)
        self.assertEqual(result["rotation"], 90)
        self.assertTrue(result["rotation_swapped"])
        self.assertEqual(result["coded_width"], 1920)
        self.assertEqual(result["coded_height"], 1080)
        self.assertEqual(result["width"], 1080)
        self.assertEqual(result["height"], 1920)
        self.assertEqual(result["video_streams"][0]["width"], 1080)
        self.assertEqual(result["video_streams"][0]["height"], 1920)
        self.assertEqual(result["video_streams"][0]["rotation"], 90)

    def test_rotation_minus_90_normalizes_to_270_and_swaps(self):
        payload = _base_probe_payload(
            width=1920,
            height=1080,
            video_extra={"side_data_list": [{"rotation": -90}], "tags": {}},
        )
        result = media.parse_probe_json(payload)
        self.assertEqual(result["rotation"], 270)
        self.assertTrue(result["rotation_swapped"])
        self.assertEqual(result["width"], 1080)
        self.assertEqual(result["height"], 1920)

    def test_rotation_270_from_side_data_swaps(self):
        payload = _base_probe_payload(
            width=3840,
            height=2160,
            video_extra={"side_data_list": [{"rotation": 270}], "tags": {}},
        )
        result = media.parse_probe_json(payload)
        self.assertEqual(result["rotation"], 270)
        self.assertEqual(result["width"], 2160)
        self.assertEqual(result["height"], 3840)
        self.assertEqual(result["coded_width"], 3840)
        self.assertEqual(result["coded_height"], 2160)

    def test_tags_rotate_90_swaps_when_side_data_absent(self):
        payload = _base_probe_payload(
            width=1080,
            height=1920,
            video_extra={"tags": {"rotate": "90"}, "side_data_list": []},
        )
        result = media.parse_probe_json(payload)
        self.assertEqual(result["rotation"], 90)
        self.assertTrue(result["rotation_swapped"])
        self.assertEqual(result["width"], 1920)
        self.assertEqual(result["height"], 1080)

    def test_rotation_0_and_180_do_not_swap(self):
        for rotation in (0, 180, -180):
            with self.subTest(rotation=rotation):
                payload = _base_probe_payload(
                    width=1920,
                    height=1080,
                    video_extra={"side_data_list": [{"rotation": rotation}], "tags": {}},
                )
                result = media.parse_probe_json(payload)
                self.assertEqual(result["rotation"], 0 if rotation == 0 else 180)
                self.assertFalse(result["rotation_swapped"])
                self.assertEqual(result["width"], 1920)
                self.assertEqual(result["height"], 1080)

    def test_parse_frame_rate_values(self):
        self.assertEqual(media.parse_frame_rate("30000/1001"), 29.97)
        self.assertEqual(media.parse_frame_rate("30/1"), 30.0)
        self.assertEqual(media.parse_frame_rate("60/1"), 60.0)
        self.assertEqual(media.parse_frame_rate("25"), 25.0)
        self.assertIsNone(media.parse_frame_rate("0/0"))
        self.assertIsNone(media.parse_frame_rate("0/1"))
        self.assertIsNone(media.parse_frame_rate(0))
        self.assertIsNone(media.parse_frame_rate("0"))
        self.assertIsNone(media.parse_frame_rate("N/A"))
        self.assertIsNone(media.parse_frame_rate(None))
        self.assertIsNone(media.parse_frame_rate("abc"))

    def test_fps_falls_back_to_r_frame_rate(self):
        payload = _base_probe_payload(
            video_extra={"avg_frame_rate": "0/0", "r_frame_rate": "60/1"}
        )
        result = media.parse_probe_json(payload)
        self.assertEqual(result["fps"], 60.0)

    def test_has_audio_true_and_false(self):
        with_audio = media.parse_probe_json(_base_probe_payload(include_audio=True))
        without_audio = media.parse_probe_json(_base_probe_payload(include_audio=False))
        self.assertTrue(with_audio["has_audio"])
        self.assertEqual(with_audio["audio_codec"], "aac")
        self.assertEqual(with_audio["sample_rate"], 48000)
        self.assertEqual(with_audio["channels"], 2)
        self.assertFalse(without_audio["has_audio"])
        self.assertIsNone(without_audio["audio_codec"])
        self.assertIsNone(without_audio["audio_stream_index"])

    def test_invalid_payload_raises_media_error(self):
        with self.assertRaises(media.MediaError):
            media.parse_probe_json([])  # type: ignore[arg-type]

    def test_size_and_duration_fallbacks(self):
        payload = {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 640,
                    "height": 360,
                    "duration": "8.0",
                    "avg_frame_rate": "25/1",
                }
            ],
            "format": {},
        }
        result = media.parse_probe_json(payload)
        self.assertEqual(result["duration"], 8.0)
        self.assertIsNone(result["size_bytes"])


class MediaGridTests(unittest.TestCase):
    """media.py build_sheet / build_strip 内存拼图测试（中文路径）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="brain_media_")
        self.tmp = Path(self._tmp.name)
        self.source_dir = self.tmp / "中文素材 目录"
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.source = self.source_dir / "采访 原片.mp4"
        self.source.write_bytes(b"fake-video-placeholder-bytes")
        self.probe_info = {
            "duration": 10.0,
            "width": 1920,
            "height": 1080,
            "has_video": True,
            "has_audio": True,
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _forbid_copy(self):
        return [
            mock.patch.object(shutil, "copy", side_effect=AssertionError("禁止拷贝整片")),
            mock.patch.object(shutil, "copy2", side_effect=AssertionError("禁止拷贝整片")),
            mock.patch.object(shutil, "copyfile", side_effect=AssertionError("禁止拷贝整片")),
        ]

    def test_build_sheet_chinese_path_memory_frames_no_temp_copy(self):
        png = _png_bytes(320, 180)
        output = self.tmp / "中文输出 目录" / "接触表 预览.png"
        seen = []

        def fake_extract(media_path, timestamp, **kwargs):
            seen.append((Path(media_path), round(float(timestamp), 3)))
            return png

        patches = self._forbid_copy()
        for p in patches:
            p.start()
        try:
            with mock.patch.object(media, "extract_frame_png", side_effect=fake_extract):
                result = media.build_sheet(
                    self.source,
                    output,
                    count=4,
                    columns=2,
                    tile_width=200,
                    probe_info=self.probe_info,
                )
        finally:
            for p in reversed(patches):
                p.stop()

        self.assertEqual(Path(result), output)
        self.assertTrue(output.is_file())
        self.assertEqual(len(seen), 4)
        self.assertEqual([ts for _, ts in seen], [1.25, 3.75, 6.25, 8.75])
        self.assertTrue(all(p == self.source for p, _ in seen))

        from PIL import Image

        with Image.open(output) as sheet:
            self.assertEqual(sheet.format, "PNG")
            self.assertGreater(sheet.width, 0)
            self.assertGreater(sheet.height, 0)
            # 2 列网格：宽度应明显大于单帧宽度
            self.assertGreater(sheet.width, 2 * 200)

        # 临时工作目录里只应存在原素材与输出图片，零额外整片/临时视频拷贝
        files = sorted(p for p in self.tmp.rglob("*") if p.is_file())
        self.assertEqual(files, sorted([self.source, output]))

    def test_build_strip_with_explicit_timestamps_and_jpg_output(self):
        png = _png_bytes(180, 320)
        output = self.tmp / "竖屏 帧条" / "帧条.jpg"
        seen = []

        def fake_extract(media_path, timestamp, **kwargs):
            seen.append(round(float(timestamp), 3))
            return png

        patches = self._forbid_copy()
        for p in patches:
            p.start()
        try:
            with mock.patch.object(media, "extract_frame_png", side_effect=fake_extract):
                result = media.build_strip(
                    self.source,
                    output,
                    timestamps=[0.25, 2.5, 4.75],
                    tile_width=120,
                    title="采访 帧条",
                    probe_info=self.probe_info,
                )
        finally:
            for p in reversed(patches):
                p.stop()

        self.assertEqual(Path(result), output)
        self.assertTrue(output.is_file())
        self.assertEqual(seen, [0.25, 2.5, 4.75])

        from PIL import Image

        with Image.open(output) as strip:
            self.assertEqual(strip.format, "JPEG")
            # 3 帧横向单行，宽度大于高度
            self.assertGreater(strip.width, strip.height)

        files = sorted(p for p in self.tmp.rglob("*") if p.is_file())
        self.assertEqual(files, sorted([self.source, output]))

    def test_build_sheet_missing_file_raises(self):
        output = self.tmp / "不会生成.png"
        with self.assertRaises(media.MediaError):
            media.build_sheet(
                self.tmp / "不存在.mp4",
                output,
                count=2,
                probe_info=self.probe_info,
            )
        self.assertFalse(output.exists())


class LoudnessParseTests(unittest.TestCase):
    """loudness.py 扫描输出解析测试。"""

    def test_parse_loudness_scan_volumedetect_and_ebur128(self):
        metrics = loudness.parse_loudness_scan(EBUR128_0770_STDERR)
        self.assertEqual(metrics["integrated_lufs"], -26.2)
        self.assertEqual(metrics["loudness_range_lu"], 3.4)
        self.assertEqual(metrics["true_peak_dbfs"], -1.2)
        self.assertEqual(metrics["mean_volume_db"], -26.2)
        self.assertEqual(metrics["max_volume_db"], -3.1)
        self.assertEqual(metrics["crest_factor_db"], 23.1)

    def test_parse_loudness_scan_silent_sample(self):
        metrics = loudness.parse_loudness_scan(EBUR128_SILENT_STDERR)
        self.assertEqual(metrics["integrated_lufs"], -70.0)
        self.assertEqual(metrics["mean_volume_db"], -91.0)
        self.assertEqual(metrics["max_volume_db"], -91.0)
        self.assertEqual(metrics["crest_factor_db"], 0.0)
        self.assertEqual(metrics["true_peak_dbfs"], -91.0)

    def test_parse_loudness_scan_empty_or_inf_returns_none(self):
        empty = loudness.parse_loudness_scan("")
        for key in (
            "integrated_lufs",
            "loudness_range_lu",
            "true_peak_dbfs",
            "mean_volume_db",
            "max_volume_db",
            "crest_factor_db",
        ):
            self.assertIsNone(empty[key])

        inf_text = (
            "mean_volume: -inf dB\nmax_volume: -inf dB\n"
            "Integrated loudness:\n    I: -inf LUFS\n"
        )
        metrics = loudness.parse_loudness_scan(inf_text)
        self.assertIsNone(metrics["mean_volume_db"])
        self.assertIsNone(metrics["max_volume_db"])
        self.assertIsNone(metrics["integrated_lufs"])
        self.assertIsNone(metrics["crest_factor_db"])


class LoudnessReportTests(unittest.TestCase):
    """loudness.py 增益计算与非采访静音判定测试。"""

    def test_gain_for_0770_minus_26_2_lufs(self):
        metrics = loudness.parse_loudness_scan(EBUR128_0770_STDERR)
        report = loudness.build_loudness_report(metrics, path="0770.mov")
        self.assertEqual(report["target_lufs"], -14.0)
        self.assertAlmostEqual(report["recommended_gain_db"], 12.2, places=6)
        expected_volume = round(10 ** (12.2 / 20), 6)
        self.assertAlmostEqual(report["recommended_volume"], expected_volume, places=6)
        self.assertEqual(report["analyzed_role"], "interview")
        self.assertFalse(report["non_interview"])
        self.assertFalse(report["mute"])
        self.assertIn("目标响度", report["advice_zh"])
        self.assertIn("当前实测 -26.2 LUFS", report["advice_zh"])
        self.assertIn("+12.20 dB", report["advice_zh"])

    def test_gain_for_0772_minus_15_2_lufs(self):
        metrics = {
            "integrated_lufs": -15.2,
            "loudness_range_lu": 4.0,
            "true_peak_dbfs": -2.0,
            "mean_volume_db": -18.0,
            "max_volume_db": -2.0,
            "crest_factor_db": 16.0,
        }
        report = loudness.build_loudness_report(metrics, path="0772.mov")
        self.assertAlmostEqual(report["recommended_gain_db"], 1.2, places=6)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (1.2 / 20), 6), places=6
        )
        self.assertEqual(report["analyzed_role"], "interview")
        self.assertIn("+1.20 dB", report["advice_zh"])

    def test_negative_gain_linear_volume_conversion(self):
        metrics = {
            "integrated_lufs": -10.0,
            "true_peak_dbfs": -6.0,
            "mean_volume_db": -15.0,
            "max_volume_db": -6.0,
            "crest_factor_db": 9.0,
        }
        report = loudness.build_loudness_report(metrics, path="hot.mov")
        self.assertAlmostEqual(report["recommended_gain_db"], -4.0, places=6)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (-4.0 / 20), 6), places=6
        )
        self.assertAlmostEqual(report["recommended_volume"], 0.630957, places=5)

    def test_gain_not_clamped_within_normal_range(self):
        metrics = {
            "integrated_lufs": -20.0,
            "true_peak_dbfs": -6.0,
            "mean_volume_db": -22.0,
            "max_volume_db": -6.0,
            "crest_factor_db": 16.0,
        }
        report = loudness.build_loudness_report(metrics, path="normal.mov")
        self.assertFalse(report["gain_clamped"])
        self.assertAlmostEqual(report["raw_gain_db"], 6.0, places=2)
        self.assertAlmostEqual(report["recommended_gain_db"], 6.0, places=2)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (6.0 / 20), 6), places=6
        )
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], 0.0, places=2)
        self.assertNotIn("已触顶", report["advice_zh"])
        self.assertNotIn("已触底", report["advice_zh"])
        self.assertNotIn("建议人工检查", report["advice_zh"])

    def test_gain_above_max_is_clamped_with_ceiling_advice(self):
        metrics = {
            "integrated_lufs": -40.0,
            "true_peak_dbfs": -30.0,
            "mean_volume_db": -42.0,
            "max_volume_db": -30.0,
            "crest_factor_db": 12.0,
        }
        report = loudness.build_loudness_report(metrics, path="too_quiet.mov")
        self.assertFalse(report["non_interview"])
        self.assertTrue(report["gain_clamped"])
        self.assertAlmostEqual(report["raw_gain_db"], 26.0, places=2)
        self.assertAlmostEqual(
            report["recommended_gain_db"],
            loudness.MAX_RECOMMENDED_GAIN_DB,
            places=6,
        )
        self.assertEqual(report["recommended_gain_db"], 24.0)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (24.0 / 20), 6), places=6
        )
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], -6.0, places=2)
        self.assertIn("已触顶", report["advice_zh"])
        self.assertIn("建议人工检查", report["advice_zh"])
        self.assertNotIn("已触底", report["advice_zh"])

    def test_gain_below_min_is_clamped_with_floor_advice(self):
        metrics = {
            "integrated_lufs": 50.0,
            "true_peak_dbfs": -10.0,
            "mean_volume_db": 48.0,
            "max_volume_db": 50.0,
            "crest_factor_db": 2.0,
        }
        report = loudness.build_loudness_report(metrics, path="too_loud.mov")
        self.assertFalse(report["non_interview"])
        self.assertTrue(report["gain_clamped"])
        self.assertAlmostEqual(report["raw_gain_db"], -64.0, places=2)
        self.assertAlmostEqual(
            report["recommended_gain_db"],
            loudness.MIN_RECOMMENDED_GAIN_DB,
            places=6,
        )
        self.assertEqual(report["recommended_gain_db"], -60.0)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (-60.0 / 20), 6), places=6
        )
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], -70.0, places=2)
        self.assertIn("已触底", report["advice_zh"])
        self.assertIn("建议人工检查", report["advice_zh"])
        self.assertNotIn("已触顶", report["advice_zh"])

    def test_gain_clamp_boundary_values(self):
        upper_boundary = {
            "integrated_lufs": -38.0,
            "true_peak_dbfs": -30.0,
            "mean_volume_db": -40.0,
            "max_volume_db": -30.0,
            "crest_factor_db": 10.0,
        }
        report_upper = loudness.build_loudness_report(
            upper_boundary, path="upper_edge.mov"
        )
        self.assertAlmostEqual(report_upper["raw_gain_db"], 24.0, places=2)
        self.assertAlmostEqual(report_upper["recommended_gain_db"], 24.0, places=6)
        self.assertTrue(report_upper["gain_clamped"])
        self.assertIn("已触顶", report_upper["advice_zh"])
        self.assertIn("建议人工检查", report_upper["advice_zh"])

        lower_boundary = {
            "integrated_lufs": 46.0,
            "true_peak_dbfs": -10.0,
            "mean_volume_db": 44.0,
            "max_volume_db": 46.0,
            "crest_factor_db": 2.0,
        }
        report_lower = loudness.build_loudness_report(
            lower_boundary, path="lower_edge.mov"
        )
        self.assertAlmostEqual(report_lower["raw_gain_db"], -60.0, places=2)
        self.assertAlmostEqual(report_lower["recommended_gain_db"], -60.0, places=6)
        self.assertTrue(report_lower["gain_clamped"])
        self.assertIn("已触底", report_lower["advice_zh"])
        self.assertIn("建议人工检查", report_lower["advice_zh"])

    def test_gain_just_inside_boundaries_not_clamped(self):
        just_inside_upper = {
            "integrated_lufs": -37.99,
            "true_peak_dbfs": -30.0,
            "mean_volume_db": -40.0,
            "max_volume_db": -30.0,
            "crest_factor_db": 10.0,
        }
        report_upper = loudness.build_loudness_report(
            just_inside_upper, path="upper_inside.mov"
        )
        self.assertAlmostEqual(report_upper["raw_gain_db"], 23.99, places=2)
        self.assertFalse(report_upper["gain_clamped"])
        self.assertAlmostEqual(report_upper["recommended_gain_db"], 23.99, places=2)
        self.assertNotIn("已触顶", report_upper["advice_zh"])
        self.assertNotIn("建议人工检查", report_upper["advice_zh"])

        just_inside_lower = {
            "integrated_lufs": 45.99,
            "true_peak_dbfs": -10.0,
            "mean_volume_db": 44.0,
            "max_volume_db": 46.0,
            "crest_factor_db": 2.0,
        }
        report_lower = loudness.build_loudness_report(
            just_inside_lower, path="lower_inside.mov"
        )
        self.assertAlmostEqual(report_lower["raw_gain_db"], -59.99, places=2)
        self.assertFalse(report_lower["gain_clamped"])
        self.assertAlmostEqual(report_lower["recommended_gain_db"], -59.99, places=2)
        self.assertNotIn("已触底", report_lower["advice_zh"])
        self.assertNotIn("建议人工检查", report_lower["advice_zh"])

    def test_clipping_warning_true_when_predicted_peak_exceeds_ceiling(self):
        metrics = {
            "integrated_lufs": -15.2,
            "true_peak_dbfs": 0.5,
            "mean_volume_db": -18.0,
            "max_volume_db": -1.0,
            "crest_factor_db": 17.0,
        }
        report = loudness.build_loudness_report(metrics, path="clip.mov")
        self.assertTrue(report["clipping_warning"])
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], 1.7, places=2)
        self.assertIn("削顶", report["advice_zh"])

    def test_clipping_warning_false_when_headroom_is_enough(self):
        metrics = {
            "integrated_lufs": -26.2,
            "true_peak_dbfs": -20.0,
            "mean_volume_db": -26.2,
            "max_volume_db": -20.0,
            "crest_factor_db": 6.2,
        }
        report = loudness.build_loudness_report(metrics, path="safe.mov")
        self.assertAlmostEqual(report["recommended_gain_db"], 12.2, places=2)
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], -7.8, places=2)
        self.assertFalse(report["clipping_warning"])
        self.assertNotIn("可能削顶", report["advice_zh"])

    def test_safe_true_peak_ceiling_constant(self):
        self.assertEqual(loudness.SAFE_TRUE_PEAK_CEILING_DB, -1.0)

    def test_safe_gain_pulls_plus_4dbfs_peak_back_within_ceiling(self):
        metrics = {
            "integrated_lufs": -14.0,
            "true_peak_dbfs": 4.0,
            "mean_volume_db": -16.0,
            "max_volume_db": 4.0,
            "crest_factor_db": 20.0,
        }
        report = loudness.build_loudness_report(metrics, path="hot_peak.mov")
        self.assertEqual(report["recommended_gain_db"], 0.0)
        self.assertTrue(report["clipping_warning"])
        self.assertAlmostEqual(report["safe_gain_db"], -5.0, places=2)
        self.assertAlmostEqual(
            report["safe_volume"], round(10 ** (-5.0 / 20), 6), places=6
        )
        safe_peak = round(metrics["true_peak_dbfs"] + report["safe_gain_db"], 2)
        self.assertLessEqual(safe_peak, loudness.SAFE_TRUE_PEAK_CEILING_DB)
        self.assertIn("安全增益", report["advice_zh"])
        self.assertIn("-5.00 dB", report["advice_zh"])
        self.assertIn("削顶", report["advice_zh"])

    def test_safe_gain_boundary_between_minus_1_and_0_dbfs_advice(self):
        metrics = {
            "integrated_lufs": -20.0,
            "true_peak_dbfs": -6.5,
            "mean_volume_db": -22.0,
            "max_volume_db": -6.5,
            "crest_factor_db": 15.5,
        }
        report = loudness.build_loudness_report(metrics, path="boundary.mov")
        # 老字段保持 100% 兼容
        self.assertAlmostEqual(report["recommended_gain_db"], 6.0, places=2)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (6.0 / 20), 6), places=6
        )
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], -0.5, places=2)
        self.assertFalse(report["clipping_warning"])
        # 预测真峰值 -0.5 dBFS 落在 -1.0 ~ 0.0 区间，安全增益应压回 -1.0 dBFS
        self.assertAlmostEqual(report["safe_gain_db"], 5.5, places=2)
        self.assertAlmostEqual(
            report["safe_volume"], round(10 ** (5.5 / 20), 6), places=6
        )
        self.assertIn("安全余量", report["advice_zh"])
        self.assertIn("+5.50 dB", report["advice_zh"])
        self.assertNotIn("可能削顶", report["advice_zh"])

    def test_safe_gain_falls_back_when_true_peak_missing(self):
        metrics = {
            "integrated_lufs": -20.0,
            "mean_volume_db": -22.0,
            "max_volume_db": -6.0,
            "crest_factor_db": 16.0,
        }
        report = loudness.build_loudness_report(metrics, path="no_peak.mov")
        self.assertEqual(report["recommended_gain_db"], 6.0)
        self.assertEqual(report["safe_gain_db"], report["recommended_gain_db"])
        self.assertEqual(report["safe_volume"], report["recommended_volume"])

    def test_safe_gain_keeps_recommended_when_headroom_is_enough(self):
        metrics = {
            "integrated_lufs": -26.2,
            "true_peak_dbfs": -20.0,
            "mean_volume_db": -26.2,
            "max_volume_db": -20.0,
            "crest_factor_db": 6.2,
        }
        report = loudness.build_loudness_report(metrics, path="headroom.mov")
        self.assertAlmostEqual(report["recommended_gain_db"], 12.2, places=2)
        self.assertAlmostEqual(report["safe_gain_db"], 12.2, places=2)
        self.assertEqual(report["safe_volume"], report["recommended_volume"])
        self.assertNotIn("安全余量", report["advice_zh"])
        self.assertNotIn("安全增益", report["advice_zh"])

    def test_safe_gain_clipping_keeps_legacy_fields_intact(self):
        metrics = {
            "integrated_lufs": -15.2,
            "true_peak_dbfs": 0.5,
            "mean_volume_db": -18.0,
            "max_volume_db": -1.0,
            "crest_factor_db": 17.0,
        }
        report = loudness.build_loudness_report(metrics, path="legacy.mov")
        self.assertAlmostEqual(report["recommended_gain_db"], 1.2, places=2)
        self.assertAlmostEqual(
            report["recommended_volume"], round(10 ** (1.2 / 20), 6), places=6
        )
        self.assertAlmostEqual(report["predicted_true_peak_dbfs"], 1.7, places=2)
        self.assertTrue(report["clipping_warning"])
        self.assertAlmostEqual(report["safe_gain_db"], -1.5, places=2)
        self.assertAlmostEqual(
            report["safe_volume"], round(10 ** (-1.5 / 20), 6), places=6
        )
        self.assertLessEqual(
            round(metrics["true_peak_dbfs"] + report["safe_gain_db"], 2),
            loudness.SAFE_TRUE_PEAK_CEILING_DB,
        )

    def test_safe_gain_zero_for_non_interview(self):
        no_audio = loudness.build_loudness_report(
            None, path="空镜.mp4", has_audio=False
        )
        self.assertEqual(no_audio["safe_gain_db"], 0.0)
        self.assertEqual(no_audio["safe_volume"], 0.0)

        metrics = {
            "integrated_lufs": -16.0,
            "true_peak_dbfs": 2.0,
            "mean_volume_db": -20.0,
            "max_volume_db": 2.0,
            "crest_factor_db": 22.0,
        }
        explicit = loudness.build_loudness_report(
            metrics, path="broll.mp4", non_interview=True
        )
        self.assertEqual(explicit["safe_gain_db"], 0.0)
        self.assertEqual(explicit["safe_volume"], 0.0)
        self.assertEqual(explicit["recommended_gain_db"], 0.0)
        self.assertEqual(explicit["recommended_volume"], 0.0)

    def test_no_audio_is_non_interview_and_muted(self):
        report = loudness.build_loudness_report(
            None, path="空镜.mp4", has_audio=False
        )
        self.assertTrue(report["non_interview"])
        self.assertTrue(report["mute"])
        self.assertEqual(report["analyzed_role"], "non_interview")
        self.assertIn("no_audio", report["reasons"])
        self.assertEqual(report["recommended_gain_db"], 0.0)
        self.assertEqual(report["recommended_volume"], 0.0)
        self.assertIn("没有音轨", report["advice_zh"])
        self.assertIn("静音", report["advice_zh"])

    def test_quiet_below_minus_45_lufs_is_non_interview(self):
        metrics = {
            "integrated_lufs": -50.0,
            "mean_volume_db": -55.0,
            "max_volume_db": -40.0,
            "crest_factor_db": 15.0,
        }
        report = loudness.build_loudness_report(metrics, path="quiet.mov")
        self.assertTrue(report["non_interview"])
        self.assertIn("quiet_below_-45lufs", report["reasons"])
        self.assertEqual(report["recommended_gain_db"], 0.0)
        self.assertEqual(report["recommended_volume"], 0.0)
        self.assertEqual(report["raw_gain_db"], 36.0)
        self.assertIn("-50.0 LUFS", report["advice_zh"])
        self.assertIn("-45 LUFS", report["advice_zh"])

    def test_missing_integrated_lufs_is_treated_as_quiet(self):
        report = loudness.build_loudness_report({}, path="unknown.mov")
        self.assertTrue(report["non_interview"])
        self.assertIn("quiet_below_-45lufs", report["reasons"])
        self.assertEqual(report["recommended_volume"], 0.0)

    def test_boundary_minus_45_lufs_not_quiet(self):
        metrics = {
            "integrated_lufs": -45.0,
            "mean_volume_db": -45.0,
            "max_volume_db": -30.0,
            "crest_factor_db": 15.0,
        }
        report = loudness.build_loudness_report(metrics, path="edge.mov")
        self.assertFalse(report["non_interview"])
        self.assertIn("audio_heuristic_interview", report["reasons"])

    def test_crest_factor_ge_25_db_simulated_0768_is_non_interview(self):
        metrics = {
            "integrated_lufs": -28.0,
            "loudness_range_lu": 8.0,
            "true_peak_dbfs": -4.0,
            "mean_volume_db": -32.0,
            "max_volume_db": -7.0,
            "crest_factor_db": 25.0,
        }
        report = loudness.build_loudness_report(metrics, path="0768.mp4")
        self.assertTrue(report["non_interview"])
        self.assertEqual(report["analyzed_role"], "non_interview")
        self.assertIn("crest_factor_ge_25db", report["reasons"])
        self.assertEqual(report["recommended_gain_db"], 0.0)
        self.assertEqual(report["recommended_volume"], 0.0)
        self.assertIn("波峰因数", report["advice_zh"])

    def test_crest_factor_below_25_db_stays_interview(self):
        metrics = {
            "integrated_lufs": -20.0,
            "mean_volume_db": -22.0,
            "max_volume_db": 2.0,
            "crest_factor_db": 24.99,
        }
        report = loudness.build_loudness_report(metrics, path="talk.mov")
        self.assertFalse(report["non_interview"])
        self.assertIn("audio_heuristic_interview", report["reasons"])

    def test_explicit_non_interview_role_and_flag_mute_even_with_good_audio(self):
        metrics = {
            "integrated_lufs": -16.0,
            "true_peak_dbfs": -3.0,
            "mean_volume_db": -20.0,
            "max_volume_db": -3.0,
            "crest_factor_db": 17.0,
        }
        for kwargs in (
            {"role": "non_interview"},
            {"role": "非采访"},
            {"role": "broll"},
            {"non_interview": True},
        ):
            with self.subTest(kwargs=kwargs):
                report = loudness.build_loudness_report(metrics, path="b.mp4", **kwargs)
                self.assertTrue(report["non_interview"])
                self.assertIn("explicit_non_interview", report["reasons"])
                self.assertEqual(report["recommended_volume"], 0.0)
                self.assertIn("显式", report["advice_zh"])

    def test_explicit_interview_role_and_flag_override_crest_heuristic(self):
        metrics = {
            "integrated_lufs": -20.0,
            "true_peak_dbfs": -3.0,
            "mean_volume_db": -30.0,
            "max_volume_db": -5.0,
            "crest_factor_db": 25.0,
        }
        for kwargs in (
            {"role": "interview"},
            {"role": "采访"},
            {"role": "口播"},
            {"interview": True},
        ):
            with self.subTest(kwargs=kwargs):
                report = loudness.build_loudness_report(metrics, path="a.mp4", **kwargs)
                self.assertFalse(report["non_interview"])
                self.assertEqual(report["analyzed_role"], "interview")
                self.assertIn("explicit_interview", report["reasons"])
                self.assertAlmostEqual(report["recommended_gain_db"], 6.0, places=2)

    def test_explicit_interview_overrides_empty_transcript(self):
        metrics = {
            "integrated_lufs": -16.0,
            "true_peak_dbfs": -3.0,
            "mean_volume_db": -18.0,
            "max_volume_db": -3.0,
            "crest_factor_db": 15.0,
        }
        report = loudness.build_loudness_report(
            metrics, path="a.mp4", interview=True, transcript=""
        )
        self.assertFalse(report["non_interview"])
        self.assertIn("explicit_interview", report["reasons"])

    def test_empty_transcript_marks_non_interview(self):
        metrics = {
            "integrated_lufs": -18.0,
            "true_peak_dbfs": -3.0,
            "mean_volume_db": -20.0,
            "max_volume_db": -3.0,
            "crest_factor_db": 17.0,
        }
        for transcript in ("", "。。。……", {"segments": [{"text": "  "}]}):
            with self.subTest(transcript=transcript):
                report = loudness.build_loudness_report(
                    metrics, path="t.mp4", transcript=transcript
                )
                self.assertTrue(report["non_interview"])
                self.assertIn("transcript_empty", report["reasons"])
                self.assertFalse(report["transcript"]["has_speech"])
                self.assertEqual(report["recommended_volume"], 0.0)
                self.assertIn("转写", report["advice_zh"])

    def test_transcript_with_speech_marks_interview_even_with_high_crest(self):
        metrics = {
            "integrated_lufs": -18.0,
            "true_peak_dbfs": -3.0,
            "mean_volume_db": -30.0,
            "max_volume_db": -4.0,
            "crest_factor_db": 26.0,
        }
        for transcript in (
            "主持人：你好，今天聊聊剪辑。",
            {"segments": [{"text": "你好"}, {"text": "欢迎收看"}]},
            {"result": "这是一段有效语音"},
        ):
            with self.subTest(transcript=transcript):
                report = loudness.build_loudness_report(
                    metrics, path="speech.mp4", transcript=transcript
                )
                self.assertFalse(report["non_interview"])
                self.assertIn("transcript_speech", report["reasons"])
                self.assertTrue(report["transcript"]["has_speech"])
                self.assertAlmostEqual(report["recommended_gain_db"], 4.0, places=2)

    def test_parameter_conflicts_raise_value_error(self):
        metrics = {"integrated_lufs": -16.0}
        with self.assertRaises(ValueError):
            loudness.build_loudness_report(
                metrics, path="x.mp4", interview=True, non_interview=True
            )
        with self.assertRaises(ValueError):
            loudness.build_loudness_report(
                metrics, path="x.mp4", role="interview", non_interview=True
            )
        with self.assertRaises(ValueError):
            loudness.build_loudness_report(
                metrics, path="x.mp4", role="non_interview", interview=True
            )
        with self.assertRaises(ValueError):
            loudness.build_loudness_report(metrics, path="x.mp4", role="未知角色")
        with self.assertRaises(ValueError):
            loudness.build_loudness_report(
                metrics, path="x.mp4", target_lufs=float("nan")
            )

    def test_role_normalization_helpers(self):
        self.assertEqual(loudness.normalize_role("采访"), "interview")
        self.assertEqual(loudness.normalize_role("A-Roll"), "interview")
        self.assertEqual(loudness.normalize_role("非采访"), "non_interview")
        self.assertEqual(loudness.normalize_role("BGM"), "non_interview")
        self.assertIsNone(loudness.normalize_role(None))
        self.assertIsNone(loudness.normalize_role("   "))

    def test_advice_zh_present_for_all_major_branches(self):
        metrics = {
            "integrated_lufs": -14.0,
            "true_peak_dbfs": -2.0,
            "mean_volume_db": -16.0,
            "max_volume_db": -2.0,
            "crest_factor_db": 14.0,
        }
        interview_report = loudness.build_loudness_report(metrics, path="ok.mp4")
        self.assertTrue(interview_report["advice_zh"])
        self.assertRegex(interview_report["advice_zh"], r"[\u4e00-\u9fff]")

        no_audio_report = loudness.build_loudness_report(
            None, path="none.mp4", has_audio=False
        )
        self.assertRegex(no_audio_report["advice_zh"], r"[\u4e00-\u9fff]")

        unknown_report = loudness.build_loudness_report(
            {"integrated_lufs": -14.0}, path="weird.mp4", has_audio=True
        )
        self.assertNotIn("未能测出", unknown_report["advice_zh"])

        missing_report = loudness.build_loudness_report(
            {"integrated_lufs": None}, path="missing.mp4", has_audio=True
        )
        self.assertIn("无法测出有效响度", missing_report["advice_zh"])


class StaticRedlineTests(unittest.TestCase):
    """静态红线体检：扫描 scripts/brain/*.py。"""

    def _brain_sources(self) -> list[Path]:
        files = sorted(BRAIN_DIR.glob("*.py"))
        self.assertGreaterEqual(len(files), 3, "未找到 scripts/brain 下的源码文件")
        return files

    def test_no_legacy_grey_channel_or_imageio_ffmpeg_references(self):
        banned = ("lyra", "vebun", "imageio_ffmpeg")
        violations: list[str] = []
        for path in self._brain_sources():
            text = path.read_text(encoding="utf-8")
            lowered = text.lower()
            for term in banned:
                if term in lowered:
                    violations.append(f"{path.name} 含禁用引用：{term}")
        self.assertEqual(violations, [])

    def test_no_whole_video_copy_to_temp_code(self):
        copy_call = re.compile(r"\bshutil\.(copy|copy2|copyfile)\s*\(")
        video_ext = re.compile(r"\.(mp4|mov|mkv|avi|flv|webm|m4v|ts|mts)\b", re.IGNORECASE)
        temp_hint = re.compile(r"(temp|tmp|gettempdir|tempfile)", re.IGNORECASE)
        violations: list[str] = []
        for path in self._brain_sources():
            lines = path.read_text(encoding="utf-8").splitlines()
            for idx, line in enumerate(lines):
                if not copy_call.search(line):
                    continue
                window = "\n".join(lines[max(0, idx - 12) : min(len(lines), idx + 13)])
                if video_ext.search(window):
                    violations.append(f"{path.name}:{idx + 1} 疑似整片视频拷贝：{line.strip()}")
                # 若确实在复制到临时目录，只允许小模型文件（.onnx 等），不允许音视频
                if temp_hint.search(window):
                    copied_name = re.search(r"/(\w+)\.(\w+)", window)
                    if copied_name and copied_name.group(2).lower() in {
                        "mp4",
                        "mov",
                        "mkv",
                        "wav",
                        "mp3",
                        "jpg",
                        "png",
                    }:
                        violations.append(
                            f"{path.name}:{idx + 1} 疑似复制媒体到临时目录：{line.strip()}"
                        )
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
