#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/brain/asr.py 静音谷底吸附纯函数与开关的 100% 离线单测。

完全离线：不联网、不下载 Whisper 权重、不调用真实 ffmpeg/faster-whisper。
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import asr  # noqa: E402


def _make_audio(
    sr: int = 1000,
    duration: float = 10.0,
    speech: list[tuple[float, float]] | None = None,
    valleys: list[float] | None = None,
    valley_half_sec: float = 0.025,
) -> np.ndarray:
    """构造带恒定底噪、语音块与静音谷底缺口的合成音频。"""
    n = int(round(sr * duration))
    samples = np.full((n,), 0.01, dtype=np.float32)
    for start, end in speech or []:
        i0 = max(0, int(round(start * sr)))
        i1 = min(n, int(round(end * sr)))
        if i1 > i0:
            samples[i0:i1] = 0.5
    for center in valleys or []:
        i0 = max(0, int(round((center - valley_half_sec) * sr)))
        i1 = min(n, int(round((center + valley_half_sec) * sr)))
        if i1 > i0:
            samples[i0:i1] = 0.0001
    return samples


class RmsEnvelopeTests(unittest.TestCase):
    def test_silence_and_burst(self):
        sr = 1000
        samples = np.zeros((sr,), dtype=np.float32)
        samples[sr // 2 :] = 1.0
        env = asr.compute_rms_envelope(samples, sr, window_ms=20.0, hop_ms=10.0)
        # (1000 - 20) // 10 + 1 = 99 帧
        self.assertEqual(env.shape, (99,))
        self.assertEqual(env.dtype, np.float32)
        self.assertAlmostEqual(float(env[0]), 0.0, places=6)
        # 帧中心 (i*10 + 10)/1000 秒，取第 60 帧中心 0.61s 已完全落在语音段
        self.assertAlmostEqual(float(env[60]), 1.0, places=5)
        # 第 48 帧中心 0.49s 仍全在静音段
        self.assertAlmostEqual(float(env[48]), 0.0, places=6)

    def test_custom_window_hop_and_short_input(self):
        sr = 16000
        samples = np.full((sr,), 0.25, dtype=np.float32)
        env = asr.compute_rms_envelope(samples, sr, window_ms=40.0, hop_ms=20.0)
        self.assertEqual(env.shape, ((16000 - 640) // 320 + 1,))
        self.assertAlmostEqual(float(env[0]), 0.25, places=5)

        short = np.full((5,), 0.5, dtype=np.float32)
        short_env = asr.compute_rms_envelope(short, 1000)
        self.assertEqual(short_env.shape, (1,))
        self.assertAlmostEqual(float(short_env[0]), 0.5, places=5)

    def test_empty_and_invalid_params(self):
        self.assertEqual(asr.compute_rms_envelope([], 16000).shape, (0,))
        with self.assertRaises(asr._common.BrainError):
            asr.compute_rms_envelope([0.1, 0.2], 0)
        with self.assertRaises(asr._common.BrainError):
            asr.compute_rms_envelope([0.1, 0.2], 16000, window_ms=0)
        with self.assertRaises(asr._common.BrainError):
            asr.compute_rms_envelope([0.1, 0.2], 16000, hop_ms=-1)


class SnapSegmentsTests(unittest.TestCase):
    def test_split_pad_edge_pad_and_valley_snap(self):
        sr = 1000
        samples = _make_audio(
            sr=sr,
            duration=10.0,
            speech=[(1.0, 2.0), (2.2, 3.0), (4.5, 5.5)],
            valleys=[0.45, 3.25, 4.20, 6.10],
        )
        segments = [
            {"start": 1.0, "end": 2.0, "text": "第一句"},
            {"start": 2.2, "end": 3.0, "text": "第二句"},
            {"start": 4.5, "end": 5.5, "text": "第三句"},
        ]
        points = asr.snap_segments_to_silence(segments, samples, sr)
        self.assertEqual(len(points), 2)
        for point in points:
            self.assertEqual(
                set(point),
                {"start", "end", "segment_indices", "snapped_left", "snapped_right"},
            )
            self.assertIsInstance(point["snapped_left"], bool)
            self.assertIsInstance(point["snapped_right"], bool)
            self.assertTrue(point["snapped_left"])
            self.assertTrue(point["snapped_right"])

        first, second = points
        self.assertEqual(first["segment_indices"], [0, 1])
        self.assertEqual(second["segment_indices"], [2])
        # 首尾 edge_pad=0.5、句间单侧 pad=0.22，吸附到各自谷底
        self.assertAlmostEqual(first["start"], 0.45, delta=0.05)
        self.assertAlmostEqual(first["end"], 3.25, delta=0.05)
        self.assertAlmostEqual(second["start"], 4.20, delta=0.05)
        self.assertAlmostEqual(second["end"], 6.10, delta=0.05)

    def test_pause_threshold_controls_grouping(self):
        sr = 1000
        samples = _make_audio(sr=sr, duration=6.0, speech=[(1.0, 1.5), (2.4, 3.0), (4.1, 4.5)])
        segments = [
            {"start": 1.0, "end": 1.5, "text": "a"},
            {"start": 2.4, "end": 3.0, "text": "b"},
            {"start": 4.1, "end": 4.5, "text": "c"},
        ]
        default_points = asr.snap_segments_to_silence(segments, samples, sr)
        self.assertEqual([p["segment_indices"] for p in default_points], [[0, 1], [2]])

        tight_points = asr.snap_segments_to_silence(
            segments, samples, sr, pause_threshold_sec=0.8
        )
        self.assertEqual(
            [p["segment_indices"] for p in tight_points], [[0], [1], [2]]
        )

    def test_edge_pad_clamped_to_audio_bounds(self):
        sr = 1000
        samples = _make_audio(sr=sr, duration=5.0, speech=[(0.05, 0.1), (4.9, 4.95)])
        segments = [
            {"start": 0.05, "end": 0.1, "text": "头"},
            {"start": 4.9, "end": 4.95, "text": "尾"},
        ]
        points = asr.snap_segments_to_silence(segments, samples, sr)
        self.assertEqual(len(points), 2)
        self.assertGreaterEqual(points[0]["start"], 0.0)
        self.assertLessEqual(points[0]["start"], 0.05)
        self.assertGreaterEqual(points[-1]["end"], 4.95)
        self.assertLessEqual(points[-1]["end"], 5.0)
        for left, right in zip(points, points[1:]):
            self.assertLessEqual(left["end"], right["start"])

    def test_word_boundaries_preferred_over_segment_bounds(self):
        sr = 1000
        samples = _make_audio(
            sr=sr,
            duration=4.0,
            speech=[(1.2, 1.8)],
            valleys=[0.45, 0.65, 2.35],
        )
        segments = [
            {
                "start": 1.0,
                "end": 2.0,
                "text": "你",
                "words": [
                    {"word": "你", "start_sec": 1.2, "end_sec": 1.8},
                ],
            }
        ]
        points = asr.snap_segments_to_silence(segments, samples, sr)
        self.assertEqual(len(points), 1)
        # 使用词边界 1.2/1.8 计算首尾缓冲，命中 0.65 与 2.35 谷底而非 0.45
        self.assertAlmostEqual(points[0]["start"], 0.65, delta=0.05)
        self.assertAlmostEqual(points[0]["end"], 2.35, delta=0.05)

    def test_empty_inputs_return_empty(self):
        self.assertEqual(
            asr.snap_segments_to_silence([], np.zeros((100,), dtype=np.float32), 1000),
            [],
        )
        self.assertEqual(
            asr.snap_segments_to_silence(
                [{"start": 0.1, "end": 0.2, "text": "x"}],
                np.zeros((0,), dtype=np.float32),
                1000,
            ),
            [],
        )


class _FakeModel:
    def __init__(self, segments):
        self._segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(segments=self._segments)


def _fake_segments():
    return [
        SimpleNamespace(
            start=1.0,
            end=2.0,
            text="你好",
            words=[
                SimpleNamespace(word="你", start=1.0, end=1.5),
                SimpleNamespace(word="好", start=1.5, end=2.0),
            ],
        ),
        SimpleNamespace(
            start=4.0,
            end=5.0,
            text="世界",
            words=[
                SimpleNamespace(word="世", start=4.0, end=4.5),
                SimpleNamespace(word="界", start=4.5, end=5.0),
            ],
        ),
    ]


class TranscribeSnapTests(unittest.TestCase):
    def _audio(self):
        sr = asr.DEFAULT_SR
        samples = np.zeros((sr * 10,), dtype=np.float32)
        for start, end in [(1.0, 2.0), (4.0, 5.0)]:
            samples[int(start * sr) : int(end * sr)] = 0.5
        return samples

    def test_snap_silence_enabled_and_cache_reuse(self):
        audio = self._audio()
        fake_model = _FakeModel(_fake_segments())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.bin"
            source.write_bytes(b"dummy")
            cache_dir = Path(tmp) / "cache"
            with mock.patch.object(asr, "decode_pcm", return_value=audio) as decode_mock:
                first = asr.transcribe(
                    source,
                    model="base",
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=cache_dir,
                    model_loader=lambda name, **kw: fake_model,
                    word_timestamps=True,
                    snap_silence=True,
                )
                self.assertFalse(first["cached"])
                self.assertTrue(first["snap_silence"])
                self.assertIn("cut_points", first)
                self.assertEqual(len(first["cut_points"]), 2)
                self.assertEqual(
                    [p["segment_indices"] for p in first["cut_points"]], [[0], [1]]
                )
                self.assertAlmostEqual(first["cut_points"][0]["start"], 0.5, delta=0.03)
                self.assertAlmostEqual(first["cut_points"][0]["end"], 2.22, delta=0.03)
                self.assertAlmostEqual(first["cut_points"][1]["start"], 3.78, delta=0.03)
                self.assertAlmostEqual(first["cut_points"][1]["end"], 5.5, delta=0.03)
                self.assertTrue(first["word_timestamps"])
                self.assertEqual(len(first["segments"][0]["words"]), 2)
                self.assertEqual(decode_mock.call_count, 1)

                second = asr.transcribe(
                    source,
                    model="base",
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=cache_dir,
                    model_loader=lambda name, **kw: fake_model,
                    word_timestamps=True,
                    snap_silence=True,
                )
                self.assertTrue(second["cached"])
                self.assertEqual(second["cut_points"], first["cut_points"])
                # 缓存命中不重跑推理，但仍解码本地音频计算谷底切点
                self.assertEqual(decode_mock.call_count, 2)

    def test_snap_silence_default_off_is_backward_compatible(self):
        audio = self._audio()
        fake_model = _FakeModel(_fake_segments())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.bin"
            source.write_bytes(b"dummy")
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                result = asr.transcribe(
                    source,
                    model="base",
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache",
                    model_loader=lambda name, **kw: fake_model,
                    word_timestamps=True,
                )
            self.assertNotIn("snap_silence", result)
            self.assertNotIn("cut_points", result)
            self.assertTrue(result["word_timestamps"])

        path_off = asr.cache_path_for("clip.bin", snap_silence=False)
        path_on = asr.cache_path_for("clip.bin", snap_silence=True)
        self.assertNotEqual(path_off, path_on)

    def test_snap_silence_respects_start_offset(self):
        audio = self._audio()
        fake_model = _FakeModel(_fake_segments())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.bin"
            source.write_bytes(b"dummy")
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                result = asr.transcribe(
                    source,
                    model="base",
                    start=10.0,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache",
                    model_loader=lambda name, **kw: fake_model,
                    word_timestamps=True,
                    snap_silence=True,
                )
            points = result["cut_points"]
            self.assertEqual(len(points), 2)
            self.assertAlmostEqual(points[0]["start"], 10.5, delta=0.03)
            self.assertAlmostEqual(points[0]["end"], 12.22, delta=0.03)
            self.assertAlmostEqual(points[1]["start"], 13.78, delta=0.03)
            self.assertAlmostEqual(points[1]["end"], 15.5, delta=0.03)

    def test_cli_flag_default_and_forwarding(self):
        parser = asr.build_parser()
        default_args = parser.parse_args(["clip.mp4"])
        self.assertFalse(default_args.snap_silence)

        enabled_args = parser.parse_args(["clip.mp4", "--snap-silence", "--word-timestamps"])
        self.assertTrue(enabled_args.snap_silence)
        self.assertTrue(enabled_args.word_timestamps)

        captured = {}

        def fake_transcribe(source, **kwargs):
            captured.update(kwargs)
            return {"segments": []}

        with mock.patch.object(asr, "transcribe", side_effect=fake_transcribe):
            code = asr.main(["clip.mp4", "--snap-silence", "--word-timestamps", "--plain"])
        self.assertEqual(code, 0)
        self.assertTrue(captured["snap_silence"])
        self.assertTrue(captured["word_timestamps"])


_SHORT_PAUSE_VALLEYS = [0.85, 1.44, 2.27, 2.80, 3.38]


def _short_pause_audio():
    return _make_audio(
        sr=asr.DEFAULT_SR,
        duration=5.0,
        speech=[(1.0, 2.1), (2.45, 3.2)],
        valleys=_SHORT_PAUSE_VALLEYS,
        valley_half_sec=0.01,
    )


def _short_pause_segments():
    return [
        SimpleNamespace(
            start=1.0,
            end=2.1,
            text="你好呀",
            words=[
                SimpleNamespace(word="你", start=1.0, end=1.3),
                SimpleNamespace(word="好", start=1.56, end=1.9),
                SimpleNamespace(word="呀", start=2.0, end=2.1),
            ],
        ),
        SimpleNamespace(
            start=2.45,
            end=3.2,
            text="世界",
            words=[
                SimpleNamespace(word="世", start=2.45, end=2.65),
                SimpleNamespace(word="界", start=2.95, end=3.2),
            ],
        ),
    ]


class ShortPauseSentenceSnapTests(unittest.TestCase):
    def _transcribe(self, *, start=None, snap_silence=True):
        audio = _short_pause_audio()
        fake_model = _FakeModel(_short_pause_segments())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.bin"
            source.write_bytes(b"dummy")
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                return asr.transcribe(
                    source,
                    model="base",
                    start=start,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache",
                    model_loader=lambda name, **kw: fake_model,
                    word_timestamps=True,
                    snap_silence=snap_silence,
                )

    def test_continuous_speech_short_pauses_snap_and_word_gaps(self):
        result = self._transcribe()
        # 无 >1.0s 大停顿：cut_points 仅 1 块
        self.assertEqual(len(result["cut_points"]), 1)
        self.assertEqual(result["cut_points"][0]["segment_indices"], [0, 1])

        seg0, seg1 = result["segments"]
        self.assertAlmostEqual(seg0["snapped_start_sec"], 0.85, places=3)
        self.assertAlmostEqual(seg0["snapped_end_sec"], 2.27, places=3)
        self.assertAlmostEqual(seg1["snapped_start_sec"], 2.27, places=3)
        self.assertAlmostEqual(seg1["snapped_end_sec"], 3.38, places=3)

        # 吸附点落在词外侧，不侵入任何词内部
        for seg in (seg0, seg1):
            for boundary in (seg["snapped_start_sec"], seg["snapped_end_sec"]):
                for word in seg["words"]:
                    self.assertFalse(
                        word["start_sec"] < boundary < word["end_sec"],
                        f"boundary {boundary} intrudes into word {word}",
                    )
        self.assertLessEqual(seg0["snapped_start_sec"], seg0["words"][0]["start_sec"])
        self.assertGreaterEqual(seg0["snapped_end_sec"], seg0["words"][-1]["end_sec"])
        self.assertLessEqual(seg0["snapped_end_sec"], seg1["words"][0]["start_sec"])
        self.assertGreaterEqual(seg1["snapped_start_sec"], seg0["words"][-1]["end_sec"])
        self.assertGreaterEqual(seg1["snapped_end_sec"], seg1["words"][-1]["end_sec"])

        gaps = result["word_gaps"]
        self.assertEqual(len(gaps), 3)
        self.assertEqual(
            [(g["start_sec"], g["end_sec"]) for g in gaps],
            [(1.3, 1.56), (2.1, 2.45), (2.65, 2.95)],
        )
        self.assertEqual([g["is_inter_segment"] for g in gaps], [False, True, False])
        self.assertEqual([g["gap_sec"] for g in gaps], [0.26, 0.35, 0.3])
        self.assertEqual([g["valley_sec"] for g in gaps], [1.44, 2.27, 2.8])
        self.assertEqual(
            [(g["prev_word"], g["next_word"]) for g in gaps],
            [("你", "好"), ("呀", "世"), ("世", "界")],
        )
        # 0.10s 极短词隙（好→呀 1.9→2.0）不误报
        for gap in gaps:
            self.assertNotEqual((gap["start_sec"], gap["end_sec"]), (1.9, 2.0))
        self.assertEqual(
            [(g["start_sec"], g["end_sec"]) for g in seg0["word_gaps"]],
            [(1.3, 1.56)],
        )
        self.assertEqual(
            [(g["start_sec"], g["end_sec"]) for g in seg1["word_gaps"]],
            [(2.65, 2.95)],
        )

    def test_sentence_summary_is_lightweight_and_words_preserved(self):
        result = self._transcribe()
        summary = result["sentence_summary"]
        self.assertEqual(len(summary), 2)
        for entry in summary:
            self.assertNotIn("words", entry)
        self.assertEqual([entry["word_count"] for entry in summary], [3, 2])

        seg0, seg1 = result["segments"]
        self.assertEqual([w["word"] for w in seg0["words"]], ["你", "好", "呀"])
        self.assertEqual([w["word"] for w in seg1["words"]], ["世", "界"])
        self.assertEqual(
            seg0["words"][0], {"word": "你", "start_sec": 1.0, "end_sec": 1.3}
        )
        self.assertEqual(
            seg1["words"][-1], {"word": "界", "start_sec": 2.95, "end_sec": 3.2}
        )

        # _build_result 在 word_timestamps + snap_silence 时确保每条保留 words 列表
        built = asr._build_result(
            "clip.bin",
            model="base",
            language="zh",
            start=None,
            end=None,
            simplified=False,
            clean_fillers=False,
            use_vad=True,
            cached=False,
            segments=[
                {
                    "start": 1.0,
                    "end": 2.0,
                    "text": "x",
                    "words": [{"word": "x", "start_sec": 1.0, "end_sec": 2.0}],
                }
            ],
            word_timestamps=True,
            snap_silence=True,
            snapped_segments=[
                {
                    "start": 1.0,
                    "end": 2.0,
                    "text": "x",
                    "snapped_start_sec": 0.9,
                    "snapped_end_sec": 2.1,
                    "word_gaps": [],
                    "words": [{"word": "x", "start_sec": 1.0, "end_sec": 2.0}],
                }
            ],
        )
        self.assertEqual(
            built["segments"][0]["words"],
            [{"word": "x", "start_sec": 1.0, "end_sec": 2.0}],
        )

    def test_start_offset_shifts_all_sentence_snap_fields(self):
        result = self._transcribe(start=10.0)
        seg0, seg1 = result["segments"]
        self.assertAlmostEqual(seg0["snapped_start_sec"], 10.85, places=3)
        self.assertAlmostEqual(seg0["snapped_end_sec"], 12.27, places=3)
        self.assertAlmostEqual(seg1["snapped_start_sec"], 12.27, places=3)
        self.assertAlmostEqual(seg1["snapped_end_sec"], 13.38, places=3)

        gaps = result["word_gaps"]
        self.assertEqual(len(gaps), 3)
        self.assertEqual(
            [(g["start_sec"], g["end_sec"], g["valley_sec"]) for g in gaps],
            [
                (11.3, 11.56, 11.44),
                (12.1, 12.45, 12.27),
                (12.65, 12.95, 12.8),
            ],
        )
        self.assertEqual([g["gap_sec"] for g in gaps], [0.26, 0.35, 0.3])
        self.assertEqual([g["is_inter_segment"] for g in gaps], [False, True, False])

        summary = result["sentence_summary"]
        self.assertEqual(len(summary), 2)
        self.assertAlmostEqual(summary[0]["start"], 11.0, places=3)
        self.assertAlmostEqual(summary[0]["end"], 12.1, places=3)
        self.assertAlmostEqual(summary[0]["snapped_start_sec"], 10.85, places=3)
        self.assertAlmostEqual(summary[0]["snapped_end_sec"], 12.27, places=3)
        self.assertAlmostEqual(summary[1]["start"], 12.45, places=3)
        self.assertAlmostEqual(summary[1]["end"], 13.2, places=3)
        self.assertAlmostEqual(summary[1]["snapped_start_sec"], 12.27, places=3)
        self.assertAlmostEqual(summary[1]["snapped_end_sec"], 13.38, places=3)
        self.assertEqual([g["valley_sec"] for g in summary[0]["word_gaps"]], [11.44])
        self.assertEqual([g["valley_sec"] for g in summary[1]["word_gaps"]], [12.8])
        for entry in summary:
            self.assertNotIn("words", entry)

    def test_cached_result_matches_first_transcribe(self):
        audio = _short_pause_audio()
        fake_model = _FakeModel(_short_pause_segments())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.bin"
            source.write_bytes(b"dummy")
            cache_dir = Path(tmp) / "cache"
            with mock.patch.object(asr, "decode_pcm", return_value=audio) as decode_mock:
                kwargs = dict(
                    model="base",
                    start=10.0,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=cache_dir,
                    model_loader=lambda name, **kw: fake_model,
                    word_timestamps=True,
                    snap_silence=True,
                )
                first = asr.transcribe(source, **kwargs)
                self.assertFalse(first["cached"])
                second = asr.transcribe(source, **kwargs)
                self.assertTrue(second["cached"])
                self.assertEqual(decode_mock.call_count, 2)

        self.assertEqual(len(second["segments"]), len(first["segments"]))
        for first_seg, second_seg in zip(first["segments"], second["segments"]):
            self.assertEqual(
                second_seg["snapped_start_sec"], first_seg["snapped_start_sec"]
            )
            self.assertEqual(
                second_seg["snapped_end_sec"], first_seg["snapped_end_sec"]
            )
            self.assertEqual(second_seg["word_gaps"], first_seg["word_gaps"])
            self.assertEqual(second_seg["words"], first_seg["words"])
        self.assertEqual(second["word_gaps"], first["word_gaps"])
        self.assertEqual(second["sentence_summary"], first["sentence_summary"])

    def test_snap_silence_off_omits_word_gaps_and_sentence_summary(self):
        result = self._transcribe(snap_silence=False)
        self.assertNotIn("snap_silence", result)
        self.assertNotIn("cut_points", result)
        self.assertNotIn("word_gaps", result)
        self.assertNotIn("sentence_summary", result)
        self.assertEqual(len(result["segments"]), 2)
        for seg in result["segments"]:
            self.assertNotIn("snapped_start_sec", seg)
            self.assertNotIn("word_gaps", seg)
            self.assertIn("words", seg)


class BatchOutDirTests(unittest.TestCase):
    def test_transcribe_batch_chinese_paths_and_utf8_no_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src1 = root / "目录甲" / "第一段.mp4"
            src2 = root / "目录乙" / "第二段.mp4"
            src1.parent.mkdir(parents=True)
            src2.parent.mkdir(parents=True)
            src1.write_bytes(b"a")
            src2.write_bytes(b"b")
            out_dir = root / "输出" / "批量"

            def fake_transcribe(source, **kwargs):
                return {
                    "source": str(source),
                    "segments": [
                        {"start": 0.0, "end": 1.0, "text": Path(source).stem}
                    ],
                    "cached": False,
                }

            with mock.patch.object(asr, "transcribe", side_effect=fake_transcribe):
                summary = asr.transcribe_batch([src1, src2], out_dir)

            self.assertEqual(summary["out_dir"], str(out_dir))
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 2)
            self.assertEqual(summary["failed"], 0)
            paths = [Path(item["out_path"]) for item in summary["items"]]
            self.assertEqual(
                [p.name for p in paths], ["asr_第一段.json", "asr_第二段.json"]
            )
            for path in paths:
                raw = path.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                self.assertNotIn(b"\r\n", raw)
                payload = json.loads(raw.decode("utf-8"))
                self.assertEqual(
                    payload["segments"][0]["text"], path.stem.replace("asr_", "")
                )
            for item in summary["items"]:
                self.assertEqual(item["segment_count"], 1)
                self.assertIsNone(item["error"])
                self.assertFalse(item["cached"])

    def test_duplicate_stems_get_stable_suffix_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_a = root / "a" / "clip.mp4"
            src_b = root / "b" / "clip.mp4"
            src_a.parent.mkdir(parents=True)
            src_b.parent.mkdir(parents=True)
            src_a.write_bytes(b"aaa")
            src_b.write_bytes(b"bbb")
            out_dir = root / "out"

            def fake_transcribe(source, **kwargs):
                return {
                    "source": str(source),
                    "segments": [
                        {"start": 0.0, "end": 1.0, "text": str(source)}
                    ],
                    "cached": False,
                }

            with mock.patch.object(asr, "transcribe", side_effect=fake_transcribe):
                first = asr.transcribe_batch([src_a, src_b], out_dir)
            first_paths = [Path(item["out_path"]) for item in first["items"]]
            self.assertEqual(len(set(first_paths)), 2)
            for path in first_paths:
                self.assertTrue(path.is_file())
            texts = [
                json.loads(p.read_text(encoding="utf-8"))["segments"][0]["text"]
                for p in first_paths
            ]
            self.assertEqual(texts, [str(src_a), str(src_b)])

            # 再次运行同名冲突派生保持稳定
            with mock.patch.object(asr, "transcribe", side_effect=fake_transcribe):
                second = asr.transcribe_batch([src_a, src_b], out_dir)
            self.assertEqual(
                [item["out_path"] for item in second["items"]],
                [str(p) for p in first_paths],
            )

    def test_cli_multi_file_out_and_out_dir_mutual_exclusion(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                asr.main(["a.mp4", "b.mp4", "--out", "result.json"])
            with self.assertRaises(SystemExit):
                asr.main(["a.mp4", "b.mp4"])
            with self.assertRaises(SystemExit):
                asr.main(["a.mp4", "--out", "x.json", "--out-dir", "out"])

    def test_cli_out_dir_batch_success_and_failure_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_ok = root / "第一段.mp4"
            src_bad = root / "第二段.mp4"
            src_ok.write_bytes(b"1")
            src_bad.write_bytes(b"2")
            out_dir = root / "批量输出"

            def fake_transcribe(source, **kwargs):
                if Path(source).name == "第二段.mp4":
                    raise asr._common.BrainError("模拟转写失败")
                return {
                    "segments": [{"start": 0.0, "end": 1.0, "text": "你好"}],
                    "cached": False,
                }

            with mock.patch.object(
                asr, "transcribe", side_effect=fake_transcribe
            ), contextlib.redirect_stdout(io.StringIO()) as buf:
                code = asr.main(
                    [str(src_ok), str(src_bad), "--out-dir", str(out_dir), "--json"]
                )
            self.assertEqual(code, 1)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 1)
            self.assertTrue((out_dir / "asr_第一段.json").is_file())
            self.assertFalse((out_dir / "asr_第二段.json").exists())
            failed = [item for item in summary["items"] if item["error"]]
            self.assertEqual(len(failed), 1)
            self.assertIn("模拟转写失败", failed[0]["error"])

            with mock.patch.object(
                asr, "transcribe", side_effect=fake_transcribe
            ), contextlib.redirect_stdout(io.StringIO()):
                code_ok = asr.main([str(src_ok), "--out-dir", str(out_dir)])
            self.assertEqual(code_ok, 0)


class InitialPromptTests(unittest.TestCase):
    def test_norm_initial_prompt(self):
        self.assertIsNone(asr._norm_initial_prompt(None))
        self.assertIsNone(asr._norm_initial_prompt(""))
        self.assertIsNone(asr._norm_initial_prompt("   "))
        self.assertEqual(asr._norm_initial_prompt("  剪映, CapCut "), "剪映, CapCut")

    def test_cache_path_backward_compatible_and_isolated(self):
        src = Path("clip.mp4")
        base = asr.cache_path_for(src, cache_dir="cache")
        self.assertEqual(
            base, asr.cache_path_for(src, cache_dir="cache", initial_prompt=None)
        )
        self.assertEqual(
            base, asr.cache_path_for(src, cache_dir="cache", initial_prompt="   ")
        )
        payload = {
            "version": asr.CACHE_VERSION,
            "source": asr._norm_source(src),
            "model": asr.DEFAULT_MODEL,
            "language": "zh",
            "simplified": False,
            "clean_fillers": True,
            "start": None,
            "end": None,
        }
        digest = hashlib.sha1(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:20]
        self.assertEqual(base, Path("cache") / f"asr_base_{digest}.json")

        prompt_a = asr.cache_path_for(src, cache_dir="cache", initial_prompt="剪映")
        prompt_b = asr.cache_path_for(src, cache_dir="cache", initial_prompt="CapCut")
        self.assertNotEqual(prompt_a, base)
        self.assertNotEqual(prompt_a, prompt_b)
        self.assertEqual(
            prompt_a,
            asr.cache_path_for(src, cache_dir="cache", initial_prompt=" 剪映 "),
        )

    def test_transcribe_passes_prompt_and_isolates_cache(self):
        sr = asr.DEFAULT_SR
        audio = np.ones(sr * 2, dtype=np.float32)
        calls = []

        class PromptModel:
            def transcribe(self, audio, **kwargs):
                calls.append(dict(kwargs))
                return (
                    [SimpleNamespace(start=0.0, end=1.0, text="剪映转写")],
                    {"language": "zh"},
                )

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.mp4"
            source.write_bytes(b"dummy")
            cache_dir = Path(tmp) / "cache"
            common = dict(
                model="base",
                language="zh",
                simplified=False,
                clean_fillers=False,
                cache_dir=cache_dir,
            )
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                first = asr.transcribe(
                    source,
                    initial_prompt="剪映",
                    model_loader=lambda name, **kw: PromptModel(),
                    **common,
                )
                self.assertFalse(first["cached"])
                self.assertEqual(first["initial_prompt"], "剪映")
                self.assertEqual(calls[0]["initial_prompt"], "剪映")

                second = asr.transcribe(
                    source,
                    initial_prompt="剪映",
                    model_loader=lambda name, **kw: PromptModel(),
                    **common,
                )
                self.assertTrue(second["cached"])
                self.assertEqual(second["initial_prompt"], "剪映")
                self.assertEqual(len(calls), 1)

                plain = asr.transcribe(
                    source,
                    model_loader=lambda name, **kw: PromptModel(),
                    **common,
                )
                self.assertFalse(plain["cached"])
                self.assertNotIn("initial_prompt", plain)
                self.assertNotIn("initial_prompt", calls[-1])

                other = asr.transcribe(
                    source,
                    initial_prompt="CapCut",
                    model_loader=lambda name, **kw: PromptModel(),
                    **common,
                )
                self.assertFalse(other["cached"])
                self.assertEqual(calls[-1]["initial_prompt"], "CapCut")
                self.assertEqual(len(calls), 3)

                # 旧缓存（无 initial_prompt 字段）只匹配 initial_prompt=None
                old_cache = asr.cache_path_for(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=cache_dir,
                )
                asr.write_cache(
                    old_cache,
                    source,
                    [{"start": 0.0, "end": 1.0, "text": "旧缓存"}],
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=False,
                )
                stored = json.loads(old_cache.read_text(encoding="utf-8"))
                self.assertNotIn("initial_prompt", stored)
                self.assertIsNotNone(
                    asr.read_cache(
                        old_cache,
                        source,
                        model="base",
                        language="zh",
                        simplified=False,
                        clean_fillers=False,
                    )
                )
                self.assertIsNone(
                    asr.read_cache(
                        old_cache,
                        source,
                        model="base",
                        language="zh",
                        simplified=False,
                        clean_fillers=False,
                        initial_prompt="剪映",
                    )
                )

    def test_model_without_initial_prompt_kwarg_falls_back(self):
        sr = asr.DEFAULT_SR
        audio = np.ones(sr, dtype=np.float32)
        calls = []

        class StrictModel:
            def transcribe(self, audio, language=None, vad_filter=False):
                calls.append({"language": language, "vad_filter": vad_filter})
                return (
                    [{"start": 0.0, "end": 0.5, "text": "回退成功"}],
                    {"language": "zh"},
                )

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.mp4"
            source.write_bytes(b"dummy")
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                result = asr.transcribe(
                    source,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache",
                    model_loader=lambda name, **kw: StrictModel(),
                    initial_prompt="剪映",
                )
        self.assertEqual([s["text"] for s in result["segments"]], ["回退成功"])
        self.assertEqual(result["initial_prompt"], "剪映")
        self.assertEqual(len(calls), 1)

    def test_cli_initial_prompt_forwarding(self):
        parser = asr.build_parser()
        args = parser.parse_args(["clip.mp4", "--initial-prompt", "剪映"])
        self.assertEqual(args.initial_prompt, "剪映")

        captured = {}

        def fake_transcribe(source, **kwargs):
            captured.update(kwargs)
            return {"segments": []}

        with mock.patch.object(
            asr, "transcribe", side_effect=fake_transcribe
        ), contextlib.redirect_stdout(io.StringIO()):
            code = asr.main(["clip.mp4", "--initial-prompt", "剪映", "--plain"])
        self.assertEqual(code, 0)
        self.assertEqual(captured["initial_prompt"], "剪映")


class SilenceHallucinationTests(unittest.TestCase):
    def _audio(self, duration=10.0, speech=((3.0, 5.0), (6.0, 8.0))):
        sr = asr.DEFAULT_SR
        samples = np.zeros((int(sr * duration),), dtype=np.float32)
        for start, end in speech:
            samples[int(start * sr) : int(end * sr)] = 0.5
        return samples

    def test_filter_removes_leading_silence_hallucination(self):
        audio = self._audio()
        segments = [
            SimpleNamespace(start=0.0, end=2.5, text="谢谢观看"),
            SimpleNamespace(start=3.0, end=5.0, text="正常说话"),
            SimpleNamespace(start=6.0, end=8.0, text="继续说话"),
        ]
        kept = asr.filter_silence_hallucinations(segments, audio, asr.DEFAULT_SR)
        self.assertEqual([s.text for s in kept], ["正常说话", "继续说话"])

    def test_filter_keeps_out_of_range_and_low_volume_speech(self):
        sr = asr.DEFAULT_SR
        short = np.zeros((sr // 2,), dtype=np.float32)
        kept_short = asr.filter_silence_hallucinations(
            [SimpleNamespace(start=10.0, end=12.0, text="越界保留")], short, sr
        )
        self.assertEqual(len(kept_short), 1)

        # 低音量人声（幅值 0.01）高于绝对门限，应保留；静音段仍被滤除
        quiet = self._audio(speech=((1.0, 2.0),)) * 0.02
        kept_quiet = asr.filter_silence_hallucinations(
            [
                SimpleNamespace(start=0.0, end=1.0, text="静音幻觉"),
                SimpleNamespace(start=1.0, end=2.0, text="小声说话"),
            ],
            quiet,
            sr,
        )
        self.assertEqual([s.text for s in kept_quiet], ["小声说话"])

    def test_transcribe_filters_silence_only_when_vad_enabled(self):
        audio = self._audio()
        raw = [
            SimpleNamespace(start=0.0, end=2.5, text="谢谢观看"),
            SimpleNamespace(start=3.0, end=5.0, text="你好"),
            SimpleNamespace(start=6.0, end=8.0, text="世界"),
        ]

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                return SimpleNamespace(segments=raw)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.mp4"
            source.write_bytes(b"dummy")
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                vad_on = asr.transcribe(
                    source,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache_on",
                    model_loader=lambda name, **kw: FakeModel(),
                )
                vad_off = asr.transcribe(
                    source,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache_off",
                    model_loader=lambda name, **kw: FakeModel(),
                    use_vad=False,
                )
        self.assertEqual([s["text"] for s in vad_on["segments"]], ["你好", "世界"])
        self.assertEqual(
            [s["text"] for s in vad_off["segments"]], ["谢谢观看", "你好", "世界"]
        )

    def test_vad_dependency_error_falls_back_and_filters_silence(self):
        audio = self._audio()
        raw = [
            SimpleNamespace(start=0.0, end=2.5, text="幻觉文本"),
            SimpleNamespace(start=3.0, end=5.0, text="正常语音"),
        ]
        calls = []

        class VadBrokenModel:
            def transcribe(self, audio, **kwargs):
                calls.append(dict(kwargs))
                if kwargs.get("vad_filter"):
                    raise RuntimeError("onnxruntime missing")
                return SimpleNamespace(segments=raw)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.mp4"
            source.write_bytes(b"dummy")
            with mock.patch.object(asr, "decode_pcm", return_value=audio):
                result = asr.transcribe(
                    source,
                    simplified=False,
                    clean_fillers=False,
                    cache_dir=Path(tmp) / "cache",
                    model_loader=lambda name, **kw: VadBrokenModel(),
                )
        self.assertTrue(calls[0]["vad_filter"])
        self.assertFalse(calls[-1]["vad_filter"])
        self.assertEqual([s["text"] for s in result["segments"]], ["正常语音"])


if __name__ == "__main__":
    unittest.main()
