#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/brain/asr.py 静音谷底吸附纯函数与开关的 100% 离线单测。

完全离线：不联网、不下载 Whisper 权重、不调用真实 ffmpeg/faster-whisper。
"""

from __future__ import annotations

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
        i0 = max(0, int(round((center - 0.025) * sr)))
        i1 = min(n, int(round((center + 0.025) * sr)))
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


if __name__ == "__main__":
    unittest.main()
