#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/brain/motion.py 的纯离线单元测试。

覆盖：
- ffprobe 解析（rotation=90/270 宽高交换、color_transfer 判定 Log/HDR）；
- 缺依赖提示（skills/ENV_SETUP.md#python-deps）；
- ffmpeg 管道流式解码参数与分帧读取（Mock Popen，不调用真实 ffmpeg）；
- 合成帧稠密光流：静止 / 平移 / 过曝 / 欠曝 / 曝光骤变与过曝带 / Log 跳过 /
  长空镜高光段拆分 / 色温漂移联动（静止判漂、运镜不误杀）/ 三信号联合遮挡；
- 合成帧稀疏追踪：平稳运镜 / 中度高频抖动（needs_stabilize=True）/ 重度糊片与剧烈抖动；
- 目录相对 EV 跳差 candidate 与绝对异常保留；
- CLI --help、scan / scan-dir 的 JSON 输出与 UTF-8 无 BOM 落盘。

全程不调用真实 ffmpeg / ffprobe，不读取任何真实视频文件。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import motion  # noqa: E402


# ---------------------------------------------------------------- 合成帧工具


def _textured_frame(level: int = 128, seed: int = 7, height: int = 144, width: int = 256) -> np.ndarray:
    """生成带随机纹理的 BGR 合成帧，便于 Farneback / LK 稳定追踪。"""
    rng = np.random.default_rng(seed)
    pattern = rng.integers(-50, 51, size=(height, width, 3))
    return np.clip(level + pattern, 0, 255).astype(np.uint8)


def _shift_frame(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    height, width = frame.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def _color_shifted(frame: np.ndarray, r_gain: float, b_gain: float) -> np.ndarray:
    result = frame.astype(np.float32).copy()
    result[:, :, 2] = np.clip(result[:, :, 2] * r_gain, 0, 255)
    result[:, :, 0] = np.clip(result[:, :, 0] * b_gain, 0, 255)
    return result.astype(np.uint8)


class _FakePipe:
    """模拟 Popen 的 stdout / stderr / wait / poll，全程不启动真实进程。"""

    def __init__(self, stdout_bytes: bytes, stderr_bytes: bytes = b"", returncode: int = 0) -> None:
        self.stdout = io.BytesIO(stdout_bytes)
        self.stderr = io.BytesIO(stderr_bytes)
        self.returncode = returncode
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


# ---------------------------------------------------------------- 探测与依赖


class ProbeAndDependencyTests(unittest.TestCase):
    def test_parse_probe_payload_rotation_and_color_transfer(self):
        payload = {
            "format": {"duration": "12.500000"},
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "30000/1001",
                    "side_data_list": [{"rotation": -90}],
                    "color_transfer": "arib-std-b67",
                }
            ],
        }
        meta = motion.parse_probe_payload(payload, path="样片/竖拍.mp4")
        self.assertEqual(meta["rotation"], 270)
        self.assertEqual(meta["width"], 1080)
        self.assertEqual(meta["height"], 1920)
        self.assertAlmostEqual(meta["duration"], 12.5)
        self.assertEqual(meta["color_transfer"], "arib-std-b67")
        self.assertTrue(meta["is_log_or_hdr"])
        self.assertEqual(meta["path"], "样片/竖拍.mp4")

        hdr = motion.parse_probe_payload(
            {
                "format": {"duration": 5},
                "streams": [
                    {"codec_type": "video", "width": 3840, "height": 2160, "color_transfer": "smpte2084"}
                ],
            }
        )
        self.assertTrue(hdr["is_log_or_hdr"])
        self.assertEqual(hdr["width"], 3840)

        normal = motion.parse_probe_payload(
            {
                "format": {"duration": 5},
                "streams": [
                    {"codec_type": "video", "width": 1280, "height": 720, "color_transfer": "bt709"}
                ],
            }
        )
        self.assertFalse(normal["is_log_or_hdr"])
        self.assertEqual(normal["rotation"], 0)

    def test_missing_dependency_raises_motion_error_with_hint(self):
        frame = _textured_frame()
        with mock.patch.object(motion, "cv2", None):
            with self.assertRaises(motion.MotionError) as ctx:
                motion.analyze_dense_frames([frame])
        message = str(ctx.exception)
        self.assertIn("skills/ENV_SETUP.md#python-deps", message)
        self.assertIn("opencv-python", message)

        with mock.patch.object(motion, "np", None):
            with self.assertRaises(motion.MotionError) as ctx_np:
                motion.analyze_sparse_frames([frame])
        self.assertIn("skills/ENV_SETUP.md#python-deps", str(ctx_np.exception))
        self.assertIn("numpy", str(ctx_np.exception))

    def test_iter_decoded_frames_uses_ffmpeg_pipe_and_streams_frames(self):
        width, height = 8, 6
        frame_a = np.arange(width * height * 3, dtype=np.uint8).reshape(height, width, 3)
        frame_b = np.full((height, width, 3), 77, dtype=np.uint8)
        raw = frame_a.tobytes() + frame_b.tobytes()
        fake = _FakePipe(raw)
        captured = {}

        def fake_popen(command, **kwargs):
            captured["command"] = list(command)
            captured["kwargs"] = kwargs
            return fake

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "素材目录" / "中文 视频.mp4"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"")
            with mock.patch.object(motion.subprocess, "Popen", side_effect=fake_popen):
                frames = list(
                    motion.iter_decoded_frames(source, width, height, 4.0, ffmpeg="ffmpeg-test")
                )

        command = captured["command"]
        self.assertEqual(command[0], "ffmpeg-test")
        for token in ("-loglevel", "error", "-nostats", "-f", "rawvideo", "-pix_fmt", "bgr24"):
            self.assertIn(token, command)
        self.assertIn("pipe:1", command)
        self.assertIn(str(source), command)
        self.assertTrue(any("中文 视频.mp4" in token for token in command))
        self.assertNotIn("shell", captured["kwargs"])
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].shape, (height, width, 3))
        np.testing.assert_array_equal(frames[0], frame_a)
        np.testing.assert_array_equal(frames[1], frame_b)

    def test_sample_luma_frames_pipe_and_graceful_failure(self):
        width, height = 4, 2
        frame_a = np.full((height, width, 3), 100, dtype=np.uint8)
        frame_b = np.full((height, width, 3), 200, dtype=np.uint8)
        raw = frame_a.tobytes() + frame_b.tobytes()
        fake = _FakePipe(raw)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "亮度.mp4"
            source.write_bytes(b"")
            with mock.patch.object(motion.subprocess, "Popen", return_value=fake):
                samples = motion.sample_luma_frames(
                    source, width=width, height=height, fps=1.0, ffmpeg="ffmpeg-test"
                )
        self.assertEqual(len(samples), 2)
        self.assertAlmostEqual(samples[0]["sec"], 0.0)
        self.assertAlmostEqual(samples[0]["luma"], 100.0, places=1)
        self.assertAlmostEqual(samples[1]["sec"], 1.0)
        self.assertAlmostEqual(samples[1]["luma"], 200.0, places=1)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "失败.mp4"
            source.write_bytes(b"")
            with mock.patch.object(
                motion, "iter_decoded_frames", side_effect=motion.MotionError("ffmpeg 失败")
            ):
                with self.assertRaises(motion.MotionError):
                    motion.sample_luma_frames(source, width=width, height=height)


# ---------------------------------------------------------------- 稠密光流


class DenseMotionTests(unittest.TestCase):
    def test_static_frames_are_static_and_exposure_clean(self):
        base = _textured_frame()
        result = motion.analyze_dense_frames([base] * 8, fps=4.0, duration=2.0)
        self.assertTrue(result["virtual_segments"])
        self.assertEqual(result["virtual_segments"][0]["phase_type"], "static")
        self.assertLess(result["virtual_segments"][0]["motion_magnitude"], 0.35)
        self.assertAlmostEqual(result["virtual_segments"][-1]["end_sec"], 2.0, places=2)
        self.assertLess(abs(result["exposure_ev"]), 1.0)
        self.assertIsNone(result["exposure_alert"])
        self.assertFalse(result["exposure_skipped"])
        self.assertFalse(result["occlusion_suspected"])
        self.assertFalse(result["wb_drift_suspected"])
        self.assertEqual(result["highlight_segments"], [])

    def test_translation_frames_detected_as_pan(self):
        base = _textured_frame()
        frames = [_shift_frame(base, i * 3.0, 0.0) for i in range(8)]
        result = motion.analyze_dense_frames(frames, fps=4.0, duration=2.0)
        phases = {seg["phase_type"] for seg in result["virtual_segments"]}
        self.assertTrue(phases & {"slow_pan", "fast_pan"}, msg=phases)
        self.assertGreater(result["motion_magnitude_mean"], 1.0)
        moving = [seg for seg in result["virtual_segments"] if seg["phase_type"] in {"slow_pan", "fast_pan"}]
        self.assertGreater(moving[0]["motion_magnitude"], 1.0)

    def test_overexposed_white_marks_absolute_alert(self):
        white = np.full((144, 256, 3), 255, dtype=np.uint8)
        result = motion.analyze_dense_frames([white] * 4, fps=4.0, duration=1.0)
        self.assertGreaterEqual(result["exposure_ev"], 1.0)
        self.assertGreaterEqual(result["clipped_white_ratio"], 0.9)
        self.assertEqual(result["exposure_alert"], "absolute")
        self.assertTrue(result["overexposed_ranges"])
        self.assertAlmostEqual(result["overexposed_ranges"][0]["start_sec"], 0.0)
        self.assertAlmostEqual(result["overexposed_ranges"][0]["end_sec"], 1.0)

    def test_underexposed_dark_and_black_mark_absolute_alert(self):
        dark = np.full((144, 256, 3), 40, dtype=np.uint8)
        dark_result = motion.analyze_dense_frames([dark] * 4, fps=4.0, duration=1.0)
        self.assertLessEqual(dark_result["exposure_ev"], -1.0)
        self.assertEqual(dark_result["exposure_alert"], "absolute")

        black = np.zeros((144, 256, 3), dtype=np.uint8)
        black_result = motion.analyze_dense_frames([black] * 4, fps=4.0, duration=1.0)
        self.assertLess(black_result["exposure_ev"], -1.0)
        self.assertGreaterEqual(black_result["clipped_black_ratio"], 0.9)
        self.assertEqual(black_result["exposure_alert"], "absolute")

    def test_exposure_jump_and_overexposed_range_recorded(self):
        normal = np.full((144, 256, 3), 118, dtype=np.uint8)
        white = np.full((144, 256, 3), 255, dtype=np.uint8)
        frames = [normal, normal, normal, white, normal, normal]
        result = motion.analyze_dense_frames(frames, fps=4.0, duration=1.5)
        self.assertGreaterEqual(len(result["exposure_jumps"]), 2)
        self.assertEqual(len(result["overexposed_ranges"]), 1)
        over = result["overexposed_ranges"][0]
        self.assertAlmostEqual(over["start_sec"], 0.75, places=2)
        self.assertAlmostEqual(over["end_sec"], 1.0, places=2)
        self.assertIsNone(result["exposure_alert"])

    def test_log_or_hdr_skips_absolute_exposure_alert(self):
        white = np.full((144, 256, 3), 255, dtype=np.uint8)
        dense = motion.analyze_dense_frames([white] * 4, fps=4.0, duration=1.0, is_log_or_hdr=True)
        self.assertTrue(dense["exposure_skipped"])
        self.assertIsNone(dense["exposure_alert"])
        self.assertGreaterEqual(dense["exposure_ev"], 1.0)

        combined = motion.analyze_video_frames(
            [white] * 4,
            [white] * 4,
            fps_dense=4.0,
            fps_sparse=12.0,
            duration=1.0,
            probe_meta={
                "path": "log片段.mp4",
                "width": 256,
                "height": 144,
                "rotation": 0,
                "duration": 1.0,
                "color_transfer": "smpte2084",
                "is_log_or_hdr": True,
            },
        )
        self.assertTrue(combined["is_log_or_hdr"])
        self.assertEqual(combined["color_transfer"], "smpte2084")
        self.assertIsNone(combined["exposure_alert"])
        self.assertTrue(combined["exposure_skipped"])

    def test_long_take_splits_highlight_segments(self):
        base = _textured_frame()
        frames = [base] * 120  # 30s @ 4fps
        result = motion.analyze_dense_frames(frames, fps=4.0, duration=30.0)
        highlights = result["highlight_segments"]
        self.assertGreaterEqual(len(highlights), 3)
        self.assertAlmostEqual(highlights[0]["start_sec"], 0.0, places=2)
        self.assertAlmostEqual(highlights[-1]["end_sec"], 30.0, places=2)
        for previous, current in zip(highlights, highlights[1:]):
            self.assertAlmostEqual(previous["end_sec"], current["start_sec"], places=3)
        for segment in highlights:
            self.assertTrue(segment["candidate"])
            self.assertLess(segment["motion_magnitude"], 0.5)

        short = motion.analyze_dense_frames([base] * 32, fps=4.0, duration=8.0)
        self.assertEqual(short["highlight_segments"], [])

    def test_wb_drift_flags_static_but_ignores_camera_move(self):
        base = _textured_frame()
        drifted = _color_shifted(base, r_gain=1.5, b_gain=0.6)
        static_result = motion.analyze_dense_frames(
            [base, base, drifted, drifted], fps=4.0, duration=1.0
        )
        self.assertTrue(static_result["wb_drift_suspected"])
        self.assertTrue(static_result["wb_drift_timestamps"])

        pan_frames = []
        for i in range(6):
            gain = 1.0 + 0.3 * i
            colored = _color_shifted(base, r_gain=gain, b_gain=1.0 / gain)
            pan_frames.append(_shift_frame(colored, i * 4.0, 0.0))
        pan_result = motion.analyze_dense_frames(pan_frames, fps=4.0, duration=1.5)
        self.assertGreater(pan_result["motion_magnitude_mean"], 0.6)
        self.assertFalse(pan_result["wb_drift_suspected"])
        self.assertEqual(pan_result["wb_drift_timestamps"], [])

    def test_occlusion_requires_multiple_signals_and_records_timestamps(self):
        base = _textured_frame()
        frames = [base.copy() for _ in range(5)]
        for k in range(6):
            frame = base.copy()
            x = 40 + k * 20
            cv2.rectangle(frame, (x, 20), (x + 70, 124), (25, 25, 25), -1)
            frames.append(frame)
        frames.extend(base.copy() for _ in range(5))
        result = motion.analyze_dense_frames(frames, fps=4.0, duration=4.0)
        self.assertTrue(result["occlusion_suspected"])
        self.assertTrue(result["occlusion_timestamps"])
        self.assertTrue(any(len(event["signals"]) == 3 for event in result["occlusion_events"]))
        for event in result["occlusion_events"]:
            self.assertGreaterEqual(len(event["signals"]), 2)

        base_signal = {
            "time_sec": 0.0,
            "center_motion": 0.0,
            "edge_motion": 0.0,
            "center_contrast": 20.0,
            "center_luma": 128.0,
        }
        only_motion = dict(base_signal, time_sec=0.25, center_motion=5.0, edge_motion=0.2)
        self.assertFalse(motion.detect_occlusion([base_signal, only_motion])["occlusion_suspected"])

        # 单帧瞬变（如 PPT 翻页）必须被最短连续覆盖门槛滤掉
        contrast_and_luma = dict(
            base_signal, time_sec=0.5, center_contrast=8.0, center_luma=60.0
        )
        single_frame = [base_signal] * 5 + [contrast_and_luma] + [base_signal] * 5
        self.assertFalse(motion.detect_occlusion(single_frame)["occlusion_suspected"])

        two_frames = (
            [base_signal] * 5
            + [
                dict(contrast_and_luma, time_sec=0.25),
                dict(contrast_and_luma, time_sec=0.5),
            ]
            + [base_signal] * 5
        )
        self.assertFalse(motion.detect_occlusion(two_frames)["occlusion_suspected"])

        # 连续 >=3 帧（4fps 下 0.75s >= 0.6s）才标遮挡候选
        three_frames = (
            [base_signal] * 5
            + [
                dict(contrast_and_luma, time_sec=0.25),
                dict(contrast_and_luma, time_sec=0.5),
                dict(contrast_and_luma, time_sec=0.75),
            ]
            + [base_signal] * 5
        )
        joint = motion.detect_occlusion(three_frames)
        self.assertTrue(joint["occlusion_suspected"])
        self.assertEqual(joint["occlusion_timestamps"], [0.25, 0.5, 0.75])
        self.assertEqual(len(joint["occlusion_events"]), 3)

    def test_exposure_rank_and_best_segment(self):
        def make_signal(index, phase, ev, white, black, luma):
            return {
                "index": index,
                "time_sec": float(index) / 4.0,
                "phase": phase,
                "global_motion": 0.1,
                "center_motion": 0.1,
                "edge_motion": 0.1,
                "ev": ev,
                "median_luma": luma,
                "clipped_white_ratio": white,
                "clipped_black_ratio": black,
                "center_contrast": 20.0,
                "center_luma": luma,
                "rb_ratio": 1.0,
            }

        signals = []
        for i in range(4):
            signals.append(make_signal(i, "static", 0.05, 0.01, 0.01, 118.0))
        for i in range(4, 8):
            signals.append(make_signal(i, "slow_pan", 1.8, 0.55, 0.0, 245.0))
        for i in range(8, 12):
            signals.append(make_signal(i, "fast_pan", -2.2, 0.0, 0.65, 30.0))
        result = motion.summarize_dense(signals, 4.0, duration=3.0)
        segments = result["virtual_segments"]
        self.assertEqual(len(segments), 3)
        ranks = sorted(seg["exposure_rank"] for seg in segments)
        self.assertEqual(ranks, [1, 2, 3])
        by_phase = {seg["phase_type"]: seg for seg in segments}
        self.assertEqual(by_phase["static"]["exposure_rank"], 1)
        self.assertGreater(by_phase["slow_pan"]["exposure_rank"], 1)
        self.assertGreater(by_phase["fast_pan"]["exposure_rank"], 1)
        for seg in segments:
            self.assertGreaterEqual(seg["stability_score"], 0.0)
            self.assertLessEqual(seg["stability_score"], 100.0)
        best = result["best_exposure_segment"]
        self.assertIsNotNone(best)
        for key in ("start_sec", "end_sec", "phase_type", "exposure_ev", "exposure_rank"):
            self.assertIn(key, best)
        self.assertEqual(best["phase_type"], "static")
        self.assertEqual(best["exposure_rank"], 1)
        self.assertAlmostEqual(best["start_sec"], 0.0, places=2)
        self.assertAlmostEqual(best["end_sec"], 1.0, places=2)

    def test_long_take_highlights_have_rank_and_stability_score(self):
        base = _textured_frame()
        result = motion.analyze_dense_frames([base] * 120, fps=4.0, duration=30.0)
        highlights = result["highlight_segments"]
        self.assertGreaterEqual(len(highlights), 3)
        ranks = sorted(seg["exposure_rank"] for seg in highlights)
        self.assertEqual(ranks, list(range(1, len(highlights) + 1)))
        for seg in highlights:
            self.assertIn("exposure_ev", seg)
            self.assertGreaterEqual(seg["stability_score"], 0.0)
            self.assertLessEqual(seg["stability_score"], 100.0)
        self.assertIsNotNone(result["best_exposure_segment"])

    def test_safe_inset_and_complete_motion_flags(self):
        def make_signal(index, phase, motion_value, dx=0.0, dy=0.0):
            return {
                "index": index,
                "time_sec": float(index) / 4.0,
                "phase": phase,
                "global_motion": motion_value,
                "center_motion": motion_value,
                "edge_motion": motion_value,
                "motion_dx": dx,
                "motion_dy": dy,
                "ev": 0.0,
                "median_luma": 118.0,
                "clipped_white_ratio": 0.0,
                "clipped_black_ratio": 0.0,
                "center_contrast": 20.0,
                "center_luma": 118.0,
                "rb_ratio": 1.0,
            }

        # 长稳段：首尾各内缩 0.28s，安全时长 >= 1.5s 且匀速 -> 完整运镜
        long_pan = motion.summarize_dense(
            [make_signal(i, "slow_pan", 1.0, dx=2.0) for i in range(16)],
            4.0,
            duration=4.0,
        )
        seg = long_pan["virtual_segments"][0]
        self.assertAlmostEqual(seg["start_sec"], 0.0)
        self.assertAlmostEqual(seg["end_sec"], 4.0)
        self.assertAlmostEqual(seg["safe_start_sec"], 0.28)
        self.assertAlmostEqual(seg["safe_end_sec"], 3.72)
        self.assertTrue(seg["is_complete_motion"])

        # 短稳段收缩后 < 0.8s：safe 置 None 且不标完整
        short = motion.summarize_dense(
            [make_signal(i, "static", 0.1) for i in range(4)], 4.0, duration=1.0
        )
        short_seg = short["virtual_segments"][0]
        self.assertIsNone(short_seg["safe_start_sec"])
        self.assertIsNone(short_seg["safe_end_sec"])
        self.assertFalse(short_seg["is_complete_motion"])

        # 中等长度：safe 有效但 < 1.5s -> 非完整
        medium = motion.summarize_dense(
            [make_signal(i, "static", 0.1) for i in range(8)], 4.0, duration=2.0
        )
        medium_seg = medium["virtual_segments"][0]
        self.assertAlmostEqual(medium_seg["safe_start_sec"], 0.28)
        self.assertAlmostEqual(medium_seg["safe_end_sec"], 1.72)
        self.assertFalse(medium_seg["is_complete_motion"])

        # 速度不均匀或方向反转 -> 非完整运镜
        uneven = motion.summarize_dense(
            [
                make_signal(i, "slow_pan", 0.5 if i % 2 else 3.0, dx=2.0)
                for i in range(16)
            ],
            4.0,
            duration=4.0,
        )
        self.assertFalse(uneven["virtual_segments"][0]["is_complete_motion"])
        reversing = motion.summarize_dense(
            [
                make_signal(i, "slow_pan", 1.0, dx=2.0 if i < 8 else -2.0)
                for i in range(16)
            ],
            4.0,
            duration=4.0,
        )
        self.assertFalse(reversing["virtual_segments"][0]["is_complete_motion"])

        # transition / mixed_motion 不参与内缩，全部置空/False
        for phase in ("transition", "mixed_motion"):
            result = motion.summarize_dense(
                [make_signal(i, phase, 1.0) for i in range(16)], 4.0, duration=4.0
            )
            seg = result["virtual_segments"][0]
            self.assertIsNone(seg["safe_start_sec"])
            self.assertIsNone(seg["safe_end_sec"])
            self.assertFalse(seg["is_complete_motion"])

    def test_oscillating_motion_penalized_below_gentle_push_in(self):
        def make_signal(index, phase, motion_value, dx=0.0, dy=0.0):
            return {
                "index": index,
                "time_sec": float(index) / 4.0,
                "phase": phase,
                "global_motion": motion_value,
                "center_motion": motion_value,
                "edge_motion": motion_value,
                "motion_dx": dx,
                "motion_dy": dy,
                "ev": 0.0,
                "median_luma": 118.0,
                "clipped_white_ratio": 0.0,
                "clipped_black_ratio": 0.0,
                "center_contrast": 20.0,
                "center_luma": 118.0,
                "rb_ratio": 1.0,
            }

        push_in = motion.summarize_dense(
            [
                make_signal(
                    i,
                    "slow_pan",
                    1.0 + 0.12 * (1.0 if i % 2 else -1.0),
                    dx=2.0,
                )
                for i in range(16)
            ],
            4.0,
            duration=4.0,
        )
        push_seg = push_in["virtual_segments"][0]
        self.assertEqual(push_seg["phase_type"], "slow_pan")
        self.assertFalse(push_seg["phase_type"] == "oscillating")
        self.assertTrue(push_seg["is_complete_motion"])
        self.assertGreaterEqual(push_seg["direction_consistency"], 0.95)
        self.assertEqual(push_seg["direction_reversals"], 0)
        self.assertIn("jitter_score", push_seg)
        self.assertGreater(push_seg["stability_score"], 70.0)

        oscillating = motion.summarize_dense(
            [
                make_signal(
                    i,
                    "slow_pan",
                    2.0,
                    dx=2.0 if i % 2 == 0 else -2.0,
                )
                for i in range(16)
            ],
            4.0,
            duration=4.0,
        )
        osc_seg = oscillating["virtual_segments"][0]
        self.assertEqual(osc_seg["phase_type"], "oscillating")
        self.assertFalse(osc_seg["is_complete_motion"])
        self.assertIsNone(osc_seg["safe_start_sec"])
        self.assertIsNone(osc_seg["safe_end_sec"])
        self.assertLess(osc_seg["direction_consistency"], 0.3)
        self.assertGreaterEqual(osc_seg["direction_reversals"], 2)
        self.assertIn("jitter_score", osc_seg)
        self.assertLess(osc_seg["stability_score"], push_seg["stability_score"])
        self.assertLess(osc_seg["stability_score"], 25.0)

    def test_phase_smoothing_avoids_micro_shake_fragmentation(self):
        def make_signal(index, phase, motion_value=1.0, dx=2.0):
            return {
                "index": index,
                "time_sec": float(index) / 4.0,
                "phase": phase,
                "global_motion": motion_value,
                "center_motion": motion_value,
                "edge_motion": motion_value,
                "motion_dx": dx,
                "motion_dy": 0.0,
                "ev": 0.0,
                "median_luma": 118.0,
                "clipped_white_ratio": 0.0,
                "clipped_black_ratio": 0.0,
                "center_contrast": 20.0,
                "center_luma": 118.0,
                "rb_ratio": 1.0,
            }

        # 连续单向平缓前推中夹杂两处单帧微晃（0.25s 相位毛刺），3 帧众数平滑应合并为整段
        phases = (
            ["slow_pan"] * 4
            + ["static"]
            + ["slow_pan"] * 3
            + ["static"]
            + ["slow_pan"] * 3
        )
        result = motion.summarize_dense(
            [make_signal(i, phases[i]) for i in range(len(phases))],
            4.0,
            duration=3.0,
        )
        segments = result["virtual_segments"]
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["phase_type"], "slow_pan")
        self.assertAlmostEqual(segments[0]["start_sec"], 0.0, places=2)
        self.assertAlmostEqual(segments[0]["end_sec"], 3.0, places=2)
        self.assertTrue(segments[0]["is_complete_motion"])

    def test_subsegment_backlit_top15_165_and_fg_p25_promotion(self):
        base = _textured_frame(level=118)
        normal_frames = [_shift_frame(base, i * 3.0, 0.0) for i in range(8)]
        backlit = np.full((144, 256, 3), 176, dtype=np.uint8)
        # 中下部主体 ROI 内暗部占 34%（fg_p25 很暗、fg_median 仍被高亮背景拉高）
        backlit[72:94, 100:150] = 20
        frames = normal_frames + [backlit] * 4
        result = motion.analyze_dense_frames(frames, fps=4.0, duration=3.0)

        # 整条平均仍被前半段亮场拉低，必须靠子段级判定命中
        self.assertLess(result["top15_luma"], motion.BACKLIT_TOP15_LUMA_MIN)
        backlit_segments = [
            seg for seg in result["virtual_segments"] if seg["backlit_underexposed"]
        ]
        self.assertTrue(backlit_segments)
        key_segments = [
            seg
            for seg in backlit_segments
            if seg["phase_type"] not in motion.BACKLIT_KEY_EXCLUDED_PHASES
            and (seg["end_sec"] - seg["start_sec"]) >= motion.BACKLIT_KEY_MIN_DURATION
        ]
        self.assertEqual(len(key_segments), 1)
        seg = key_segments[0]
        self.assertEqual(seg["phase_type"], "static")
        self.assertAlmostEqual(seg["start_sec"], 2.25, places=2)
        self.assertAlmostEqual(seg["end_sec"], 3.0, places=2)
        self.assertAlmostEqual(seg["top15_luma"], 176.0, places=1)
        self.assertLessEqual(seg["fg_p25_luma"], motion.BACKLIT_FG_LUMA_MAX)
        self.assertGreater(seg["fg_median_luma"], motion.BACKLIT_FG_LUMA_MAX)
        self.assertTrue(result["backlit_underexposed"])
        self.assertEqual(result["exposure_alert"], "backlit_underexposed")

        # 时长不足的关键可用门槛（0.5s）只标段级、不提升条级
        short_result = motion.analyze_dense_frames(
            normal_frames + [backlit] * 2, fps=4.0, duration=2.5
        )
        self.assertTrue(
            any(seg["backlit_underexposed"] for seg in short_result["virtual_segments"])
        )
        self.assertFalse(short_result["backlit_underexposed"])
        self.assertIsNone(short_result["exposure_alert"])

        # HLG/Log 沿用 exposure_skipped 保护
        hdr_result = motion.analyze_dense_frames(
            frames, fps=4.0, duration=3.0, is_log_or_hdr=True
        )
        self.assertFalse(hdr_result["backlit_underexposed"])
        self.assertIsNone(hdr_result["exposure_alert"])
        for seg in hdr_result["virtual_segments"]:
            self.assertFalse(seg["backlit_underexposed"])

    def test_backlit_underexposed_records_luma_samples_only(self):
        backlit = np.full((144, 256, 3), 200, dtype=np.uint8)
        backlit[65:115, 96:160] = 15
        result = motion.analyze_dense_frames([backlit] * 8, fps=4.0, duration=2.0)
        self.assertTrue(result["backlit_underexposed"])
        self.assertAlmostEqual(result["fg_median_luma"], 15.0, places=1)
        self.assertAlmostEqual(result["median_luma"], 200.0, places=1)
        self.assertAlmostEqual(result["top15_luma"], 200.0, places=1)
        self.assertEqual(result["exposure_alert"], "backlit_underexposed")
        self.assertFalse(result["luma_sampled_only"])
        hdr_result = motion.analyze_dense_frames(
            [backlit] * 8, fps=4.0, duration=2.0, is_log_or_hdr=True
        )
        self.assertFalse(hdr_result["backlit_underexposed"])
        self.assertIsNone(hdr_result["exposure_alert"])
        samples = result["luma_samples"]
        self.assertEqual(len(samples), 8)
        for item in samples:
            self.assertIn("sec", item)
            self.assertIn("luma", item)
            self.assertAlmostEqual(item["luma"], 200.0, places=1)
        self.assertAlmostEqual(
            float(np.median([item["luma"] for item in samples])),
            result["median_luma"],
            places=1,
        )

        normal = np.full((144, 256, 3), 118, dtype=np.uint8)
        normal_result = motion.analyze_dense_frames([normal] * 8, fps=4.0, duration=2.0)
        self.assertFalse(normal_result["backlit_underexposed"])

        # 背光只作亮度记录，不得误标 needs_stabilize
        combined = motion.analyze_video_frames(
            [backlit] * 8,
            [backlit] * 24,
            fps_dense=4.0,
            fps_sparse=12.0,
            duration=2.0,
            probe_meta={"path": "背光.mp4", "width": 256, "height": 144, "is_log_or_hdr": False},
        )
        self.assertTrue(combined["backlit_underexposed"])
        self.assertFalse(combined["needs_stabilize"])


# ---------------------------------------------------------------- 稀疏抖动


class SparseJitterTests(unittest.TestCase):
    def test_sparse_pan_is_stable(self):
        base = _textured_frame()
        frames = [_shift_frame(base, i * 2.0, 0.0) for i in range(24)]
        result = motion.analyze_sparse_frames(frames, fps=12.0)
        self.assertEqual(result["stability"], "stable")
        self.assertFalse(result["needs_stabilize"])
        self.assertLess(result["jitter_score"], motion.MODERATE_JITTER_THRESHOLD)
        self.assertGreater(result["tracked_points_mean"], 10)

    def test_sparse_moderate_high_frequency_shake_needs_stabilize(self):
        base = _textured_frame()
        frames = [
            _shift_frame(
                base,
                1.5 * np.sin(2 * np.pi * 4.0 * i / 12.0),
                0.75 * np.cos(2 * np.pi * 4.0 * i / 12.0),
            )
            for i in range(36)
        ]
        result = motion.analyze_sparse_frames(frames, fps=12.0)
        self.assertEqual(result["stability"], "moderate_shake")
        self.assertTrue(result["needs_stabilize"])
        self.assertGreaterEqual(result["jitter_score"], motion.MODERATE_JITTER_THRESHOLD)
        self.assertLess(result["jitter_score"], motion.SEVERE_JITTER_THRESHOLD)

    def test_sparse_severe_blur_and_violent_shake(self):
        uniform = [np.full((144, 256, 3), 128, dtype=np.uint8) for _ in range(12)]
        blurred = motion.analyze_sparse_frames(uniform, fps=12.0)
        self.assertEqual(blurred["stability"], "severe_blur_or_shake")
        self.assertFalse(blurred["needs_stabilize"])
        self.assertEqual(blurred["stability_reason"], "insufficient_features")

        base = _textured_frame()
        violent = [
            _shift_frame(
                base,
                10.0 * np.sin(2 * np.pi * 4.0 * i / 12.0),
                5.0 * np.cos(2 * np.pi * 4.0 * i / 12.0),
            )
            for i in range(36)
        ]
        violent_result = motion.analyze_sparse_frames(violent, fps=12.0)
        self.assertEqual(violent_result["stability"], "severe_blur_or_shake")
        self.assertFalse(violent_result["needs_stabilize"])
        self.assertGreaterEqual(violent_result["jitter_score"], motion.SEVERE_JITTER_THRESHOLD)

    def test_stability_score_scalar_ordering(self):
        base = _textured_frame()
        stable_frames = [_shift_frame(base, i * 2.0, 0.0) for i in range(24)]
        stable = motion.analyze_sparse_frames(stable_frames, fps=12.0)
        moderate_frames = [
            _shift_frame(
                base,
                1.5 * np.sin(2 * np.pi * 4.0 * i / 12.0),
                0.75 * np.cos(2 * np.pi * 4.0 * i / 12.0),
            )
            for i in range(36)
        ]
        moderate = motion.analyze_sparse_frames(moderate_frames, fps=12.0)
        violent_frames = [
            _shift_frame(
                base,
                10.0 * np.sin(2 * np.pi * 4.0 * i / 12.0),
                5.0 * np.cos(2 * np.pi * 4.0 * i / 12.0),
            )
            for i in range(36)
        ]
        severe = motion.analyze_sparse_frames(violent_frames, fps=12.0)
        uniform = motion.analyze_sparse_frames(
            [np.full((144, 256, 3), 128, dtype=np.uint8) for _ in range(12)], fps=12.0
        )
        for item in (stable, moderate, severe, uniform):
            self.assertIn("stability_score", item)
            self.assertGreaterEqual(item["stability_score"], 0.0)
            self.assertLessEqual(item["stability_score"], 100.0)
        self.assertGreater(stable["stability_score"], moderate["stability_score"])
        self.assertGreater(moderate["stability_score"], severe["stability_score"])
        self.assertGreater(moderate["stability_score"], uniform["stability_score"])

    def test_compute_jitter_score_removes_low_frequency_trend(self):
        linear = [(i * 2.0, -i * 1.5) for i in range(36)]
        self.assertLess(motion.compute_jitter_score(linear, 12.0), 0.05)

        low_freq = [
            (4.0 * np.sin(2 * np.pi * 0.5 * i / 12.0), 0.0) for i in range(36)
        ]
        self.assertLess(motion.compute_jitter_score(low_freq, 12.0), motion.MODERATE_JITTER_THRESHOLD)

        high_freq = [
            (2.0 * np.sin(2 * np.pi * 4.0 * i / 12.0), 0.0) for i in range(36)
        ]
        self.assertGreater(motion.compute_jitter_score(high_freq, 12.0), motion.MODERATE_JITTER_THRESHOLD)

    def test_analyze_video_frames_combines_dense_and_sparse(self):
        base = _textured_frame()
        dense_frames = [base] * 8
        sparse_frames = [_shift_frame(base, i * 2.0, 0.0) for i in range(24)]
        result = motion.analyze_video_frames(
            dense_frames,
            sparse_frames,
            duration=2.0,
            probe_meta={
                "path": "合成.mp4",
                "width": 256,
                "height": 144,
                "rotation": 0,
                "duration": 2.0,
                "color_transfer": "bt709",
                "is_log_or_hdr": False,
            },
        )
        self.assertEqual(result["path"], "合成.mp4")
        self.assertEqual(result["width"], 256)
        self.assertEqual(result["stability"], "stable")
        self.assertFalse(result["needs_stabilize"])
        self.assertIn("virtual_segments", result)
        self.assertIn("exposure_ev", result)
        self.assertIn("occlusion_timestamps", result)
        self.assertIn("stability_score", result)
        self.assertIn("best_exposure_segment", result)


# ---------------------------------------------------------------- 目录相对 EV 与 CLI


class RelativeExposureAndCliTests(unittest.TestCase):
    def test_apply_relative_exposure_marks_adjacent_jumps(self):
        records = [
            {"path": "a/1.mp4", "scene": "s", "exposure_ev": 0.0, "exposure_alert": None, "is_log_or_hdr": False},
            {"path": "a/2.mp4", "scene": "s", "exposure_ev": 0.5, "exposure_alert": None, "is_log_or_hdr": False},
            {"path": "a/3.mp4", "scene": "s", "exposure_ev": 1.2, "exposure_alert": None, "is_log_or_hdr": False},
            {"path": "a/4.mp4", "scene": "s", "exposure_ev": 1.2, "exposure_alert": None, "is_log_or_hdr": False},
            {"path": "t/1.mp4", "scene": "t", "exposure_ev": 3.0, "exposure_alert": "absolute", "is_log_or_hdr": False},
            {"path": "t/2.mp4", "scene": "t", "exposure_ev": 0.0, "exposure_alert": None, "is_log_or_hdr": False},
            {"path": "u/1.mp4", "scene": "u", "exposure_ev": 0.0, "exposure_alert": None, "is_log_or_hdr": False},
            {"path": "u/2.mp4", "scene": "u", "exposure_ev": 5.0, "exposure_alert": None, "is_log_or_hdr": True},
        ]
        motion.apply_relative_exposure(records, threshold=0.6)
        self.assertIsNone(records[0]["exposure_alert"])
        self.assertEqual(records[1]["exposure_alert"], "relative_candidate")
        self.assertEqual(records[2]["exposure_alert"], "relative_candidate")
        self.assertIsNone(records[3]["exposure_alert"])
        self.assertAlmostEqual(records[1]["relative_exposure_jump_ev"], 0.7, places=3)
        self.assertEqual(records[4]["exposure_alert"], "absolute")
        self.assertEqual(records[5]["exposure_alert"], "relative_candidate")
        self.assertIsNone(records[6]["exposure_alert"])
        self.assertIsNone(records[7]["exposure_alert"])

    def test_analyze_dir_marks_relative_candidate_without_real_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clip1.mp4").write_bytes(b"")
            (root / "clip2.mp4").write_bytes(b"")
            (root / "clip3.mp4").write_bytes(b"")
            ev_map = {"clip1.mp4": 0.0, "clip2.mp4": 0.9, "clip3.mp4": 0.95}

            def fake_analyze(path, **kwargs):
                name = Path(path).name
                return {
                    "path": str(path),
                    "exposure_ev": ev_map[name],
                    "exposure_alert": None,
                    "is_log_or_hdr": False,
                    "needs_stabilize": name == "clip2.mp4",
                    "occlusion_suspected": False,
                    "wb_drift_suspected": False,
                    "stability": "moderate_shake" if name == "clip2.mp4" else "stable",
                }

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                result = motion.analyze_dir(root, use_cache=False)
        self.assertEqual(result["video_count"], 3)
        videos = result["videos"]
        self.assertEqual(videos[0]["exposure_alert"], "relative_candidate")
        self.assertEqual(videos[1]["exposure_alert"], "relative_candidate")
        self.assertIsNone(videos[2]["exposure_alert"])
        self.assertEqual(result["summary"]["relative_candidate_count"], 2)
        self.assertEqual(result["summary"]["needs_stabilize_count"], 1)

    def test_cli_help_lists_scan_and_scan_dir(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as ctx:
                motion.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        text = output.getvalue()
        self.assertIn("scan", text)
        self.assertIn("scan-dir", text)
        self.assertIn("--out", text)

    def test_analyze_dir_exclude_marks_skipped_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clip1.mp4").write_bytes(b"")
            (root / "A-roll_interview.mp4").write_bytes(b"")
            sub = root / "sub"
            sub.mkdir()
            (sub / "clip2.mp4").write_bytes(b"")
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append((Path(path).name, kwargs))
                return {
                    "path": str(path),
                    "exposure_ev": 0.0,
                    "exposure_alert": None,
                    "is_log_or_hdr": False,
                    "needs_stabilize": False,
                    "occlusion_suspected": False,
                    "wb_drift_suspected": False,
                    "stability": "stable",
                }

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                result = motion.analyze_dir(
                    root,
                    exclude=["A-roll_interview.mp4,not-exist.mp4", "sub/clip2.mp4"],
                    use_cache=False,
                )
        names_called = {name for name, _ in calls}
        self.assertIn("clip1.mp4", names_called)
        self.assertNotIn("A-roll_interview.mp4", names_called)
        self.assertNotIn("clip2.mp4", names_called)
        by_name = {Path(v["path"]).name: v for v in result["videos"]}
        excluded = by_name["A-roll_interview.mp4"]
        self.assertTrue(excluded["skipped_excluded"])
        self.assertEqual(excluded["skip_reason"], "excluded_by_user")
        self.assertFalse(excluded["skipped_long"])
        self.assertIsNone(excluded["best_exposure_segment"])
        self.assertTrue(by_name["clip2.mp4"]["skipped_excluded"])
        self.assertFalse(by_name["clip1.mp4"]["skipped_excluded"])
        self.assertEqual(result["summary"]["skipped_excluded_count"], 2)
        self.assertEqual(result["video_count"], 3)
        self.assertIn("A-roll_interview.mp4", result["exclude_patterns"])

    def test_analyze_dir_skip_long_sec_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clip1.mp4").write_bytes(b"")
            captured = []

            def fake_analyze(path, **kwargs):
                captured.append(kwargs)
                return {
                    "path": str(path),
                    "exposure_ev": 0.0,
                    "exposure_alert": None,
                    "is_log_or_hdr": False,
                    "needs_stabilize": False,
                    "occlusion_suspected": False,
                    "wb_drift_suspected": False,
                    "stability": "stable",
                }

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                default_result = motion.analyze_dir(root, use_cache=False)
                motion.analyze_dir(root, skip_long_sec=0, use_cache=False)
        self.assertEqual(captured[0]["skip_long_sec"], 180.0)
        self.assertIsNone(captured[1]["skip_long_sec"])
        self.assertEqual(default_result["skip_long_sec"], 180.0)

    def test_analyze_video_skips_long_before_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "长采访.mp4"
            source.write_bytes(b"")
            meta = {
                "path": str(source),
                "width": 1920,
                "height": 1080,
                "rotation": 0,
                "duration": 600.0,
                "fps": 25.0,
                "color_transfer": "bt709",
                "is_log_or_hdr": False,
            }
            with mock.patch.object(motion, "probe_video", return_value=meta):
                with mock.patch.object(
                    motion, "iter_decoded_frames", side_effect=AssertionError("不应解码")
                ):
                    result = motion.analyze_video(source, skip_long_sec=180)
        self.assertTrue(result["skipped_long"])
        self.assertEqual(result["skip_reason"], "duration_exceeds_skip_long_sec")
        self.assertEqual(result["skip_long_sec"], 180.0)
        self.assertEqual(result["duration"], 600.0)
        self.assertFalse(result["skipped_excluded"])
        self.assertEqual(result["virtual_segments"], [])
        self.assertIsNone(result["best_exposure_segment"])
        self.assertFalse(result["occlusion_suspected"])
        self.assertIsNone(result["stability_score"])

    def test_analyze_video_luma_sampling_failure_degrades_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "采样失败.mp4"
            source.write_bytes(b"")
            meta = {
                "path": str(source),
                "width": 256,
                "height": 144,
                "rotation": 0,
                "duration": 1.0,
                "fps": 25.0,
                "color_transfer": "bt709",
                "is_log_or_hdr": False,
            }
            base = _textured_frame()
            dense_frames = [base] * 4
            sparse_frames = [base] * 4
            calls = []

            def fake_iter(path, w, h, fps, ffmpeg=None):
                calls.append(fps)
                if len(calls) == 1:
                    return iter(dense_frames)
                if len(calls) == 2:
                    return iter(sparse_frames)
                raise motion.MotionError("ffmpeg 单帧采样失败")

            with mock.patch.object(motion, "probe_video", return_value=meta):
                with mock.patch.object(motion, "iter_decoded_frames", side_effect=fake_iter):
                    result = motion.analyze_video(source)
        self.assertEqual(len(calls), 3)
        self.assertEqual(result["luma_samples"], [])
        self.assertTrue(result["luma_sampled_only"])
        self.assertFalse(result["skipped_long"])
        self.assertFalse(result["skipped_excluded"])
        self.assertIsNone(result["skip_reason"])
        self.assertIsNotNone(result["median_luma"])

    def test_cli_scan_prints_with_flush(self):
        fake_result = {
            "path": "样片/中文.mp4",
            "duration": 2.0,
            "width": 256,
            "height": 144,
            "rotation": 0,
            "color_transfer": "bt709",
            "exposure_ev": 0.0,
            "exposure_alert": None,
            "virtual_segments": [],
            "highlight_segments": [],
            "stability": "stable",
            "needs_stabilize": False,
        }
        with mock.patch.object(motion, "analyze_video", return_value=fake_result):
            with mock.patch("builtins.print") as fake_print:
                code = motion.main(["scan", "样片/中文.mp4"])
        self.assertEqual(code, 0)
        self.assertTrue(fake_print.call_args_list)
        for call in fake_print.call_args_list:
            self.assertTrue(call.kwargs.get("flush"))

    def test_cli_scan_dir_help_lists_skip_long_and_exclude(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as ctx:
                motion.main(["scan-dir", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        text = output.getvalue()
        self.assertIn("--skip-long-sec", text)
        self.assertIn("--exclude", text)

    def test_cli_scan_dir_forwards_skip_long_and_exclude(self):
        fake_dir_result = {
            "directory": "样片",
            "video_count": 0,
            "summary": {},
            "videos": [],
        }
        captured = {}

        def fake_analyze_dir(directory, **kwargs):
            captured["directory"] = directory
            captured.update(kwargs)
            return fake_dir_result

        stdout = io.StringIO()
        with mock.patch.object(motion, "analyze_dir", side_effect=fake_analyze_dir):
            with contextlib.redirect_stdout(stdout):
                code = motion.main(
                    [
                        "scan-dir",
                        "样片",
                        "--skip-long-sec",
                        "90",
                        "--exclude",
                        "a.mp4,b.mp4",
                        "--exclude",
                        "采访.mp4",
                    ]
                )
        self.assertEqual(code, 0)
        self.assertEqual(captured["directory"], "样片")
        self.assertEqual(captured["skip_long_sec"], 90.0)
        self.assertEqual(captured["exclude"], ["a.mp4,b.mp4", "采访.mp4"])

    def test_cli_scan_and_scan_dir_write_utf8_no_bom(self):
        fake_result = {
            "path": "样片/中文.mp4",
            "duration": 2.0,
            "exposure_ev": 0.0,
            "exposure_alert": None,
            "virtual_segments": [],
            "highlight_segments": [],
            "stability": "stable",
            "needs_stabilize": False,
            "wb_drift_suspected": False,
            "occlusion_suspected": False,
        }
        fake_dir_result = {
            "directory": "样片",
            "video_count": 1,
            "summary": {
                "exposure_absolute_count": 0,
                "relative_candidate_count": 0,
                "needs_stabilize_count": 0,
                "occlusion_suspected_count": 0,
                "wb_drift_suspected_count": 0,
            },
            "videos": [fake_result],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "结果.json"
            stdout = io.StringIO()
            with mock.patch.object(motion, "analyze_video", return_value=fake_result):
                with contextlib.redirect_stdout(stdout):
                    code = motion.main(["scan", "样片/中文.mp4", "--json", "--out", str(out_path)])
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["path"], "样片/中文.mp4")
            raw = out_path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertEqual(json.loads(raw.decode("utf-8"))["stability"], "stable")

            dir_out = Path(tmp) / "目录结果.json"
            dir_stdout = io.StringIO()
            with mock.patch.object(motion, "analyze_dir", return_value=fake_dir_result):
                with contextlib.redirect_stdout(dir_stdout):
                    dir_code = motion.main(["scan-dir", "样片", "--out", str(dir_out)])
            self.assertEqual(dir_code, 0)
            self.assertIn("共 1 条视频", dir_stdout.getvalue())
            raw_dir = dir_out.read_bytes()
            self.assertFalse(raw_dir.startswith(b"\xef\xbb\xbf"))
            self.assertEqual(json.loads(raw_dir.decode("utf-8"))["video_count"], 1)


class CacheParallelManifestTests(unittest.TestCase):
    @staticmethod
    def _fake_record(path, ev=0.0, **overrides):
        record = {
            "path": str(path),
            "duration": 2.0,
            "width": 256,
            "height": 144,
            "rotation": 0,
            "color_transfer": "bt709",
            "is_log_or_hdr": False,
            "exposure_ev": ev,
            "exposure_alert": None,
            "backlit_underexposed": False,
            "occlusion_suspected": False,
            "occlusion_timestamps": [],
            "wb_drift_suspected": False,
            "skipped_long": False,
            "skipped_excluded": False,
            "skip_reason": None,
            "best_exposure_segment": {
                "start_sec": 0.0,
                "end_sec": 2.0,
                "phase_type": "static",
                "exposure_ev": ev,
                "exposure_rank": 1,
            },
            "virtual_segments": [
                {"phase_type": "static", "start_sec": 0.0, "end_sec": 2.0}
            ],
            "stability": "stable",
            "stability_score": 95.0,
            "needs_stabilize": False,
            "jitter_score": 0.1,
        }
        record.update(overrides)
        return record

    def test_cache_miss_then_hit_skips_analyze_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            (root / "clip1.mp4").write_bytes(b"video-1")
            cache_dir = Path(tmp) / "cache"
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append(str(path))
                return self._fake_record(path)

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                first = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                second = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
            self.assertEqual(len(calls), 1)
            self.assertEqual(first["summary"]["cache_miss_count"], 1)
            self.assertEqual(first["summary"]["cache_hit_count"], 0)
            self.assertEqual(second["summary"]["cache_miss_count"], 0)
            self.assertEqual(second["summary"]["cache_hit_count"], 1)
            self.assertTrue(second["cache_enabled"])
            self.assertEqual(second["workers"], 1)
            self.assertFalse(second["manifest_updated"])
            self.assertIsNone(second["manifest_path"])
            self.assertEqual(second["videos"][0]["stability"], "stable")
            self.assertAlmostEqual(second["videos"][0]["exposure_ev"], 0.0)
            cache_files = list(cache_dir.glob("motion_*.json"))
            self.assertEqual(len(cache_files), 1)
            payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], motion.MOTION_CACHE_SCHEMA_VERSION)
            self.assertEqual(payload["norm_path"], motion._norm_cache_path(root / "clip1.mp4"))
            self.assertEqual(payload["size"], (root / "clip1.mp4").stat().st_size)
            self.assertEqual(payload["mtime_ns"], (root / "clip1.mp4").stat().st_mtime_ns)

    def test_cache_invalidates_on_size_mtime_and_schema_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            clip = root / "clip1.mp4"
            clip.write_bytes(b"video-1")
            cache_dir = Path(tmp) / "cache"
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append(str(path))
                return self._fake_record(path)

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                hit = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                self.assertEqual(hit["summary"]["cache_hit_count"], 1)
                self.assertEqual(len(calls), 1)

                clip.write_bytes(b"video-1-longer")
                size_changed = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                self.assertEqual(size_changed["summary"]["cache_miss_count"], 1)
                self.assertEqual(len(calls), 2)

                stat = clip.stat()
                os.utime(clip, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                mtime_changed = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                self.assertEqual(mtime_changed["summary"]["cache_miss_count"], 1)
                self.assertEqual(len(calls), 3)

                with mock.patch.object(
                    motion, "MOTION_CACHE_SCHEMA_VERSION", "v0.3.2-test"
                ):
                    schema_changed = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                self.assertEqual(schema_changed["summary"]["cache_miss_count"], 1)
                self.assertEqual(len(calls), 4)

    def test_no_cache_forces_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            (root / "clip1.mp4").write_bytes(b"video-1")
            cache_dir = Path(tmp) / "cache"
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append(str(path))
                return self._fake_record(path)

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                first = motion.analyze_dir(
                    root, workers=1, cache_dir=cache_dir, use_cache=False
                )
                second = motion.analyze_dir(
                    root, workers=1, cache_dir=cache_dir, use_cache=False
                )
            self.assertEqual(len(calls), 2)
            for result in (first, second):
                self.assertFalse(result["cache_enabled"])
                self.assertEqual(result["summary"]["cache_hit_count"], 0)
                self.assertEqual(result["summary"]["cache_miss_count"], 1)
            self.assertFalse(cache_dir.exists())

    def test_relative_exposure_recomputed_after_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            (root / "clip1.mp4").write_bytes(b"video-1")
            (root / "clip2.mp4").write_bytes(b"video-2")
            cache_dir = Path(tmp) / "cache"
            ev_map = {"clip1.mp4": 0.0, "clip2.mp4": 1.0}
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append(str(path))
                return self._fake_record(path, ev=ev_map[Path(path).name])

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                first = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
                self.assertEqual(
                    [v["exposure_alert"] for v in first["videos"]],
                    ["relative_candidate", "relative_candidate"],
                )
                cache_files = list(cache_dir.glob("motion_*.json"))
                self.assertEqual(len(cache_files), 2)
                for cache_file in cache_files:
                    payload = json.loads(cache_file.read_text(encoding="utf-8"))
                    record = payload["record"]
                    self.assertNotIn("scene", record)
                    self.assertNotIn("relative_exposure_jump_ev", record)
                    self.assertIsNone(record["exposure_alert"])

                (root / "clip2.mp4").unlink()
                second = motion.analyze_dir(root, workers=1, cache_dir=cache_dir)
            self.assertEqual(len(calls), 2)
            self.assertEqual(second["summary"]["cache_hit_count"], 1)
            self.assertEqual(second["summary"]["cache_miss_count"], 0)
            self.assertEqual(len(second["videos"]), 1)
            video = second["videos"][0]
            self.assertIsNone(video["exposure_alert"])
            self.assertIsNone(video.get("relative_exposure_jump_ev"))
            self.assertEqual(video["scene"], ".")

    def test_cache_skip_long_rule_adjusts_without_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            (root / "long.mp4").write_bytes(b"long")
            cache_dir = Path(tmp) / "cache"
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append(kwargs.get("skip_long_sec"))
                if kwargs.get("skip_long_sec"):
                    return motion._empty_result_record(
                        path,
                        meta={
                            "duration": 10.0,
                            "width": 256,
                            "height": 144,
                            "is_log_or_hdr": False,
                        },
                        skipped_long=True,
                        skip_reason="duration_exceeds_skip_long_sec",
                    )
                return self._fake_record(path, duration=10.0)

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                first = motion.analyze_dir(
                    root, workers=1, cache_dir=cache_dir, skip_long_sec=5
                )
                self.assertTrue(first["videos"][0]["skipped_long"])
                second = motion.analyze_dir(
                    root, workers=1, cache_dir=cache_dir, skip_long_sec=0
                )
                self.assertFalse(second["videos"][0]["skipped_long"])
                self.assertEqual(second["summary"]["cache_miss_count"], 1)
                third = motion.analyze_dir(
                    root, workers=1, cache_dir=cache_dir, skip_long_sec=5
                )
                self.assertTrue(third["videos"][0]["skipped_long"])
                self.assertEqual(
                    third["videos"][0]["skip_reason"], "duration_exceeds_skip_long_sec"
                )
                self.assertEqual(third["summary"]["cache_hit_count"], 1)
            self.assertEqual(calls, [5, None])

    def test_workers_sequential_parallel_identical_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            ev_map = {}
            for index in range(1, 6):
                name = f"clip{index}.mp4"
                (root / name).write_bytes(b"x" * index)
                ev_map[name] = (index - 1) * 0.4
            calls = []

            def fake_analyze(path, **kwargs):
                calls.append(str(path))
                return self._fake_record(path, ev=ev_map[Path(path).name])

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                sequential = motion.analyze_dir(root, workers=1, use_cache=False)
                parallel = motion.analyze_dir(root, workers=3, use_cache=False)
            self.assertEqual(
                [v["path"] for v in sequential["videos"]],
                [str(root / f"clip{i}.mp4") for i in range(1, 6)],
            )
            self.assertEqual(
                [v["path"] for v in sequential["videos"]],
                [v["path"] for v in parallel["videos"]],
            )
            self.assertEqual(sequential["videos"], parallel["videos"])
            self.assertEqual(sequential["summary"]["workers_used"], 1)
            self.assertEqual(parallel["summary"]["workers_used"], 3)
            self.assertEqual(sequential["workers"], 1)
            self.assertEqual(parallel["workers"], 3)
            self.assertEqual(len(calls), 10)

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                for bad in (0, -1, True, 1.5, "2"):
                    with self.assertRaises(motion.MotionError) as ctx:
                        motion.analyze_dir(root, workers=bad, use_cache=False)
                    self.assertIn("workers 必须为正整数", str(ctx.exception))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "单条"
            root.mkdir()
            (root / "only.mp4").write_bytes(b"1")
            with mock.patch.object(
                motion,
                "analyze_video",
                side_effect=lambda path, **kwargs: self._fake_record(path),
            ):
                single = motion.analyze_dir(root, workers=3, use_cache=False)
            self.assertEqual(single["summary"]["workers_used"], 1)

    def test_merge_motion_into_manifest_preserves_manual_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            clip1 = root / "clip1.mp4"
            clip2 = root / "clip2.mp4"
            clip1.write_bytes(b"1")
            clip2.write_bytes(b"2")
            manifest_path = Path(tmp) / "clip_manifest.json"
            manifest = {
                "version": 1,
                "clips": [
                    {
                        "path": str(clip1),
                        "content_summary": "海边日落",
                        "shot_type": "空镜",
                        "has_hero_subject": True,
                        "decision": "keep",
                        "decision_reason": "画面稳",
                        "motion": {"old": 1},
                    },
                    {
                        "norm_path": motion._norm_cache_path(clip2),
                        "content_summary": "采访",
                        "shot_type": "人物",
                        "has_hero_subject": False,
                        "decision": "cut",
                        "decision_reason": "抖动",
                    },
                    {
                        "path": str(Path(tmp) / "not_in_scan.mp4"),
                        "content_summary": "未扫描",
                        "decision": "keep",
                    },
                ],
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            def fake_analyze(path, **kwargs):
                return self._fake_record(
                    path,
                    ev=1.2,
                    stability="moderate_shake",
                    needs_stabilize=True,
                )

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                result = motion.analyze_dir(
                    root, workers=1, use_cache=False, manifest_path=manifest_path
                )
            self.assertTrue(result["manifest_updated"])
            self.assertEqual(result["manifest_path"], str(manifest_path.resolve()))
            raw = manifest_path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            updated = json.loads(raw.decode("utf-8"))
            first, second, third = updated["clips"]
            self.assertEqual(first["content_summary"], "海边日落")
            self.assertEqual(first["shot_type"], "空镜")
            self.assertTrue(first["has_hero_subject"])
            self.assertEqual(first["decision"], "keep")
            self.assertEqual(first["decision_reason"], "画面稳")
            self.assertNotIn("old", first["motion"])
            for key in (
                "stability",
                "stability_score",
                "needs_stabilize",
                "jitter_score",
                "exposure_ev",
                "exposure_alert",
                "backlit_underexposed",
                "relative_exposure_jump_ev",
                "occlusion_suspected",
                "occlusion_timestamps",
                "wb_drift_suspected",
                "skipped_long",
                "skipped_excluded",
                "skip_reason",
                "best_exposure_segment",
                "virtual_segments",
            ):
                self.assertIn(key, first["motion"])
            self.assertEqual(first["motion"]["stability"], "moderate_shake")
            self.assertTrue(first["motion"]["needs_stabilize"])
            self.assertEqual(second["decision"], "cut")
            self.assertFalse(second["has_hero_subject"])
            self.assertEqual(second["content_summary"], "采访")
            self.assertEqual(second["motion"]["stability"], "moderate_shake")
            self.assertNotIn("motion", third)

            info = motion.merge_motion_into_manifest(manifest_path, result)
            self.assertEqual(info["matched_count"], 2)
            self.assertEqual(info["total_clips"], 3)
            self.assertEqual(info["manifest_path"], str(manifest_path.resolve()))

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                missing_manifest = Path(tmp) / "missing_manifest.json"
                missing = motion.analyze_dir(
                    root, workers=1, use_cache=False, manifest_path=missing_manifest
                )
            self.assertFalse(missing["manifest_updated"])
            self.assertEqual(
                missing["manifest_path"], str(missing_manifest.resolve())
            )

            with self.assertRaises(motion.MotionError):
                motion.merge_motion_into_manifest(missing_manifest, result)
            bad_manifest = Path(tmp) / "bad_manifest.json"
            bad_manifest.write_text('{"clips": {}}', encoding="utf-8")
            with self.assertRaises(motion.MotionError):
                motion.merge_motion_into_manifest(bad_manifest, result)

    def test_cli_scan_dir_help_lists_new_options(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as ctx:
                motion.main(["scan-dir", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        text = output.getvalue()
        for token in ("--workers", "--cache-dir", "--no-cache", "--manifest"):
            self.assertIn(token, text)

    def test_cli_scan_dir_forwards_cache_workers_and_manifest(self):
        fake_dir_result = {
            "directory": "样片",
            "video_count": 0,
            "summary": {},
            "videos": [],
        }
        captured = {}

        def fake_analyze_dir(directory, **kwargs):
            captured["directory"] = directory
            captured.update(kwargs)
            return fake_dir_result

        stdout = io.StringIO()
        with mock.patch.object(motion, "analyze_dir", side_effect=fake_analyze_dir):
            with contextlib.redirect_stdout(stdout):
                code = motion.main(
                    [
                        "scan-dir",
                        "样片",
                        "--workers",
                        "1",
                        "--cache-dir",
                        "缓存目录",
                        "--no-cache",
                        "--manifest",
                        "clip_manifest.json",
                    ]
                )
        self.assertEqual(code, 0)
        self.assertEqual(captured["workers"], 1)
        self.assertEqual(captured["cache_dir"], "缓存目录")
        self.assertFalse(captured["use_cache"])
        self.assertEqual(captured["manifest_path"], "clip_manifest.json")


class TimeoutAndSmoothPanTests(unittest.TestCase):
    @staticmethod
    def _make_dense_signal(index, phase, motion_value, dx=0.0, dy=0.0, fps=4.0):
        return {
            "index": index,
            "time_sec": float(index) / fps,
            "phase": phase,
            "global_motion": motion_value,
            "center_motion": motion_value,
            "edge_motion": motion_value,
            "motion_dx": dx,
            "motion_dy": dy,
            "ev": 0.0,
            "median_luma": 118.0,
            "clipped_white_ratio": 0.0,
            "clipped_black_ratio": 0.0,
            "center_contrast": 20.0,
            "center_luma": 118.0,
            "rb_ratio": 1.0,
        }

    def test_iter_decoded_frames_drains_large_stderr_without_deadlock(self):
        width, height = 4, 2
        frame_a = np.full((height, width, 3), 11, dtype=np.uint8)
        frame_b = np.full((height, width, 3), 22, dtype=np.uint8)
        raw = frame_a.tobytes() + frame_b.tobytes()
        gate = threading.Event()

        class _DrainingStderr:
            def __init__(self, total_bytes, drained_event):
                self.remaining = int(total_bytes)
                self.drained_event = drained_event
                self.lock = threading.Lock()

            def read(self, size=-1):
                with self.lock:
                    if self.remaining <= 0:
                        self.drained_event.set()
                        return b""
                    limit = size if isinstance(size, int) and size > 0 else 8192
                    count = min(limit, self.remaining, 8192)
                    self.remaining -= count
                    if self.remaining <= 0:
                        self.drained_event.set()
                    return b"W" * count

            def close(self):
                pass

        class _GatedStdout:
            def __init__(self, data, gate_event):
                self._bio = io.BytesIO(data)
                self._gate = gate_event

            def read(self, size=-1):
                if not self._gate.wait(timeout=5.0):
                    raise RuntimeError("stderr 未被并发排空，发生管道死锁")
                return self._bio.read(size)

            def close(self):
                self._bio.close()

        class _DrainPipe:
            def __init__(self, stdout_stream, stderr_stream):
                self.stdout = stdout_stream
                self.stderr = stderr_stream
                self.returncode = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode

            def kill(self):
                self.returncode = -9

        fake = _DrainPipe(
            _GatedStdout(raw, gate), _DrainingStderr(512 * 1024, gate)
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "大stderr.mp4"
            source.write_bytes(b"")
            with mock.patch.object(motion.subprocess, "Popen", return_value=fake):
                frames = list(
                    motion.iter_decoded_frames(
                        source, width, height, 4.0, ffmpeg="ffmpeg-test"
                    )
                )
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[0], frame_a)
        np.testing.assert_array_equal(frames[1], frame_b)
        self.assertTrue(gate.is_set())

    def test_iter_decoded_frames_timeout_kills_process_and_raises(self):
        class _BlockingStdout:
            def __init__(self):
                self.unblocked = threading.Event()

            def read(self, size=-1):
                self.unblocked.wait(timeout=5.0)
                return b""

            def close(self):
                pass

        class _BlockingPipe:
            def __init__(self):
                self.stdout = _BlockingStdout()
                self.stderr = io.BytesIO(b"")
                self.returncode = None
                self.killed = False

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode if self.returncode is not None else -9

            def kill(self):
                self.killed = True
                self.returncode = -9
                self.stdout.unblocked.set()

        fake = _BlockingPipe()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "超时.mp4"
            source.write_bytes(b"")
            with mock.patch.object(motion.subprocess, "Popen", return_value=fake):
                with self.assertRaises(motion.MotionTimeoutError) as ctx:
                    list(
                        motion.iter_decoded_frames(
                            source,
                            4,
                            2,
                            4.0,
                            ffmpeg="ffmpeg-test",
                            timeout_sec=0.05,
                        )
                    )
        self.assertTrue(fake.killed)
        message = str(ctx.exception)
        self.assertIn(str(source), message)
        self.assertIn("0.05", message)
        self.assertIsInstance(ctx.exception, motion.MotionError)

        self.assertEqual(motion._resolve_file_timeout_sec(10.0, 120), 120.0)
        self.assertIsNone(motion._resolve_file_timeout_sec(10.0, 0))
        self.assertIsNone(motion._resolve_file_timeout_sec(10.0, -5))
        self.assertEqual(motion._resolve_file_timeout_sec(10.0, None), 90.0)
        self.assertEqual(motion._resolve_file_timeout_sec(30.0, None), 165.0)
        self.assertEqual(motion._resolve_file_timeout_sec(1000.0, None), 360.0)
        self.assertEqual(motion._resolve_file_timeout_sec(None, None), 180.0)

    def test_analyze_dir_retries_timeout_single_thread_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            (root / "a.mp4").write_bytes(b"a")
            (root / "b.mp4").write_bytes(b"b")
            calls = {}
            timeout_values = []
            lock = threading.Lock()

            def fake_analyze(path, **kwargs):
                name = Path(path).name
                with lock:
                    calls[name] = calls.get(name, 0) + 1
                    attempt = calls[name]
                    timeout_values.append(kwargs.get("file_timeout_sec"))
                if name == "a.mp4" and attempt == 1:
                    raise motion.MotionTimeoutError(path, 5.0)
                return {
                    "path": str(path),
                    "exposure_ev": 0.0,
                    "exposure_alert": None,
                    "is_log_or_hdr": False,
                    "needs_stabilize": False,
                    "occlusion_suspected": False,
                    "wb_drift_suspected": False,
                    "stability": "stable",
                    "stability_score": 90.0,
                    "jitter_score": 0.1,
                }

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                result = motion.analyze_dir(
                    root, workers=2, use_cache=False, file_timeout_sec=5.0
                )
        self.assertEqual(calls.get("a.mp4"), 2)
        self.assertEqual(calls.get("b.mp4"), 1)
        by_name = {Path(v["path"]).name: v for v in result["videos"]}
        self.assertNotIn("error", by_name["a.mp4"])
        self.assertFalse(by_name["a.mp4"].get("timed_out"))
        self.assertEqual(by_name["a.mp4"]["stability"], "stable")
        self.assertEqual(result["summary"]["timeout_retry_count"], 1)
        self.assertEqual(result["summary"]["timeout_failed_count"], 0)
        self.assertEqual(result["summary"]["error_count"], 0)
        self.assertEqual(result["file_timeout_sec"], 5.0)
        self.assertTrue(timeout_values)
        for value in timeout_values:
            self.assertEqual(value, 5.0)

    def test_analyze_dir_timeout_retry_failure_records_error_without_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "素材"
            root.mkdir()
            (root / "a.mp4").write_bytes(b"a")
            (root / "b.mp4").write_bytes(b"b")
            cache_dir = Path(tmp) / "cache"
            calls = {}
            lock = threading.Lock()

            def fake_analyze(path, **kwargs):
                name = Path(path).name
                with lock:
                    calls[name] = calls.get(name, 0) + 1
                if name == "a.mp4":
                    raise motion.MotionTimeoutError(path, 5.0)
                return {
                    "path": str(path),
                    "exposure_ev": 0.0,
                    "exposure_alert": None,
                    "is_log_or_hdr": False,
                    "needs_stabilize": False,
                    "occlusion_suspected": False,
                    "wb_drift_suspected": False,
                    "stability": "stable",
                    "stability_score": 90.0,
                    "jitter_score": 0.1,
                }

            with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze):
                result = motion.analyze_dir(
                    root, workers=2, cache_dir=cache_dir, file_timeout_sec=5.0
                )
            cache_files = list(cache_dir.glob("motion_*.json"))
        self.assertEqual(calls.get("a.mp4"), 2)
        self.assertEqual(calls.get("b.mp4"), 1)
        by_name = {Path(v["path"]).name: v for v in result["videos"]}
        failed = by_name["a.mp4"]
        self.assertTrue(failed.get("timed_out"))
        self.assertIn("MotionTimeoutError", failed.get("error", ""))
        self.assertIsNone(failed.get("stability"))
        self.assertEqual(by_name["b.mp4"]["stability"], "stable")
        self.assertEqual(result["summary"]["timeout_retry_count"], 1)
        self.assertEqual(result["summary"]["timeout_failed_count"], 1)
        self.assertEqual(result["summary"]["error_count"], 1)
        self.assertEqual(len(cache_files), 1)
        self.assertEqual(result["file_timeout_sec"], 5.0)

    def test_default_workers_and_cli_file_timeout_passthrough(self):
        self.assertEqual(motion.DEFAULT_WORKERS, 2)
        fake_result = {
            "path": "样片/中文.mp4",
            "duration": 2.0,
            "exposure_ev": 0.0,
            "exposure_alert": None,
            "virtual_segments": [],
            "highlight_segments": [],
            "stability": "stable",
            "needs_stabilize": False,
        }
        captured_scan = {}

        def fake_analyze_video(video, **kwargs):
            captured_scan["video"] = video
            captured_scan.update(kwargs)
            return fake_result

        with mock.patch.object(motion, "analyze_video", side_effect=fake_analyze_video):
            with contextlib.redirect_stdout(io.StringIO()):
                code = motion.main(["scan", "样片/中文.mp4", "--file-timeout-sec", "120"])
        self.assertEqual(code, 0)
        self.assertEqual(captured_scan["file_timeout_sec"], 120.0)

        captured_dir = {}

        def fake_analyze_dir(directory, **kwargs):
            captured_dir["directory"] = directory
            captured_dir.update(kwargs)
            return {"directory": "样片", "video_count": 0, "summary": {}, "videos": []}

        with mock.patch.object(motion, "analyze_dir", side_effect=fake_analyze_dir):
            with contextlib.redirect_stdout(io.StringIO()):
                dir_code = motion.main(["scan-dir", "样片", "--file-timeout-sec", "0"])
        self.assertEqual(dir_code, 0)
        self.assertEqual(captured_dir["file_timeout_sec"], 0.0)
        self.assertEqual(captured_dir["workers"], 2)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit):
                motion.main(["scan", "--help"])
        self.assertIn("--file-timeout-sec", output.getvalue())

    def test_smooth_unidirectional_fast_pan_not_false_positive(self):
        # 平滑单向揭示摇镜：缓起/缓停 + 与速度成正比的近景视差残差
        speeds = [1.5, 2.2, 3.0, 3.8, 4.4, 4.8, 4.9, 4.7, 4.2, 3.5, 2.8, 2.1]
        smooth_signals = [
            self._make_dense_signal(i, "fast_pan", speed, dx=4.0)
            for i, speed in enumerate(speeds)
        ]
        smooth = motion.summarize_dense(smooth_signals, 4.0, duration=3.0)
        self.assertEqual(len(smooth["virtual_segments"]), 1)
        seg = smooth["virtual_segments"][0]
        self.assertEqual(seg["phase_type"], "fast_pan")
        self.assertGreaterEqual(seg["direction_consistency"], 0.85)
        self.assertLessEqual(seg["direction_reversals"], 1)
        self.assertGreater(seg["jitter_score"], 0.5)
        self.assertGreaterEqual(seg["stability_score"], 70.0)
        raw_score = motion._motion_stability_score(
            seg["motion_magnitude"],
            direction_consistency=seg["direction_consistency"],
            jitter_score=seg["jitter_score"],
            oscillating=False,
        )
        self.assertLess(raw_score, seg["stability_score"])

        meta = {
            "path": "摇镜.mp4",
            "width": 3840,
            "height": 2160,
            "rotation": 0,
            "duration": 3.0,
            "color_transfer": "bt709",
            "is_log_or_hdr": False,
        }
        sparse_ok = {
            "stability": "moderate_shake",
            "stability_score": 62.0,
            "needs_stabilize": True,
            "stability_reason": "moderate_high_frequency_shake",
            "jitter_score": 1.1,
            "trajectory_end": [42.0, 3.0],
        }
        combined = motion._combine_results(meta, smooth, sparse_ok, 4.0, 12.0)
        self.assertEqual(combined["stability"], "stable")
        self.assertFalse(combined["needs_stabilize"])
        self.assertEqual(combined["stability_reason"], "smooth_unidirectional_pan")
        self.assertGreaterEqual(combined["stability_score"], 75.0)

        # 底线：高抖动（>=1.8）、原地抖动（累计位移不足）、oscillating 稠密段均不放行
        high_jitter = dict(sparse_ok, jitter_score=1.9)
        self.assertEqual(
            motion._combine_results(meta, smooth, high_jitter, 4.0, 12.0)["stability"],
            "moderate_shake",
        )
        in_place = dict(sparse_ok, trajectory_end=[2.0, 1.0])
        self.assertEqual(
            motion._combine_results(meta, smooth, in_place, 4.0, 12.0)["stability"],
            "moderate_shake",
        )
        severe = dict(
            sparse_ok,
            stability="severe_blur_or_shake",
            needs_stabilize=False,
            stability_reason="severe_high_frequency_shake",
        )
        self.assertEqual(
            motion._combine_results(meta, smooth, severe, 4.0, 12.0)["stability"],
            "severe_blur_or_shake",
        )

        osc_signals = [
            self._make_dense_signal(
                i, "fast_pan", 3.2, dx=4.0 if i % 2 == 0 else -4.0
            )
            for i in range(12)
        ]
        osc_dense = motion.summarize_dense(osc_signals, 4.0, duration=3.0)
        osc_seg = osc_dense["virtual_segments"][0]
        self.assertEqual(osc_seg["phase_type"], "oscillating")
        self.assertLess(osc_seg["stability_score"], 25.0)
        osc_combined = motion._combine_results(meta, osc_dense, sparse_ok, 4.0, 12.0)
        self.assertEqual(osc_combined["stability"], "moderate_shake")
        self.assertTrue(osc_combined["needs_stabilize"])

        static_dense = motion.summarize_dense(
            [self._make_dense_signal(i, "static", 0.1) for i in range(12)],
            4.0,
            duration=3.0,
        )
        static_combined = motion._combine_results(meta, static_dense, sparse_ok, 4.0, 12.0)
        self.assertEqual(static_combined["stability"], "moderate_shake")
        self.assertTrue(static_combined["needs_stabilize"])

        # 真实原地高频手抖仍严格检出
        base = _textured_frame()
        shake_frames = [
            _shift_frame(
                base,
                1.5 * np.sin(2 * np.pi * 4.0 * i / 12.0),
                0.75 * np.cos(2 * np.pi * 4.0 * i / 12.0),
            )
            for i in range(36)
        ]
        shake = motion.analyze_sparse_frames(shake_frames, fps=12.0)
        self.assertEqual(shake["stability"], "moderate_shake")
        self.assertTrue(shake["needs_stabilize"])


if __name__ == "__main__":
    unittest.main()
