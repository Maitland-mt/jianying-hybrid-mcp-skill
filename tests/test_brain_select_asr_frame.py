#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/brain 中 select / asr / frame 三个模块的离线单元测试。

覆盖：
1. select.py：黑帧/过曝/欠曝/正常纹理/模糊跳过/亮度波动评分、中文路径批量体检只打标不删片；
2. asr.py：口水词清洗、长段标点切分、缓存命中与各类失效条件、注入模型加载器转写与二次缓存命中；
3. frame.py：旋转显示尺寸、9:16 裁切缩放、索引兼容、主体选择与多人并集、眼位头框混合、
   同场景中位数统一缩放、容差内不动、显式遮挡/字幕带避让、头顶下巴边界告警、离线批量分析。

完全离线：不调用真实 ffmpeg/ffprobe/faster-whisper，不依赖真实视频或下载模型。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import asr, frame, select  # noqa: E402


def _texture_frame(level: int = 128, seed: int = 7, shape=(180, 320)) -> np.ndarray:
    """生成带高频纹理的灰度帧，用于通过清晰度判定。"""
    rng = np.random.default_rng(seed)
    pattern = rng.integers(-35, 36, size=shape)
    return np.clip(level + pattern, 0, 255).astype(np.uint8)


def _png_bytes(gray_array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray_array).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- select.py


class SelectBrainTests(unittest.TestCase):
    def test_black_frame_unusable(self):
        black = np.zeros((180, 320), dtype=np.uint8)
        metrics = select.measure_frames([black, black])
        self.assertEqual(len(metrics), 2)
        self.assertEqual(metrics[0]["luma_mean"], 0.0)
        self.assertTrue(metrics[0]["black"])
        self.assertLessEqual(metrics[0]["exposure_score"], 0.01)

        result = select.score_metrics(metrics)
        self.assertEqual(result["verdict"], "unusable")
        self.assertIn("black", result["flags"])
        self.assertIn("exposure", result["flags"])
        self.assertIn("underexposed", result["flags"])
        self.assertEqual(result["black_ratio"], 1.0)

    def test_overexposed_frame_unusable(self):
        white = np.full((180, 320), 255, dtype=np.uint8)
        metrics = select.measure_frames([white])
        self.assertFalse(metrics[0]["black"])
        self.assertAlmostEqual(metrics[0]["overexposed_ratio"], 1.0)
        self.assertGreater(metrics[0]["luma_mean"], 250.0)

        result = select.score_metrics(metrics)
        self.assertEqual(result["verdict"], "unusable")
        self.assertIn("exposure", result["flags"])
        self.assertIn("overexposed", result["flags"])
        self.assertNotIn("underexposed", result["flags"])
        self.assertNotIn("black", result["flags"])

    def test_underexposed_frame_unusable(self):
        dark = np.zeros((180, 320), dtype=np.uint8)
        rng = np.random.default_rng(3)
        # 约 25% 区域保留中等亮度纹理，其余 75% 全黑：平均亮度高于全黑阈值但欠曝严重
        dark[:45, :] = rng.integers(60, 220, size=(45, 320), dtype=np.uint8)
        metrics = select.measure_frames([dark])
        self.assertFalse(metrics[0]["black"])
        self.assertGreater(metrics[0]["exposure_bad_ratio"], 0.5)
        self.assertLessEqual(metrics[0]["exposure_score"], 0.01)
        self.assertLess(metrics[0]["overexposed_ratio"], 0.01)

        result = select.score_metrics(metrics)
        self.assertEqual(result["verdict"], "unusable")
        self.assertIn("exposure", result["flags"])
        self.assertIn("underexposed", result["flags"])
        self.assertNotIn("overexposed", result["flags"])

    def test_normal_textured_frame_ok(self):
        tex = _texture_frame(seed=42)
        metrics = select.measure_frames([tex, tex, tex], timestamps=[0.5, 1.0, 1.5])
        for item in metrics:
            self.assertFalse(item["black"])
            self.assertEqual(item["exposure_score"], 1.0)
            self.assertGreater(item["lap_var"], 300.0)
            self.assertEqual(item["width"], 320)
            self.assertEqual(item["height"], 180)
        self.assertEqual(metrics[0]["timestamp"], 0.5)
        self.assertEqual(metrics[2]["timestamp"], 1.5)

        result = select.score_metrics(metrics)
        self.assertEqual(result["verdict"], "ok")
        self.assertEqual(result["flags"], [])
        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["frame_count"], 3)

    def test_blurry_frame_unusable_except_action_sports(self):
        # 水平平滑渐变：亮度适中、无过曝欠曝，但拉普拉斯方差极低
        grad = np.tile(np.linspace(100.0, 156.0, 200), (120, 1)).astype(np.uint8)
        metrics = select.measure_frames([grad, grad])
        self.assertLess(metrics[0]["lap_var"], 300.0)
        self.assertGreater(metrics[0]["exposure_score"], 0.99)

        normal = select.score_metrics(metrics)
        self.assertEqual(normal["verdict"], "unusable")
        self.assertIn("blur", normal["flags"])
        self.assertFalse(normal["blur_skipped"])

        for trait in ("is_action", "sports"):
            skipped = select.score_metrics(metrics, trait=trait)
            self.assertEqual(skipped["verdict"], "ok", msg=trait)
            self.assertTrue(skipped["blur_skipped"], msg=trait)
            self.assertNotIn("blur", skipped["flags"], msg=trait)
            self.assertTrue(any("跳过模糊判定" in r for r in skipped["reasons"]), msg=trait)
            self.assertEqual(skipped["score"], 100.0, msg=trait)

    def test_brightness_fluctuation_lowers_score(self):
        stable_metrics = select.measure_frames(
            [_texture_frame(125, seed=5), _texture_frame(125, seed=5), _texture_frame(125, seed=5)]
        )
        unstable_metrics = select.measure_frames(
            [_texture_frame(100, seed=5), _texture_frame(150, seed=5), _texture_frame(100, seed=5)]
        )
        stable = select.score_metrics(stable_metrics)
        unstable = select.score_metrics(unstable_metrics)

        self.assertEqual(stable["verdict"], "ok")
        self.assertNotIn("unstable", stable["flags"])
        self.assertEqual(stable["stability_score"], 1.0)

        self.assertEqual(unstable["verdict"], "ok")
        self.assertIn("unstable", unstable["flags"])
        self.assertLess(unstable["stability_score"], 1.0)
        self.assertGreater(unstable["luma_diff_max"], 0.25)
        self.assertLess(unstable["score"], stable["score"])
        self.assertEqual(unstable["score"], 80.0)

    def test_analyze_batch_chinese_path_marks_without_deleting(self):
        payload = b"fake-media-payload-keep-me"
        with tempfile.TemporaryDirectory(prefix="capcut_select_") as tmp:
            folder = Path(tmp) / "中文素材目录"
            folder.mkdir(parents=True)
            video = folder / "测试片段_01.mp4"
            video.write_bytes(payload)
            png = _png_bytes(_texture_frame(seed=11))
            fake_meta = {"duration": 10.0, "width": 1920, "height": 1080, "has_audio": True}

            with mock.patch.object(select, "_probe_basic", return_value=fake_meta), mock.patch.object(
                select.media, "extract_frame_png", return_value=png
            ) as extract_mock:
                records = select.analyze_batch(str(folder), samples=3)

            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(Path(record["path"]), video)
            self.assertEqual(record["verdict"], "ok")
            self.assertEqual(record["samples"], 3)
            self.assertEqual(len(record["sample_timestamps"]), 3)
            self.assertEqual(extract_mock.call_count, 3)
            self.assertTrue(all(call.args[0] == video for call in extract_mock.call_args_list))

            # 只打标不删片：原文件仍存在且内容未被改动
            self.assertTrue(video.exists())
            self.assertEqual(video.read_bytes(), payload)


# ---------------------------------------------------------------- asr.py


class AsrBrainTests(unittest.TestCase):
    def test_clean_filler_words(self):
        self.assertEqual(asr.clean_filler_words("呃，嗯，啊，那个，就是说，大家好"), "大家好")
        self.assertEqual(asr.clean_filler_words("嗯，那个，我们开始吧"), "我们开始吧")
        self.assertEqual(asr.clean_filler_words("就是说，今天天气不错"), "今天天气不错")
        # 保留正常实词，避免误伤
        self.assertEqual(asr.clean_filler_words("那个人好啊"), "那个人好啊")
        self.assertEqual(asr.clean_filler_words("这个名额很紧张"), "这个名额很紧张")
        self.assertEqual(asr.clean_filler_words(""), "")

    def test_split_long_by_punctuation(self):
        text = "大家好，今天我们来聊一聊剪辑，然后再讲一下调色，最后总结一下经验。"
        segments = asr._split_long(0.0, 11.0, text, max_dur=6.0)

        self.assertGreater(len(segments), 1)
        self.assertEqual(segments[0]["start"], 0.0)
        self.assertEqual(segments[-1]["end"], 11.0)
        for prev, curr in zip(segments, segments[1:]):
            self.assertAlmostEqual(prev["end"], curr["start"], places=3)
        for seg in segments:
            self.assertGreater(seg["end"], seg["start"])
            self.assertTrue(seg["text"])
            self.assertLessEqual(round(seg["end"] - seg["start"], 3), 6.0)
        self.assertEqual("".join(seg["text"] for seg in segments), text)
        # 优先在标点处切分
        self.assertTrue(segments[0]["text"].endswith("，"))

        short = asr._split_long(1.0, 2.0, "短句", max_dur=6.0)
        self.assertEqual(short, [{"start": 1.0, "end": 2.0, "text": "短句"}])

    def _prepare_cache_case(self, root: Path):
        src = root / "语音样本.wav"
        src.write_bytes(b"fake-audio-payload")
        cache_file = root / "缓存" / "asr_case.json"
        params = {
            "model": "base",
            "language": "zh",
            "simplified": False,
            "clean_fillers": True,
            "start": None,
            "end": None,
        }
        asr.write_cache(
            cache_file,
            src,
            [{"start": 0.0, "end": 1.5, "text": "你好世界"}],
            **params,
        )
        return src, cache_file, params

    def test_cache_hit_and_parameter_invalidation(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_cache_") as tmp:
            src, cache_file, params = self._prepare_cache_case(Path(tmp))
            segments = asr.read_cache(cache_file, src, **params)
            self.assertIsNotNone(segments)
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0]["text"], "你好世界")
            self.assertEqual(segments[0]["raw_text"], "你好世界")

            invalidations = (
                ("model", "small"),
                ("language", "en"),
                ("simplified", True),
                ("clean_fillers", False),
            )
            for key, value in invalidations:
                overridden = dict(params)
                overridden[key] = value
                self.assertIsNone(
                    asr.read_cache(cache_file, src, **overridden),
                    msg=f"{key} 变化后缓存应失效",
                )

    def test_cache_range_invalidation(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_range_") as tmp:
            root = Path(tmp)
            src = root / "音频.wav"
            src.write_bytes(b"fake-audio-payload")
            cache_file = root / "cache.json"
            common = {
                "model": "base",
                "language": "zh",
                "simplified": False,
                "clean_fillers": True,
            }
            asr.write_cache(
                cache_file,
                src,
                [{"start": 1.0, "end": 2.0, "text": "区间片段"}],
                start=0.5,
                end=5.0,
                **common,
            )
            self.assertIsNotNone(
                asr.read_cache(cache_file, src, start=0.5, end=5.0, **common)
            )
            # start / end 任一变化即失效（片段时间仍在新区间内，确保是区间字段本身触发失效）
            self.assertIsNone(
                asr.read_cache(cache_file, src, start=1.0, end=5.0, **common)
            )
            self.assertIsNone(
                asr.read_cache(cache_file, src, start=0.5, end=4.0, **common)
            )

    def test_cache_invalidates_on_mtime_and_size(self):
        # mtime 变化
        with tempfile.TemporaryDirectory(prefix="capcut_asr_mtime_") as tmp:
            src, cache_file, params = self._prepare_cache_case(Path(tmp))
            stat = src.stat()
            os.utime(src, (stat.st_atime, stat.st_mtime + 10.0))
            self.assertIsNone(asr.read_cache(cache_file, src, **params))

        # size 变化（仅改缓存记录的 source_size，保持 mtime 不变，独立验证 size 校验）
        with tempfile.TemporaryDirectory(prefix="capcut_asr_size_") as tmp:
            src, cache_file, params = self._prepare_cache_case(Path(tmp))
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            data["source_size"] = int(data["source_size"]) + 123
            cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            self.assertIsNone(asr.read_cache(cache_file, src, **params))

    def test_transcribe_inference_then_cache_hit_with_chinese_path(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_") as tmp:
            root = Path(tmp)
            source = root / "素材目录" / "语音样本.mp4"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-video-audio")
            cache_dir = root / "缓存目录"

            loader_calls = {"count": 0}

            def fake_loader(model_name, *, device="cpu", compute_type="int8"):
                loader_calls["count"] += 1
                self.assertEqual(model_name, "base")
                self.assertEqual(device, "cpu")
                self.assertEqual(compute_type, "int8")

                class FakeModel:
                    def transcribe(self, audio, **kwargs):
                        return (
                            [
                                {"start": 0.0, "end": 1.2, "text": "嗯，大家好"},
                                {"start": 1.2, "end": 2.4, "text": "今天测试剪辑"},
                            ],
                            {"language": "zh"},
                        )

                return FakeModel()

            fake_audio = np.ones(asr.DEFAULT_SR, dtype=np.float32)
            with mock.patch.object(asr, "decode_pcm", return_value=fake_audio) as decode_mock:
                first = asr.transcribe(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    cache_dir=cache_dir,
                    model_loader=fake_loader,
                )
                self.assertFalse(first["cached"])
                self.assertEqual([seg["text"] for seg in first["segments"]], ["大家好", "今天测试剪辑"])
                self.assertEqual(first["segments"][0]["raw_text"], "嗯，大家好")
                self.assertEqual(loader_calls["count"], 1)
                self.assertEqual(decode_mock.call_count, 1)

                cache_files = list(cache_dir.glob("asr_base_*.json"))
                self.assertEqual(len(cache_files), 1)
                cached_segments = asr.read_cache(
                    cache_files[0],
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                )
                self.assertIsNotNone(cached_segments)
                self.assertEqual(
                    [(s["start"], s["end"], s["text"]) for s in cached_segments],
                    [(0.0, 1.2, "大家好"), (1.2, 2.4, "今天测试剪辑")],
                )

                def failing_loader(*args, **kwargs):
                    raise AssertionError("缓存命中时不应重复加载模型")

                second = asr.transcribe(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    cache_dir=cache_dir,
                    model_loader=failing_loader,
                )
                self.assertTrue(second["cached"])
                self.assertEqual([seg["text"] for seg in second["segments"]], ["大家好", "今天测试剪辑"])
                self.assertEqual(second["segments"], first["segments"])
                self.assertEqual(loader_calls["count"], 1)
                self.assertEqual(decode_mock.call_count, 1)

    def test_transcribe_default_word_timestamps_off(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_noword_") as tmp:
            root = Path(tmp)
            source = root / "默认素材" / "语音样本.mp4"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")
            cache_dir = root / "缓存目录"

            captured_kwargs = []

            class FakeModel:
                def transcribe(self, audio, **kwargs):
                    captured_kwargs.append(dict(kwargs))
                    return (
                        [
                            {
                                "start": 0.0,
                                "end": 1.0,
                                "text": "默认转写",
                                "words": [{"word": "默认", "start": 0.0, "end": 1.0}],
                            }
                        ],
                        {"language": "zh"},
                    )

            def fake_loader(model_name, *, device="cpu", compute_type="int8"):
                return FakeModel()

            def failing_loader(*args, **kwargs):
                raise AssertionError("缓存命中时不应重复加载模型")

            fake_audio = np.ones(asr.DEFAULT_SR, dtype=np.float32)
            with mock.patch.object(asr, "decode_pcm", return_value=fake_audio):
                first = asr.transcribe(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    cache_dir=cache_dir,
                    model_loader=fake_loader,
                )
                self.assertFalse(first["cached"])
                self.assertNotIn("word_timestamps", first)
                self.assertEqual(len(captured_kwargs), 1)
                self.assertNotIn("word_timestamps", captured_kwargs[0])
                for seg in first["segments"]:
                    self.assertNotIn("words", seg)

                second = asr.transcribe(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    cache_dir=cache_dir,
                    model_loader=failing_loader,
                )
                self.assertTrue(second["cached"])
                self.assertEqual([seg["text"] for seg in second["segments"]], ["默认转写"])
                self.assertNotIn("word_timestamps", second)
                for seg in second["segments"]:
                    self.assertNotIn("words", seg)

    def test_transcribe_word_timestamps_true_exports_and_isolated_cache(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_wordts_") as tmp:
            root = Path(tmp)
            source = root / "词级素材" / "语音样本.mp4"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")
            cache_dir = root / "缓存目录"

            word_kwargs = []
            default_kwargs = []

            class WordModel:
                def transcribe(self, audio, **kwargs):
                    word_kwargs.append(dict(kwargs))
                    seg0 = SimpleNamespace(
                        start=0.0,
                        end=12.0,
                        text="你好，世界，再见",
                        words=[
                            SimpleNamespace(word="你好", start=0.5, end=1.5),
                            SimpleNamespace(word="世界", start=6.5, end=7.5),
                            SimpleNamespace(word="再见", start=11.0, end=12.0),
                        ],
                    )
                    seg1 = {
                        "start": 12.0,
                        "end": 14.0,
                        "text": "测试词级",
                        "words": [
                            {"word": "测试", "start": 12.0, "end": 12.8},
                            {"word": "词级", "start": 13.0, "end": 15.5},
                            {"word": "越界", "start": 15.0, "end": 15.8},
                        ],
                    }
                    return ([seg0, seg1], {"language": "zh"})

            class DefaultModel:
                def transcribe(self, audio, **kwargs):
                    default_kwargs.append(dict(kwargs))
                    return ([{"start": 0.0, "end": 1.0, "text": "默认片段"}], {"language": "zh"})

            def word_loader(model_name, *, device="cpu", compute_type="int8"):
                return WordModel()

            def default_loader(model_name, *, device="cpu", compute_type="int8"):
                return DefaultModel()

            def failing_loader(*args, **kwargs):
                raise AssertionError("缓存命中时不应重复加载模型")

            fake_audio = np.ones(asr.DEFAULT_SR, dtype=np.float32)
            common = {
                "model": "base",
                "language": "zh",
                "simplified": False,
                "clean_fillers": True,
                "cache_dir": cache_dir,
            }
            with mock.patch.object(asr, "decode_pcm", return_value=fake_audio):
                first = asr.transcribe(
                    source,
                    start=10.0,
                    end=25.0,
                    word_timestamps=True,
                    model_loader=word_loader,
                    **common,
                )

                self.assertFalse(first["cached"])
                self.assertTrue(first["word_timestamps"])
                self.assertEqual(len(word_kwargs), 1)
                self.assertTrue(word_kwargs[0].get("word_timestamps") is True)

                segments = first["segments"]
                self.assertEqual(
                    [seg["text"] for seg in segments],
                    ["你好，", "世界，", "再见", "测试词级"],
                )
                # 长段 _split_long 按词中点归属：各分片仅保留中点落在自身区间内的词
                self.assertEqual(
                    segments[0]["words"],
                    [{"word": "你好", "start_sec": 10.5, "end_sec": 11.5}],
                )
                self.assertEqual(
                    segments[1]["words"],
                    [{"word": "世界", "start_sec": 16.5, "end_sec": 17.5}],
                )
                self.assertEqual(
                    segments[2]["words"],
                    [{"word": "再见", "start_sec": 21.0, "end_sec": 22.0}],
                )
                # end 截断（词级 25.5 -> 25.0）与越界词（start 25.0 >= end）跳过
                self.assertEqual(
                    segments[3]["words"],
                    [
                        {"word": "测试", "start_sec": 22.0, "end_sec": 22.8},
                        {"word": "词级", "start_sec": 23.0, "end_sec": 25.0},
                    ],
                )

                # 二次调用命中词级缓存
                second = asr.transcribe(
                    source,
                    start=10.0,
                    end=25.0,
                    word_timestamps=True,
                    model_loader=failing_loader,
                    **common,
                )
                self.assertTrue(second["cached"])
                self.assertEqual(second["segments"], first["segments"])

                # 默认模式独立写默认缓存，两条缓存路径互相隔离
                default_first = asr.transcribe(
                    source,
                    start=10.0,
                    end=25.0,
                    word_timestamps=False,
                    model_loader=default_loader,
                    **common,
                )
                self.assertFalse(default_first["cached"])
                self.assertNotIn("word_timestamps", default_first)
                self.assertEqual(len(default_kwargs), 1)
                self.assertNotIn("word_timestamps", default_kwargs[0])

                cache_files = sorted(cache_dir.glob("asr_base_*.json"))
                self.assertEqual(len(cache_files), 2)
                word_cache = asr.cache_path_for(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    start=10.0,
                    end=25.0,
                    cache_dir=cache_dir,
                    word_timestamps=True,
                )
                default_cache = asr.cache_path_for(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    start=10.0,
                    end=25.0,
                    cache_dir=cache_dir,
                    word_timestamps=False,
                )
                self.assertNotEqual(word_cache, default_cache)
                self.assertIn(word_cache, cache_files)
                self.assertIn(default_cache, cache_files)

                self.assertIsNotNone(
                    asr.read_cache(
                        word_cache,
                        source,
                        model="base",
                        language="zh",
                        simplified=False,
                        clean_fillers=True,
                        start=10.0,
                        end=25.0,
                        word_timestamps=True,
                    )
                )
                self.assertIsNone(
                    asr.read_cache(
                        word_cache,
                        source,
                        model="base",
                        language="zh",
                        simplified=False,
                        clean_fillers=True,
                        start=10.0,
                        end=25.0,
                        word_timestamps=False,
                    )
                )
                self.assertIsNone(
                    asr.read_cache(
                        default_cache,
                        source,
                        model="base",
                        language="zh",
                        simplified=False,
                        clean_fillers=True,
                        start=10.0,
                        end=25.0,
                        word_timestamps=True,
                    )
                )

    def test_transcribe_word_timestamps_empty_or_missing_words(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_emptywords_") as tmp:
            root = Path(tmp)
            source = root / "空词素材" / "语音样本.mp4"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")
            cache_dir = root / "缓存目录"

            class FakeModel:
                def transcribe(self, audio, **kwargs):
                    return (
                        [
                            {"start": 0.0, "end": 1.0, "text": "空词列表", "words": []},
                            {"start": 1.0, "end": 2.0, "text": "缺词键"},
                            SimpleNamespace(start=2.0, end=3.0, text="无词属性"),
                        ],
                        {"language": "zh"},
                    )

            def fake_loader(model_name, *, device="cpu", compute_type="int8"):
                return FakeModel()

            fake_audio = np.ones(asr.DEFAULT_SR, dtype=np.float32)
            with mock.patch.object(asr, "decode_pcm", return_value=fake_audio):
                result = asr.transcribe(
                    source,
                    model="base",
                    language="zh",
                    simplified=False,
                    clean_fillers=True,
                    cache_dir=cache_dir,
                    model_loader=fake_loader,
                    word_timestamps=True,
                )
            self.assertTrue(result["word_timestamps"])
            self.assertEqual(
                [seg["text"] for seg in result["segments"]],
                ["空词列表", "缺词键", "无词属性"],
            )
            for seg in result["segments"]:
                self.assertEqual(seg["words"], [])

    def test_transcribe_word_timestamps_empty_audio_raises(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_noaudio_") as tmp:
            root = Path(tmp)
            source = root / "静音素材" / "语音样本.mp4"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")

            def failing_loader(*args, **kwargs):
                raise AssertionError("空音频时不应加载模型")

            with mock.patch.object(
                asr, "decode_pcm", return_value=np.zeros((0,), dtype=np.float32)
            ):
                with self.assertRaises(asr._common.BrainError):
                    asr.transcribe(
                        source,
                        model="base",
                        language="zh",
                        simplified=False,
                        clean_fillers=True,
                        cache_dir=root / "缓存目录",
                        model_loader=failing_loader,
                        word_timestamps=True,
                    )

    def test_cli_main_word_timestamps_json_chinese_path(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_cli_") as tmp:
            root = Path(tmp)
            source = root / "中文素材" / "口播样本.wav"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")
            cache_dir = root / "缓存目录"

            captured_kwargs = []

            class FakeModel:
                def transcribe(self, audio, **kwargs):
                    captured_kwargs.append(dict(kwargs))
                    return (
                        [
                            {
                                "start": 0.0,
                                "end": 1.5,
                                "text": "开始剪辑",
                                "words": [
                                    {"word": "开始", "start": 0.0, "end": 0.6},
                                    {"word": "剪辑", "start": 0.6, "end": 1.5},
                                ],
                            }
                        ],
                        {"language": "zh"},
                    )

            def fake_default_loader(model_name, *, device="cpu", compute_type="int8"):
                return FakeModel()

            fake_audio = np.ones(asr.DEFAULT_SR // 2, dtype=np.float32)
            argv = [
                "--word-timestamps",
                "--json",
                "--cache-dir",
                str(cache_dir),
                str(source),
            ]
            with mock.patch.object(asr, "decode_pcm", return_value=fake_audio), mock.patch.object(
                asr, "_default_model_loader", fake_default_loader
            ), contextlib.redirect_stdout(io.StringIO()) as buf:
                exit_code = asr.main(argv)

            self.assertEqual(exit_code, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload.get("word_timestamps"))
            self.assertEqual(len(captured_kwargs), 1)
            self.assertTrue(captured_kwargs[0].get("word_timestamps") is True)
            words = [w for seg in payload["segments"] for w in seg["words"]]
            self.assertEqual([w["word"] for w in words], ["开始", "剪辑"])
            self.assertEqual(words[0]["start_sec"], 0.0)
            self.assertEqual(words[0]["end_sec"], 0.6)
            self.assertEqual(words[1]["start_sec"], 0.6)
            self.assertEqual(words[1]["end_sec"], 1.5)

    def _run_cli(self, argv, fake_audio=None):
        class FakeModel:
            def transcribe(self, audio, **kwargs):
                return (
                    [
                        {"start": 0.0, "end": 1.25, "text": "嗯，大家好"},
                        {"start": 1.25, "end": 2.5, "text": "今天测试剪辑"},
                    ],
                    {"language": "zh"},
                )

        def fake_default_loader(model_name, *, device="cpu", compute_type="int8"):
            return FakeModel()

        audio = fake_audio if fake_audio is not None else np.ones(
            asr.DEFAULT_SR // 2, dtype=np.float32
        )
        with mock.patch.object(asr, "decode_pcm", return_value=audio), mock.patch.object(
            asr, "_default_model_loader", fake_default_loader
        ), contextlib.redirect_stdout(io.StringIO()) as buf:
            exit_code = asr.main(argv)
        return exit_code, buf.getvalue()

    def test_cli_main_out_writes_utf8_no_bom_json_nested_chinese_dir(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_out_") as tmp:
            root = Path(tmp)
            source = root / "中文素材" / "口播样本.wav"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")
            cache_dir = root / "缓存目录"
            out_path = root / "输出目录" / "嵌套子目录" / "转写结果.json"
            self.assertFalse(out_path.parent.exists())

            exit_code, stdout = self._run_cli(
                ["--cache-dir", str(cache_dir), "--out", str(out_path), str(source)]
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(stdout, "")
            self.assertTrue(out_path.is_file())
            raw = out_path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r\n", raw)
            text = raw.decode("utf-8")
            self.assertIn("大家好", text)
            payload = json.loads(text)
            self.assertEqual(
                [seg["text"] for seg in payload["segments"]],
                ["大家好", "今天测试剪辑"],
            )
            self.assertEqual(payload["model"], "base")

    def test_cli_main_without_out_keeps_stdout_modes(self):
        with tempfile.TemporaryDirectory(prefix="capcut_asr_stdout_") as tmp:
            root = Path(tmp)
            source = root / "中文素材" / "口播样本.wav"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake-audio")
            base_args = ["--cache-dir", str(root / "缓存目录"), str(source)]

            code_json, out_json = self._run_cli(base_args + ["--json"])
            self.assertEqual(code_json, 0)
            payload = json.loads(out_json)
            self.assertEqual(
                [seg["text"] for seg in payload["segments"]],
                ["大家好", "今天测试剪辑"],
            )

            code_plain, out_plain = self._run_cli(base_args + ["--plain"])
            self.assertEqual(code_plain, 0)
            self.assertEqual(out_plain.splitlines(), ["大家好", "今天测试剪辑"])

            code_default, out_default = self._run_cli(base_args)
            self.assertEqual(code_default, 0)
            self.assertEqual(
                out_default.splitlines(),
                [
                    "[00:00:00.000 --> 00:00:01.250] 大家好",
                    "[00:00:01.250 --> 00:00:02.500] 今天测试剪辑",
                ],
            )


# ---------------------------------------------------------------- frame.py


class FrameBrainTests(unittest.TestCase):
    def test_display_size_rotation_90_270_swaps_dimensions(self):
        for rotation in (90, 270):
            item = {"width": 1920, "height": 1080, "rotation": rotation}
            info = frame.display_size(item, (1080, 1920))
            self.assertEqual((info["width"], info["height"]), (1080, 1920), msg=rotation)
            self.assertEqual(
                (info["display_width"], info["display_height"]), (1080, 1920), msg=rotation
            )
            self.assertEqual(info["rotation"], rotation)
            self.assertEqual(info["orientation"], "portrait")
            self.assertAlmostEqual(info["base_scale"], 1.0, places=6)
            self.assertAlmostEqual(info["crop_x"], 0.0, places=6)
            self.assertAlmostEqual(info["crop_y"], 0.0, places=6)
            self.assertFalse(info["landscape_to_portrait"])

    def test_display_size_landscape_into_portrait_scale_and_crop(self):
        info = frame.display_size({"width": 1920, "height": 1080}, (1080, 1920))
        expected_base = 1920.0 / 1080.0
        self.assertTrue(info["landscape_to_portrait"])
        self.assertAlmostEqual(info["base_scale"], expected_base, places=6)
        self.assertAlmostEqual(info["scaled_height"], 1920.0, places=4)
        self.assertAlmostEqual(info["scaled_width"], 1920.0 * expected_base, places=3)
        self.assertAlmostEqual(
            info["crop_x"], (1920.0 * expected_base - 1080.0) / 2.0, places=3
        )
        self.assertAlmostEqual(info["crop_y"], 0.0, places=6)
        self.assertEqual((info["crop_width"], info["crop_height"]), (1080, 1920))
        self.assertAlmostEqual(info["source_crop"]["width"], 1080.0 / expected_base, places=3)
        self.assertAlmostEqual(info["source_crop"]["height"], 1080.0, places=3)

    def test_display_size_explicit_occlusion_overrides_default_band(self):
        default = frame.display_size({"width": 1920, "height": 1080}, (1080, 1920))
        self.assertEqual(default["occlusion_source"], "default")
        self.assertAlmostEqual(default["band_top"], frame.BAND_TOP)
        self.assertAlmostEqual(default["occlusion"][0]["y0"], frame.BAND_TOP)

        explicit_item = {
            "width": 1920,
            "height": 1080,
            "occlusion": {"x0": 0.0, "y0": 0.82, "x1": 1.0, "y1": 1.0},
        }
        explicit = frame.display_size(explicit_item, (1080, 1920))
        self.assertEqual(explicit["occlusion_source"], "explicit")
        self.assertAlmostEqual(explicit["band_top"], 0.82)
        self.assertEqual(len(explicit["occlusion"]), 1)
        self.assertAlmostEqual(explicit["occlusion"][0]["y0"], 0.82)

        none_item = {"width": 1920, "height": 1080, "occlusion": "none"}
        none_info = frame.display_size(none_item, (1080, 1920))
        self.assertEqual(none_info["occlusion_source"], "explicit")
        self.assertEqual(none_info["occlusion"], [])
        self.assertIsNone(none_info["band_top"])

    def test_load_media_index_files_and_items(self):
        idx_files = frame.load_media_index(
            {"files": [{"id": "clip_a", "path": "素材/a.mp4", "width": 1080, "height": 1920}]}
        )
        self.assertEqual(len(idx_files), 1)
        item_a = idx_files.resolve("clip_a")
        self.assertIsNotNone(item_a)
        self.assertEqual(item_a["path"], "素材/a.mp4")
        self.assertEqual(item_a["_id"], "clip_a")

        idx_items = frame.load_media_index(
            {
                "items": [
                    {
                        "source_id": "src_b",
                        "name": "片段B",
                        "path": "b.mp4",
                        "width": 1920,
                        "height": 1080,
                    }
                ]
            }
        )
        self.assertEqual(len(idx_items), 1)
        self.assertIsNotNone(idx_items.resolve("src_b"))
        self.assertIsNotNone(idx_items.resolve("片段B"))
        self.assertEqual(idx_items.resolve("src_b")["name"], "片段B")

        # 从中文路径 JSON 文件加载
        with tempfile.TemporaryDirectory(prefix="capcut_idx_") as tmp:
            index_file = Path(tmp) / "素材索引.json"
            index_file.write_text(
                json.dumps(
                    {"items": [{"id": "x1", "path": "中文.mp4", "width": 720, "height": 1280}]},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            idx_from_file = frame.load_media_index(str(index_file))
            self.assertIsNotNone(idx_from_file.resolve("x1"))

    def test_select_subject_single_and_multi_union(self):
        image = np.zeros((64, 48, 3), dtype=np.uint8)
        single_raw = [
            {"bbox": [0.30, 0.25, 0.22, 0.26], "eye_x": 0.41, "eye_y": 0.36, "score": 0.95}
        ]
        faces = frame.detect_faces(image, detector=lambda _img: list(single_raw))
        self.assertEqual(len(faces), 1)
        subject = frame.select_subject(faces)
        self.assertIsNotNone(subject)
        self.assertFalse(subject["is_group"])
        self.assertEqual(subject["face_count"], 1)
        self.assertEqual(len(subject["group_faces"]), 1)
        self.assertAlmostEqual(subject["eye_x"], 0.41)
        self.assertAlmostEqual(subject["head_top"], 0.25)
        self.assertAlmostEqual(subject["chin"], 0.51)
        self.assertAlmostEqual(subject["head_center_y"], 0.38)
        self.assertTrue(subject["talent"])
        self.assertEqual(subject["second_ratio"], 0.0)

        multi_raw = [
            {"bbox": [0.30, 0.22, 0.22, 0.26], "eye_x": 0.41, "eye_y": 0.33, "score": 0.95},
            {"bbox": [0.58, 0.24, 0.20, 0.24], "eye_x": 0.68, "eye_y": 0.34, "score": 0.90},
            {"bbox": [0.05, 0.30, 0.07, 0.07], "eye_x": 0.085, "eye_y": 0.33, "score": 0.80},
        ]
        multi_faces = frame.detect_faces(image, detector=lambda _img: list(multi_raw))
        self.assertEqual(len(multi_faces), 3)
        group_subject = frame.select_subject(multi_faces)
        self.assertIsNotNone(group_subject)
        self.assertTrue(group_subject["is_group"])
        self.assertEqual(group_subject["face_count"], 3)
        self.assertEqual(len(group_subject["group_faces"]), 2)
        self.assertAlmostEqual(group_subject["h"], 0.26)
        self.assertAlmostEqual(group_subject["eye_x"], 0.41)
        self.assertAlmostEqual(group_subject["second_ratio"], 0.24 / 0.26, places=5)

        # measure_shot 多人镜头输出 group_rects 并集
        measure = frame.measure_shot(
            {"id": "g1", "time": 0.0},
            {"width": 1080, "height": 1920},
            image,
            detector=lambda _img: list(multi_raw),
            canvas=(1080, 1920),
        )
        self.assertEqual(measure["status"], "ok")
        self.assertTrue(measure["is_group"])
        self.assertEqual(len(measure["placement"]["group_rects"]), 2)

    def test_measure_shot_single_eye_and_head_box_blend(self):
        image = np.zeros((64, 48, 3), dtype=np.uint8)
        face = [
            {"bbox": [0.40, 0.30, 0.20, 0.25], "eye_x": 0.50, "eye_y": 0.405, "score": 0.95}
        ]
        result = frame.measure_shot(
            {"id": "blend", "time": 0.0},
            {"width": 1080, "height": 1920},
            image,
            detector=lambda _img: list(face),
            canvas=(1080, 1920),
        )
        self.assertEqual(result["status"], "ok")
        subject = result["subject"]
        display = result["display"]
        sy = display["scale_y"] * result["scale"]
        ey0 = 0.5 + (subject["eye_y"] - 0.5) * sy
        hc0 = 0.5 + (subject["head_center_y"] - 0.5) * sy
        desired_eye_for_head = ey0 + (frame.HEAD_CENTER_Y - hc0)
        expected_target = (
            (1.0 - frame.HEAD_WEIGHT) * frame.EYE_TARGET_Y
            + frame.HEAD_WEIGHT * desired_eye_for_head
        )
        placement = result["placement"]
        self.assertAlmostEqual(placement["target_eye_y"], expected_target, places=4)
        self.assertAlmostEqual(placement["eye_y"], placement["target_eye_y"], places=4)
        # 验证确实同时参考眼位与头框，而非单独命中其一
        self.assertNotAlmostEqual(placement["target_eye_y"], frame.EYE_TARGET_Y, places=3)
        self.assertNotAlmostEqual(placement["target_eye_y"], desired_eye_for_head, places=3)
        self.assertIn("face_rect", placement)
        self.assertIn("head_center_y", placement)

    def test_measure_shot_within_tolerance_keeps_zero_offset_and_warns_outside(self):
        image = np.zeros((64, 48, 3), dtype=np.uint8)
        face = [
            {"bbox": [0.42, 0.326, 0.20, 0.25], "eye_x": 0.52, "eye_y": 0.431, "score": 0.95}
        ]
        result = frame.measure_shot(
            {"id": "tol", "time": 0.0},
            {"width": 1080, "height": 1920},
            image,
            detector=lambda _img: list(face),
            canvas=(1080, 1920),
            scale=1.0,
        )
        self.assertEqual(result["transform"]["x"], 0.0)
        self.assertEqual(result["transform"]["y"], 0.0)
        self.assertNotIn("eye_x_missed", result["warnings"])
        self.assertIn("x_offset_clamped", result["warnings"])

        strict = frame.measure_shot(
            {"id": "tol", "time": 0.0},
            {"width": 1080, "height": 1920},
            image,
            detector=lambda _img: list(face),
            canvas=(1080, 1920),
            scale=1.0,
            tolerance=0.01,
        )
        self.assertEqual(strict["transform"]["x"], 0.0)
        self.assertIn("eye_x_missed", strict["warnings"])

    def test_measure_shot_explicit_occlusion_and_subtitle_band_avoidance(self):
        image = np.zeros((64, 48, 3), dtype=np.uint8)
        face = [
            {"bbox": [0.40, 0.345, 0.20, 0.25], "eye_x": 0.50, "eye_y": 0.45, "score": 0.95}
        ]
        shot = {
            "id": "band",
            "time": 0.0,
            "occlusion": {"x0": 0.0, "y0": 0.55, "x1": 1.0, "y1": 1.0},
        }
        media = {
            "width": 1080,
            "height": 1920,
            "occlusion": {"x0": 0.0, "y0": 0.9, "x1": 1.0, "y1": 1.0},
        }
        result = frame.measure_shot(
            shot,
            media,
            image,
            detector=lambda _img: list(face),
            canvas=(1080, 1920),
            scale=1.2,
        )
        self.assertEqual(result["status"], "ok")
        # 镜头显式 occlusion 优先于素材默认/自带值
        self.assertEqual(result["occlusion_source"], "explicit")
        self.assertAlmostEqual(result["band_top"], 0.55)
        band_limit = 0.55 - frame.BAND_MARGIN
        # 下巴被抬至字幕带安全线以上
        self.assertLess(result["transform"]["y"], -0.011)
        self.assertLessEqual(result["placement"]["chin"], band_limit + 1e-4)
        self.assertNotIn("subtitle_band_overlap", result["warnings"])

    def test_measure_shot_head_top_and_chin_boundary_warnings(self):
        image = np.zeros((64, 48, 3), dtype=np.uint8)
        top_face = [
            {"bbox": [0.40, 0.03, 0.20, 0.25], "eye_x": 0.50, "eye_y": 0.135, "score": 0.95}
        ]
        top_result = frame.measure_shot(
            {"id": "top", "time": 0.0},
            {"width": 1080, "height": 1920},
            image,
            detector=lambda _img: list(top_face),
            canvas=(1080, 1920),
            scale=1.0,
        )
        self.assertIn("head_top_too_high", top_result["warnings"])

        bottom_face = [
            {"bbox": [0.40, 0.45, 0.20, 0.25], "eye_x": 0.50, "eye_y": 0.555, "score": 0.95}
        ]
        bottom_result = frame.measure_shot(
            {"id": "bottom", "time": 0.0},
            {"width": 1080, "height": 1920},
            image,
            detector=lambda _img: list(bottom_face),
            canvas=(1080, 1920),
            scale=1.0,
        )
        self.assertIn("chin_below_limit", bottom_result["warnings"])
        self.assertIn("subtitle_band_overlap", bottom_result["warnings"])

    def test_assign_frames_by_time_and_dict(self):
        shots = [
            {"id": "s1", "start": 0.0, "end": 2.0},
            {"id": "s2", "start": 2.0, "end": 4.0},
        ]
        assigned = frame.assign_frames(shots)
        self.assertEqual([entry["shot_id"] for entry in assigned], ["s1", "s2"])
        self.assertAlmostEqual(assigned[0]["time"], 1.0)
        self.assertAlmostEqual(assigned[1]["time"], 3.0)
        self.assertIsNone(assigned[0]["frame"])

        by_time = frame.assign_frames(
            shots,
            [{"time": 0.5, "frame": "A"}, {"time": 2.5, "frame": "B"}],
        )
        self.assertEqual(by_time[0]["frame"], "A")
        self.assertEqual(by_time[1]["frame"], "B")

        by_id = frame.assign_frames(shots, {"s1": {"tag": "X"}})
        self.assertEqual(by_id[0]["frame"], {"tag": "X"})
        self.assertIsNone(by_id[1]["frame"])

    def test_analyze_shots_offline_with_fake_detector_and_scene_median(self):
        with tempfile.TemporaryDirectory(prefix="capcut_frame_") as tmp:
            folder = Path(tmp) / "素材目录"
            folder.mkdir(parents=True)
            video = folder / "竖屏样本.mp4"
            video.write_bytes(b"fake-video")

            index = frame.load_media_index(
                {
                    "files": [
                        {
                            "id": "m1",
                            "path": str(video),
                            "width": 1080,
                            "height": 1920,
                        }
                    ]
                }
            )
            shots = [
                {"id": "s1", "scene_id": "sceneA", "media_id": "m1", "start": 0.0, "end": 2.0},
                {"id": "s2", "scene_id": "sceneA", "media_id": "m1", "start": 2.0, "end": 4.0},
                {"id": "s3", "scene_id": "sceneB", "media_id": "m1", "start": 4.0, "end": 6.0},
            ]
            faces_by_marker = {
                1: [{"bbox": [0.40, 0.30, 0.20, 0.25], "eye_x": 0.50, "eye_y": 0.405, "score": 0.95}],
                2: [{"bbox": [0.40, 0.30, 0.20, 0.28], "eye_x": 0.50, "eye_y": 0.4176, "score": 0.95}],
                3: [],
            }

            def fake_detector(image_bgr):
                marker = int(image_bgr[0, 0, 0])
                return list(faces_by_marker.get(marker, []))

            extracted = []

            def fake_extract(path, time_sec=0.0, **kwargs):
                extracted.append((Path(path), float(time_sec)))
                marker = {1.0: 1, 3.0: 2, 5.0: 3}.get(round(float(time_sec), 3), 3)
                return np.full((48, 32, 3), marker, dtype=np.uint8)

            with mock.patch.object(frame, "extract_frame_bgr", side_effect=fake_extract) as extract_mock:
                result = frame.analyze_shots(
                    index,
                    shots,
                    detector=fake_detector,
                    canvas=(1080, 1920),
                )

            self.assertEqual(extract_mock.call_count, 3)
            self.assertEqual(
                extracted,
                [(video, 1.0), (video, 3.0), (video, 5.0)],
            )
            summary = result["summary"]
            self.assertEqual(summary["shot_count"], 3)
            self.assertEqual(summary["ok"], 2)
            self.assertEqual(summary["no_face"], 1)
            self.assertEqual(summary["error"], 0)
            self.assertEqual(summary["scene_count"], 2)

            shot1, shot2, shot3 = result["shots"]
            self.assertEqual(shot1["status"], "ok")
            self.assertEqual(shot2["status"], "ok")
            self.assertEqual(shot3["status"], "no_face")
            # 同场景两镜的原始建议缩放不同，但按中位数统一为同一缩放
            self.assertNotAlmostEqual(shot1["scale_raw"], shot2["scale_raw"], places=4)
            expected_scene_scale = statistics.median([shot1["scale_raw"], shot2["scale_raw"]])
            scene_a = result["scenes"]["sceneA"]
            self.assertAlmostEqual(scene_a["scale"], expected_scene_scale, places=5)
            self.assertEqual(shot1["scale"], shot2["scale"])
            self.assertEqual(shot1["scale"], scene_a["scale"])
            self.assertEqual(scene_a["talent_count"], 2)
            self.assertEqual(scene_a["shot_ids"], ["s1", "s2"])
            self.assertEqual(result["scenes"]["sceneB"]["scale"], 1.0)
            self.assertEqual(shot1["transform"]["scale"], scene_a["scale"])
            self.assertEqual(shot2["transform"]["scale"], scene_a["scale"])


if __name__ == "__main__":
    unittest.main()
