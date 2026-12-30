#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/brain/loudness.py 分段测量与批量方案 A/B 离线单元测试。

完全离线：全部 ffmpeg/ffprobe 调用均以 Mock 替代，零真实媒体解码、零联网。
覆盖：
1. 整片测量 TP 钳位解除与新增字段；
2. 6 段模拟 0781 场景（极差 5.5 dB，第 4/5 段撞 -1.0 dBFS 墙触发告警）；
3. 方案 B --align-common-ceiling 统一向下对齐；
4. 测量 scope 字段、ffmpeg -ss/-t 参数位置与参数校验；
5. edit_plan 静音/隐藏/备用片段排除；
6. CLI --help 含 4 个新参数。
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import _common, loudness  # noqa: E402

EBUR128_STDERR = """\
[Parsed_volumedetect_0 @ 000001] mean_volume: -26.2 dB
[Parsed_volumedetect_0 @ 000001] max_volume: -3.1 dB
[Parsed_ebur128_0 @ 000002] Summary:

  Integrated loudness:
    I:         -26.2 LUFS
    Threshold: -36.5 LUFS

  Loudness range:
    LRA:         3.4 LU
    Threshold: -46.5 LUFS

  True peak:
    Peak:       -1.2 dBFS
"""


def _metrics(
    integrated: float,
    true_peak: float,
    *,
    mean: float | None = None,
    max_volume: float | None = None,
) -> dict:
    mean_value = integrated if mean is None else mean
    max_value = true_peak if max_volume is None else max_volume
    return {
        "integrated_lufs": integrated,
        "loudness_range_lu": 3.0,
        "true_peak_dbfs": true_peak,
        "mean_volume_db": mean_value,
        "max_volume_db": max_value,
        "crest_factor_db": round(max_value - mean_value, 2),
    }


class FullFileCompatibilityTests(unittest.TestCase):
    """默认整片模式兼容 + 新增字段。"""

    def test_full_file_tp_clamp_release_fields(self):
        metrics = _metrics(-26.2, -20.0, mean=-26.2, max_volume=-20.0)
        report = loudness.build_loudness_report(metrics, path="0770.mov")
        self.assertAlmostEqual(report["recommended_gain_db"], 12.2, places=2)
        self.assertAlmostEqual(report["safe_gain_db"], 12.2, places=2)
        self.assertFalse(report["tp_limited"])
        self.assertAlmostEqual(report["post_gain_lufs"], -14.0, places=2)
        self.assertAlmostEqual(report["true_peak_after_gain"], -7.8, places=2)
        self.assertEqual(report["measurement_scope"], "full_file")
        self.assertIsNone(report["start_sec"])
        self.assertIsNone(report["duration_sec"])

    def test_true_peak_wall_marks_tp_limited(self):
        metrics = _metrics(-14.0, 4.0, mean=-16.0, max_volume=4.0)
        report = loudness.build_loudness_report(metrics, path="hot.mov")
        self.assertEqual(report["recommended_gain_db"], 0.0)
        self.assertAlmostEqual(report["safe_gain_db"], -5.0, places=2)
        self.assertTrue(report["tp_limited"])
        self.assertAlmostEqual(report["post_gain_lufs"], -19.0, places=2)
        self.assertAlmostEqual(report["true_peak_after_gain"], -1.0, places=2)

    def test_non_interview_keeps_new_fields_defined(self):
        report = loudness.build_loudness_report(None, path="none.mp4", has_audio=False)
        self.assertFalse(report["tp_limited"])
        self.assertIsNone(report["post_gain_lufs"])
        self.assertIsNone(report["true_peak_after_gain"])
        self.assertEqual(report["measurement_scope"], "full_file")


class SegmentMeasureTests(unittest.TestCase):
    """分段 ffmpeg 参数与 scope/参数校验。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="brain_loudness_")
        self.tmp = Path(self._tmp.name)
        self.source = self.tmp / "采访 素材.mp4"
        self.source.write_bytes(b"fake-media")

    def tearDown(self):
        self._tmp.cleanup()

    def test_ffmpeg_uses_ss_before_i_and_t_after_i(self):
        captured: dict = {}

        def fake_run(command, timeout=None):
            captured["command"] = list(command)
            return SimpleNamespace(returncode=0, stderr=EBUR128_STDERR)

        with mock.patch.object(_common, "run_command", side_effect=fake_run):
            metrics = loudness.measure_loudness_scan(
                self.source,
                ffmpeg="ffmpeg",
                start_sec=2.5,
                duration_sec=4.0,
            )
        command = captured["command"]
        ss_index = command.index("-ss")
        i_index = command.index("-i")
        t_index = command.index("-t")
        self.assertLess(ss_index, i_index)
        self.assertGreater(t_index, i_index)
        self.assertEqual(command[ss_index + 1], "2.5")
        self.assertEqual(command[t_index + 1], "4")
        self.assertAlmostEqual(metrics["integrated_lufs"], -26.2, places=2)

    def test_measure_scan_omits_segment_flags_for_full_file(self):
        captured: dict = {}

        def fake_run(command, timeout=None):
            captured["command"] = list(command)
            return SimpleNamespace(returncode=0, stderr=EBUR128_STDERR)

        with mock.patch.object(_common, "run_command", side_effect=fake_run):
            loudness.measure_loudness_scan(self.source, ffmpeg="ffmpeg")
        self.assertNotIn("-ss", captured["command"])
        self.assertNotIn("-t", captured["command"])

    def test_analyze_loudness_scope_and_segment_params(self):
        with mock.patch.object(
            loudness, "probe_media", return_value={"has_audio": True}
        ), mock.patch.object(
            loudness,
            "measure_loudness_scan",
            return_value=_metrics(-20.0, -8.0, mean=-22.0, max_volume=-8.0),
        ) as scan_mock:
            report = loudness.analyze_loudness(
                self.source, start_sec=1.0, duration_sec=3.5
            )
        scan_mock.assert_called_once()
        _, kwargs = scan_mock.call_args
        self.assertEqual(kwargs["start_sec"], 1.0)
        self.assertEqual(kwargs["duration_sec"], 3.5)
        self.assertEqual(report["measurement_scope"], "segment")
        self.assertEqual(report["start_sec"], 1.0)
        self.assertEqual(report["duration_sec"], 3.5)
        self.assertAlmostEqual(report["post_gain_lufs"], -14.0, places=2)

    def test_analyze_loudness_full_file_scope(self):
        with mock.patch.object(
            loudness, "probe_media", return_value={"has_audio": True}
        ), mock.patch.object(
            loudness,
            "measure_loudness_scan",
            return_value=_metrics(-20.0, -8.0, mean=-22.0, max_volume=-8.0),
        ):
            report = loudness.analyze_loudness(self.source)
        self.assertEqual(report["measurement_scope"], "full_file")
        self.assertIsNone(report["start_sec"])
        self.assertIsNone(report["duration_sec"])

    def test_invalid_segment_params_raise_value_error(self):
        for kwargs in (
            {"start_sec": -1.0},
            {"start_sec": float("nan")},
            {"duration_sec": 0.0},
            {"duration_sec": -2.0},
            {"duration_sec": float("inf")},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    loudness.measure_loudness_scan(
                        self.source, ffmpeg="ffmpeg", **kwargs
                    )
                with self.assertRaises(ValueError):
                    loudness.analyze_loudness(
                        self.source, probe_info={"has_audio": True}, **kwargs
                    )
        with self.assertRaises(ValueError):
            loudness.build_loudness_report(
                _metrics(-20.0, -8.0), path="x.mp4", measurement_scope="bad"
            )


class PlanBatchTests(unittest.TestCase):
    """批量方案 A / 方案 B 与 0781 六段模拟场景。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="brain_loudness_plan_")
        self.tmp = Path(self._tmp.name)
        self.media = self.tmp / "0781.mp4"
        self.media.write_bytes(b"fake-media")

    def tearDown(self):
        self._tmp.cleanup()

    def _write_plan(self, segments: list[dict], name: str = "edit_plan.json") -> Path:
        plan_path = self.tmp / name
        plan_doc = {
            "video_tracks": [
                {
                    "name": "main",
                    "is_overlay": False,
                    "segments": segments,
                }
            ]
        }
        plan_path.write_text(
            json.dumps(plan_doc, ensure_ascii=False), encoding="utf-8"
        )
        return plan_path

    def _segment(
        self,
        index: int,
        *,
        path: str = "0781.mp4",
        duration_sec: float = 10.0,
        **extra,
    ) -> dict:
        segment = {
            "path": path,
            "source_start_sec": float(index * 10),
            "source_duration_sec": duration_sec,
            "role": "a_roll",
        }
        segment.update(extra)
        return segment

    def _scan_side_effect(self, limited_indexes: set[int]):
        def fake_scan(media_path, *, start_sec=None, duration_sec=None, **kwargs):
            index = int(round(float(start_sec) / 10.0))
            if index in limited_indexes:
                return _metrics(-14.0, 4.5, mean=-16.0, max_volume=4.5)
            return _metrics(-16.0, -6.0, mean=-18.0, max_volume=-6.0)

        return fake_scan

    def _run_plan(self, plan_path: Path, limited: set[int], **kwargs):
        with mock.patch.object(
            loudness, "probe_media", return_value={"has_audio": True}
        ), mock.patch.object(
            loudness,
            "measure_loudness_scan",
            side_effect=self._scan_side_effect(limited),
        ):
            return loudness.analyze_plan_loudness(plan_path, **kwargs)

    def test_six_segment_0781_scenario_plan_a_warning(self):
        segments = [self._segment(i) for i in range(6)]
        plan_path = self._write_plan(segments)
        report = self._run_plan(plan_path, {3, 4})

        self.assertEqual(report["measurement_scope"], "plan_segments")
        self.assertEqual(report["plan_path"], str(plan_path))
        self.assertEqual(report["target_lufs"], -14.0)
        self.assertFalse(report["align_common_ceiling"])
        self.assertEqual(len(report["segments"]), 6)
        self.assertAlmostEqual(report["lufs_spread_db"], 5.5, places=2)
        self.assertTrue(report["lufs_spread_warning"])

        limited = report["tp_limited_segments"]
        self.assertEqual(len(limited), 2)
        self.assertEqual([item["segment_index"] for item in limited], [3, 4])
        for item in limited:
            self.assertEqual(item["path"], str(self.media))
            self.assertEqual(item["start_sec"], float(item["segment_index"] * 10))
            self.assertEqual(item["duration_sec"], 10.0)
            self.assertAlmostEqual(item["post_gain_lufs"], -19.5, places=2)
            self.assertAlmostEqual(item["diff_from_max_db"], 5.5, places=2)

        seg3 = report["segments"][3]
        self.assertTrue(seg3["tp_limited"])
        self.assertAlmostEqual(seg3["safe_gain_db"], -5.5, places=2)
        self.assertAlmostEqual(seg3["post_gain_lufs"], -19.5, places=2)
        self.assertAlmostEqual(seg3["true_peak_after_gain"], -1.0, places=2)
        self.assertAlmostEqual(seg3["applied_gain_db"], -5.5, places=2)
        self.assertEqual(seg3["measurement_scope"], "segment")

        seg0 = report["segments"][0]
        self.assertFalse(seg0["tp_limited"])
        self.assertAlmostEqual(seg0["post_gain_lufs"], -14.0, places=2)
        self.assertAlmostEqual(seg0["applied_gain_db"], 2.0, places=2)

        self.assertIn("人声响度统一", report["advice_zh"])
        self.assertIn("压限", report["advice_zh"])

    def test_plan_b_align_common_ceiling(self):
        segments = [self._segment(i) for i in range(6)]
        plan_path = self._write_plan(segments, name="plan_b.json")
        report = self._run_plan(
            plan_path, {3, 4}, align_common_ceiling=True
        )

        self.assertTrue(report["align_common_ceiling"])
        self.assertAlmostEqual(report["lufs_spread_db"], 0.0, places=2)
        self.assertFalse(report["lufs_spread_warning"])
        self.assertEqual(report["tp_limited_segments"], [])

        seg0 = report["segments"][0]
        # safe_gain_db 保留原分段值（2.0），applied_gain_db 改为统一对齐值
        self.assertAlmostEqual(seg0["safe_gain_db"], 2.0, places=2)
        self.assertAlmostEqual(seg0["applied_gain_db"], -3.5, places=2)
        self.assertAlmostEqual(seg0["post_gain_lufs"], -19.5, places=2)
        self.assertAlmostEqual(seg0["true_peak_after_gain"], -9.5, places=2)

        seg3 = report["segments"][3]
        self.assertAlmostEqual(seg3["safe_gain_db"], -5.5, places=2)
        self.assertAlmostEqual(seg3["applied_gain_db"], -5.5, places=2)
        self.assertAlmostEqual(seg3["post_gain_lufs"], -19.5, places=2)
        self.assertAlmostEqual(seg3["true_peak_after_gain"], -1.0, places=2)

    def test_plan_excludes_muted_hidden_backup_and_zero_volume_segments(self):
        segments = [
            self._segment(0),
            self._segment(1, mute=True),
            self._segment(2, volume=0.0),
            self._segment(3, role="backup_pool"),
            self._segment(4, visible=False),
            self._segment(5),
        ]
        plan_path = self._write_plan(segments)
        report = self._run_plan(plan_path, set())

        self.assertEqual(len(report["segments"]), 2)
        starts = [seg["start_sec"] for seg in report["segments"]]
        self.assertEqual(starts, [0.0, 50.0])
        self.assertAlmostEqual(report["lufs_spread_db"], 0.0, places=2)
        self.assertFalse(report["lufs_spread_warning"])

    def test_plan_uses_source_start_us_when_sec_missing(self):
        segments = [
            {
                "path": "0781.mp4",
                "source_start_us": 2_000_000,
                "source_duration_us": 3_500_000,
                "role": "a_roll",
            }
        ]
        plan_path = self._write_plan(segments)
        report = self._run_plan(plan_path, set())
        self.assertEqual(len(report["segments"]), 1)
        self.assertEqual(report["segments"][0]["start_sec"], 2.0)
        self.assertEqual(report["segments"][0]["duration_sec"], 3.5)
        self.assertEqual(report["lufs_spread_db"], 0.0)
        self.assertFalse(report["lufs_spread_warning"])

    def test_plan_excludes_low_volume_ambient_and_reports_true_spread(self):
        segments = [self._segment(i) for i in range(6)]
        # 混入片尾 -20 dB 现场环境音：若计入会把极差虚高到 9.7 dB
        segments.append(
            self._segment(
                7,
                path="0773.mp4",
                volume_db=-20.0,
            )
        )
        plan_path = self._write_plan(segments, name="plan_ambient.json")
        scan_starts: list[float] = []

        def fake_scan(media_path, *, start_sec=None, duration_sec=None, **kwargs):
            scan_starts.append(float(start_sec))
            index = int(round(float(start_sec) / 10.0))
            if index in {3, 4}:
                # 撞 -1.0 dBFS 真峰值墙：safe_gain -5.5，post_gain -18.0
                return _metrics(-12.5, 4.5, mean=-14.0, max_volume=4.5)
            return _metrics(-16.0, -6.0, mean=-18.0, max_volume=-6.0)

        with mock.patch.object(
            loudness, "probe_media", return_value={"has_audio": True}
        ), mock.patch.object(
            loudness, "measure_loudness_scan", side_effect=fake_scan
        ):
            report = loudness.analyze_plan_loudness(plan_path)

        self.assertEqual(len(report["segments"]), 6)
        self.assertEqual(len(scan_starts), 6)
        self.assertNotIn(70.0, scan_starts)
        self.assertAlmostEqual(report["lufs_spread_db"], 4.0, places=2)
        self.assertTrue(report["lufs_spread_warning"])
        self.assertEqual(
            [item["segment_index"] for item in report["tp_limited_segments"]],
            [3, 4],
        )
        self.assertIn("人声响度统一", report["advice_zh"])

        self.assertEqual(report["excluded_ambient_count"], 1)
        self.assertEqual(len(report["excluded_ambient_segments"]), 1)
        excluded = report["excluded_ambient_segments"][0]
        self.assertEqual(excluded["segment_index"], 6)
        self.assertEqual(excluded["path"], str(self.tmp / "0773.mp4"))
        self.assertEqual(excluded["start_sec"], 70.0)
        self.assertEqual(excluded["duration_sec"], 10.0)
        self.assertAlmostEqual(excluded["volume_db"], -20.0, places=2)
        self.assertEqual(excluded["reason"], "volume_db_le_-12.0")

    def test_plan_excludes_ambient_role_markers_and_mute(self):
        segments = [
            self._segment(0),
            self._segment(1, role="ambient"),
            self._segment(2, segment_role="b_roll"),
            self._segment(3, kind="broll"),
            self._segment(4, type="non_interview"),
            self._segment(5, role="backup_pool"),
            self._segment(6, mute=True),
            self._segment(7),
        ]
        plan_path = self._write_plan(segments, name="plan_ambient_roles.json")
        report = self._run_plan(plan_path, set())

        self.assertEqual(len(report["segments"]), 2)
        self.assertEqual(
            [seg["start_sec"] for seg in report["segments"]], [0.0, 70.0]
        )
        self.assertAlmostEqual(report["lufs_spread_db"], 0.0, places=2)
        self.assertFalse(report["lufs_spread_warning"])

        self.assertEqual(report["excluded_ambient_count"], 6)
        excluded = report["excluded_ambient_segments"]
        self.assertEqual(
            [item["segment_index"] for item in excluded], [1, 2, 3, 4, 5, 6]
        )
        self.assertEqual(
            [item["reason"] for item in excluded],
            [
                "role:ambient",
                "segment_role:b_roll",
                "kind:broll",
                "type:non_interview",
                "role:backup_pool",
                "mute",
            ],
        )
        for item in excluded:
            self.assertEqual(item["path"], str(self.media))
            self.assertIsNotNone(item["start_sec"])
            self.assertEqual(item["duration_sec"], 10.0)
            self.assertIn("volume_db", item)

    def test_plan_volume_db_threshold_boundary(self):
        segments = [
            self._segment(0, volume_db=-11.9),
            self._segment(1, volume_db=-12.0),
        ]
        plan_path = self._write_plan(segments, name="plan_volume_db_boundary.json")
        report = self._run_plan(plan_path, set())

        self.assertEqual(len(report["segments"]), 1)
        self.assertEqual(report["segments"][0]["start_sec"], 0.0)
        self.assertEqual(report["excluded_ambient_count"], 1)
        self.assertEqual(
            report["excluded_ambient_segments"][0]["segment_index"], 1
        )
        self.assertEqual(
            report["excluded_ambient_segments"][0]["reason"],
            "volume_db_le_-12.0",
        )

    def test_plan_b_common_ceiling_ignores_ambient(self):
        segments = [self._segment(i) for i in range(6)]
        segments.append(
            self._segment(7, path="0773.mp4", volume_db=-20.0)
        )
        plan_path = self._write_plan(segments, name="plan_b_ambient.json")
        scan_starts: list[float] = []

        def fake_scan(media_path, *, start_sec=None, duration_sec=None, **kwargs):
            scan_starts.append(float(start_sec))
            index = int(round(float(start_sec) / 10.0))
            if index == 6:
                # 若被误扫会以 -30 LUFS 把公共天花板拖到 -30
                return _metrics(-30.0, -20.0, mean=-32.0, max_volume=-20.0)
            if index in {3, 4}:
                return _metrics(-12.5, 4.5, mean=-14.0, max_volume=4.5)
            return _metrics(-16.0, -6.0, mean=-18.0, max_volume=-6.0)

        with mock.patch.object(
            loudness, "probe_media", return_value={"has_audio": True}
        ), mock.patch.object(
            loudness, "measure_loudness_scan", side_effect=fake_scan
        ):
            report = loudness.analyze_plan_loudness(
                plan_path, align_common_ceiling=True
            )

        self.assertEqual(len(scan_starts), 6)
        self.assertNotIn(60.0, scan_starts)
        self.assertEqual(report["excluded_ambient_count"], 1)
        self.assertAlmostEqual(report["lufs_spread_db"], 0.0, places=2)
        self.assertFalse(report["lufs_spread_warning"])
        self.assertEqual(report["tp_limited_segments"], [])
        seg0 = report["segments"][0]
        self.assertAlmostEqual(seg0["applied_gain_db"], -2.0, places=2)
        self.assertAlmostEqual(seg0["post_gain_lufs"], -18.0, places=2)
        seg3 = report["segments"][3]
        self.assertAlmostEqual(seg3["applied_gain_db"], -5.5, places=2)
        self.assertAlmostEqual(seg3["post_gain_lufs"], -18.0, places=2)

    def test_plan_missing_file_raises(self):
        with self.assertRaises(loudness.LoudnessError):
            loudness.analyze_plan_loudness(self.tmp / "不存在.json")


class CliTests(unittest.TestCase):
    """CLI 新参数与 help 输出。"""

    def test_help_contains_four_new_parameters(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as ctx:
                loudness._main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buffer.getvalue()
        for flag in (
            "--start-sec",
            "--duration-sec",
            "--plan",
            "--align-common-ceiling",
        ):
            self.assertIn(flag, help_text)

    def test_cli_rejects_align_without_plan(self):
        with tempfile.TemporaryDirectory(prefix="brain_loudness_cli_") as tmp:
            media = Path(tmp) / "a.mp4"
            media.write_bytes(b"fake")
            stderr = io.StringIO()
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = loudness._main([str(media), "--align-common-ceiling"])
        self.assertEqual(code, 1)
        self.assertIn("--plan", stderr.getvalue())

    def test_cli_plan_mode_calls_batch_analyzer(self):
        fake_report = {"measurement_scope": "plan_segments", "segments": []}
        with tempfile.TemporaryDirectory(prefix="brain_loudness_cli_plan_") as tmp:
            plan = Path(tmp) / "edit_plan.json"
            plan.write_text("{}", encoding="utf-8")
            out = Path(tmp) / "out.json"
            stdout = io.StringIO()
            with mock.patch.object(
                loudness, "analyze_plan_loudness", return_value=fake_report
            ) as batch_mock, contextlib.redirect_stdout(stdout):
                code = loudness._main(
                    [
                        "--plan",
                        str(plan),
                        "--align-common-ceiling",
                        "--out",
                        str(out),
                    ]
                )
            self.assertEqual(code, 0)
            batch_mock.assert_called_once()
            _, kwargs = batch_mock.call_args
            self.assertTrue(kwargs["align_common_ceiling"])
            self.assertTrue(out.is_file())
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), fake_report)


if __name__ == "__main__":
    unittest.main()
