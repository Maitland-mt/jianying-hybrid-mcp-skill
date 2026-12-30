#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plain_draft/plan.py 关联报告非阻塞告警纯 Mock 单测。

覆盖：motion 纯相位越界 WARN、旧缓存 Schema WARN、整片响度防呆 WARN、
顶层路径字段兼容，以及不传新参数时的向后兼容。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plain_draft import plan as pm  # noqa: E402


def _make_plan(segment_extra: dict | None = None) -> dict:
    segment = {
        "path": "clip.mp4",
        "source_start_us": 0,
        "source_duration_us": 2_000_000,
        "target_start_us": 0,
        "name": "测试镜头",
    }
    if segment_extra:
        segment.update(segment_extra)
    return {
        "schema_version": "1.0",
        "draft_name": "报告测试草稿",
        "canvas": {"width": 1080, "height": 1920},
        "fps": 30,
        "video_tracks": [
            {"name": "main", "segments": [segment]},
        ],
        "subtitles": [],
    }


def _vseg(
    phase: str,
    start: float,
    end: float,
    safe_start: float | None,
    safe_end: float | None,
    *,
    complete: bool = False,
) -> dict:
    return {
        "phase_type": phase,
        "start_sec": start,
        "end_sec": end,
        "safe_start_sec": safe_start,
        "safe_end_sec": safe_end,
        "exposure_rank": 1,
        "stability_score": 90.0,
        "is_complete_motion": complete,
    }


def _motion_record(path: str = "clip.mp4", **extra: object) -> dict:
    record = {
        "path": path,
        "duration": 5.0,
        "skipped_long": False,
        "skipped_excluded": False,
        "stability_score": 88.0,
        "backlit_underexposed": False,
        "virtual_segments": [
            _vseg("static", 0.0, 1.0, 0.28, 0.72),
            _vseg("transition", 1.0, 1.5, None, None),
            _vseg("fast_pan", 1.5, 3.0, 1.78, 2.72, complete=True),
        ],
    }
    record.update(extra)
    return record


class TestPlanReportWarnings(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)
        self.media = self.tmp / "clip.mp4"
        self.media.write_bytes(b"fake-video")
        self.infos = {
            str(self.media.resolve()): {
                "duration_us": 5_000_000,
                "width": 1080,
                "height": 1920,
                "has_audio": True,
                "fps": 30.0,
                "file_size_bytes": 10,
            }
        }

    def prober(self, abs_path: str) -> dict:
        return dict(self.infos[str(Path(abs_path).resolve())])

    def _write_json(self, name: str, payload: object) -> Path:
        path = self.tmp / name
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def _validate(self, plan: dict, **kwargs: object) -> pm.ValidationResult:
        return pm.validate_edit_plan(
            plan, media_prober=self.prober, base_dir=self.tmp, **kwargs
        )

    def test_motion_phase_out_of_bounds_warn_non_blocking(self) -> None:
        for container in ("single", "items_list", "results_dict"):
            with self.subTest(container=container):
                record = _motion_record()
                if container == "single":
                    motion_doc: object = record
                elif container == "items_list":
                    motion_doc = {"items": [record]}
                else:
                    motion_doc = {"results": {"clip.mp4": record}}
                motion_path = self._write_json(
                    "motion_{}.json".format(container), motion_doc
                )
                result = self._validate(
                    _make_plan(), motion_report=str(motion_path)
                )
                self.assertTrue(result.ok, result.errors)
                joined = "\n".join(result.warnings)
                self.assertIn("纯相位越界提示", joined)
                self.assertIn("测试镜头", joined)
                self.assertIn("0.00–2.00s", joined)
                self.assertIn("transition", joined)
                self.assertIn("[0.28, 0.72]", joined)

    def test_motion_phase_in_bounds_no_phase_warning(self) -> None:
        motion_doc = {"videos": [_motion_record()]}
        result = self._validate(
            _make_plan(
                {
                    "source_start_us": 300_000,
                    "source_duration_us": 400_000,
                }
            ),
            motion_report=motion_doc,
        )
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertNotIn("纯相位越界提示", joined)
        self.assertNotIn("旧缓存 Schema 提示", joined)

    def test_old_cache_motion_schema_warn_non_blocking(self) -> None:
        old_record = {
            "path": "clip.mp4",
            "duration": 5.0,
            "skipped_long": False,
            "skipped_excluded": False,
            "virtual_segments": [
                {
                    "phase_type": "static",
                    "start_sec": 0.0,
                    "end_sec": 5.0,
                    "safe_start_sec": 0.28,
                    "safe_end_sec": 4.72,
                }
            ],
        }
        result = self._validate(
            _make_plan(
                {
                    "source_start_us": 500_000,
                    "source_duration_us": 1_000_000,
                }
            ),
            motion_report={"items": [old_record]},
        )
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("旧缓存 Schema 提示", joined)
        self.assertIn("motion.py scan-dir", joined)
        self.assertIn("exposure_rank", joined)
        self.assertIn("backlit_underexposed", joined)

    def test_old_cache_skipped_record_not_warned(self) -> None:
        skipped = {
            "path": "clip.mp4",
            "duration": 999.0,
            "skipped_long": True,
            "virtual_segments": [],
        }
        result = self._validate(_make_plan(), motion_report={"items": [skipped]})
        self.assertTrue(result.ok, result.errors)
        self.assertNotIn("旧缓存 Schema 提示", "\n".join(result.warnings))

    def test_full_file_loudness_warn_non_blocking(self) -> None:
        trimmed_plan = _make_plan(
            {
                "source_start_us": 1_000_000,
                "source_duration_us": 2_000_000,
            }
        )
        for scope in ("full_file", None):
            with self.subTest(scope=scope):
                report: dict = {"target_lufs": -14.0}
                if scope is not None:
                    report["measurement_scope"] = scope
                result = self._validate(trimmed_plan, loudness_report=report)
                self.assertTrue(result.ok, result.errors)
                joined = "\n".join(result.warnings)
                self.assertIn("整片响度防呆提示", joined)
                self.assertIn("loudness.py --plan", joined)

        plan_segment_report = {
            "measurement_scope": "plan_segments",
            "lufs_spread_warning": False,
        }
        result = self._validate(
            trimmed_plan, loudness_report=plan_segment_report
        )
        self.assertTrue(result.ok, result.errors)
        self.assertNotIn("整片响度防呆提示", "\n".join(result.warnings))

    def test_plan_top_level_report_paths_are_honored(self) -> None:
        motion_path = self._write_json(
            "top_motion.json", {"items": [_motion_record()]}
        )
        loudness_path = self._write_json(
            "top_loudness.json", {"measurement_scope": "full_file"}
        )
        plan = _make_plan(
            {
                "source_start_us": 1_000_000,
                "source_duration_us": 2_000_000,
            }
        )
        plan["motion_report"] = str(motion_path)
        plan["loudness_report"] = str(loudness_path)
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("纯相位越界提示", joined)
        self.assertIn("整片响度防呆提示", joined)

    def test_backward_compatible_without_new_params(self) -> None:
        result = self._validate(_make_plan())
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertNotIn("纯相位越界提示", joined)
        self.assertNotIn("旧缓存 Schema 提示", joined)
        self.assertNotIn("整片响度防呆提示", joined)

    def test_muted_v2_broll_phase_and_oscillating_warn(self) -> None:
        record = _motion_record()
        record["virtual_segments"] = [
            {
                "phase_type": "oscillating",
                "start_sec": 0.5,
                "end_sec": 3.0,
                "safe_start_sec": None,
                "safe_end_sec": None,
                "is_complete_motion": False,
            },
            {
                "phase_type": "slow_pan",
                "start_sec": 3.0,
                "end_sec": 5.0,
                "safe_start_sec": 3.28,
                "safe_end_sec": 4.72,
                "is_complete_motion": True,
            },
        ]
        plan = {
            "schema_version": "1.0",
            "draft_name": "muted_broll_check",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "主轨",
                    "segments": [
                        {
                            "path": "clip.mp4",
                            "source_start_us": 3_500_000,
                            "source_duration_us": 1_000_000,
                            "target_start_us": 0,
                        }
                    ],
                },
                {
                    "name": "V2_Broll",
                    "segments": [
                        {
                            "path": "clip.mp4",
                            "source_start_us": 1_000_000,
                            "source_duration_us": 1_500_000,
                            "target_start_us": 0,
                            "volume": 0.0,
                        }
                    ],
                },
            ],
            "subtitles": [],
        }
        result = self._validate(plan, motion_report={"videos": [record]})
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("纯相位越界提示", joined)
        self.assertIn("oscillating", joined)
        self.assertIn("3.28", joined)

    def test_missing_motion_report_warns_non_blocking(self) -> None:
        result = self._validate(_make_plan())
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("motion.py scan-dir", joined)
        self.assertIn("--motion-report", joined)

    def test_same_device_burst_stack_warn_and_cross_device_ignored(self) -> None:
        names = ("DSC_3354.MP4", "DSC_3355.MP4", "DJI_0852.MP4")
        for name in names:
            media = self.tmp / name
            media.write_bytes(b"fake-video")
            self.infos[str(media.resolve())] = {
                "duration_us": 5_000_000,
                "width": 1920,
                "height": 1080,
                "has_audio": True,
                "fps": 30.0,
                "file_size_bytes": 10,
            }
        burst_plan = {
            "schema_version": "1.0",
            "draft_name": "burst_check",
            "canvas": {"width": 1920, "height": 1080},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "主轨",
                    "segments": [
                        {
                            "path": "DSC_3354.MP4",
                            "source_start_us": 0,
                            "source_duration_us": 2_000_000,
                            "target_start_us": 0,
                            "creation_time": "2025-03-21T02:41:28Z",
                        },
                        {
                            "path": "DSC_3355.MP4",
                            "source_start_us": 0,
                            "source_duration_us": 2_000_000,
                            "target_start_us": 2_000_000,
                            "creation_time": "2025-03-21T02:42:47Z",
                        },
                    ],
                }
            ],
            "subtitles": [],
        }
        res_burst = self._validate(burst_plan)
        self.assertTrue(res_burst.ok, res_burst.errors)
        self.assertIn("同机位连拍堆叠提示", "\n".join(res_burst.warnings))

        cross_plan = {
            "schema_version": "1.0",
            "draft_name": "cross_device_check",
            "canvas": {"width": 1920, "height": 1080},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "主轨",
                    "segments": [
                        {
                            "path": "DJI_0852.MP4",
                            "source_start_us": 0,
                            "source_duration_us": 2_000_000,
                            "target_start_us": 0,
                            "creation_time": "2025-03-21T02:41:28Z",
                        },
                        {
                            "path": "DSC_3354.MP4",
                            "source_start_us": 0,
                            "source_duration_us": 2_000_000,
                            "target_start_us": 2_000_000,
                            "creation_time": "2025-03-21T02:41:40Z",
                        },
                    ],
                }
            ],
            "subtitles": [],
        }
        res_cross = self._validate(cross_plan)
        self.assertTrue(res_cross.ok, res_cross.errors)
        self.assertNotIn("同机位连拍堆叠提示", "\n".join(res_cross.warnings))

    def test_consecutive_orbit_stack_warn_non_blocking(self) -> None:
        orbit_plan = {
            "schema_version": "1.0",
            "draft_name": "orbit_check",
            "canvas": {"width": 1920, "height": 1080},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "主轨",
                    "segments": [
                        {
                            "path": "clip.mp4",
                            "source_start_us": 0,
                            "source_duration_us": 2_000_000,
                            "target_start_us": 0,
                            "motion": "orbit_left",
                        },
                        {
                            "path": "clip.mp4",
                            "source_start_us": 2_000_000,
                            "source_duration_us": 2_000_000,
                            "target_start_us": 2_000_000,
                            "motion": "orbit_left",
                        },
                    ],
                }
            ],
            "subtitles": [],
        }
        res = self._validate(orbit_plan)
        self.assertTrue(res.ok, res.errors)
        self.assertIn("同向环绕堆叠提示", "\n".join(res.warnings))


if __name__ == "__main__":
    unittest.main()
