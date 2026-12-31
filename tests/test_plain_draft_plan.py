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

    def _add_media(self, name: str) -> None:
        media = self.tmp / name
        media.write_bytes(b"fake-video")
        self.infos[str(media.resolve())] = {
            "duration_us": 5_000_000,
            "width": 1080,
            "height": 1920,
            "has_audio": True,
            "fps": 30.0,
            "file_size_bytes": 10,
        }

    def _clean_motion_record(self, path: str = "clip.mp4") -> dict:
        return {
            "path": path,
            "duration": 5.0,
            "skipped_long": False,
            "skipped_excluded": False,
            "stability_score": 88.0,
            "backlit_underexposed": False,
            "virtual_segments": [
                {
                    "phase_type": "static",
                    "start_sec": 0.0,
                    "end_sec": 5.0,
                    "safe_start_sec": 0.28,
                    "safe_end_sec": 4.72,
                    "exposure_rank": 1,
                    "stability_score": 90.0,
                    "is_complete_motion": False,
                }
            ],
        }

    def test_asr_cut_word_warn_non_blocking(self) -> None:
        plan = _make_plan(
            {
                "source_start_us": 1_000_000,
                "source_duration_us": 2_000_000,
            }
        )
        asr_doc = {
            "path": "clip.mp4",
            "segments": [
                {"words": [{"word": "你好", "start_sec": 0.95, "end_sec": 1.05}]}
            ],
            "words": [{"word": "世界", "start": 2.95, "end": 3.05}],
        }
        result = self._validate(plan, asr_report=asr_doc)
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("ASR 吃字提示", joined)
        self.assertIn("测试镜头", joined)
        self.assertIn("入点", joined)
        self.assertIn("出点", joined)
        self.assertIn("你好", joined)
        self.assertIn("世界", joined)
        self.assertIn("snap", joined)
        self.assertIn("--asr-report", joined)

        asr_path = self._write_json("asr_report.json", asr_doc)
        plan_with_top = dict(plan)
        plan_with_top["asr_report"] = str(asr_path)
        top_result = self._validate(plan_with_top)
        self.assertTrue(top_result.ok, top_result.errors)
        self.assertIn("ASR 吃字提示", "\n".join(top_result.warnings))

        path_result = self._validate(plan, asr_report=str(asr_path))
        self.assertTrue(path_result.ok, path_result.errors)
        self.assertIn("ASR 吃字提示", "\n".join(path_result.warnings))

    def test_asr_aligned_boundary_and_muted_backup_no_warn(self) -> None:
        aligned_doc = {
            "path": "clip.mp4",
            "words": [
                {"word": "甲", "start_sec": 1.0, "end_sec": 1.5},
                {"word": "乙", "start_sec": 2.5, "end_sec": 3.0},
            ],
        }
        aligned_plan = _make_plan(
            {
                "source_start_us": 1_000_000,
                "source_duration_us": 2_000_000,
            }
        )
        result = self._validate(aligned_plan, asr_report=aligned_doc)
        self.assertTrue(result.ok, result.errors)
        self.assertNotIn("ASR 吃字提示", "\n".join(result.warnings))

        cut_doc = {
            "path": "clip.mp4",
            "words": [{"word": "吃字词", "start_sec": 0.95, "end_sec": 1.05}],
        }
        muted_plan = _make_plan(
            {
                "source_start_us": 1_000_000,
                "source_duration_us": 2_000_000,
                "mute": True,
            }
        )
        muted_result = self._validate(muted_plan, asr_report=cut_doc)
        self.assertTrue(muted_result.ok, muted_result.errors)
        self.assertNotIn("ASR 吃字提示", "\n".join(muted_result.warnings))

        backup_plan = _make_plan(
            {
                "source_start_us": 1_000_000,
                "source_duration_us": 2_000_000,
                "role": "backup_pool",
            }
        )
        backup_result = self._validate(backup_plan, asr_report=cut_doc)
        self.assertTrue(backup_result.ok, backup_result.errors)
        self.assertNotIn("ASR 吃字提示", "\n".join(backup_result.warnings))

    def test_motion_coverage_low_warn_non_blocking(self) -> None:
        self._add_media("clip2.mp4")
        two_clip_plan = {
            "schema_version": "1.0",
            "draft_name": "coverage_plan",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "main",
                    "segments": [
                        {
                            "path": "clip.mp4",
                            "source_start_us": 500_000,
                            "source_duration_us": 1_000_000,
                            "target_start_us": 0,
                        },
                        {
                            "path": "clip2.mp4",
                            "source_start_us": 500_000,
                            "source_duration_us": 1_000_000,
                            "target_start_us": 1_000_000,
                        },
                    ],
                }
            ],
            "subtitles": [],
        }
        result = self._validate(
            two_clip_plan,
            motion_report={"items": [self._clean_motion_record("clip.mp4")]},
        )
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("Motion 扫描覆盖率提示", joined)
        self.assertIn("50.0%", joined)
        self.assertIn("scan-dir", joined)

        single_plan = _make_plan(
            {
                "source_start_us": 500_000,
                "source_duration_us": 1_000_000,
            }
        )
        pool_result = self._validate(
            single_plan,
            motion_report={
                "pool_total": 10,
                "items": [self._clean_motion_record("clip.mp4")],
            },
        )
        self.assertTrue(pool_result.ok, pool_result.errors)
        pool_joined = "\n".join(pool_result.warnings)
        self.assertIn("Motion 扫描覆盖率提示", pool_joined)
        self.assertIn("素材池共 10 个", pool_joined)
        self.assertIn("10.0%", pool_joined)

        pool_dir = self.tmp / "pool_dir"
        pool_dir.mkdir()
        for index in range(10):
            (pool_dir / "pool_{:02d}.mp4".format(index)).write_bytes(b"fake")
        dir_result = self._validate(
            single_plan,
            motion_report={
                "directory": str(pool_dir),
                "items": [self._clean_motion_record("clip.mp4")],
            },
        )
        self.assertTrue(dir_result.ok, dir_result.errors)
        self.assertIn(
            "素材池共 10 个", "\n".join(dir_result.warnings)
        )

    def test_motion_coverage_high_no_warn_and_missing_dir_safe(self) -> None:
        single_plan = _make_plan(
            {
                "source_start_us": 500_000,
                "source_duration_us": 1_000_000,
            }
        )
        records = [self._clean_motion_record("clip.mp4")] + [
            self._clean_motion_record("other_{}.mp4".format(index))
            for index in range(6)
        ]
        result = self._validate(
            single_plan,
            motion_report={"pool_total": 10, "items": records},
        )
        self.assertTrue(result.ok, result.errors)
        self.assertNotIn("Motion 扫描覆盖率提示", "\n".join(result.warnings))

        missing_dir_result = self._validate(
            single_plan,
            motion_report={
                "directory": str(self.tmp / "no_such_pool_dir"),
                "items": [self._clean_motion_record("clip.mp4")],
            },
        )
        self.assertTrue(missing_dir_result.ok, missing_dir_result.errors)
        self.assertNotIn(
            "Motion 扫描覆盖率提示", "\n".join(missing_dir_result.warnings)
        )


    def _rhythm_segment(
        self, target_start_sec: float, duration_sec: float, **extra: object
    ) -> dict:
        duration_us = int(round(duration_sec * 1_000_000))
        segment = {
            "path": "clip.mp4",
            "source_start_us": 0,
            "source_duration_us": duration_us,
            "target_start_us": int(round(target_start_sec * 1_000_000)),
            "target_duration_us": duration_us,
        }
        segment.update(extra)
        return segment

    def _rhythm_plan(self, main_segments: list[dict], broll_segments: list[dict]) -> dict:
        tracks: list[dict] = [{"name": "main", "segments": main_segments}]
        if broll_segments:
            tracks.append({"name": "V2_Broll", "segments": broll_segments})
        return {
            "schema_version": "1.0",
            "draft_name": "节奏质检测试",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": tracks,
            "subtitles": [],
        }

    def test_aroll_long_uncovered_and_low_broll_coverage_warn(self) -> None:
        main_segments = [
            self._rhythm_segment(index * 2.0, 2.0) for index in range(6)
        ]
        main_segments.append(self._rhythm_segment(12.0, 0.76))
        main_segments.append(self._rhythm_segment(13.0, 3.0))
        plan = self._rhythm_plan(
            main_segments,
            [self._rhythm_segment(13.0, 3.0, mute=True)],
        )
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("采访区纯露脸空窗提示", joined)
        self.assertIn("0.00s–12.76s（12.76s）", joined)
        self.assertIn("采访区 B-roll 覆盖率偏低提示", joined)
        self.assertIn("15.76s", joined)
        self.assertIn("19.0%", joined)

    def test_aroll_flash_face_sandwiched_and_head_cut_warn(self) -> None:
        advice = "建议将后段 B-roll 向前推合覆盖，或拉宽露脸至 >= 3.5s 完整建立"
        sandwiched_plan = self._rhythm_plan(
            [self._rhythm_segment(0.0, 5.0)],
            [
                self._rhythm_segment(0.0, 2.0, mute=True),
                self._rhythm_segment(3.18, 1.82, mute=True),
            ],
        )
        result = self._validate(sandwiched_plan)
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertIn("A-roll 极短闪脸提示", joined)
        self.assertIn("2.00s–3.18s（1.18s）", joined)
        self.assertIn(advice, joined)

        head_cut_plan = self._rhythm_plan(
            [
                self._rhythm_segment(0.0, 3.0),
                self._rhythm_segment(3.0, 5.0),
            ],
            [self._rhythm_segment(4.5, 3.5, mute=True)],
        )
        head_result = self._validate(head_cut_plan)
        self.assertTrue(head_result.ok, head_result.errors)
        head_joined = "\n".join(head_result.warnings)
        self.assertIn("A-roll 极短闪脸提示", head_joined)
        self.assertIn("3.00s–4.50s（1.50s）", head_joined)
        self.assertIn(advice, head_joined)

    def test_normal_rhythm_and_muted_v1_no_rhythm_warnings(self) -> None:
        normal_plan = self._rhythm_plan(
            [
                self._rhythm_segment(0.0, 4.0),
                self._rhythm_segment(4.0, 4.0),
                self._rhythm_segment(8.0, 4.0),
            ],
            [
                self._rhythm_segment(0.0, 4.0, mute=True),
                self._rhythm_segment(4.0, 4.0, mute=True),
                self._rhythm_segment(8.0, 2.0, mute=True),
            ],
        )
        result = self._validate(normal_plan)
        self.assertTrue(result.ok, result.errors)
        joined = "\n".join(result.warnings)
        self.assertNotIn("采访区纯露脸空窗提示", joined)
        self.assertNotIn("采访区 B-roll 覆盖率偏低提示", joined)
        self.assertNotIn("A-roll 极短闪脸提示", joined)

        muted_plan = self._rhythm_plan(
            [
                self._rhythm_segment(0.0, 5.0, mute=True),
                self._rhythm_segment(5.0, 5.0, mute=True),
                self._rhythm_segment(10.0, 5.0, mute=True),
            ],
            [],
        )
        muted_result = self._validate(muted_plan)
        self.assertTrue(muted_result.ok, muted_result.errors)
        muted_joined = "\n".join(muted_result.warnings)
        self.assertNotIn("采访区纯露脸空窗提示", muted_joined)
        self.assertNotIn("采访区 B-roll 覆盖率偏低提示", muted_joined)
        self.assertNotIn("A-roll 极短闪脸提示", muted_joined)


if __name__ == "__main__":
    unittest.main()
