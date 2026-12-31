#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plain_draft/cli.py build 回执增强纯 Mock 单测。

覆盖：backlit_underexposed 并入曝光待调候选、lufs_spread_warning 透传到 build 回执、
validate --motion-report 越界 WARN，以及不传新参数时的向后兼容。
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plain_draft import cli  # noqa: E402
from scripts.plain_draft import plan as pm  # noqa: E402


class TestCliBuildReports(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)
        self.media = self.tmp / "clip.mp4"
        self.media.write_bytes(b"fake-video-bytes")
        self.infos = {
            str(self.media.resolve()): {
                "duration_us": 5_000_000,
                "width": 1080,
                "height": 1920,
                "has_audio": True,
                "fps": 30.0,
                "file_size_bytes": 16,
            }
        }

    def prober(self, abs_path: str) -> dict:
        return dict(self.infos[str(Path(abs_path).resolve())])

    def _plan(self, **segment_extra: object) -> dict:
        segment = {
            "path": "clip.mp4",
            "source_start_us": 0,
            "source_duration_us": 2_000_000,
            "target_start_us": 0,
            "name": "背光镜头",
        }
        segment.update(segment_extra)
        return {
            "schema_version": "1.0",
            "draft_name": "回执测试草稿",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": [
                {"name": "main", "segments": [segment]},
            ],
            "subtitles": [],
        }

    def _write_json(self, name: str, payload: object) -> Path:
        path = self.tmp / name
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _build_argv(
        self,
        plan_path: Path,
        out_name: str,
        *,
        as_json: bool = True,
        extra: list[str] | None = None,
    ) -> list[str]:
        out_dir = self.tmp / out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        root_dir = self.tmp / (out_name + "_root")
        root_dir.mkdir(parents=True, exist_ok=True)
        argv = [
            "build",
            str(plan_path),
            "--base-dir",
            str(self.tmp),
            "--output-parent",
            str(out_dir),
            "--draft-root",
            str(root_dir),
        ]
        if as_json:
            argv.append("--json")
        if extra:
            argv.extend(extra)
        return argv

    def _motion_report(self, *, backlit: bool) -> dict:
        return {
            "items": [
                {
                    "path": "clip.mp4",
                    "duration": 5.0,
                    "skipped_long": False,
                    "skipped_excluded": False,
                    "stability_score": 80.0,
                    "backlit_underexposed": backlit,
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
            ]
        }

    def test_backlit_underexposed_merged_into_exposure_candidates(self) -> None:
        plan_path = self._write_json("plan.json", self._plan())
        motion_path = self._write_json(
            "motion.json", self._motion_report(backlit=True)
        )

        code, out, err = self._run_cli(
            self._build_argv(
                plan_path,
                "backlit_json_out",
                extra=["--motion-report", str(motion_path)],
            )
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        pending = payload["pending_refinements"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["name"], "背光镜头")
        self.assertTrue(
            any("backlit_underexposed" in reason for reason in pending[0]["reasons"]),
            pending[0],
        )
        exposure = payload["refinement_guidance"]["exposure"]
        self.assertEqual(exposure["count"], 1)
        self.assertEqual(exposure["items"][0]["name"], "背光镜头")
        self.assertIn("阴影", pending[0].get("action_hint", ""))
        self.assertIn("光感", pending[0].get("action_hint", ""))
        self.assertIn("亮屏", pending[0].get("action_hint", ""))

        code, text_out, err = self._run_cli(
            self._build_argv(
                plan_path,
                "backlit_text_out",
                as_json=False,
                extra=["--motion-report", str(motion_path)],
            )
        )
        self.assertEqual(code, 0, err)
        self.assertIn("曝光待调片段分流（共 1 个", text_out)
        self.assertIn("背光镜头", text_out)
        self.assertIn("阴影/光感", text_out)
        self.assertIn("避免拉爆亮屏", text_out)

    def test_segment_exposure_alert_backlit_without_motion_report(self) -> None:
        plan_path = self._write_json(
            "plan_alert.json",
            self._plan(exposure_alert="backlit_underexposed"),
        )
        code, out, err = self._run_cli(
            self._build_argv(plan_path, "alert_out")
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        exposure = payload["refinement_guidance"]["exposure"]
        self.assertEqual(exposure["count"], 1)
        self.assertIn("阴影/光感", exposure["items"][0].get("action_hint", ""))

    def test_lufs_spread_warning_passthrough_to_build_receipt(self) -> None:
        plan_path = self._write_json("plan.json", self._plan())
        loudness_path = self._write_json(
            "loudness.json",
            {
                "measurement_scope": "plan_segments",
                "lufs_spread_warning": True,
                "lufs_spread_db": 3.2,
                "tp_limited_segments": [
                    {
                        "segment_index": 0,
                        "path": "clip.mp4",
                        "start_sec": 0.0,
                        "duration_sec": 2.0,
                        "post_gain_lufs": -17.2,
                        "diff_from_max_db": 3.2,
                    }
                ],
                "advice_zh": "应用安全增益后各段响度极差 3.2 dB。",
            },
        )

        code, out, err = self._run_cli(
            self._build_argv(
                plan_path,
                "loud_json_out",
                extra=["--loudness-report", str(loudness_path)],
            )
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["lufs_spread_warning"], True)
        self.assertEqual(payload["lufs_spread_db"], 3.2)
        self.assertEqual(len(payload["tp_limited_segments"]), 1)
        self.assertEqual(
            payload["tp_limited_segments"][0]["path"], "clip.mp4"
        )
        self.assertEqual(len(payload["delivery_checklist"]), 4)
        extra_item = payload["delivery_checklist"][-1]
        self.assertIn("clip.mp4", extra_item)
        self.assertIn("偏轻", extra_item)
        self.assertIn("人声响度统一", extra_item)
        self.assertIn("压限", extra_item)

        code, text_out, err = self._run_cli(
            self._build_argv(
                plan_path,
                "loud_text_out",
                as_json=False,
                extra=["--loudness-report", str(loudness_path)],
            )
        )
        self.assertEqual(code, 0, err)
        self.assertIn("交付提醒（共 4 项）", text_out)
        self.assertIn("clip.mp4", text_out)
        self.assertIn("人声响度统一", text_out)
        self.assertIn("压限", text_out)

    def test_validate_motion_report_out_of_bounds_warn_ok_true(self) -> None:
        plan_path = self._write_json(
            "plan_oob.json",
            self._plan(source_duration_us=5_000_000),
        )
        motion_path = self._write_json(
            "motion_oob.json",
            {
                "results": {
                    "clip.mp4": {
                        "path": "clip.mp4",
                        "duration": 5.0,
                        "skipped_long": False,
                        "skipped_excluded": False,
                        "stability_score": 80.0,
                        "backlit_underexposed": False,
                        "virtual_segments": [
                            {
                                "phase_type": "static",
                                "start_sec": 0.0,
                                "end_sec": 2.0,
                                "safe_start_sec": 0.28,
                                "safe_end_sec": 1.72,
                                "exposure_rank": 1,
                                "stability_score": 90.0,
                                "is_complete_motion": False,
                            },
                            {
                                "phase_type": "transition",
                                "start_sec": 2.0,
                                "end_sec": 5.0,
                                "safe_start_sec": None,
                                "safe_end_sec": None,
                                "exposure_rank": 2,
                                "stability_score": 60.0,
                                "is_complete_motion": False,
                            },
                        ],
                    }
                }
            },
        )
        code, out, err = self._run_cli(
            [
                "validate",
                str(plan_path),
                "--base-dir",
                str(self.tmp),
                "--motion-report",
                str(motion_path),
                "--json",
            ]
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        joined = "\n".join(payload["warnings"])
        self.assertIn("纯相位越界提示", joined)
        self.assertIn("transition", joined)

    def test_validate_asr_report_warn_ok_true(self) -> None:
        plan_path = self._write_json(
            "plan_asr.json",
            self._plan(source_start_us=1_000_000, source_duration_us=2_000_000),
        )
        asr_path_1 = self._write_json(
            "asr_1.json",
            {
                "path": "clip.mp4",
                "words": [{"word": "采访", "start_sec": 0.95, "end_sec": 1.05}],
            },
        )
        asr_path_2 = self._write_json(
            "asr_2.json",
            {
                "path": "clip.mp4",
                "words": [{"word": "结尾", "start_sec": 2.95, "end_sec": 3.05}],
            },
        )
        code, out, err = self._run_cli(
            [
                "validate",
                str(plan_path),
                "--base-dir",
                str(self.tmp),
                "--asr-report",
                str(asr_path_1),
                "--asr-report",
                str(asr_path_2),
                "--json",
            ]
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        joined = "\n".join(payload["warnings"])
        self.assertIn("ASR 吃字提示", joined)
        self.assertIn("采访", joined)
        self.assertIn("结尾", joined)
        self.assertIn("snap", joined)

    def test_build_receipt_and_handoff_map_file(self) -> None:
        plan_path = self._write_json("plan_handoff.json", self._plan())
        code, out, err = self._run_cli(
            self._build_argv(plan_path, "handoff_json_out")
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["handoff_map_path"])
        handoff_path = Path(payload["handoff_map_path"])
        self.assertTrue(handoff_path.is_file())
        self.assertEqual(handoff_path.name, "handoff_map.json")
        self.assertEqual(
            handoff_path.parent.resolve(),
            Path(payload["output_dir"]).resolve(),
        )
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        self.assertEqual(handoff["draft_name"], payload["draft_name"])
        self.assertEqual(handoff["draft_id"], payload["draft_id"])
        self.assertEqual(
            handoff["video_tracks"][0]["segments"][0]["name"], "背光镜头"
        )
        self.assertEqual(
            handoff["pending_refinements"], payload["pending_refinements"]
        )

        code, text_out, err = self._run_cli(
            self._build_argv(plan_path, "handoff_text_out", as_json=False)
        )
        self.assertEqual(code, 0, err)
        self.assertIn("交接地图：", text_out)
        self.assertIn("handoff_map.json", text_out)

    def test_build_backlit_refreshes_handoff_pending(self) -> None:
        plan_path = self._write_json(
            "plan_handoff_backlit.json", self._plan()
        )
        motion_path = self._write_json(
            "motion_handoff.json", self._motion_report(backlit=True)
        )
        code, out, err = self._run_cli(
            self._build_argv(
                plan_path,
                "handoff_backlit_out",
                extra=["--motion-report", str(motion_path)],
            )
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        handoff_path = Path(payload["handoff_map_path"])
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        self.assertEqual(len(handoff["pending_refinements"]), 1)
        self.assertEqual(
            handoff["pending_refinements"], payload["pending_refinements"]
        )
        self.assertTrue(
            any(
                "backlit_underexposed" in reason
                for reason in handoff["pending_refinements"][0]["reasons"]
            )
        )

    def test_build_without_new_params_backward_compatible(self) -> None:
        plan_path = self._write_json("plan.json", self._plan())
        code, out, err = self._run_cli(
            self._build_argv(plan_path, "compat_out")
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(len(payload["delivery_checklist"]), 3)
        self.assertNotIn("lufs_spread_warning", payload)
        self.assertEqual(payload["pending_refinements"], [])
        self.assertEqual(payload["refinement_guidance"]["exposure"]["count"], 0)


    def test_schema_text_and_json(self) -> None:
        code, out, err = self._run_cli(["schema"])
        self.assertEqual(code, 0, err)
        for token in (
            "volume_db",
            "禁用 gain_db",
            "audio_gain_db",
            "auto_landscape_fill",
            "export_range",
            "互斥",
            "backup_pool",
            "visible: false",
            "6.0",
            "-0.78",
            "10.0",
            "-0.55",
            "schema_version",
        ):
            self.assertIn(token, out)

        code, out, err = self._run_cli(["schema", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["schema_version"], pm.SCHEMA_VERSION)
        self.assertIn("volume_db", payload["segment_allowed_keys"])
        self.assertNotIn("gain_db", payload["segment_allowed_keys"])
        self.assertIn("auto_landscape_fill", payload["segment_allowed_keys"])
        self.assertTrue(payload["export_range_rule"]["mutually_exclusive"])
        self.assertEqual(
            payload["export_range_rule"]["choose_one_of"],
            [["duration_sec", "duration_us"], ["end_sec", "end_us"]],
        )
        conventions = "\n".join(payload["track_and_backup_conventions"])
        self.assertIn("backup_pool", conventions)
        self.assertIn("visible: false", conventions)
        self.assertIn("V1", conventions)
        self.assertIn("V2+", conventions)
        self.assertEqual(
            payload["subtitle_defaults"]["landscape_16_9"],
            {"font_size": 6.0, "transform_y": -0.78},
        )
        self.assertEqual(
            payload["subtitle_defaults"]["portrait_9_16"],
            {"font_size": 10.0, "transform_y": -0.55},
        )
        self.assertEqual(
            payload["subtitle_defaults"]["default_transform_y"],
            pm.DEFAULT_SUBTITLE_TRANSFORM_Y,
        )
        example = payload["minimal_example"]
        self.assertEqual(example["schema_version"], pm.SCHEMA_VERSION)
        self.assertIn("video_tracks", example)
        self.assertIn("subtitles", example)
        self.assertIn("export_range", example)

    def test_build_motion_report_excludes_hidden_and_backup_pool(self) -> None:
        for name in ("main.mp4", "backup.mp4"):
            path = self.tmp / name
            path.write_bytes(b"fake-video-bytes")
            self.infos[str(path.resolve())] = {
                "duration_us": 5_000_000,
                "width": 1080,
                "height": 1920,
                "has_audio": True,
                "fps": 30.0,
                "file_size_bytes": 16,
            }

        def seg(
            path: str,
            start_us: int,
            duration_us: int,
            target_start_us: int,
            **extra: object,
        ) -> dict:
            segment = {
                "path": path,
                "source_start_us": start_us,
                "source_duration_us": duration_us,
                "target_start_us": target_start_us,
            }
            segment.update(extra)
            return segment

        plan = {
            "schema_version": "1.0",
            "draft_name": "隐藏备胎过滤草稿",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "main",
                    "segments": [
                        seg("main.mp4", 0, 1_000_000, 0, name="正片主镜"),
                        seg(
                            "backup.mp4", 0, 1_000_000, 1_000_000,
                            name="同轨隐藏备胎", visible=False,
                        ),
                        seg(
                            "backup.mp4", 0, 1_000_000, 2_000_000,
                            name="右侧备选池",
                        ),
                    ],
                },
                {
                    "name": "hidden_overlay",
                    "visible": False,
                    "segments": [
                        seg("backup.mp4", 0, 1_000_000, 0, name="隐藏轨备胎")
                    ],
                },
                {
                    "name": "backup_pool",
                    "role": "backup_pool",
                    "segments": [
                        seg("backup.mp4", 0, 1_000_000, 0, name="备选池轨片段")
                    ],
                },
            ],
            "subtitles": [],
            "export_range": {"start_sec": 0, "duration_sec": 2},
        }
        plan_path = self._write_json("plan_hidden.json", plan)

        def record(path: str, backlit: bool) -> dict:
            return {
                "path": path,
                "duration": 5.0,
                "skipped_long": False,
                "skipped_excluded": False,
                "stability_score": 80.0,
                "backlit_underexposed": backlit,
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

        motion_path = self._write_json(
            "motion_hidden.json",
            {
                "items": [
                    record("main.mp4", False),
                    record("backup.mp4", True),
                ]
            },
        )
        code, out, err = self._run_cli(
            self._build_argv(
                plan_path,
                "hidden_filter_out",
                extra=["--motion-report", str(motion_path)],
            )
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["pending_refinements"], [])
        self.assertEqual(
            payload["refinement_guidance"]["exposure"]["count"], 0
        )
        handoff = json.loads(
            Path(payload["handoff_map_path"]).read_text(encoding="utf-8")
        )
        self.assertEqual(handoff["pending_refinements"], [])
        self.assertEqual(
            handoff["pending_refinements"], payload["pending_refinements"]
        )


if __name__ == "__main__":
    unittest.main()
