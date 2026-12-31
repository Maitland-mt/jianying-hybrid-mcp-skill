#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plain_draft/snap.py 离线单测（100% 离线、零联网、零真实媒体）。

覆盖：
1. A 采访刀口防吃字 + V1/字幕/V2/export_range/右侧备选联动顺移；
2. B 画面避抽动与纯相位修边（含静音 V2、oscillating 平移、无稳段不删换）；
3. C 右侧备选池动态灌装（设备分组、时间分桶、连拍去重、动态配额、轮取）；
4. 防覆盖、CLI snap 子命令与纯标准库 AST 检查。
"""

from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import os
import subprocess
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
from scripts.plain_draft.guards import PlainDraftError  # noqa: E402
from scripts.plain_draft.snap import (  # noqa: E402
    snap_and_write_plan,
    snap_edit_plan,
)

CLI_PATH = REPO_ROOT / "scripts" / "plain_draft" / "cli.py"
SNAP_PATH = REPO_ROOT / "scripts" / "plain_draft" / "snap.py"


def _seg(path: str, src_start: float, src_dur: float, tgt_start: float, **extra: object) -> dict:
    seg: dict = {
        "path": path,
        "source_start_sec": src_start,
        "source_duration_sec": src_dur,
        "target_start_sec": tgt_start,
        "target_duration_sec": src_dur,
    }
    seg.update(extra)
    return seg


def _plan(tracks: list[dict], subtitles: list[dict] | None = None, export_range: dict | None = None) -> dict:
    plan: dict = {
        "schema_version": "1.0",
        "draft_name": "snap单测草稿",
        "canvas": {"width": 1080, "height": 1920},
        "fps": 30,
        "video_tracks": tracks,
        "subtitles": list(subtitles or []),
    }
    if export_range is not None:
        plan["export_range"] = export_range
    return plan


def _track(name: str, segments: list[dict], **extra: object) -> dict:
    track: dict = {"name": name, "segments": segments}
    track.update(extra)
    return track


def _prober(abs_path: str) -> dict:
    return {
        "duration_us": 600_000_000,
        "width": 1920,
        "height": 1080,
        "has_audio": True,
        "fps": 30.0,
        "file_size_bytes": 16,
    }


class SnapTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)

    def _write_json(self, name: str, payload: object) -> Path:
        path = self.tmp / name
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def _assert_valid(self, plan_doc: dict) -> None:
        for track in plan_doc.get("video_tracks") or []:
            if not isinstance(track, dict):
                continue
            for seg in track.get("segments") or []:
                if not isinstance(seg, dict):
                    continue
                raw = seg.get("path")
                if isinstance(raw, str) and raw.strip():
                    candidate = Path(raw)
                    if not candidate.is_absolute():
                        candidate = self.tmp / candidate
                    if not candidate.exists():
                        candidate.write_bytes(b"fake-media")
        result = pm.validate_edit_plan(
            plan_doc, media_prober=_prober, base_dir=str(self.tmp)
        )
        self.assertTrue(result.ok, result.errors)


# ============================================================ A 采访防吃字


class TestAsrSnap(SnapTestBase):
    def _asr_report(self) -> dict:
        return {
            "path": "clip0.mp4",
            "duration": 20.0,
            "segments": [
                {
                    "words": [
                        {"word": "大家", "start_sec": 1.0, "end_sec": 1.4},
                        {"word": "好", "start_sec": 1.4, "end_sec": 1.8},
                        {"word": "然后", "start_sec": 3.0, "end_sec": 3.5},
                        {"word": "那么", "start_sec": 3.5, "end_sec": 4.0},
                    ],
                    "word_gaps": [{"valley_sec": 1.95}],
                    "snapped_start_sec": 0.9,
                    "snapped_end_sec": 4.1,
                }
            ],
            "word_gaps": [{"valley_sec": 0.9}],
            "cut_points": [{"start": 4.1, "end": 4.5}],
        }

    def _base_plan(self) -> dict:
        return _plan(
            tracks=[
                _track(
                    "main",
                    [
                        _seg("clip0.mp4", 1.2, 2.5, 0.0, name="采访一"),
                        _seg("clip1.mp4", 10.0, 2.5, 2.5, name="采访二"),
                        _seg(
                            "backup.mp4",
                            0.0,
                            2.0,
                            5.5,
                            role="backup_pool",
                            mute=True,
                            name="手动备选",
                        ),
                    ],
                ),
                _track(
                    "overlay",
                    [_seg("broll.mp4", 0.0, 1.0, 3.0, mute=True, name="V2空镜")],
                ),
            ],
            subtitles=[
                {"text": "第一句", "target_start_sec": 0.5, "target_duration_sec": 0.5},
                {"text": "第二句", "target_start_sec": 2.6, "target_duration_sec": 0.6},
            ],
            export_range={"start_sec": 0.0, "duration_sec": 5.0},
        )

    def test_in_left_and_out_right_expand_with_tail_word(self) -> None:
        plan = self._base_plan()
        original = copy.deepcopy(plan)
        snapped, receipt = snap_edit_plan(plan, asr_reports=[self._asr_report()])

        # 不修改调用方传入对象
        self.assertEqual(plan, original)

        seg0 = snapped["video_tracks"][0]["segments"][0]
        # 入点 1.2 落在「大家」内部 -> 向左扩到谷底 0.9
        self.assertAlmostEqual(seg0["source_start_sec"], 0.9, places=3)
        # 出点 3.7 落在尾词「那么」(3.5-4.0) 内部 -> 向右扩到谷底 4.1（严禁向左截断）
        self.assertAlmostEqual(seg0["source_duration_sec"], 3.2, places=3)
        self.assertAlmostEqual(seg0["source_start_sec"] + seg0["source_duration_sec"], 4.1, places=3)
        self.assertNotIn("source_start_us", seg0)
        self.assertNotIn("source_duration_us", seg0)

        adj = receipt["asr"]["adjustments"][0]
        self.assertEqual(adj["left_word"], "大家")
        self.assertEqual(adj["right_word"], "那么")
        self.assertAlmostEqual(adj["left_expand_sec"], 0.3, places=3)
        self.assertAlmostEqual(adj["right_expand_sec"], 0.4, places=3)
        self.assertFalse(adj["clamped_left"])
        self.assertFalse(adj["clamped_right"])

    def test_reflow_subtitles_v2_export_and_backups(self) -> None:
        snapped, receipt = snap_edit_plan(self._base_plan(), asr_reports=self._asr_report())
        main_segs = snapped["video_tracks"][0]["segments"]
        seg0, seg1, backup = main_segs[0], main_segs[1], main_segs[2]

        # V1 正片无缝顺移
        self.assertAlmostEqual(seg0["target_start_sec"], 0.0, places=3)
        self.assertAlmostEqual(seg0["target_duration_sec"], 3.2, places=3)
        self.assertAlmostEqual(seg1["target_start_sec"], 3.2, places=3)
        self.assertAlmostEqual(seg1["target_duration_sec"], 2.5, places=3)
        self.assertAlmostEqual(seg1["target_start_sec"] + seg1["target_duration_sec"], 5.7, places=3)

        # 字幕锁定说话原声：seg0 内字幕 +left_expand(0.3)，seg1 内字幕 +累计偏移(0.7)
        subs = snapped["subtitles"]
        self.assertAlmostEqual(subs[0]["target_start_sec"], 0.8, places=3)
        self.assertAlmostEqual(subs[1]["target_start_sec"], 3.3, places=3)

        # V2 按旧位置所在 V1 段累计偏移顺移
        v2 = snapped["video_tracks"][1]["segments"][0]
        self.assertAlmostEqual(v2["target_start_sec"], 3.7, places=3)

        # export_range 按新 V1 正片末尾更新，旧 end 字段移除
        er = snapped["export_range"]
        self.assertAlmostEqual(er["duration_sec"], 5.7, places=3)
        self.assertNotIn("end_sec", er)
        self.assertNotIn("end_us", er)

        # 右侧已有备选保持原 0.5s 间隙整体右移到 5.7+0.5=6.2
        self.assertAlmostEqual(backup["target_start_sec"], 6.2, places=3)
        self.assertAlmostEqual(receipt["asr"]["backups_shifted_sec"], 0.7, places=3)

        self.assertEqual(receipt["asr"]["subtitles_shifted"], 2)
        self.assertEqual(receipt["asr"]["v2_shifted"], 1)
        self.assertTrue(receipt["asr"]["export_range_updated"])
        self._assert_valid(snapped)

    def test_single_side_shift_clamped_to_max_asr_shift(self) -> None:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [_seg("clip.mp4", 1.5, 2.0, 0.0, name="封顶测试")],
                )
            ]
        )
        report = {
            "path": "clip.mp4",
            "segments": [
                {
                    "words": [
                        {"word": "甲", "start_sec": 1.0, "end_sec": 2.0},
                        {"word": "乙", "start_sec": 3.0, "end_sec": 4.5},
                    ]
                }
            ],
        }
        snapped, receipt = snap_edit_plan(
            plan, asr_reports=[report], max_asr_shift_sec=0.2
        )
        seg = snapped["video_tracks"][0]["segments"][0]
        self.assertAlmostEqual(seg["source_start_sec"], 1.3, places=3)
        self.assertAlmostEqual(seg["source_duration_sec"], 2.4, places=3)
        adj = receipt["asr"]["adjustments"][0]
        self.assertTrue(adj["clamped_left"])
        self.assertTrue(adj["clamped_right"])
        self.assertLessEqual(adj["left_expand_sec"], 0.2 + 1e-9)
        self.assertLessEqual(adj["right_expand_sec"], 0.2 + 1e-9)

    def test_exit_cut_on_connector_word_expands_right_not_truncates(self) -> None:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [_seg("clip.mp4", 0.0, 3.2, 0.0, name="连词尾")],
                )
            ]
        )
        report = {
            "path": "clip.mp4",
            "duration": 10.0,
            "segments": [
                {
                    "words": [
                        {"word": "好的", "start_sec": 0.5, "end_sec": 2.5},
                        {"word": "然后", "start_sec": 2.8, "end_sec": 3.4},
                    ]
                }
            ],
            "word_gaps": [{"valley_sec": 3.55}],
        }
        snapped, _receipt = snap_edit_plan(plan, asr_reports=[report])
        seg = snapped["video_tracks"][0]["segments"][0]
        new_end = seg["source_start_sec"] + seg["source_duration_sec"]
        self.assertGreaterEqual(new_end, 3.4)
        self.assertAlmostEqual(new_end, 3.55, places=3)


# ============================================================ B 画面避抽动


class TestMotionSnap(SnapTestBase):
    def _motion_report(self) -> dict:
        return {
            "videos": [
                {
                    "path": "interview.mp4",
                    "duration": 10.0,
                    "skipped_long": False,
                    "skipped_excluded": False,
                    "stability_score": 50.0,
                    "virtual_segments": [
                        {"phase_type": "oscillating", "start_sec": 0.0, "end_sec": 4.0},
                        {
                            "phase_type": "static",
                            "start_sec": 5.0,
                            "end_sec": 9.0,
                            "safe_start_sec": 5.0,
                            "safe_end_sec": 9.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                    ],
                },
                {
                    "path": "broll_v1.mp4",
                    "duration": 10.0,
                    "skipped_long": False,
                    "skipped_excluded": False,
                    "virtual_segments": [
                        {
                            "phase_type": "static",
                            "start_sec": 0.0,
                            "end_sec": 2.2,
                            "safe_start_sec": 1.0,
                            "safe_end_sec": 2.0,
                            "stability_score": 85.0,
                            "exposure_rank": 1,
                        },
                        {"phase_type": "transition", "start_sec": 2.0, "end_sec": 3.5},
                    ],
                },
                {
                    "path": "osc_v2.mp4",
                    "duration": 16.0,
                    "virtual_segments": [
                        {"phase_type": "oscillating", "start_sec": 0.0, "end_sec": 4.0},
                        {
                            "phase_type": "static",
                            "start_sec": 5.0,
                            "end_sec": 9.0,
                            "safe_start_sec": 5.0,
                            "safe_end_sec": 9.0,
                            "stability_score": 80.0,
                            "exposure_rank": 2,
                        },
                        {
                            "phase_type": "pan",
                            "start_sec": 10.0,
                            "end_sec": 15.0,
                            "safe_start_sec": 10.0,
                            "safe_end_sec": 15.0,
                            "stability_score": 95.0,
                            "exposure_rank": 1,
                        },
                    ],
                },
                {
                    "path": "mild_v2.mp4",
                    "duration": 10.0,
                    "virtual_segments": [
                        {
                            "phase_type": "static",
                            "start_sec": 0.5,
                            "end_sec": 3.0,
                            "safe_start_sec": 0.5,
                            "safe_end_sec": 3.0,
                            "stability_score": 88.0,
                            "exposure_rank": 1,
                        },
                        {"phase_type": "transition", "start_sec": 3.0, "end_sec": 4.0},
                    ],
                },
                {
                    "path": "unfix.mp4",
                    "duration": 8.0,
                    "virtual_segments": [
                        {"phase_type": "oscillating", "start_sec": 0.0, "end_sec": 8.0}
                    ],
                },
            ]
        }

    def _base_plan(self) -> dict:
        return _plan(
            tracks=[
                _track(
                    "main",
                    [
                        _seg("interview.mp4", 0.0, 4.0, 0.0, name="采访口播"),
                        _seg(
                            "broll_v1.mp4",
                            1.5,
                            2.0,
                            4.0,
                            mute=True,
                            name="V1空镜",
                        ),
                    ],
                ),
                _track(
                    "overlay",
                    [
                        _seg(
                            "osc_v2.mp4",
                            0.0,
                            4.0,
                            0.0,
                            mute=True,
                            volume=0,
                            name="V2静音抽动",
                        ),
                        _seg(
                            "mild_v2.mp4",
                            2.5,
                            1.0,
                            4.0,
                            mute=True,
                            name="V2轻度越界",
                        ),
                        _seg(
                            "unfix.mp4",
                            0.0,
                            4.0,
                            5.0,
                            mute=True,
                            name="V2全抽动",
                        ),
                    ],
                ),
            ],
            subtitles=[
                {"text": "空镜字幕", "target_start_sec": 4.2, "target_duration_sec": 0.5}
            ],
            export_range={"start_sec": 0.0, "duration_sec": 6.0},
        )

    def test_motion_snap_relocate_unfixable_and_asr_voice_skip(self) -> None:
        asr_report = {
            "path": "interview.mp4",
            "segments": [
                {"words": [{"word": "嗨", "start_sec": 0.2, "end_sec": 0.5}]}
            ],
        }
        snapped, receipt = snap_edit_plan(
            self._base_plan(),
            asr_reports=[asr_report],
            motion_report=self._motion_report(),
        )

        # 已被 ASR 对齐的人声 A-roll 必须跳过，不被 Motion 破坏词边界
        interview = snapped["video_tracks"][0]["segments"][0]
        self.assertAlmostEqual(interview["source_start_sec"], 0.0, places=3)
        self.assertAlmostEqual(interview["source_duration_sec"], 4.0, places=3)
        self.assertGreaterEqual(receipt["motion"]["skipped_asr_voice_segments"], 1)

        # V1 空镜轻度越界 -> 修边到稳段 [1.0, 2.0]（长度缩短）
        broll_v1 = snapped["video_tracks"][0]["segments"][1]
        self.assertAlmostEqual(broll_v1["source_start_sec"], 1.0, places=3)
        self.assertAlmostEqual(broll_v1["source_duration_sec"], 1.0, places=3)
        # V1 无缝重排：0-4、4-5，零黑场零重叠
        self.assertAlmostEqual(
            interview["target_start_sec"] + interview["target_duration_sec"],
            broll_v1["target_start_sec"],
            places=3,
        )
        self.assertAlmostEqual(broll_v1["target_start_sec"], 4.0, places=3)
        self.assertAlmostEqual(broll_v1["target_duration_sec"], 1.0, places=3)
        self.assertAlmostEqual(
            snapped["export_range"]["duration_sec"], 5.0, places=3
        )
        # 字幕仍被钳制在所属 V1 段内
        sub = snapped["subtitles"][0]
        self.assertGreaterEqual(sub["target_start_sec"], 4.0 - 1e-6)
        self.assertLessEqual(
            sub["target_start_sec"] + sub["target_duration_sec"], 5.0 + 1e-6
        )

        # 静音 V2 B-roll 同样被核查：整段踩入 oscillating -> 平移到最高稳度纯相位稳段
        overlay = snapped["video_tracks"][1]["segments"]
        osc_v2 = overlay[0]
        self.assertAlmostEqual(osc_v2["source_start_sec"], 10.0, places=3)
        self.assertAlmostEqual(osc_v2["source_duration_sec"], 4.0, places=3)
        self.assertAlmostEqual(osc_v2["target_duration_sec"], 4.0, places=3)

        # 轻度越界 V2 吸附到 safe_end
        mild_v2 = overlay[1]
        self.assertAlmostEqual(mild_v2["source_start_sec"], 2.0, places=3)
        self.assertAlmostEqual(mild_v2["source_duration_sec"], 1.0, places=3)
        self.assertAlmostEqual(mild_v2["target_duration_sec"], 1.0, places=3)

        # 全片无可用稳段：绝不删换素材，原样保留并高亮 unfixable_oscillating
        unfix = overlay[2]
        self.assertEqual(unfix["path"], "unfix.mp4")
        self.assertAlmostEqual(unfix["source_start_sec"], 0.0, places=3)
        self.assertAlmostEqual(unfix["source_duration_sec"], 4.0, places=3)
        unfixable = receipt["unfixable_oscillating"]
        self.assertEqual(len(unfixable), 1)
        self.assertEqual(unfixable[0]["name"], "V2全抽动")
        self.assertEqual(unfixable[0]["track"], "overlay")
        self.assertEqual(unfixable[0]["segment_index"], 2)
        self.assertIn("全片无可用纯相位稳段", unfixable[0]["reason"])
        self.assertIn("请人工换镜", unfixable[0]["reason"])

        actions = {item["path"]: item["action"] for item in receipt["motion"]["adjustments"]}
        self.assertEqual(actions["broll_v1.mp4"], "snapped_to_safe_phase")
        self.assertEqual(actions["osc_v2.mp4"], "relocated_from_oscillating")
        self.assertEqual(actions["mild_v2.mp4"], "snapped_to_safe_phase")
        self.assertNotIn("interview.mp4", actions)
        self.assertNotIn("unfix.mp4", actions)

        # 同轨 V2 零重叠
        timed = sorted(
            (seg["target_start_sec"], seg["target_duration_sec"]) for seg in overlay
        )
        for index in range(1, len(timed)):
            prev_start, prev_dur = timed[index - 1]
            self.assertLessEqual(prev_start + prev_dur, timed[index][0] + 1e-6)

        # V2 源时长与目标时长保持一致
        for seg in overlay:
            self.assertAlmostEqual(
                seg["source_duration_sec"], seg["target_duration_sec"], places=3
            )
        self._assert_valid(snapped)

    def test_skipped_motion_records_are_ignored(self) -> None:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [_seg("long.mp4", 0.0, 4.0, 0.0, name="超长跳过")],
                )
            ]
        )
        motion = {
            "items": [
                {
                    "path": "long.mp4",
                    "duration": 200.0,
                    "skipped_long": True,
                    "skipped_excluded": False,
                    "virtual_segments": [],
                }
            ]
        }
        snapped, receipt = snap_edit_plan(plan, motion_report=motion)
        seg = snapped["video_tracks"][0]["segments"][0]
        self.assertAlmostEqual(seg["source_start_sec"], 0.0, places=3)
        self.assertAlmostEqual(seg["source_duration_sec"], 4.0, places=3)
        self.assertEqual(receipt["motion"]["adjustments"], [])


class TestRevealPanProtection(SnapTestBase):
    def _motion_report(self) -> dict:
        return {
            "videos": [
                {
                    "path": "reveal.mp4",
                    "duration": 10.0,
                    "virtual_segments": [
                        {
                            "phase_type": "static",
                            "start_sec": 0.0,
                            "end_sec": 1.0,
                            "safe_start_sec": 0.0,
                            "safe_end_sec": 1.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                        {
                            "phase_type": "fast_pan",
                            "start_sec": 1.0,
                            "end_sec": 4.0,
                            "safe_start_sec": 1.0,
                            "safe_end_sec": 4.0,
                            "stability_score": 85.0,
                            "exposure_rank": 2,
                            "direction_consistency": 0.95,
                            "direction_reversals": 0,
                            "is_complete_motion": True,
                        },
                        {
                            "phase_type": "static",
                            "start_sec": 4.0,
                            "end_sec": 5.0,
                            "safe_start_sec": 4.0,
                            "safe_end_sec": 5.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                    ],
                },
                {
                    "path": "reveal_osc.mp4",
                    "duration": 10.0,
                    "virtual_segments": [
                        {"phase_type": "oscillating", "start_sec": 0.0, "end_sec": 3.0},
                        {
                            "phase_type": "static",
                            "start_sec": 3.0,
                            "end_sec": 4.0,
                            "safe_start_sec": 3.0,
                            "safe_end_sec": 4.0,
                            "stability_score": 88.0,
                            "exposure_rank": 1,
                        },
                        {
                            "phase_type": "fast_pan",
                            "start_sec": 4.0,
                            "end_sec": 7.0,
                            "safe_start_sec": 4.0,
                            "safe_end_sec": 7.0,
                            "stability_score": 95.0,
                            "exposure_rank": 1,
                            "direction_consistency": 0.95,
                            "direction_reversals": 0,
                            "is_complete_motion": True,
                        },
                        {
                            "phase_type": "static",
                            "start_sec": 7.0,
                            "end_sec": 8.0,
                            "safe_start_sec": 7.0,
                            "safe_end_sec": 8.0,
                            "stability_score": 88.0,
                            "exposure_rank": 1,
                        },
                    ],
                },
                {
                    "path": "shaky_low.mp4",
                    "duration": 10.0,
                    "virtual_segments": [
                        {
                            "phase_type": "static",
                            "start_sec": 0.0,
                            "end_sec": 1.0,
                            "safe_start_sec": 0.0,
                            "safe_end_sec": 1.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                        {
                            "phase_type": "fast_pan",
                            "start_sec": 1.0,
                            "end_sec": 4.0,
                            "safe_start_sec": 1.0,
                            "safe_end_sec": 4.0,
                            "stability_score": 95.0,
                            "exposure_rank": 1,
                            "direction_consistency": 0.5,
                            "direction_reversals": 0,
                            "is_complete_motion": False,
                        },
                        {
                            "phase_type": "static",
                            "start_sec": 4.0,
                            "end_sec": 5.0,
                            "safe_start_sec": 4.0,
                            "safe_end_sec": 5.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                    ],
                },
                {
                    "path": "shaky_rev.mp4",
                    "duration": 10.0,
                    "virtual_segments": [
                        {
                            "phase_type": "static",
                            "start_sec": 0.0,
                            "end_sec": 1.0,
                            "safe_start_sec": 0.0,
                            "safe_end_sec": 1.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                        {
                            "phase_type": "slow_pan",
                            "start_sec": 1.0,
                            "end_sec": 4.0,
                            "safe_start_sec": 1.0,
                            "safe_end_sec": 4.0,
                            "stability_score": 95.0,
                            "exposure_rank": 1,
                            "direction_consistency": 0.95,
                            "direction_reversals": 3,
                            "is_complete_motion": False,
                        },
                        {
                            "phase_type": "static",
                            "start_sec": 4.0,
                            "end_sec": 5.0,
                            "safe_start_sec": 4.0,
                            "safe_end_sec": 5.0,
                            "stability_score": 90.0,
                            "exposure_rank": 1,
                        },
                    ],
                },
            ]
        }

    def test_complete_reveal_pan_preserved_and_shaky_pans_still_snapped(self) -> None:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [
                        _seg("reveal.mp4", 0.0, 5.0, 0.0, name="完整揭示摇镜"),
                        _seg("reveal_osc.mp4", 0.0, 8.0, 5.0, name="摇镜含抽动"),
                        _seg("shaky_low.mp4", 0.0, 5.0, 13.0, name="低一致性晃动"),
                        _seg("shaky_rev.mp4", 0.0, 5.0, 18.0, name="多次折返晃动"),
                    ],
                )
            ],
            export_range={"start_sec": 0.0, "duration_sec": 23.0},
        )
        snapped, receipt = snap_edit_plan(plan, motion_report=self._motion_report())
        segs = snapped["video_tracks"][0]["segments"]

        # 完整起幅 -> 摇镜 -> 落幅 5 秒区间原样保留，绝不裁短为尾部 1 秒静态
        reveal = segs[0]
        self.assertAlmostEqual(reveal["source_start_sec"], 0.0, places=3)
        self.assertAlmostEqual(reveal["source_duration_sec"], 5.0, places=3)
        self.assertAlmostEqual(reveal["target_duration_sec"], 5.0, places=3)

        adjusted_paths = {
            item["path"] for item in receipt["motion"]["adjustments"]
        }
        self.assertNotIn("reveal.mp4", adjusted_paths)

        # 踩入 oscillating 的摇镜仍被平移/修边
        reveal_osc = segs[1]
        self.assertIn("reveal_osc.mp4", adjusted_paths)
        self.assertAlmostEqual(reveal_osc["source_duration_sec"], 3.0, places=3)

        # 低方向一致性 / 多次折返的晃动摇镜仍被修边到稳段
        for idx, path in ((2, "shaky_low.mp4"), (3, "shaky_rev.mp4")):
            seg = segs[idx]
            self.assertIn(path, adjusted_paths)
            self.assertAlmostEqual(seg["source_start_sec"], 1.0, places=3)
            self.assertAlmostEqual(seg["source_duration_sec"], 3.0, places=3)
        self._assert_valid(snapped)


# ============================================================ C 备选池灌装


class TestBackupFill(SnapTestBase):
    def _main_plan(self, duration: float = 30.0, export_range: bool = True) -> dict:
        er = {"start_sec": 0.0, "duration_sec": duration} if export_range else None
        return _plan(
            tracks=[
                _track(
                    "main",
                    [_seg("main.mp4", 0.0, duration, 0.0, name="正片")],
                )
            ],
            export_range=er,
        )

    def _clip(self, path: str, creation_time: object = None, stab: float = 80.0, **extra: object) -> dict:
        clip = {
            "path": path,
            "creation_time": creation_time,
            "duration": 10.0,
            "probe_ok": True,
            "stability_score": stab,
        }
        clip.update(extra)
        return clip

    def _mixed_manifest(self) -> dict:
        return {
            "clips": [
                self._clip("DJI_0001.MP4", "2025-01-01T10:00:00Z", 70.0),
                self._clip("DJI_0002.MP4", "2025-01-01T10:00:30Z", 95.0),
                self._clip("DJI_0003.MP4", "2025-01-01T10:20:00Z", 80.0),
                self._clip("DJI_0004.MP4", "2025-01-01T10:40:00Z", 60.0),
                self._clip("DSC_0001.MP4", "2025-01-01T10:00:05Z", 88.0),
                self._clip("DSC_0002.MP4", "2025-01-01T10:30:00Z", 77.0),
                self._clip("IMG_0001.MP4", None, 82.0, duration=None),
                self._clip("IMG_0002.MP4", None, 82.0, duration=None),
            ]
        }

    def test_fill_backup_disabled_by_default(self) -> None:
        plan = self._main_plan(30.0, export_range=False)
        snapped, receipt = snap_edit_plan(
            plan, manifest_path=self._mixed_manifest()
        )
        self.assertIs(receipt["backup_fill"]["enabled"], False)
        self.assertEqual(receipt["backup_fill"]["added_backup_count"], 0)
        self.assertEqual(len(snapped["video_tracks"][0]["segments"]), 1)
        self.assertNotIn("export_range", snapped)

    def test_device_grouping_buckets_burst_dedupe_and_quota(self) -> None:
        plan = self._main_plan(30.0, export_range=False)
        snapped, receipt = snap_edit_plan(
            plan,
            manifest_path=self._mixed_manifest(),
            fill_backup=True,
        )
        fill = receipt["backup_fill"]
        self.assertIs(fill["enabled"], True)
        # 30s / 5s = 6 条
        self.assertEqual(fill["target_quota"], 6)
        self.assertEqual(fill["added_backup_count"], 6)
        # 连拍 <120s 的 DJI_0001/DJI_0002 只保留最高稳度 DJI_0002
        self.assertEqual(fill["deduped_burst_count"], 1)
        added_paths = [item["path"] for item in fill["added"]]
        self.assertIn("DJI_0002.MP4", added_paths)
        self.assertNotIn("DJI_0001.MP4", added_paths)
        self.assertNotIn("main.mp4", added_paths)

        bucket_names = [bucket["bucket"] for bucket in fill["buckets"]]
        # DJI 3 桶（10:00 连拍簇、10:20、10:40）；DSC 2 桶；IMG 无时间戳 1 桶
        self.assertEqual(
            bucket_names,
            [
                "DJI_bucket_1",
                "DJI_bucket_2",
                "DJI_bucket_3",
                "DSC_bucket_1",
                "DSC_bucket_2",
                "IMG_bucket_1",
            ],
        )
        # 不同设备绝不混比时间戳（DJI 与 DSC 各自独立分桶）
        self.assertIn("DJI_bucket_1", [item["bucket"] for item in fill["added"]])
        self.assertIn("DSC_bucket_1", [item["bucket"] for item in fill["added"]])
        # 各桶均匀轮取：6 个桶各取 1 条
        added_buckets = [item["bucket"] for item in fill["added"]]
        self.assertEqual(len(set(added_buckets)), 6)

        # 自动补齐 export_range 防止备选混入正片
        self.assertAlmostEqual(snapped["export_range"]["duration_sec"], 30.0, places=3)
        # V1 主轨绝不被自动灌装污染，只保留原正片 1 条
        main_segs = snapped["video_tracks"][0]["segments"]
        self.assertEqual(len(main_segs), 1)
        self.assertEqual(main_segs[0]["path"], "main.mp4")
        # 自动灌装写入独立 role == backup_pool 轨道
        backup_tracks = [
            track
            for track in snapped["video_tracks"][1:]
            if track.get("role") == "backup_pool"
        ]
        self.assertEqual(len(backup_tracks), 1)
        self.assertEqual(backup_tracks[0]["name"], "backup_pool")
        self.assertEqual(fill["backup_track"], "backup_pool")
        added_segs = backup_tracks[0]["segments"]
        self.assertEqual(len(added_segs), 6)
        # 起点 = max(正片时长 30, 已有备选最右终点) + 5 = 35，依次无缝顺排
        self.assertAlmostEqual(added_segs[0]["target_start_sec"], 35.0, places=3)
        cursor = 35.0
        for seg in added_segs:
            self.assertAlmostEqual(seg["target_start_sec"], cursor, places=3)
            self.assertIs(seg["mute"], True)
            self.assertIs(seg["auto_landscape_fill"], True)
            self.assertEqual(seg["role"], "backup_pool")
            self.assertTrue(seg["note"].startswith("snap 自动灌装备选（稳度="))
            self.assertGreaterEqual(seg["source_duration_sec"], 3.0)
            self.assertLessEqual(seg["source_duration_sec"], 5.0)
            self.assertAlmostEqual(seg["source_duration_sec"], seg["target_duration_sec"], places=3)
            cursor += seg["target_duration_sec"]
        self._assert_valid(snapped)

    def test_dynamic_quota_60s_90s_and_clamped_by_available(self) -> None:
        clips = []
        base_minutes = 0
        for index in range(1, 25):
            minute = base_minutes + index * 15
            hour = 10 + minute // 60
            minute_rem = minute % 60
            clips.append(
                self._clip(
                    "SONY_{:04d}.MP4".format(index),
                    "2025-01-01T{:02d}:{:02d}:00Z".format(hour, minute_rem),
                    80.0 + index,
                )
            )
        manifest = {"clips": clips}

        for duration, expected in ((60.0, 12), (90.0, 18)):
            plan = self._main_plan(duration, export_range=True)
            _snapped, receipt = snap_edit_plan(
                plan, manifest_path=manifest, fill_backup=True
            )
            fill = receipt["backup_fill"]
            self.assertEqual(fill["target_quota"], expected)
            self.assertEqual(fill["added_backup_count"], expected)

        # 可用候选不足时受总数钳位
        small_manifest = {"clips": clips[:3]}
        _snapped, receipt = snap_edit_plan(
            self._main_plan(30.0),
            manifest_path=small_manifest,
            fill_backup=True,
        )
        self.assertEqual(receipt["backup_fill"]["target_quota"], 6)
        self.assertEqual(receipt["backup_fill"]["added_backup_count"], 3)

    def test_existing_manual_backup_preserved_and_padded(self) -> None:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [
                        _seg("main.mp4", 0.0, 30.0, 0.0, name="正片"),
                        _seg(
                            "manual_backup.mp4",
                            0.0,
                            3.0,
                            35.0,
                            role="backup_pool",
                            mute=True,
                            note="人工备选",
                        ),
                    ],
                )
            ],
            export_range={"start_sec": 0.0, "duration_sec": 30.0},
        )
        clips = [
            self._clip(
                "SONY_{:04d}.MP4".format(i),
                "2025-01-01T{:02d}:{:02d}:00Z".format(10 + (i * 15) // 60, (i * 15) % 60),
                80.0,
            )
            for i in range(1, 11)
        ]
        snapped, receipt = snap_edit_plan(
            plan,
            manifest_path={"clips": clips},
            fill_backup=True,
        )
        fill = receipt["backup_fill"]
        self.assertEqual(fill["existing_backup_count"], 1)
        self.assertEqual(fill["target_quota"], 6)
        self.assertEqual(fill["added_backup_count"], 5)
        manual = snapped["video_tracks"][0]["segments"][1]
        self.assertEqual(manual["path"], "manual_backup.mp4")
        self.assertAlmostEqual(manual["target_start_sec"], 35.0, places=3)
        self.assertEqual(manual["note"], "人工备选")
        # 自动灌装不写入 V1 主轨（仍只有正片 + 历史手动备选 2 条）
        self.assertEqual(len(snapped["video_tracks"][0]["segments"]), 2)
        backup_tracks = [
            track
            for track in snapped["video_tracks"][1:]
            if track.get("role") == "backup_pool"
        ]
        self.assertEqual(len(backup_tracks), 1)
        added = backup_tracks[0]["segments"]
        self.assertEqual(len(added), 5)
        # max(正片 30, 已有 V1 最右备选终点 38) + 5 = 43
        self.assertAlmostEqual(added[0]["target_start_sec"], 43.0, places=3)
        self._assert_valid(snapped)

    def test_existing_independent_backup_track_reused_without_touching_v1(self) -> None:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [_seg("main.mp4", 0.0, 30.0, 0.0, name="正片")],
                ),
                _track(
                    "backup_pool",
                    [
                        _seg(
                            "existing_backup.mp4",
                            0.0,
                            4.0,
                            40.0,
                            role="backup_pool",
                            mute=True,
                            note="已有独立备选",
                        )
                    ],
                    role="backup_pool",
                ),
            ],
            export_range={"start_sec": 0.0, "duration_sec": 30.0},
        )
        clips = [
            self._clip(
                "SONY_{:04d}.MP4".format(i),
                "2025-01-01T{:02d}:{:02d}:00Z".format(10 + (i * 15) // 60, (i * 15) % 60),
                80.0,
            )
            for i in range(1, 11)
        ]
        snapped, receipt = snap_edit_plan(
            plan,
            manifest_path={"clips": clips},
            fill_backup=True,
        )
        fill = receipt["backup_fill"]
        self.assertEqual(fill["existing_backup_count"], 1)
        self.assertEqual(fill["added_backup_count"], 5)
        # 不新建第二条 backup_pool 轨，复用已有独立轨
        backup_tracks = [
            track
            for track in snapped["video_tracks"][1:]
            if track.get("role") == "backup_pool"
        ]
        self.assertEqual(len(backup_tracks), 1)
        self.assertEqual(len(snapped["video_tracks"]), 2)
        self.assertEqual(len(snapped["video_tracks"][0]["segments"]), 1)
        segments = backup_tracks[0]["segments"]
        self.assertEqual(len(segments), 6)
        self.assertEqual(segments[0]["path"], "existing_backup.mp4")
        # max(正片 30, 已有独立备选终点 44) + 5 = 49
        self.assertAlmostEqual(segments[1]["target_start_sec"], 49.0, places=3)
        self._assert_valid(snapped)

    def test_preview_segment_and_candidate_exclusions(self) -> None:
        motion_record = {
            "path": "DJI_0001.MP4",
            "duration": 10.0,
            "stability_score": 90.0,
            "virtual_segments": [
                {
                    "phase_type": "static",
                    "start_sec": 2.0,
                    "end_sec": 9.0,
                    "safe_start_sec": 2.0,
                    "safe_end_sec": 9.0,
                    "stability_score": 90.0,
                    "exposure_rank": 1,
                }
            ],
        }
        manifest = {
            "clips": [
                self._clip("DJI_0001.MP4", "2025-01-01T10:00:00Z", 90.0),
                self._clip("BAD_PROBE.MP4", "2025-01-01T11:00:00Z", 99.0, probe_ok=False),
                self._clip("BAD_LONG.MP4", "2025-01-01T12:00:00Z", 99.0, skipped_long=True),
                self._clip("BAD_EXCL.MP4", "2025-01-01T13:00:00Z", 99.0, skipped_excluded=True),
                self._clip("BAD_OSC.MP4", "2025-01-01T14:00:00Z", 99.0),
            ]
        }
        motion = {
            "videos": [
                motion_record,
                {
                    "path": "BAD_OSC.MP4",
                    "duration": 8.0,
                    "virtual_segments": [
                        {"phase_type": "oscillating", "start_sec": 0.0, "end_sec": 8.0}
                    ],
                },
            ]
        }
        snapped, receipt = snap_edit_plan(
            self._main_plan(30.0),
            manifest_path=manifest,
            motion_report=motion,
            fill_backup=True,
            backup_target_count=10,
        )
        fill = receipt["backup_fill"]
        self.assertEqual(fill["available_count"], 1)
        self.assertEqual(fill["added_backup_count"], 1)
        self.assertEqual(len(snapped["video_tracks"][0]["segments"]), 1)
        backup_track = [
            track
            for track in snapped["video_tracks"][1:]
            if track.get("role") == "backup_pool"
        ][0]
        added = backup_track["segments"][0]
        self.assertEqual(added["path"], "DJI_0001.MP4")
        # 稳段 [2,9] 长 7s，目标 4s：中段靠前起取 -> 2 + (7-4)*0.35 = 3.05
        self.assertAlmostEqual(added["source_start_sec"], 3.05, places=3)
        self.assertAlmostEqual(added["source_duration_sec"], 4.0, places=3)

    def test_media_dir_discovery_and_no_timestamp_fallback(self) -> None:
        media_dir = self.tmp / "media"
        media_dir.mkdir()
        (media_dir / "GOPR0001.MP4").write_bytes(b"fake")
        (media_dir / "notes.txt").write_text("ignore", encoding="utf-8")
        snapped, receipt = snap_edit_plan(
            self._main_plan(30.0),
            media_dir=str(media_dir),
            fill_backup=True,
            backup_target_count=1,
        )
        fill = receipt["backup_fill"]
        self.assertEqual(fill["added_backup_count"], 1)
        self.assertEqual(len(snapped["video_tracks"][0]["segments"]), 1)
        backup_track = [
            track
            for track in snapped["video_tracks"][1:]
            if track.get("role") == "backup_pool"
        ][0]
        added = backup_track["segments"][0]
        self.assertTrue(added["path"].endswith("GOPR0001.MP4"))
        self.assertEqual(added["bucket"], "GOPR_bucket_1")
        # 无 motion 记录且总长未知 -> 回退 0.0 / 3.0
        self.assertAlmostEqual(added["source_start_sec"], 0.0, places=3)
        self.assertAlmostEqual(added["source_duration_sec"], 3.0, places=3)


    def test_independent_backup_track_shifts_with_v1_reflow_not_as_overlay(self) -> None:
        plan = _plan(
            tracks=[
                _track("main", [_seg("clip0.mp4", 1.2, 2.5, 0.0, name="采访")]),
                _track(
                    "backup_pool",
                    [
                        _seg(
                            "pool.mp4",
                            0.0,
                            3.0,
                            5.0,
                            role="backup_pool",
                            mute=True,
                            note="独立备选",
                        )
                    ],
                    role="backup_pool",
                ),
            ],
            export_range={"start_sec": 0.0, "duration_sec": 2.5},
        )
        asr_report = {
            "path": "clip0.mp4",
            "duration": 20.0,
            "segments": [
                {
                    "words": [
                        {"word": "大家", "start_sec": 1.0, "end_sec": 1.4},
                        {"word": "那么", "start_sec": 3.5, "end_sec": 4.0},
                    ],
                    "word_gaps": [{"valley_sec": 4.1}],
                    "snapped_start_sec": 0.9,
                }
            ],
            "word_gaps": [{"valley_sec": 0.9}],
        }
        snapped, receipt = snap_edit_plan(plan, asr_reports=[asr_report])
        self.assertEqual(len(snapped["video_tracks"][0]["segments"]), 1)
        pool_seg = snapped["video_tracks"][1]["segments"][0]
        self.assertAlmostEqual(pool_seg["target_start_sec"], 5.7, places=3)
        self.assertEqual(receipt["asr"]["v2_shifted"], 0)
        self.assertAlmostEqual(receipt["asr"]["backups_shifted_sec"], 0.7, places=3)
        self._assert_valid(snapped)


# ============================================================ 防覆盖 / CLI / 标准库


class TestSnapSafetyAndCli(SnapTestBase):
    def _simple_plan_file(self) -> Path:
        plan = _plan(
            tracks=[
                _track(
                    "main",
                    [_seg("main.mp4", 0.0, 30.0, 0.0, name="正片")],
                )
            ],
        )
        return self._write_json("plan.json", plan)

    def test_snap_and_write_rejects_same_out_path(self) -> None:
        plan_path = self._simple_plan_file()
        before = plan_path.read_bytes()
        with self.assertRaises(PlainDraftError) as ctx:
            snap_and_write_plan(str(plan_path), str(plan_path))
        self.assertIn("拒绝覆盖原初稿", str(ctx.exception))
        self.assertEqual(plan_path.read_bytes(), before)
        if os.name == "nt":
            with self.assertRaises(PlainDraftError):
                snap_and_write_plan(str(plan_path), str(plan_path).upper())

    def test_cli_snap_help_chinese_exit_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "snap", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("snap", proc.stdout)
        self.assertIn("防吃字", proc.stdout)
        self.assertIn("--out", proc.stdout)

    def test_cli_snap_json_and_text_receipt(self) -> None:
        plan_path = self._simple_plan_file()
        original_bytes = plan_path.read_bytes()
        manifest_path = self._write_json(
            "manifest.json",
            {
                "clips": [
                    {
                        "path": "DJI_0001.MP4",
                        "creation_time": "2025-01-01T10:00:00Z",
                        "duration": 10.0,
                        "probe_ok": True,
                        "stability_score": 90.0,
                    },
                    {
                        "path": "DJI_0002.MP4",
                        "creation_time": "2025-01-01T10:30:00Z",
                        "duration": 10.0,
                        "probe_ok": True,
                        "stability_score": 85.0,
                    },
                ]
            },
        )
        out_json = self.tmp / "snapped.json"
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(
                [
                    "snap",
                    str(plan_path),
                    "--out",
                    str(out_json),
                    "--manifest",
                    str(manifest_path),
                    "--fill-backup",
                    "--json",
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertIs(payload["ok"], True)
        self.assertEqual(payload["input_plan"], str(plan_path))
        self.assertEqual(payload["output_plan"], str(out_json))
        self.assertEqual(payload["backup_fill"]["added_backup_count"], 2)
        self.assertEqual(payload["unfixable_oscillating"], [])
        self.assertEqual(plan_path.read_bytes(), original_bytes)

        raw = out_json.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r\n", raw)
        written = json.loads(raw.decode("utf-8"))
        self.assertEqual(written["export_range"]["duration_sec"], 30.0)

        out_text = self.tmp / "snapped_text.json"
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(
                [
                    "snap",
                    str(plan_path),
                    "--out",
                    str(out_text),
                    "--manifest",
                    str(manifest_path),
                    "--fill-backup",
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        text_out = stdout.getvalue()
        self.assertIn("ASR 防吃字修边明细", text_out)
        self.assertIn("Motion 避抽动/纯相位修边明细", text_out)
        self.assertIn("unfixable_oscillating 换镜提醒", text_out)
        self.assertIn("右侧备选池灌装统计", text_out)
        self.assertIn("实际追加=2 条", text_out)

    def test_cli_snap_same_out_path_returns_nonzero(self) -> None:
        plan_path = self._simple_plan_file()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(
                ["snap", str(plan_path), "--out", str(plan_path), "--json"]
            )
        self.assertNotEqual(code, 0)
        self.assertIn("拒绝覆盖原初稿", stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertIs(payload["ok"], False)

    def test_snap_module_uses_only_stdlib_and_local_imports(self) -> None:
        tree = ast.parse(SNAP_PATH.read_text(encoding="utf-8"))
        allowed = set(sys.stdlib_module_names) | {
            "__future__",
            "guards",
            "plan",
            "plain_draft",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    continue
                if node.module:
                    imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= allowed, imported - allowed)
        for forbidden in ("numpy", "cv2", "PIL"):
            self.assertNotIn(forbidden, imported)


if __name__ == "__main__":
    unittest.main()
