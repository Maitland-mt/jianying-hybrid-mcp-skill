#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯自研明文草稿引擎命令行入口（100% Python 标准库）。

提供五个子命令：
- validate：只读校验 edit_plan.json；
- build：生成唯一明文草稿目录并写入 5 个标准文件（与 register 彻底解耦，绝不自动登记）；
- inspect：只读判定草稿明文 / 加密 / 损坏 / 缺失状态（绝不解密）；
- register：显式把已生成的明文草稿登记到剪映首页索引（须先彻底退出剪映主程序与托盘
  并经用户明确同意后单独执行，与 build 彻底解耦）；
- snap：对初稿做采访防吃字、画面避抽动与右侧备选池动态灌装（另存新文件，绝不覆盖原初稿）。

设计红线：不提供任何 --force 或覆盖类参数；任何写操作只新建、不覆盖。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

try:
    from .guards import (
        PlainDraftError,
        ensure_utf8_stdio,
        inspect_draft_state,
        write_json,
    )
    from .plan import (
        ALLOWED_EXPORT_RANGE_KEYS,
        ALLOWED_SEGMENT_KEYS,
        ALLOWED_SUBTITLE_KEYS,
        DEFAULT_SUBTITLE_TRANSFORM_Y,
        SCHEMA_VERSION,
        PlanValidationError,
        extract_motion_records,
        find_motion_record,
        load_edit_plan,
        resolve_report_documents,
        validate_edit_plan,
    )
    from .engine import (
        _is_segment_in_visible_export_zone,
        build_and_write_draft,
    )
    from .register import register_draft_to_index
    from .snap import snap_and_write_plan
except ImportError:  # 兼容直接运行 python scripts/plain_draft/cli.py
    _SCRIPTS_DIR = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from plain_draft.guards import (  # type: ignore
        PlainDraftError,
        ensure_utf8_stdio,
        inspect_draft_state,
        write_json,
    )
    from plain_draft.plan import (  # type: ignore
        ALLOWED_EXPORT_RANGE_KEYS,
        ALLOWED_SEGMENT_KEYS,
        ALLOWED_SUBTITLE_KEYS,
        DEFAULT_SUBTITLE_TRANSFORM_Y,
        SCHEMA_VERSION,
        PlanValidationError,
        extract_motion_records,
        find_motion_record,
        load_edit_plan,
        resolve_report_documents,
        validate_edit_plan,
    )
    from plain_draft.engine import (  # type: ignore
        _is_segment_in_visible_export_zone,
        build_and_write_draft,
    )
    from plain_draft.register import register_draft_to_index  # type: ignore
    from plain_draft.snap import snap_and_write_plan  # type: ignore


_STATE_LABELS = {
    "plaintext": "明文草稿（可直接读写）",
    "encrypted": "加密草稿（剪映已加密，仅做只读判定，绝不解密）",
    "corrupted": "损坏草稿（内容无法解析或不完整）",
    "missing": "草稿缺失（找不到草稿目录或 draft_content.json）",
}

STABILIZE_MANUAL_GUIDANCE = (
    "命中 needs_stabilize（疑似高频抖动）：请附局部帧条（4-6 帧连拍）交用户在"
    "剪映客户端右侧面板手动开启「防抖 → 推荐」；v0.3.0 不在 CLI 侧下发防抖。"
)
EXPOSURE_ENGINE2_GUIDANCE = (
    "命中曝光待调候选：请附关键帧截图询问用户是否授权走引擎 2 一行 CLI 调光"
    "（python scripts/mcp_adapter/cli.py polish --clip-desc <片段> "
    "--adjust 光感=<数值> --confirm，可能消耗剪映积分）。"
)

DELIVERY_CHECKLIST = [
    "交付前请检查：① 命中 needs_stabilize 的明显高频抖动片段，列出片段名与时间线秒数"
    "并附局部帧条（4-6 帧连拍），交用户在剪映客户端右侧面板手动开启「防抖 → 推荐」"
    "（v0.3.0 暂禁通过引擎 2 下发防抖）；② 仅命中曝光待调候选"
    "（同场跳差 ≥0.5-0.7 EV 或单镜绝对 ≥1.0 EV）的片段，附关键帧截图询问用户"
    "是否授权走 Engine 2 一行 CLI 调光（python scripts/mcp_adapter/cli.py polish，"
    "可能消耗剪映积分）。",
    "请在剪映中亲自目视与听感复核成片，并手动补充转场与 BGM。",
    "若剪映首页未出现新草稿，请彻底退出剪映主程序与托盘，"
    "并在获得用户明确同意后再运行 cli.py register。",
]


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="纯自研剪映明文草稿引擎命令行工具（只新建、不覆盖，不提供覆盖参数）。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate",
        help="只读校验 edit_plan.json（不写任何文件）",
        description="只读校验剪辑计划 edit_plan.json，输出中文错误明细或 JSON 结果。",
    )
    validate_parser.add_argument("plan_json", help="edit_plan.json 文件路径")
    validate_parser.add_argument("--base-dir", default=None, help="素材相对路径的基准目录")
    validate_parser.add_argument(
        "--motion-report",
        default=None,
        help="关联的 motion.py scan / scan-dir JSON 报告路径（可选，仅非阻塞提示）",
    )
    validate_parser.add_argument(
        "--loudness-report",
        default=None,
        help="关联的 loudness.py JSON 报告路径（可选，仅非阻塞提示）",
    )
    validate_parser.add_argument(
        "--asr-report",
        action="append",
        default=None,
        help="关联的 asr.py JSON 报告路径，支持重复传入，仅非阻塞吃字提示",
    )
    validate_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出校验结果"
    )

    build_parser = subparsers.add_parser(
        "build",
        help="生成唯一明文草稿目录并写入标准草稿文件（绝不覆盖已有草稿）",
        description="校验计划后新建唯一草稿目录并写入 5 个明文草稿文件。",
    )
    build_parser.add_argument("plan_json", help="edit_plan.json 文件路径")
    build_parser.add_argument(
        "--draft-root", default=None, help="剪映草稿根目录（默认自动探测）"
    )
    build_parser.add_argument(
        "--output-parent", default=None, help="新草稿目录的父目录（默认与草稿根目录一致）"
    )
    build_parser.add_argument("--base-dir", default=None, help="素材相对路径的基准目录")
    build_parser.add_argument(
        "--motion-report",
        default=None,
        help="关联的 motion.py scan / scan-dir JSON 报告路径（可选，仅用于回执提示）",
    )
    build_parser.add_argument(
        "--loudness-report",
        default=None,
        help="关联的 loudness.py JSON 报告路径（可选，仅用于回执提示）",
    )
    build_parser.add_argument(
        "--no-verify", action="store_true", help="跳过生成后的草稿自校验"
    )
    build_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出生成结果"
    )

    schema_parser = subparsers.add_parser(
        "schema",
        help="只读输出 edit_plan.json 字段速查卡（不写任何文件）",
        description="只读输出 edit_plan.json 字段白名单、易错键纠偏、互斥约定与最小合法示例。",
    )
    schema_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出字段速查结构"
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="只读判定草稿状态（明文/加密/损坏/缺失，绝不解密）",
        description="只读判定指定草稿目录或 draft_content.json 的状态，绝不解密。",
    )
    inspect_parser.add_argument("draft_path", help="草稿目录或 draft_content.json 路径")
    inspect_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出判定结果"
    )

    register_parser = subparsers.add_parser(
        "register",
        help=(
            "显式将明文草稿登记到剪映首页索引（须先彻底退出剪映主程序与托盘"
            "并经用户明确同意后执行，与 build 彻底解耦）"
        ),
        description=(
            "显式把已生成的明文草稿登记到剪映首页索引（root_meta_info.json）。"
            "执行前必须彻底退出剪映主程序与系统托盘并经用户明确同意；"
            "本子命令与 build 彻底解耦，build 绝不自动调用 register。"
        ),
    )
    register_parser.add_argument("draft_dir", help="待登记的明文草稿目录")
    register_parser.add_argument(
        "--draft-root", default=None, help="剪映草稿根目录（默认自动探测）"
    )
    register_parser.add_argument(
        "--index-path",
        default=None,
        help="显式指定 root_meta_info.json 路径（仅用于受控场景或测试）",
    )
    register_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出登记结果"
    )

    snap_parser = subparsers.add_parser(
        "snap",
        help=(
            "对初稿做采访刀口防吃字、画面避抽动与右侧备选池动态灌装"
            "（必须另存新文件，绝不覆盖原初稿）"
        ),
        description=(
            "读取原 edit_plan.json，执行 ASR 防吃字修边、Motion 避抽动/纯相位修边、"
            "右侧备选池动态灌装，并写入 --out 指定的新文件（绝不覆盖原初稿）。"
        ),
    )
    snap_parser.add_argument("plan_json", help="原 edit_plan.json 文件路径")
    snap_parser.add_argument(
        "--out",
        required=True,
        help="输出新计划路径（必须与输入不同，绝不覆盖原初稿）",
    )
    snap_parser.add_argument(
        "--asr-report",
        action="append",
        default=None,
        help="ASR JSON 报告路径（可多次传入以提供多份报告）",
    )
    snap_parser.add_argument(
        "--motion-report", default=None, help="motion.py scan / scan-dir JSON 报告路径"
    )
    snap_parser.add_argument(
        "--manifest", default=None, help="素材清单 JSON 路径（用于备选池灌装）"
    )
    snap_parser.add_argument(
        "--media-dir", default=None, help="素材目录（遍历视频扩展名补充备选候选）"
    )
    snap_parser.add_argument(
        "--fill-backup",
        action="store_true",
        help="启用右侧备选池动态灌装（不传则跳过）",
    )
    snap_parser.add_argument(
        "--backup-sec-per-clip",
        type=float,
        default=5.0,
        help="每 5 秒正片时长配额 1 条备选（默认 5.0）",
    )
    snap_parser.add_argument(
        "--backup-target-count",
        type=int,
        default=None,
        help="显式指定备选目标条数（默认按正片时长动态计算）",
    )
    snap_parser.add_argument(
        "--max-asr-shift",
        type=float,
        default=0.8,
        help="ASR 单端最大修边秒数（默认 0.8）",
    )
    snap_parser.add_argument(
        "--base-dir", default=None, help="相对路径（报告/素材）的基准目录"
    )
    snap_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出白盒回执"
    )

    return parser


def _normalize_pending_refinements(
    pending: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """按 needs_stabilize 与曝光待调候选分流待精修片段并统一中文口径。"""
    normalized: list[dict[str, Any]] = []
    stabilize_items: list[dict[str, Any]] = []
    exposure_items: list[dict[str, Any]] = []
    if not isinstance(pending, (list, tuple)):
        return normalized, stabilize_items, exposure_items
    for raw_item in pending:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        has_stabilize = False
        has_exposure = False
        has_backlit = False
        reasons: list[str] = []
        raw_reasons = item.get("reasons")
        if isinstance(raw_reasons, (list, tuple)):
            for reason in raw_reasons:
                text = str(reason)
                lowered = text.lower()
                if "needs_stabilize" in text:
                    has_stabilize = True
                    reasons.append(
                        "needs_stabilize: 疑似高频抖动，请在剪映客户端右侧面板"
                        "手动开启「防抖 → 推荐」（v0.3.0 不在 CLI 侧下发防抖）"
                    )
                else:
                    if (
                        "exposure" in lowered
                        or "backlit" in lowered
                        or "背光" in text
                    ):
                        has_exposure = True
                    if "backlit" in lowered or "背光" in text:
                        has_backlit = True
                    reasons.append(text)
        item["reasons"] = reasons
        item["needs_stabilize"] = has_stabilize
        item["needs_exposure_adjust"] = has_exposure
        hints: list[str] = []
        if has_stabilize:
            hints.append(
                "附局部帧条（4-6 帧连拍）交用户在剪映客户端右侧面板手动开启「防抖 → 推荐」"
            )
        if has_exposure:
            hints.append("附关键帧截图询问用户是否授权走引擎 2 一行 CLI 调光")
        if has_backlit:
            hints.append("背光黑主体优先调阴影/光感，避免拉爆亮屏")
        if hints:
            item["action_hint"] = "；".join(hints)
        normalized.append(item)
        if has_stabilize:
            stabilize_items.append(item)
        if has_exposure:
            exposure_items.append(item)
    return normalized, stabilize_items, exposure_items


def _summarize_plan(validation: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "draft_name": None,
        "video_tracks": 0,
        "video_segments": 0,
        "subtitles": 0,
        "total_duration_sec": 0.0,
        "fps": None,
        "unique_media_count": 0,
    }
    normalized = getattr(validation, "normalized_plan", None)
    if isinstance(normalized, dict):
        tracks = normalized.get("video_tracks") or []
        track_items = [track for track in tracks if isinstance(track, dict)]
        segments = sum(
            len(track.get("segments") or []) for track in track_items
        )
        subtitles = normalized.get("subtitles") or []
        summary["draft_name"] = normalized.get("draft_name")
        summary["video_tracks"] = len(track_items)
        summary["video_segments"] = segments
        summary["subtitles"] = len(
            [item for item in subtitles if isinstance(item, dict)]
        )
        summary["total_duration_sec"] = round(
            float(normalized.get("total_duration_us") or 0) / 1000000.0, 3
        )
        summary["fps"] = normalized.get("fps")
    media_info = getattr(validation, "media_info", None)
    if isinstance(media_info, dict):
        summary["unique_media_count"] = len(media_info)
    return summary


BACKLIT_EXPOSURE_REASON = (
    "backlit_underexposed: 背光黑主体，属曝光待调候选；"
    "优先调阴影/光感，避免拉爆亮屏"
)
_BACKUP_ROLE_KEYS = frozenset({"backup_pool", "backup", "备用", "备选"})


def _raw_segment_target_start_sec(seg: dict[str, Any]) -> float:
    raw_us = seg.get("target_start_us")
    if isinstance(raw_us, int) and not isinstance(raw_us, bool):
        return round(raw_us / 1000000.0, 3)
    for key in ("target_start_sec", "target_start"):
        raw = seg.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            try:
                return round(float(raw), 3)
            except (OverflowError, ValueError):
                continue
    return 0.0


def _collect_backlit_refinements(
    plan_doc: Any,
    motion_doc: Any,
    pending_refinements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """把片段或关联 motion 报告命中的背光黑主体并入曝光待调候选。"""
    records = extract_motion_records(motion_doc)
    pending = [dict(item) for item in pending_refinements if isinstance(item, dict)]
    if not isinstance(plan_doc, dict):
        return pending
    tracks = plan_doc.get("video_tracks")
    if not isinstance(tracks, list):
        return pending
    export_range = plan_doc.get("export_range")
    for track_index, track in enumerate(tracks):
        if not isinstance(track, dict):
            continue
        raw_track_name = track.get("name")
        if isinstance(raw_track_name, str) and raw_track_name.strip():
            track_name = raw_track_name
        else:
            track_name = "main" if track_index == 0 else "overlay_{}".format(track_index)
        segments = track.get("segments")
        if not isinstance(segments, list):
            continue
        for seg_index, seg in enumerate(segments):
            if not isinstance(seg, dict):
                continue
            if not _is_segment_in_visible_export_zone(track, seg, export_range):
                continue
            raw_path = seg.get("path")
            motion_hit = False
            if records:
                record = find_motion_record(records, raw_path)
                if record is not None and record.get("backlit_underexposed") is True:
                    motion_hit = True
            alert_hit = False
            alert_val = seg.get("exposure_alert")
            if isinstance(alert_val, str) and "backlit" in alert_val.lower():
                alert_hit = True
            if seg.get("backlit_underexposed") is True:
                alert_hit = True
            if not motion_hit and not alert_hit:
                continue

            seg_name = seg.get("name")
            if not isinstance(seg_name, str) or not seg_name.strip():
                seg_name = (
                    Path(str(raw_path)).name if isinstance(raw_path, str) and raw_path else ""
                )
            start_sec = _raw_segment_target_start_sec(seg)

            matched_item: Optional[dict[str, Any]] = None
            for item in pending:
                if (
                    item.get("track") == track_name
                    and item.get("segment_index") == seg_index
                ):
                    matched_item = item
                    break
            if matched_item is None:
                matched_item = {
                    "track": track_name,
                    "segment_index": seg_index,
                    "name": seg_name,
                    "target_start_sec": start_sec,
                    "reasons": [],
                }
                pending.append(matched_item)
            reasons = matched_item.get("reasons")
            if not isinstance(reasons, list):
                reasons = []
                matched_item["reasons"] = reasons
            if not any(
                "backlit" in str(reason).lower() or "背光" in str(reason)
                for reason in reasons
            ):
                reasons.append(BACKLIT_EXPOSURE_REASON)
    return pending


def _extract_loudness_spread(loudness_doc: Any) -> Optional[dict[str, Any]]:
    if loudness_doc is None:
        return None
    docs = (
        [item for item in loudness_doc if isinstance(item, dict)]
        if isinstance(loudness_doc, list)
        else [loudness_doc]
        if isinstance(loudness_doc, dict)
        else []
    )
    for doc in docs:
        if doc.get("lufs_spread_warning") is True:
            tp_segments = doc.get("tp_limited_segments")
            return {
                "lufs_spread_warning": True,
                "lufs_spread_db": doc.get("lufs_spread_db"),
                "tp_limited_segments": (
                    list(tp_segments) if isinstance(tp_segments, list) else []
                ),
                "advice_zh": doc.get("advice_zh"),
            }
    return None


def _describe_tp_limited_segments(tp_segments: list[Any]) -> str:
    parts: list[str] = []
    for item in tp_segments:
        if not isinstance(item, dict):
            continue
        raw_path = item.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            name = Path(raw_path).name
        else:
            name = "片段#{}".format(item.get("segment_index"))
        detail = name
        start_sec = item.get("start_sec")
        if start_sec is not None:
            detail += " @ {}s".format(start_sec)
        post_gain = item.get("post_gain_lufs")
        if post_gain is not None:
            detail += "（post_gain_lufs={}）".format(post_gain)
        diff = item.get("diff_from_max_db")
        if diff is not None:
            detail += "（比最响段低 {} dB）".format(diff)
        parts.append(detail)
    if not parts:
        return "（报告未列出具体 TP 受限片段明细）"
    return "、".join(parts)


def _build_loudness_spread_checklist_item(spread: dict[str, Any]) -> str:
    spread_db = spread.get("lufs_spread_db")
    spread_text = (
        "{} dB".format(spread_db) if spread_db is not None else "超过阈值"
    )
    tp_text = _describe_tp_limited_segments(spread.get("tp_limited_segments") or [])
    return (
        "响度极差提醒：应用安全增益后各段响度极差 {}，以下 TP 受限片段仍明显偏轻：{}；"
        "请进剪映开启「人声响度统一 / 压限」后再导出，避免段间忽大忽小。".format(
            spread_text, tp_text
        )
    )


def _load_build_reports(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    try:
        plan_doc = load_edit_plan(args.plan_json)
    except Exception:  # noqa: BLE001 - build 已成功，回执增强失败不阻断
        return None, None, None
    base_dir = (
        args.base_dir
        if args.base_dir is not None
        else str(Path(args.plan_json).resolve().parent)
    )
    motion_doc, loudness_doc, _warnings = resolve_report_documents(
        plan_doc,
        base_dir=base_dir,
        motion_report=args.motion_report,
        loudness_report=args.loudness_report,
    )
    return plan_doc, motion_doc, loudness_doc


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        validation = validate_edit_plan(
            args.plan_json,
            base_dir=args.base_dir,
            motion_report=getattr(args, "motion_report", None),
            loudness_report=getattr(args, "loudness_report", None),
            asr_report=getattr(args, "asr_report", None),
        )
    except PlanValidationError as exc:
        errors = list(exc.errors)
        validation = None
    except PlainDraftError as exc:
        errors = [str(exc)]
        validation = None
    else:
        errors = list(getattr(validation, "errors", []) or [])

    if validation is not None:
        ok = bool(validation.ok)
        warnings = list(getattr(validation, "warnings", []) or [])
        summary = _summarize_plan(validation)
    else:
        ok = False
        warnings = []
        summary = _summarize_plan(None)

    if args.json:
        payload: dict[str, Any] = {
            "ok": ok,
            "errors": errors,
            "warnings": warnings,
            "summary": summary,
        }
        if ok:
            payload["next_action"] = (
                "STOP_IF_UNCONFIRMED: 若你尚未向用户展示确认卡并获明确同意，"
                "请立即停止调用工具、发方案摘要等待确认；"
                "若用户在上一轮已明确确认本方案且本次校验 0 错误，"
                "请直接执行 cli.py build，严禁重复要求确认。"
            )
        _print_json(payload)
        return 0 if ok else 1

    if ok:
        print("剪辑计划校验通过。")
        print(
            "摘要：草稿名={}，视频轨道={}，视频片段={}，字幕={}，总时长={} 秒，帧率={}".format(
                summary["draft_name"],
                summary["video_tracks"],
                summary["video_segments"],
                summary["subtitles"],
                summary["total_duration_sec"],
                summary["fps"],
            )
        )
        if warnings:
            print("温馨提示（共 {} 条）：".format(len(warnings)))
            for index, message in enumerate(warnings, start=1):
                print("  {}. {}".format(index, message))
        return 0

    print("剪辑计划校验失败（共 {} 项错误）：".format(len(errors)), file=sys.stderr)
    for index, message in enumerate(errors, start=1):
        print("  {}. {}".format(index, message), file=sys.stderr)
    if warnings:
        print("温馨提示（共 {} 条）：".format(len(warnings)), file=sys.stderr)
        for index, message in enumerate(warnings, start=1):
            print("  {}. {}".format(index, message), file=sys.stderr)
    return 1


def _friendly_build_error(exc: BaseException) -> str:
    if isinstance(exc, PlanValidationError):
        return str(exc)
    if isinstance(exc, PlainDraftError):
        return str(exc)
    if isinstance(exc, FileExistsError):
        return "目标草稿目录已存在，为保护已有草稿已拒绝覆盖：{}".format(exc)
    if isinstance(exc, OSError):
        return "读写草稿文件失败：{}".format(exc)
    return "生成草稿失败：{}".format(exc)


def _cmd_build(args: argparse.Namespace) -> int:
    try:
        result = build_and_write_draft(
            args.plan_json,
            draft_root=args.draft_root,
            output_parent=args.output_parent,
            base_dir=args.base_dir,
            verify=not args.no_verify,
        )
    except (PlainDraftError, FileExistsError, OSError) as exc:
        message = _friendly_build_error(exc)
        print(message, file=sys.stderr)
        if args.json:
            _print_json({"ok": False, "error": message})
        return 1

    plan_doc, motion_doc, loudness_doc = _load_build_reports(args)
    raw_pending = getattr(result, "pending_refinements", []) or []
    merged_pending = _collect_backlit_refinements(
        plan_doc, motion_doc, list(raw_pending)
    )
    pending_refinements, stabilize_items, exposure_items = (
        _normalize_pending_refinements(merged_pending)
    )
    handoff_map_path = getattr(result, "handoff_map_path", None)
    if handoff_map_path is not None:
        try:
            handoff_file = Path(handoff_map_path)
            handoff_doc = json.loads(handoff_file.read_text(encoding="utf-8-sig"))
            if isinstance(handoff_doc, dict):
                handoff_doc["pending_refinements"] = pending_refinements
                write_json(handoff_file, handoff_doc)
        except (OSError, UnicodeError, ValueError, TypeError):
            pass
    loudness_spread = _extract_loudness_spread(loudness_doc)
    checklist_items = list(DELIVERY_CHECKLIST)
    if loudness_spread is not None:
        checklist_items.append(
            _build_loudness_spread_checklist_item(loudness_spread)
        )
    refinement_guidance = {
        "stabilize": {
            "count": len(stabilize_items),
            "message": STABILIZE_MANUAL_GUIDANCE,
            "items": stabilize_items,
        },
        "exposure": {
            "count": len(exposure_items),
            "message": EXPOSURE_ENGINE2_GUIDANCE,
            "items": exposure_items,
        },
    }

    if args.no_verify:
        verify_text = "已跳过（--no-verify）"
    elif result.verified:
        verify_text = "通过"
    else:
        verify_text = "未执行（缺少校验器）"

    if args.json:
        payload: dict[str, Any] = {
            "ok": True,
            "draft_name": result.draft_name,
            "draft_id": result.draft_id,
            "output_dir": str(result.output_dir),
            "handoff_map_path": (
                str(handoff_map_path) if handoff_map_path is not None else None
            ),
            "files": list(result.files),
            "video_track_count": result.video_track_count,
            "video_segment_count": result.video_segment_count,
            "subtitle_count": result.subtitle_count,
            "total_duration_us": result.total_duration_us,
            "fps": result.fps,
            "unique_media_count": result.unique_media_count,
            "verified": bool(result.verified),
            "verification": verify_text,
            "pending_refinements": pending_refinements,
            "refinement_guidance": refinement_guidance,
            "delivery_checklist": checklist_items,
        }
        if loudness_spread is not None:
            payload["lufs_spread_warning"] = True
            payload["lufs_spread_db"] = loudness_spread.get("lufs_spread_db")
            payload["tp_limited_segments"] = list(
                loudness_spread.get("tp_limited_segments") or []
            )
            if loudness_spread.get("advice_zh"):
                payload["loudness_advice_zh"] = loudness_spread["advice_zh"]
        _print_json(payload)
        return 0

    print("明文草稿生成成功。")
    print("草稿名：{}".format(result.draft_name))
    print("输出目录：{}".format(result.output_dir))
    print(
        "交接地图：{}".format(
            handoff_map_path if handoff_map_path is not None else "无"
        )
    )
    print(
        "轨道数：{}，片段数：{}，字幕数：{}".format(
            result.video_track_count,
            result.video_segment_count,
            result.subtitle_count,
        )
    )
    print("校验状态：{}".format(verify_text))
    if pending_refinements:
        print("待精修片段（共 {} 个）：".format(len(pending_refinements)))
        for index, item in enumerate(pending_refinements, start=1):
            reasons = item.get("reasons") or []
            print(
                "  {}. 轨道={} 片段#{} {} @ {}s：{}".format(
                    index,
                    item.get("track"),
                    item.get("segment_index"),
                    item.get("name"),
                    item.get("target_start_sec"),
                    "；".join(str(reason) for reason in reasons),
                )
            )
    else:
        print("待精修片段：无")
    if stabilize_items:
        print(
            "抖动片段分流（共 {} 个，仅提示在剪映客户端手动开启防抖）：".format(
                len(stabilize_items)
            )
        )
        print("  {}".format(STABILIZE_MANUAL_GUIDANCE))
        for index, item in enumerate(stabilize_items, start=1):
            print(
                "  {}. {} @ {}s：请附局部帧条（4-6 帧连拍）交用户在剪映客户端"
                "右侧面板手动开启「防抖 → 推荐」。".format(
                    index,
                    item.get("name"),
                    item.get("target_start_sec"),
                )
            )
    if exposure_items:
        print(
            "曝光待调片段分流（共 {} 个，可附关键帧截图询问授权走引擎 2 调光）：".format(
                len(exposure_items)
            )
        )
        print("  {}".format(EXPOSURE_ENGINE2_GUIDANCE))
        for index, item in enumerate(exposure_items, start=1):
            print(
                "  {}. {} @ {}s：请附关键帧截图询问用户是否授权走引擎 2 一行 CLI 调光"
                "（python scripts/mcp_adapter/cli.py polish ...）。".format(
                    index,
                    item.get("name"),
                    item.get("target_start_sec"),
                )
            )
    print("交付提醒（共 {} 项）：".format(len(checklist_items)))
    for index, item in enumerate(checklist_items, start=1):
        print("  {}. {}".format(index, item))
    return 0


def _build_schema_payload() -> dict[str, Any]:
    minimal_example: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "draft_name": "示例草稿",
        "canvas": {"width": 1080, "height": 1920},
        "fps": 60,
        "video_tracks": [
            {
                "name": "main",
                "segments": [
                    {
                        "path": "素材/采访.mp4",
                        "source_start_sec": 0,
                        "source_duration_sec": 5,
                        "target_start_sec": 0,
                    }
                ],
            }
        ],
        "subtitles": [
            {
                "text": "示例字幕",
                "target_start_sec": 0,
                "target_duration_sec": 2,
                "font_size": 10.0,
                "transform_y": -0.55,
            }
        ],
        "export_range": {"start_sec": 0, "duration_sec": 5},
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "top_level_fields": [
            "schema_version",
            "draft_name",
            "canvas",
            "fps",
            "video_tracks",
            "subtitles",
            "subtitles_visible",
            "export_range",
            "refinements",
            "motion_report",
            "loudness_report",
            "asr_report",
        ],
        "segment_allowed_keys": sorted(ALLOWED_SEGMENT_KEYS),
        "segment_key_corrections": {
            "volume_gain": "volume_db（禁用 gain_db / audio_gain_db）",
            "landscape_fill": "auto_landscape_fill",
        },
        "export_range_keys": sorted(ALLOWED_EXPORT_RANGE_KEYS),
        "export_range_rule": {
            "mutually_exclusive": True,
            "start": ["start_sec", "start_us"],
            "choose_one_of": [
                ["duration_sec", "duration_us"],
                ["end_sec", "end_us"],
            ],
            "text": (
                "start_sec/start_us 搭配 duration_sec/duration_us 或 "
                "end_sec/end_us（严格二选一互斥，不可同传）"
            ),
        },
        "track_and_backup_conventions": [
            "video_tracks[0] 为 V1 主轨，V2+ 为覆盖 B-roll（通常 mute: true）",
            "同镜头隐藏备胎标 visible: false",
            '主出点右侧备选池放独立轨 role: "backup_pool"（绝不混入 V1）',
        ],
        "subtitle_allowed_keys": sorted(ALLOWED_SUBTITLE_KEYS),
        "subtitle_defaults": {
            "landscape_16_9": {"font_size": 6.0, "transform_y": -0.78},
            "portrait_9_16": {"font_size": 10.0, "transform_y": -0.55},
            "default_transform_y": DEFAULT_SUBTITLE_TRANSFORM_Y,
            "single_line_hint": "短新闻单行 <= 12–13 字去逗号",
        },
        "minimal_example": minimal_example,
    }


def _cmd_schema(args: argparse.Namespace) -> int:
    payload = _build_schema_payload()
    if args.json:
        output: dict[str, Any] = {"ok": True}
        output.update(payload)
        _print_json(output)
        return 0
    print("edit_plan.json 速查卡（schema_version={}）".format(payload["schema_version"]))
    print("1. 顶层关键字段：")
    print("   " + "、".join(payload["top_level_fields"]))
    print("2. 视频片段字段白名单：")
    print("   " + "、".join(payload["segment_allowed_keys"]))
    print(
        "   易错键纠偏：音量增益用 volume_db（禁用 gain_db / audio_gain_db）；"
        "横转竖铺满用 auto_landscape_fill"
    )
    print("3. export_range 互斥写法：")
    print("   " + payload["export_range_rule"]["text"])
    print("4. 轨道与备选角色约定：")
    for line in payload["track_and_backup_conventions"]:
        print("   - " + line)
    print("5. 字幕字段白名单：")
    print("   " + "、".join(payload["subtitle_allowed_keys"]))
    print(
        "   横屏（16:9）font_size: 6.0 / transform_y: -0.78；"
        "竖屏（9:16）font_size: 10.0 / transform_y: -0.55"
        "（短新闻单行 <= 12–13 字去逗号）"
    )
    print("6. 最小合法 edit_plan.json 示例：")
    print(json.dumps(payload["minimal_example"], ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        state = inspect_draft_state(args.draft_path)
    except (PlainDraftError, OSError) as exc:
        message = "只读判定草稿状态失败：{}".format(exc)
        print(message, file=sys.stderr)
        if args.json:
            _print_json({"ok": False, "error": message})
        return 1

    label = _STATE_LABELS.get(state.state, "未知状态：{}".format(state.state))

    if args.json:
        _print_json(
            {
                "ok": True,
                "path": state.path,
                "state": state.state,
                "label": label,
                "has_timelines_dir": bool(state.has_timelines_dir),
                "detail": state.detail,
                "size_bytes": state.size_bytes,
            }
        )
        return 0

    print("草稿路径：{}".format(state.path))
    print("判定结果：{}（{}）".format(label, state.state))
    print("判定说明：{}".format(state.detail))
    print("Timelines 目录：{}".format("存在" if state.has_timelines_dir else "不存在"))
    if state.size_bytes is not None:
        print("draft_content.json 大小：{} 字节".format(state.size_bytes))
    return 0


def _cmd_register(args: argparse.Namespace) -> int:
    try:
        result = register_draft_to_index(
            args.draft_dir,
            draft_root=args.draft_root,
            index_path=args.index_path,
        )
    except (PlainDraftError, OSError) as exc:
        message = "登记草稿到剪映首页索引失败：{}".format(exc)
        print(message, file=sys.stderr)
        if args.json:
            _print_json({"ok": False, "error": message})
        return 1

    backup_path = str(result.backup_path) if result.backup_path is not None else None

    if args.json:
        _print_json(
            {
                "ok": True,
                "status": result.status,
                "draft_id": result.draft_id,
                "draft_name": result.draft_name,
                "draft_dir": str(result.draft_dir),
                "draft_root": str(result.draft_root),
                "index_path": str(result.index_path),
                "backup_path": backup_path,
                "previous_count": result.previous_count,
                "new_count": result.new_count,
                "reason": result.reason,
            }
        )
        return 0

    print("草稿登记完成。")
    print("状态：{}".format(result.status))
    print("草稿名：{}".format(result.draft_name))
    print("索引路径：{}".format(result.index_path))
    if backup_path is not None:
        print("备份路径：{}".format(backup_path))
    print(
        "条目数：登记前 {}，登记后 {}".format(
            result.previous_count, result.new_count
        )
    )
    print("说明：{}".format(result.reason))
    return 0


def _print_snap_receipt(receipt: dict[str, Any]) -> None:
    print("明文草稿智能修边完成（另存新文件，原初稿未改动）。")
    print("输入计划：{}".format(receipt.get("input_plan")))
    print("输出计划：{}".format(receipt.get("output_plan")))

    asr = receipt.get("asr") or {}
    asr_adjustments = asr.get("adjustments") or receipt.get("asr_adjustments") or []
    print("ASR 防吃字修边明细（共 {} 处）：".format(len(asr_adjustments)))
    if asr_adjustments:
        for index, item in enumerate(asr_adjustments, start=1):
            flags = []
            if item.get("clamped_left"):
                flags.append("入点封顶")
            if item.get("clamped_right"):
                flags.append("出点封顶")
            flag_text = "，{}".format("、".join(flags)) if flags else ""
            print(
                "  {}. 轨道={} 片段#{} {}：源区间 {}s-{}s → {}s-{}s"
                "（左扩 {}s / 右扩 {}s，入词={}，出词={}{}）".format(
                    index,
                    item.get("track"),
                    item.get("segment_index"),
                    item.get("name"),
                    item.get("old_source_start_sec"),
                    item.get("old_source_end_sec"),
                    item.get("new_source_start_sec"),
                    item.get("new_source_end_sec"),
                    item.get("left_expand_sec"),
                    item.get("right_expand_sec"),
                    item.get("left_word"),
                    item.get("right_word"),
                    flag_text,
                )
            )
    else:
        print("  无")

    motion = receipt.get("motion") or {}
    motion_adjustments = motion.get("adjustments") or receipt.get("motion_adjustments") or []
    print("Motion 避抽动/纯相位修边明细（共 {} 处）：".format(len(motion_adjustments)))
    if motion_adjustments:
        for index, item in enumerate(motion_adjustments, start=1):
            print(
                "  {}. 轨道={} 片段#{} {}：{}，源区间 {}s/{}s → {}s/{}s".format(
                    index,
                    item.get("track"),
                    item.get("segment_index"),
                    item.get("name"),
                    item.get("action"),
                    item.get("old_source_start_sec"),
                    item.get("old_source_duration_sec"),
                    item.get("new_source_start_sec"),
                    item.get("new_source_duration_sec"),
                )
            )
    else:
        print("  无")

    unfixable = receipt.get("unfixable_oscillating") or motion.get(
        "unfixable_oscillating"
    ) or []
    print("unfixable_oscillating 换镜提醒（共 {} 处）：".format(len(unfixable)))
    if unfixable:
        for index, item in enumerate(unfixable, start=1):
            print(
                "  {}. 轨道={} 片段#{} {}（{} @ {}s/{}s）：{}".format(
                    index,
                    item.get("track"),
                    item.get("segment_index"),
                    item.get("name"),
                    item.get("path"),
                    item.get("source_start_sec"),
                    item.get("source_duration_sec"),
                    item.get("reason"),
                )
            )
    else:
        print("  无")

    timeline = receipt.get("timeline") or {}
    print("时间轴联动统计：")
    print("  V1 正片末尾：{}s".format(timeline.get("v1_main_end_sec")))
    print(
        "  export_range 时长：{}".format(
            timeline.get("export_range_duration_sec")
            if timeline.get("export_range_duration_sec") is not None
            else "无"
        )
    )
    print(
        "  字幕顺移：{} 条，V2 顺移：{} 条，右侧备选右移：{}s".format(
            timeline.get("subtitles_total_shifted", 0),
            timeline.get("v2_total_shifted", 0),
            timeline.get("backup_total_shifted_sec", 0.0),
        )
    )

    backup = receipt.get("backup_fill") or {}
    if backup.get("enabled"):
        print("右侧备选池灌装统计：")
        print(
            "  正片时长={}s，目标配额={} 条，已有手动备选={} 条，"
            "可用候选={} 条，连拍去重剔除={} 条，实际追加={} 条".format(
                backup.get("main_duration_sec"),
                backup.get("target_quota"),
                backup.get("existing_backup_count"),
                backup.get("available_count"),
                backup.get("deduped_burst_count"),
                backup.get("added_backup_count"),
            )
        )
        for index, item in enumerate(backup.get("added") or [], start=1):
            print(
                "  {}. {} @ {}s/{}s（桶={}，{}）".format(
                    index,
                    item.get("path"),
                    item.get("source_start_sec"),
                    item.get("source_duration_sec"),
                    item.get("bucket"),
                    item.get("note"),
                )
            )
    else:
        print("右侧备选池灌装：未启用（未传 --fill-backup）")


def _cmd_snap(args: argparse.Namespace) -> int:
    try:
        receipt = snap_and_write_plan(
            args.plan_json,
            args.out,
            asr_reports=args.asr_report,
            motion_report=args.motion_report,
            manifest_path=args.manifest,
            media_dir=args.media_dir,
            fill_backup=bool(args.fill_backup),
            base_dir=args.base_dir,
            max_asr_shift_sec=args.max_asr_shift,
            backup_sec_per_clip=args.backup_sec_per_clip,
            backup_target_count=args.backup_target_count,
        )
    except (PlainDraftError, OSError, ValueError) as exc:
        message = "智能修边失败：{}".format(exc)
        print(message, file=sys.stderr)
        if args.json:
            _print_json({"ok": False, "error": message})
        return 1

    if args.json:
        payload = dict(receipt)
        payload.setdefault("ok", True)
        _print_json(payload)
        return 0
    _print_snap_receipt(receipt)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "build":
        return _cmd_build(args)
    if args.command == "schema":
        return _cmd_schema(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "register":
        return _cmd_register(args)
    if args.command == "snap":
        return _cmd_snap(args)
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
