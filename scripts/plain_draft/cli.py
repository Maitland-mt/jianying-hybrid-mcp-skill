#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯自研明文草稿引擎命令行入口（100% Python 标准库）。

提供四个子命令：
- validate：只读校验 edit_plan.json；
- build：生成唯一明文草稿目录并写入 5 个标准文件（与 register 彻底解耦，绝不自动登记）；
- inspect：只读判定草稿明文 / 加密 / 损坏 / 缺失状态（绝不解密）；
- register：显式把已生成的明文草稿登记到剪映首页索引（须先彻底退出剪映主程序与托盘
  并经用户明确同意后单独执行，与 build 彻底解耦）。

设计红线：不提供任何 --force 或覆盖类参数；任何写操作只新建、不覆盖。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

try:
    from .guards import PlainDraftError, ensure_utf8_stdio, inspect_draft_state
    from .plan import PlanValidationError, validate_edit_plan
    from .engine import build_and_write_draft
    from .register import register_draft_to_index
except ImportError:  # 兼容直接运行 python scripts/plain_draft/cli.py
    _SCRIPTS_DIR = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from plain_draft.guards import (  # type: ignore
        PlainDraftError,
        ensure_utf8_stdio,
        inspect_draft_state,
    )
    from plain_draft.plan import (  # type: ignore
        PlanValidationError,
        validate_edit_plan,
    )
    from plain_draft.engine import build_and_write_draft  # type: ignore
    from plain_draft.register import register_draft_to_index  # type: ignore


_STATE_LABELS = {
    "plaintext": "明文草稿（可直接读写）",
    "encrypted": "加密草稿（剪映已加密，仅做只读判定，绝不解密）",
    "corrupted": "损坏草稿（内容无法解析或不完整）",
    "missing": "草稿缺失（找不到草稿目录或 draft_content.json）",
}

DELIVERY_CHECKLIST = [
    "交付前请检查：主体曝光偏差超过 ±1 EV（附关键帧截图）或明显高频抖动"
    "（附 4-6 帧连拍条）的片段，列出片段名与时间线秒数，"
    "先询问用户再执行 Engine 2 调整曝光/防抖（可能消耗剪映积分）。",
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
        "--no-verify", action="store_true", help="跳过生成后的草稿自校验"
    )
    build_parser.add_argument(
        "--json", action="store_true", help="以 UTF-8 JSON 输出生成结果"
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

    return parser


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


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        validation = validate_edit_plan(args.plan_json, base_dir=args.base_dir)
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

    if args.no_verify:
        verify_text = "已跳过（--no-verify）"
    elif result.verified:
        verify_text = "通过"
    else:
        verify_text = "未执行（缺少校验器）"

    if args.json:
        _print_json(
            {
                "ok": True,
                "draft_name": result.draft_name,
                "draft_id": result.draft_id,
                "output_dir": str(result.output_dir),
                "files": list(result.files),
                "video_track_count": result.video_track_count,
                "video_segment_count": result.video_segment_count,
                "subtitle_count": result.subtitle_count,
                "total_duration_us": result.total_duration_us,
                "fps": result.fps,
                "unique_media_count": result.unique_media_count,
                "verified": bool(result.verified),
                "verification": verify_text,
                "delivery_checklist": list(DELIVERY_CHECKLIST),
            }
        )
        return 0

    print("明文草稿生成成功。")
    print("草稿名：{}".format(result.draft_name))
    print("输出目录：{}".format(result.output_dir))
    print(
        "轨道数：{}，片段数：{}，字幕数：{}".format(
            result.video_track_count,
            result.video_segment_count,
            result.subtitle_count,
        )
    )
    print("校验状态：{}".format(verify_text))
    print("交付提醒（共 {} 项）：".format(len(DELIVERY_CHECKLIST)))
    for index, item in enumerate(DELIVERY_CHECKLIST, start=1):
        print("  {}. {}".format(index, item))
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


def main(argv: Optional[list[str]] = None) -> int:
    ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "build":
        return _cmd_build(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "register":
        return _cmd_register(args)
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
