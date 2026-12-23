# -*- coding: utf-8 -*-
"""剪映官方 MCP 特种兵精修与 B-roll 双路线智能路由封装。

纯 Python 标准库实现，UTF-8 无 BOM，LF 换行，零第三方依赖。
所有会写入剪映或导出成片的操作都统一通过 JianyingMcpClient 执行，
自动复用人工确认门禁、串行任务队列与导演强约束校验。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Callable

try:  # 作为包导入
    from . import policy
    from .client import JianyingMcpClient
except ImportError:  # 作为脚本/平铺目录导入
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    import policy  # type: ignore
    from client import JianyingMcpClient  # type: ignore

__all__ = [
    "ROUTE_1_NAME",
    "ROUTE_3_NAME",
    "ROUTE_1_MAX_BROLL",
    "ALLOWED_ADJUST_SLIDERS",
    "MIN_ADJUST_VALUE",
    "MAX_ADJUST_VALUE",
    "VISUAL_VERIFY_REMINDER",
    "ROUTE_3_PASTE_GUIDE",
    "BrollClipSpec",
    "RouteDecision",
    "run_clip_stabilization",
    "run_clip_color_adjust",
    "run_zero_credit_export",
    "normalize_broll_items",
    "choose_broll_route",
    "execute_broll_route_1",
    "build_route_3_broll_plan",
    "execute_broll_route_3",
    "execute_broll_append",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

ROUTE_1_NAME = "route_1"
ROUTE_3_NAME = "route_3"
ROUTE_1_MAX_BROLL = 10

ALLOWED_ADJUST_SLIDERS = frozenset(
    {
        "光感",
        "亮度",
        "对比度",
        "饱和度",
        "高光",
        "阴影",
        "色温",
        "色调",
        "锐化",
        "曝光",
        "褪色",
        "暗角",
        "颗粒",
        "HSL",
        "曲线",
    }
)

MIN_ADJUST_VALUE = -100.0
MAX_ADJUST_VALUE = 100.0

VISUAL_VERIFY_REMINDER = (
    "大白话提醒：不要把 AI 视觉自检当成最终验收结果！请回到剪映客户端，"
    "自己用肉眼从头到尾复核画面、片段位置、调色和防抖效果，并手动补加段间转场与配乐。"
)

ROUTE_3_PASTE_GUIDE = (
    "【10 秒手工贴回老草稿】第 1 步：双击打开刚生成的纯 B-roll 对齐草稿；"
    "第 2 步：框选刚生成草稿里唯一视频轨上的全部 B-roll 片段，按 Ctrl+C 复制；"
    "第 3 步：切回原来的 A-roll 老草稿，把时间线播放头移到 00:00；"
    "第 4 步：在原有 A-roll 主轨上方新建或选中一条空轨道，按 Ctrl+V 粘贴；"
    "第 5 步：从头顺看一遍，确认每条 B-roll 时间码对齐后，手动补加段间转场与配乐。"
)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class BrollClipSpec:
    """一条待追加 B-roll 素材的精确定位规格。"""

    path: str
    source_duration_sec: float
    source_start_sec: float = 0.0
    target_start_sec: float | None = None
    mute: bool = True
    auto_landscape_fill: bool = True
    keyword: str | None = None
    note: str | None = None


@dataclass
class RouteDecision:
    """A-roll 密文稿追加 B-roll 的路线决策结果。"""

    route: str
    broll_count: int
    prefer_zero_credits: bool
    estimated_credits: str
    reason: str


# ---------------------------------------------------------------------------
# 内部校验与格式化辅助
# ---------------------------------------------------------------------------


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise policy.PolicyViolationError(f"{label} 必须为非空字符串")
    return value.strip()


def _require_finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise policy.PolicyViolationError(
            f"{label} 必须为数字（拒绝 bool），当前类型：{type(value).__name__}"
        )
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise policy.PolicyViolationError(f"{label} 无法转换为数字：{value!r}") from exc
    if not math.isfinite(number):
        raise policy.PolicyViolationError(f"{label} 必须为有限数值，当前：{value!r}")
    return number


def _require_nonnegative_number(value: Any, label: str) -> float:
    number = _require_finite_number(value, label)
    if number < 0:
        raise policy.PolicyViolationError(f"{label} 必须 >= 0，当前：{number}")
    return number


def _require_positive_number(value: Any, label: str) -> float:
    number = _require_finite_number(value, label)
    if number <= 0:
        raise policy.PolicyViolationError(f"{label} 必须 > 0，当前：{number}")
    return number


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise policy.PolicyViolationError(
            f"{label} 必须为布尔值（bool），当前类型：{type(value).__name__}"
        )
    return value


def _require_absolute_path_str(value: Any, label: str) -> str:
    if not isinstance(value, (str, Path)):
        raise policy.PolicyViolationError(f"{label} 必须为本地路径字符串")
    path_str = str(value).strip()
    if not path_str:
        raise policy.PolicyViolationError(f"{label} 不能为空")
    if not policy._is_absolute_path(path_str):
        raise policy.PolicyViolationError(
            f"{label} 必须为本地绝对路径，当前：{path_str!r}"
        )
    return path_str


def _fmt_adjust_value(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return format(value, ".10g")


def _fmt_seconds(value: float) -> str:
    return f"{float(value):.3f}"


def _validate_canvas(canvas: Any) -> tuple[int, int]:
    if not isinstance(canvas, (tuple, list)) or len(canvas) != 2:
        raise policy.PolicyViolationError("canvas 必须为 (width, height) 二元组")
    width, height = canvas
    for label, value in (("canvas.width", width), ("canvas.height", height)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise policy.PolicyViolationError(f"{label} 必须为整数")
        if not (240 <= value <= 7680):
            raise policy.PolicyViolationError(
                f"{label} 必须在 [240, 7680] 范围内，当前：{value}"
            )
    return int(width), int(height)


def _validate_fps(fps: Any) -> float:
    value = _require_finite_number(fps, "fps")
    if not (15.0 <= value <= 120.0):
        raise policy.PolicyViolationError(
            f"fps 必须在 [15, 120] 范围内，当前：{value}"
        )
    return value


# ---------------------------------------------------------------------------
# 特种兵精修与 0 积分导出封装
# ---------------------------------------------------------------------------


def run_clip_stabilization(
    client: JianyingMcpClient,
    project_id: str,
    *,
    clip_desc: str,
    level: str = "推荐",
    extra_notes: list[str] | None = None,
    detach_conversation: bool = True,
    project_name: str | None = None,
    poll: bool = True,
) -> dict[str, Any]:
    """只对单个指定片段开启剪映内置「防抖」功能。"""
    pid = _require_nonempty_str(project_id, "project_id")
    target_desc = _require_nonempty_str(clip_desc, "clip_desc")
    level_text = _require_nonempty_str(level, "level")

    core_instructions = (
        "请只对下面这一个目标片段开启剪映内置「防抖」功能，防抖档位设置为"
        f"「{level_text}」：{target_desc}。\n"
        "仅对该单片段执行内置防抖，严禁改动、删除、裁剪或错位其他轨道和片段，"
        "严禁顺带添加或修改滤镜、调色、转场、字幕、配乐等其他效果。"
    )
    director_prompt = policy.build_director_prompt(
        core_instructions,
        extra_constraints=extra_notes,
    )

    task_result = client.open_and_submit_task(
        pid,
        director_prompt,
        detach_conversation=detach_conversation,
        project_name=project_name,
        poll=poll,
        enforce_director_clauses=True,
    )
    return {
        "task_result": task_result,
        "director_prompt": director_prompt,
        "visual_verify_reminder": VISUAL_VERIFY_REMINDER,
    }


def run_clip_color_adjust(
    client: JianyingMcpClient,
    project_id: str,
    *,
    clip_desc: str,
    adjustments: dict[str, float],
    extra_notes: list[str] | None = None,
    detach_conversation: bool = True,
    project_name: str | None = None,
    poll: bool = True,
) -> dict[str, Any]:
    """只改单个片段自身右侧「调节」选项卡的精确滑块数值。"""
    pid = _require_nonempty_str(project_id, "project_id")
    target_desc = _require_nonempty_str(clip_desc, "clip_desc")

    if not isinstance(adjustments, dict) or not adjustments:
        raise policy.PolicyViolationError("adjustments 必须为非空 dict")
    applied_adjustments: dict[str, float] = {}
    for slider, raw_value in adjustments.items():
        if not isinstance(slider, str) or slider not in ALLOWED_ADJUST_SLIDERS:
            raise policy.PolicyViolationError(
                f"滑块名称不受支持：{slider!r}；仅允许：{sorted(ALLOWED_ADJUST_SLIDERS)}"
            )
        number = _require_finite_number(raw_value, f"adjustments[{slider!r}]")
        if number < MIN_ADJUST_VALUE or number > MAX_ADJUST_VALUE:
            raise policy.PolicyViolationError(
                f"滑块「{slider}」数值必须在 [{MIN_ADJUST_VALUE}, "
                f"{MAX_ADJUST_VALUE}] 范围内，当前：{number}"
            )
        applied_adjustments[slider] = number

    slider_text = "，".join(
        f"{name}={_fmt_adjust_value(value)}"
        for name, value in applied_adjustments.items()
    )
    core_instructions = (
        f"请只对下面这一个目标片段：{target_desc}。"
        "直接修改该单片段自身右侧「调节」选项卡中的以下滑块数值："
        f"{slider_text}。未列出的滑块保持原值，不要改到其他片段。\n"
        "必须直接修改该单片段自身右侧「调节」选项卡滑块数值，严禁新建滤镜轨或调节层，"
        "严禁改动、删除、裁剪或错位其他轨道和片段，严禁添加转场、字幕或配乐。"
    )
    director_prompt = policy.build_director_prompt(
        core_instructions,
        extra_constraints=extra_notes,
    )

    task_result = client.open_and_submit_task(
        pid,
        director_prompt,
        detach_conversation=detach_conversation,
        project_name=project_name,
        poll=poll,
        enforce_director_clauses=True,
    )
    return {
        "task_result": task_result,
        "director_prompt": director_prompt,
        "applied_adjustments": applied_adjustments,
        "visual_verify_reminder": VISUAL_VERIFY_REMINDER,
    }


def _extract_export_path_candidate(item: Any, depth: int = 0) -> str | None:
    if depth > 8:
        return None
    if isinstance(item, str):
        text = item.strip()
        return text or None
    if isinstance(item, dict):
        for key in (
            "outputPath",
            "videoPath",
            "filePath",
            "output_path",
            "video_path",
            "file_path",
            "path",
        ):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for key in ("files", "artifacts", "outputs"):
            value = item.get(key)
            if isinstance(value, list) and value:
                found = _extract_export_path_candidate(value[0], depth + 1)
                if found:
                    return found
        for value in item.values():
            if isinstance(value, (dict, list)):
                found = _extract_export_path_candidate(value, depth + 1)
                if found:
                    return found
        return None
    if isinstance(item, (list, tuple)):
        for entry in item:
            found = _extract_export_path_candidate(entry, depth + 1)
            if found:
                return found
    return None


def _extract_exported_path(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    # 优先按明确字段读取，再兼容 files[0] / artifacts[0].path 等嵌套回执。
    for key in (
        "outputPath",
        "videoPath",
        "filePath",
        "output_path",
        "video_path",
        "file_path",
        "path",
    ):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for key in ("files", "artifacts", "outputs"):
        value = response.get(key)
        if isinstance(value, list) and value:
            found = _extract_export_path_candidate(value[0], 1)
            if found:
                return found
    return _extract_export_path_candidate(response, 1)


def run_zero_credit_export(
    client: JianyingMcpClient,
    project_id: str,
    *,
    title: str,
    directory: str,
    resolution: str = "original",
    fmt: str = "MP4",
    outputs: list[str] | None = None,
    frame_rate: float | int | None = None,
    project_name: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """调用 0 积分导出（仍必过人工确认门禁），并尽力提取本地导出路径。"""
    pid = _require_nonempty_str(project_id, "project_id")
    title_text = _require_nonempty_str(title, "title")
    directory_text = _require_absolute_path_str(directory, "directory")
    if frame_rate is not None:
        _require_positive_number(frame_rate, "frame_rate")
    if outputs is not None and not isinstance(outputs, (list, tuple)):
        raise policy.PolicyViolationError("outputs 必须为字符串列表或 None")

    export_result = client.export_video(
        pid,
        title=title_text,
        directory=directory_text,
        resolution=resolution,
        fmt=fmt,
        outputs=list(outputs) if outputs is not None else None,
        frame_rate=frame_rate,
        request_id=request_id,
        project_name=project_name,
    )
    exported_path = _extract_exported_path(export_result)
    return {
        "export_result": export_result,
        "exported_path": exported_path,
        "credits_spent": 0,
    }


# ---------------------------------------------------------------------------
# B-roll 规格归一化与路由决策
# ---------------------------------------------------------------------------


def normalize_broll_items(broll_items: Any) -> list[BrollClipSpec]:
    """将 BrollClipSpec / dict 列表校验并归一化为 BrollClipSpec 列表。"""
    if not isinstance(broll_items, (list, tuple)) or not broll_items:
        raise policy.PolicyViolationError("broll_items 必须为非空列表")

    specs: list[BrollClipSpec] = []
    for index, item in enumerate(broll_items):
        label = f"broll_items[{index}]"
        if isinstance(item, BrollClipSpec):
            path_value = item.path
            source_start_value = item.source_start_sec
            source_duration_value = item.source_duration_sec
            target_start_value = item.target_start_sec
            mute_value = item.mute
            auto_fill_value = item.auto_landscape_fill
            keyword_value = item.keyword
            note_value = item.note
        elif isinstance(item, dict):
            legacy_fields = (
                ("source_start_s", "source_start_sec"),
                ("source_duration_s", "source_duration_sec"),
                ("target_start_s", "target_start_sec"),
            )
            for legacy_key, new_key in legacy_fields:
                if legacy_key in item:
                    raise policy.PolicyViolationError(
                        f"{label} 不再支持旧字段 {legacy_key}，"
                        f"请改用新字段 {new_key}"
                    )
            if "path" not in item:
                raise policy.PolicyViolationError(f"{label} 缺少 path 字段")
            if "source_duration_sec" not in item:
                raise policy.PolicyViolationError(
                    f"{label} 缺少 source_duration_sec 字段"
                )
            path_value = item.get("path")
            source_start_value = item.get("source_start_sec", 0.0)
            source_duration_value = item.get("source_duration_sec")
            target_start_value = item.get("target_start_sec")
            mute_value = item.get("mute", True)
            auto_fill_value = item.get("auto_landscape_fill", True)
            keyword_value = item.get("keyword")
            note_value = item.get("note")
        else:
            raise policy.PolicyViolationError(
                f"{label} 必须为 BrollClipSpec 或 dict，当前：{type(item).__name__}"
            )

        path = _require_absolute_path_str(path_value, f"{label}.path")
        source_start = _require_nonnegative_number(
            source_start_value, f"{label}.source_start_sec"
        )
        source_duration = _require_positive_number(
            source_duration_value, f"{label}.source_duration_sec"
        )
        if target_start_value is None:
            target_start = None
        else:
            target_start = _require_nonnegative_number(
                target_start_value, f"{label}.target_start_sec"
            )
        mute = _require_bool(mute_value, f"{label}.mute")
        auto_fill = _require_bool(
            auto_fill_value, f"{label}.auto_landscape_fill"
        )

        if keyword_value is None:
            keyword = None
        elif isinstance(keyword_value, str):
            keyword = keyword_value.strip() or None
        else:
            raise policy.PolicyViolationError(f"{label}.keyword 必须为字符串或 None")

        if note_value is None:
            note = None
        elif isinstance(note_value, str):
            note = note_value.strip() or None
        else:
            raise policy.PolicyViolationError(f"{label}.note 必须为字符串或 None")

        specs.append(
            BrollClipSpec(
                path=path,
                source_duration_sec=source_duration,
                source_start_sec=source_start,
                target_start_sec=target_start,
                mute=mute,
                auto_landscape_fill=auto_fill,
                keyword=keyword,
                note=note,
            )
        )
    return specs


def choose_broll_route(
    broll_items: Any,
    *,
    prefer_zero_credits: bool = False,
) -> RouteDecision:
    """根据 B-roll 数量与省分偏好，在大白话路线 1 / 路线 3 间自动决策。"""
    if broll_items is None or isinstance(broll_items, (str, bytes)):
        raise policy.PolicyViolationError("broll_items 必须为非空列表")
    try:
        count = len(broll_items)
    except TypeError as exc:
        raise policy.PolicyViolationError("broll_items 必须为非空列表") from exc
    if count <= 0:
        raise policy.PolicyViolationError("broll_items 不能为空，无法规划 B-roll 路线")
    if not isinstance(prefer_zero_credits, bool):
        raise policy.PolicyViolationError("prefer_zero_credits 必须为布尔值（bool）")

    if count <= ROUTE_1_MAX_BROLL and not prefer_zero_credits:
        return RouteDecision(
            route=ROUTE_1_NAME,
            broll_count=count,
            prefer_zero_credits=False,
            estimated_credits="约 50～80 积分",
            reason=(
                f"共 {count} 条 B-roll，不超过单批 10 条上限，且没有要求极限省分："
                "选路线 1，由官方 MCP 直接一次叠轨最省事，预计约 50～80 积分；"
                "缺点是会消耗积分，若想 0 积分请改选路线 3。"
            ),
        )

    if count > ROUTE_1_MAX_BROLL:
        why = (
            f"共 {count} 条 B-roll，超过官方 MCP 单批 10 条上限，路线 1 放不下："
        )
    else:
        why = f"共 {count} 条 B-roll，你明确要求追求 0 积分极限省分："
    return RouteDecision(
        route=ROUTE_3_NAME,
        broll_count=count,
        prefer_zero_credits=prefer_zero_credits,
        estimated_credits="0 积分",
        reason=(
            why
            + "选路线 3，走 0 积分导出参考片 + 本地 ASR 听出最新时间码 + "
            "引擎 1 生成纯 B-roll 对齐新稿 + 10 秒手工贴回老草稿上方轨道；"
            "好处是完全不花积分且不限条数，缺点是多一步手工复制粘贴。"
        ),
    )


# ---------------------------------------------------------------------------
# 路线 1：官方 MCP 直接叠轨
# ---------------------------------------------------------------------------


def execute_broll_route_1(
    client: JianyingMcpClient,
    project_id: str,
    broll_items: Any,
    *,
    detach_conversation: bool = True,
    extra_notes: list[str] | None = None,
    project_name: str | None = None,
    poll: bool = True,
) -> dict[str, Any]:
    """路线 1：≤10 条 B-roll 通过官方 MCP 直接叠到主轨上方独立静音轨。"""
    pid = _require_nonempty_str(project_id, "project_id")
    specs = normalize_broll_items(broll_items)
    if len(specs) > ROUTE_1_MAX_BROLL:
        raise policy.PolicyViolationError(
            f"路线 1 单批最多只能叠加 {ROUTE_1_MAX_BROLL} 条 B-roll，"
            f"当前共 {len(specs)} 条；请改走路线 3（0 积分导出参考片 + 本地 ASR + "
            "纯 B-roll 对齐新稿）完成追加。"
        )

    lines: list[str] = [
        f"请在草稿中把以下 {len(specs)} 条 B-roll 素材按精确时间码追加到原 A-roll 上方：",
        "全部 B-roll 强制静音，叠加在主轨上方独立视频轨，严禁改动原 A-roll 主轨片段"
        "（不得删除、裁剪、移动或错位原主轨片段）。",
    ]
    cursor = 0.0
    for index, spec in enumerate(specs, start=1):
        if spec.target_start_sec is None:
            target_start = cursor
        else:
            target_start = spec.target_start_sec
        source_end = spec.source_start_sec + spec.source_duration_sec
        target_end = target_start + spec.source_duration_sec
        cursor = max(cursor, target_end)
        note_text = f"；备注：{spec.note}" if spec.note else ""
        lines.append(
            f"{index}. 附件「{Path(spec.path).name}」{spec.path}："
            f"source_start_sec={_fmt_seconds(spec.source_start_sec)}s，"
            f"source_duration_sec={_fmt_seconds(spec.source_duration_sec)}s，"
            f"源终点={_fmt_seconds(source_end)}s，"
            f"target_start_sec={_fmt_seconds(target_start)}s，"
            f"目标终点={_fmt_seconds(target_end)}s；强制静音，"
            f"放在原主轨上方独立视频轨{note_text}。"
        )

    core_instructions = "\n".join(lines)
    director_prompt = policy.build_director_prompt(
        core_instructions,
        extra_constraints=extra_notes,
    )
    attachments = policy.validate_attachments(
        [
            {"path": spec.path, "name": Path(spec.path).name or spec.path}
            for spec in specs
        ]
    )
    task_result = client.open_and_submit_task(
        pid,
        director_prompt,
        attachments=attachments,
        detach_conversation=detach_conversation,
        project_name=project_name,
        poll=poll,
        enforce_director_clauses=True,
    )
    return {
        "route": ROUTE_1_NAME,
        "broll_count": len(specs),
        "director_prompt": director_prompt,
        "attachments": attachments,
        "task_result": task_result,
        "visual_verify_reminder": VISUAL_VERIFY_REMINDER,
    }


# ---------------------------------------------------------------------------
# 路线 3：0 积分导出参考片 + 本地 ASR + 纯 B-roll 对齐新稿
# ---------------------------------------------------------------------------


def _normalize_asr_segments(asr_segments: Any) -> list[dict[str, Any]]:
    if asr_segments is None:
        return []
    if isinstance(asr_segments, dict):
        asr_segments = _extract_asr_segments(asr_segments)
    if not isinstance(asr_segments, (list, tuple)):
        raise policy.PolicyViolationError("asr_segments 必须为 segments 列表")

    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(asr_segments):
        label = f"asr_segments[{index}]"
        if not isinstance(item, dict):
            raise policy.PolicyViolationError(f"{label} 必须为 dict")
        start_raw = item.get("start", item.get("start_s"))
        end_raw = item.get("end", item.get("end_s"))
        if start_raw is None or end_raw is None:
            raise policy.PolicyViolationError(f"{label} 必须包含 start 与 end")
        start = _require_nonnegative_number(start_raw, f"{label}.start")
        end = _require_nonnegative_number(end_raw, f"{label}.end")
        if end < start:
            raise policy.PolicyViolationError(
                f"{label}.end 必须 >= start，当前 start={start}, end={end}"
            )
        text_raw = item.get("text", "")
        if text_raw is None:
            text = ""
        elif isinstance(text_raw, str):
            text = text_raw
        else:
            raise policy.PolicyViolationError(f"{label}.text 必须为字符串")
        normalized.append({"start": start, "end": end, "text": text})
    return normalized


def _coerce_aligner_start(item: Any, label: str) -> float | None:
    if item is None:
        return None
    if isinstance(item, BrollClipSpec):
        if item.target_start_sec is None:
            return None
        return _require_nonnegative_number(item.target_start_sec, label)
    if isinstance(item, dict):
        if "target_start_s" in item:
            raise policy.PolicyViolationError(
                f"{label} 不再支持旧字段 target_start_s，请改用新字段 target_start_sec"
            )
        for key in ("target_start_sec", "target_start", "start"):
            if key in item:
                value = item.get(key)
                if value is None:
                    return None
                return _require_nonnegative_number(value, f"{label}.{key}")
        return None
    if isinstance(item, (list, tuple)):
        if not item:
            return None
        return _require_nonnegative_number(item[0], f"{label}[0]")
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        return _require_nonnegative_number(item, label)
    raise policy.PolicyViolationError(
        f"{label} 返回的 B-roll 目标起点格式不支持：{type(item).__name__}"
    )


def _parse_aligner_result(
    align_result: Any, specs: list[BrollClipSpec]
) -> list[float | None]:
    items: list[Any] | None = None
    if align_result is None:
        return [None] * len(specs)
    if isinstance(align_result, dict):
        if "target_start_s" in align_result:
            raise policy.PolicyViolationError(
                "broll_aligner 返回结果不再支持旧字段 target_start_s，"
                "请改用新字段 target_start_sec"
            )
        for key in (
            "target_starts",
            "target_start_sec",
            "starts",
            "positions",
            "segments",
            "items",
        ):
            value = align_result.get(key)
            if isinstance(value, (list, tuple)):
                items = list(value)
                break
        if items is None:
            by_path: list[Any] = []
            any_found = False
            for spec in specs:
                if spec.path in align_result:
                    by_path.append(align_result[spec.path])
                    any_found = True
                else:
                    by_path.append(None)
            if any_found:
                items = by_path
    elif isinstance(align_result, (list, tuple)):
        items = list(align_result)

    if items is None:
        raise policy.PolicyViolationError(
            "broll_aligner 必须返回目标起点列表、字典列表或带 positions/segments 的字典"
        )
    starts: list[float | None] = []
    for index, spec in enumerate(specs):
        if index >= len(items):
            starts.append(None)
            continue
        starts.append(
            _coerce_aligner_start(items[index], f"broll_aligner 结果[{index}]")
        )
    return starts


def _find_keyword_start(
    keyword: str | None, asr_segments: list[dict[str, Any]]
) -> float | None:
    if not isinstance(keyword, str) or not keyword.strip():
        return None
    needle = keyword.strip().lower()
    for segment in asr_segments:
        text = segment.get("text", "")
        if isinstance(text, str) and needle in text.lower():
            return float(segment["start"])
    return None


def build_route_3_broll_plan(
    broll_items: Any,
    asr_segments: Any,
    *,
    draft_name: str,
    canvas: tuple[int, int] = (1080, 1920),
    fps: float = 60.0,
    broll_aligner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """生成完全符合 plain_draft edit_plan.json v1.0 的纯 B-roll 对齐计划。"""
    specs = normalize_broll_items(broll_items)
    name = _require_nonempty_str(draft_name, "draft_name")
    canvas_w, canvas_h = _validate_canvas(canvas)
    fps_value = _validate_fps(fps)
    asr_list = _normalize_asr_segments(asr_segments)

    aligned_starts: list[float | None] | None = None
    if broll_aligner is not None:
        if not callable(broll_aligner):
            raise policy.PolicyViolationError("broll_aligner 必须为可调用对象或 None")
        align_result = broll_aligner(asr_list, specs)
        aligned_starts = _parse_aligner_result(align_result, specs)

    desired_starts: list[float | None] = []
    for index, spec in enumerate(specs):
        desired: float | None = None
        if aligned_starts is not None:
            desired = aligned_starts[index]
        if desired is None:
            desired = spec.target_start_sec
        if desired is None:
            desired = _find_keyword_start(spec.keyword, asr_list)
        if desired is None and asr_list:
            desired = float(asr_list[min(index, len(asr_list) - 1)]["start"])
        desired_starts.append(desired)

    # 同轨严格防重叠：若目标位置与已排片段冲突，顺次右移到冲突片段结束点。
    placed: list[tuple[float, float]] = []
    segments: list[dict[str, Any]] = []
    for spec, desired in zip(specs, desired_starts):
        duration = spec.source_duration_sec
        start = 0.0 if desired is None else max(0.0, float(desired))
        while True:
            conflict_end: float | None = None
            for existing_start, existing_end in placed:
                if start < existing_end and start + duration > existing_start:
                    if conflict_end is None or existing_end > conflict_end:
                        conflict_end = existing_end
            if conflict_end is None:
                break
            start = conflict_end
        end = start + duration
        placed.append((start, end))
        segments.append(
            {
                "path": spec.path,
                "source_start_sec": spec.source_start_sec,
                "source_duration_sec": spec.source_duration_sec,
                "target_start_sec": start,
                "target_duration_sec": spec.source_duration_sec,
                "mute": True,
                "volume": 0.0,
                "auto_landscape_fill": spec.auto_landscape_fill,
                "role": "overlay",
            }
        )

    # plan.py 的 video_tracks[0] 必须是带非空 segments 的主轨；
    # 路线 3 是纯 B-roll 新稿，因此把唯一非空的 B-roll 对齐轨放在首轨。
    return {
        "schema_version": "1.0",
        "draft_name": name,
        "canvas": {"width": canvas_w, "height": canvas_h},
        "fps": fps_value,
        "video_tracks": [
            {
                "name": "B-roll对齐轨",
                "is_overlay": True,
                "segments": segments,
            }
        ],
        "subtitles": [],
    }


def _extract_asr_segments(asr_result: Any) -> list[Any]:
    if isinstance(asr_result, (list, tuple)):
        return list(asr_result)
    if isinstance(asr_result, dict):
        for key in ("segments", "asr_segments", "result", "data"):
            value = asr_result.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
    segments_attr = getattr(asr_result, "segments", None)
    if isinstance(segments_attr, (list, tuple)):
        return list(segments_attr)
    raise policy.PolicyViolationError(
        "ASR 转写结果中缺少 segments 列表，无法进行 B-roll 时间码对齐"
    )


def _load_default_asr_runner() -> Callable[[str], Any]:
    try:
        from scripts.brain.asr import transcribe  # type: ignore
    except ImportError:
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from scripts.brain.asr import transcribe  # type: ignore
    return transcribe


def _load_default_draft_builder() -> Callable[..., Any]:
    try:
        from scripts.plain_draft.engine import build_and_write_draft  # type: ignore
    except ImportError:
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from scripts.plain_draft.engine import build_and_write_draft  # type: ignore
    return build_and_write_draft


def execute_broll_route_3(
    client: JianyingMcpClient,
    project_id: str,
    broll_items: Any,
    *,
    export_dir: str,
    draft_name: str,
    canvas: tuple[int, int] = (1080, 1920),
    fps: float = 60.0,
    export_title: str | None = None,
    export_resolution: str = "720P",
    asr_runner: Callable[[str], Any] | None = None,
    draft_builder: Callable[..., Any] | None = None,
    broll_aligner: Callable[..., Any] | None = None,
    media_prober: Callable[[str], Any] | None = None,
    draft_root: Any = None,
    output_parent: Any = None,
    project_name: str | None = None,
) -> dict[str, Any]:
    """路线 3：全程 0 积分，导出参考片 → ASR → 纯 B-roll 对齐新稿。"""
    pid = _require_nonempty_str(project_id, "project_id")
    specs = normalize_broll_items(broll_items)
    export_dir_text = _require_absolute_path_str(export_dir, "export_dir")
    name = _require_nonempty_str(draft_name, "draft_name")
    _validate_canvas(canvas)
    _validate_fps(fps)
    if not isinstance(export_resolution, str) or not export_resolution.strip():
        raise policy.PolicyViolationError("export_resolution 必须为非空字符串")

    # 步骤 1：0 积分导出老草稿参考片（内部仍经过人工确认门禁）。
    title = (
        export_title.strip()
        if isinstance(export_title, str) and export_title.strip()
        else f"{name}_参考片"
    )
    export_bundle = run_zero_credit_export(
        client,
        pid,
        title=title,
        directory=export_dir_text,
        resolution=export_resolution.strip(),
        project_name=project_name,
    )
    exported_path = export_bundle.get("exported_path")
    if not isinstance(exported_path, str) or not exported_path.strip():
        raise policy.McpAdapterError(
            "0 积分导出回执没有返回本地参考片路径，无法定位参考片继续做 ASR 对齐；"
            "请检查 export_video 返回的 outputPath/videoPath/filePath/files 字段。"
        )
    reference_video_path = exported_path.strip()

    # 步骤 2：本地 ASR 听出参考片最新时间码。
    runner = asr_runner if asr_runner is not None else _load_default_asr_runner()
    if not callable(runner):
        raise policy.PolicyViolationError("asr_runner 必须为可调用对象或 None")
    asr_result = runner(reference_video_path)
    asr_segments = _extract_asr_segments(asr_result)

    # 步骤 3：按 ASR 时间码生成纯 B-roll 对齐计划并交给引擎 1 建新稿。
    edit_plan = build_route_3_broll_plan(
        specs,
        asr_segments,
        draft_name=name,
        canvas=canvas,
        fps=fps,
        broll_aligner=broll_aligner,
    )
    builder = (
        draft_builder if draft_builder is not None else _load_default_draft_builder()
    )
    if not callable(builder):
        raise policy.PolicyViolationError("draft_builder 必须为可调用对象或 None")
    draft_result = builder(
        edit_plan,
        draft_root=draft_root,
        output_parent=output_parent,
        media_prober=media_prober,
    )

    return {
        "route": ROUTE_3_NAME,
        "credits_spent": 0,
        "broll_count": len(specs),
        "reference_video_path": reference_video_path,
        "asr_segments": asr_segments,
        "edit_plan": edit_plan,
        "draft_result": draft_result,
        "paste_guide": ROUTE_3_PASTE_GUIDE,
        "visual_verify_reminder": VISUAL_VERIFY_REMINDER,
    }


# ---------------------------------------------------------------------------
# 自动路由入口
# ---------------------------------------------------------------------------


def execute_broll_append(
    client: JianyingMcpClient,
    project_id: str,
    broll_items: Any,
    *,
    prefer_zero_credits: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """自动选择路线 1 或路线 3 追加 B-roll，并在结果中附带 route_decision。"""
    decision = choose_broll_route(
        broll_items, prefer_zero_credits=prefer_zero_credits
    )
    if decision.route == ROUTE_1_NAME:
        result = execute_broll_route_1(
            client, project_id, broll_items, **kwargs
        )
    else:
        result = execute_broll_route_3(
            client, project_id, broll_items, **kwargs
        )
    result["route_decision"] = decision
    return result
