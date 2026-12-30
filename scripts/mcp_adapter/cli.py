#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪映 MCP 引擎 2 极简一行 CLI（纯 Python 标准库）。

五个子命令：
- estimate：纯本地 0 积分预估（历史口径：零历史单轮防抖约 18 分、
  零历史单轮批量调光 1–12 参数约 24 分、同项目续聊约 38+ 分），不连接剪映；
- polish：零历史单轮批量合并下发单素材右侧「调节」调光；防抖因剪映 12.1+
  Agent 内部 draft algo video-stabilize 平台限制（err_code: -100147，
  video_stable matrix path escapes the draft root）继续前置拦截，任何防抖请求
  （--stabilize-level 或 spec-json 中的 stabilize_level）都会前置拦截并提示在
  剪映客户端右侧面板手动开启「防抖 → 推荐」；未传 --confirm 且非 --dry-run 时安全拒绝；
- edit：对已存在的密文草稿执行受控中途原地续剪（局部换镜/删除/修剪入出点/
  顶部 10%–20% 避脸花字标题），零历史单轮合并下发；未传 --confirm 且非 --dry-run 时安全拒绝；
- append-broll：对密文老稿追加 B-roll（路线 1 ≤10 条 / >10 条或追求 0 积分前置拦截引导路线 3）；
- export：0 积分静默导出，调用 workflows.run_zero_credit_export，仍必过人工
  确认门禁；未传 --confirm 且非 --dry-run 时安全拒绝。

安全红线：
- 剪映将「曝光」映射为右侧「调节 → 光感（light_sensation）」；
- 所有写操作与导出都必须显式 --confirm，绝不自动同意确认门禁；
- 支持注入 client_factory / transport_factory 便于纯 Mock 单元测试。
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

try:  # 作为包导入：scripts.mcp_adapter.cli
    from . import policy, workflows
    from .client import ConfirmationDecision, JianyingMcpClient
    from .transport import StdioMcpTransport
except ImportError:  # 作为脚本直接运行：python scripts/mcp_adapter/cli.py
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    import policy  # type: ignore
    import workflows  # type: ignore
    from client import ConfirmationDecision, JianyingMcpClient  # type: ignore
    from transport import StdioMcpTransport  # type: ignore

__all__ = [
    "EXPOSURE_MAPPING_NOTE",
    "EXPOSURE_MAPPING_DETAIL",
    "BRIDGE_ERROR_GUIDE",
    "ESTIMATE_TIERS",
    "CliError",
    "build_parser",
    "main",
]

# ---------------------------------------------------------------------------
# 常量与 V0.3-P0 实测积分口径
# ---------------------------------------------------------------------------

CREDITS_STABILIZE_SINGLE_ROUND = "约 18 积分（零历史单轮防抖）"
CREDITS_ADJUST_BATCH_SINGLE_ROUND = "约 24 积分（零历史单轮批量调光 1–12 参数）"
CREDITS_REUSE_SESSION = "约 38+ 积分（同项目续聊复用会话，触发上下文税）"
CREDITS_EDIT_SINGLE_ROUND = (
    "约 50～80 积分（零历史单轮中途原地续剪，最终以剪映客户端扣费为准）"
)
CREDITS_BROLL_ROUTE_1 = (
    "约 50～80 积分（零历史单轮追加 B-roll，最终以剪映客户端扣费为准）"
)
STABILIZE_PLATFORM_LIMIT_NOTE = (
    "剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
    "video_stable matrix path escapes the draft root）"
)

ESTIMATE_TIERS = {
    "zero_history_single_round_stabilize": CREDITS_STABILIZE_SINGLE_ROUND,
    "zero_history_single_round_batch_adjust_1_to_12_params": (
        CREDITS_ADJUST_BATCH_SINGLE_ROUND
    ),
    "same_project_reuse_session": CREDITS_REUSE_SESSION,
}

EXPOSURE_MAPPING_NOTE = (
    "剪映将「曝光」映射为右侧「调节 → 光感（light_sensation）」"
)
EXPOSURE_MAPPING_DETAIL = (
    "剪映底层将「曝光」映射为右侧「调节 → 光感（light_sensation）」，"
    "属于正常映射，不会新建滤镜层或调节层"
)

BRIDGE_ERROR_GUIDE = (
    "【剪映 MCP Bridge 连接排查指引】\n"
    "1. 请确认剪映专业版已打开并完全初始化（已进入草稿编辑主界面，"
    "并等待 AI 剪辑助手服务就绪）；\n"
    "2. 运行 python scripts/env_check.py --json 检查 bridge 状态与依赖；\n"
    "3. 若刚重启剪映，请稍等几秒后再重试。"
)

_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_ADJUST_SPLIT_RE = re.compile(r"[,，;；\n]")

_TASK_FAILURE_STATUSES = frozenset(
    {"failed", "error", "cancelled", "canceled", "rejected", "aborted", "timeout"}
)


class CliError(Exception):
    """命令行参数或输入校验错误（带可选排查指引）。"""

    def __init__(self, message: str, *, guide: str | None = None) -> None:
        super().__init__(message)
        self.guide = guide


# ---------------------------------------------------------------------------
# 基础输出与错误处理
# ---------------------------------------------------------------------------


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _fail(
    args: argparse.Namespace,
    message: str,
    *,
    guide: str | None = None,
    command: str | None = None,
    extra: dict[str, Any] | None = None,
) -> int:
    print(message, file=sys.stderr)
    if guide:
        print(guide, file=sys.stderr)
    if getattr(args, "json", False):
        payload: dict[str, Any] = {"ok": False, "error": message}
        if command:
            payload["command"] = command
        if guide:
            payload["troubleshooting"] = guide
        if extra:
            payload.update(extra)
        _print_json(payload)
    return 1


def _is_bridge_error_text(text: Any) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if "暂时无法连接剪映" in text or "无法连接剪映" in text:
        return True
    lower = text.lower()
    if "bridge_unreachable" in lower or "bridge_not_ready" in lower:
        return True
    if "bridge" in lower:
        markers = (
            "不可达",
            "无法连接",
            "连接失败",
            "未就绪",
            "未启动",
            "超时",
            "unreachable",
            "not ready",
            "refused",
            "econnrefused",
            "disconnect",
            "timeout",
            "unavailable",
            "error",
        )
        if any(marker in lower for marker in markers):
            return True
    return False


def _contains_bridge_error(obj: Any, depth: int = 0) -> bool:
    if depth > 6:
        return False
    if isinstance(obj, str):
        return _is_bridge_error_text(obj)
    if isinstance(obj, dict):
        return any(_contains_bridge_error(value, depth + 1) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_bridge_error(item, depth + 1) for item in obj)
    if obj is None:
        return False
    return _is_bridge_error_text(str(obj))


def _friendly_error(exc: BaseException) -> tuple[str, str | None]:
    text = str(exc).strip() or exc.__class__.__name__
    if isinstance(exc, CliError):
        return text, exc.guide
    if _is_bridge_error_text(text) or isinstance(exc, policy.TransportError):
        if "暂时无法连接剪映" in text:
            prefix = "暂时无法连接剪映（Bridge 不可达）"
        else:
            prefix = "与剪映 MCP 通信失败（Bridge 不可达或未就绪）"
        return f"{prefix}：{text}", BRIDGE_ERROR_GUIDE
    if isinstance(exc, policy.ConfirmationRequiredError):
        return f"操作需要人工确认，已中止（未获得授权）：{text}", None
    if isinstance(exc, policy.ProjectSwitchRequiredError):
        return f"剪映要求先切换当前草稿，已中止：{text}", None
    if isinstance(exc, policy.PolicyViolationError):
        return f"参数或安全策略校验未通过：{text}", None
    if isinstance(exc, policy.TaskFailedError):
        return f"剪映任务执行失败：{text}", None
    if isinstance(exc, policy.McpAdapterError):
        return f"剪映 MCP 适配层错误：{text}", None
    if isinstance(exc, json.JSONDecodeError):
        return f"JSON 解析失败：{text}", None
    if isinstance(exc, OSError):
        return f"读写文件或目录失败：{text}", None
    if isinstance(exc, ValueError):
        return f"参数格式错误：{text}", None
    return f"执行失败：{text}", None


def _extract_response_failure(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    if response.get("isError") is True:
        for key in (
            "errorMessage",
            "error_message",
            "error",
            "message",
            "text",
            "detail",
            "reason",
        ):
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return "剪映返回错误结果"
    status = None
    for key in ("status", "taskStatus", "task_status", "state"):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            status = value.strip()
            break
    if status is not None and status.lower() in _TASK_FAILURE_STATUSES:
        for key in (
            "errorMessage",
            "error_message",
            "error",
            "message",
            "text",
            "detail",
            "reason",
        ):
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return f"任务状态：{status}"
    if response.get("succeeded") is False and response.get("terminal") is True:
        for key in (
            "error_message",
            "errorMessage",
            "error",
            "message",
            "text",
        ):
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return "剪映任务未成功完成"
    return None


# ---------------------------------------------------------------------------
# 客户端注入与人工确认门禁
# ---------------------------------------------------------------------------


def _approve_confirmation_handler():
    def handler(request: Any = None) -> ConfirmationDecision:
        if getattr(request, "is_project_switch", False) is True:
            return ConfirmationDecision(
                approved=False,
                reason=(
                    "检测到跨草稿切换请求（project_switch_required），"
                    "为避免误改其他草稿已拒绝自动切换；请先确认并改用精确 --project-id。"
                ),
            )
        return ConfirmationDecision(
            approved=True,
            reason="用户在命令行显式传入 --confirm，已获明确授权",
        )

    return handler


def _invoke_client_factory(
    factory: Any,
    *,
    transport_factory: Any = None,
    confirmation_handler: Any = None,
) -> Any:
    if not callable(factory):
        raise CliError("client_factory 必须为可调用对象")
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory()

    params = sig.parameters
    has_var_kw = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    transport_state: dict[str, Any] = {"created": False, "value": None}

    def _get_transport() -> Any:
        if not transport_state["created"]:
            if transport_factory is not None:
                transport_state["value"] = transport_factory()
            else:
                transport_state["value"] = StdioMcpTransport()
            transport_state["created"] = True
        return transport_state["value"]

    positional: list[Any] = []
    keyword: dict[str, Any] = {}
    provided: set[str] = set()
    for name, param in params.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name == "transport":
            value = _get_transport()
        elif name == "transport_factory":
            value = transport_factory
        elif name == "confirmation_handler":
            value = confirmation_handler
        else:
            if param.default is inspect.Parameter.empty:
                raise CliError(f"client_factory 存在不支持的必填参数：{name}")
            continue
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            positional.append(value)
        else:
            keyword[name] = value
        provided.add(name)

    if has_var_kw and "confirmation_handler" not in provided:
        keyword["confirmation_handler"] = confirmation_handler
    if has_var_kw and transport_factory is not None and "transport" not in provided:
        keyword["transport"] = _get_transport()

    return factory(*positional, **keyword)


def _create_client(
    *,
    client_factory: Any = None,
    transport_factory: Any = None,
    confirmation_handler: Any = None,
) -> Any:
    if client_factory is not None:
        client = _invoke_client_factory(
            client_factory,
            transport_factory=transport_factory,
            confirmation_handler=confirmation_handler,
        )
        if client is None:
            raise CliError("client_factory 返回了空客户端")
        return client
    transport = (
        transport_factory() if transport_factory is not None else StdioMcpTransport()
    )
    if transport is None:
        raise CliError("transport_factory 返回了空传输层")
    return JianyingMcpClient(
        transport, confirmation_handler=confirmation_handler
    )


def _close_client(client: Any) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 参数解析与校验辅助
# ---------------------------------------------------------------------------


def _format_adjust_value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return format(float(value), ".10g")


def _validate_adjust_mapping(mapping: Any, label: str) -> dict[str, float]:
    if not isinstance(mapping, dict) or not mapping:
        raise CliError(f"{label} 必须为非空对象（滑块名=数值）")
    validated: dict[str, float] = {}
    for raw_slider, raw_value in mapping.items():
        if not isinstance(raw_slider, str) or not raw_slider.strip():
            raise CliError(f"{label} 包含无效滑块名称：{raw_slider!r}")
        slider = raw_slider.strip()
        if slider not in workflows.ALLOWED_ADJUST_SLIDERS:
            raise CliError(
                f"不支持的滑块名称：{slider!r}；仅支持："
                f"{sorted(workflows.ALLOWED_ADJUST_SLIDERS)}"
            )
        if isinstance(raw_value, bool):
            raise CliError(f"滑块「{slider}」的数值必须为数字，拒绝布尔值")
        if isinstance(raw_value, str):
            try:
                number = float(raw_value.strip())
            except ValueError as exc:
                raise CliError(
                    f"滑块「{slider}」的数值无法解析：{raw_value!r}"
                ) from exc
        elif isinstance(raw_value, (int, float)):
            number = float(raw_value)
        else:
            raise CliError(
                f"滑块「{slider}」的数值必须为数字，当前类型："
                f"{type(raw_value).__name__}"
            )
        if not math.isfinite(number):
            raise CliError(f"滑块「{slider}」的数值必须为有限数字，当前：{raw_value!r}")
        if number < workflows.MIN_ADJUST_VALUE or number > workflows.MAX_ADJUST_VALUE:
            raise CliError(
                f"滑块「{slider}」数值越界：必须在 "
                f"[{workflows.MIN_ADJUST_VALUE:g}, {workflows.MAX_ADJUST_VALUE:g}] "
                f"范围内，当前：{_format_adjust_value(number)}"
            )
        validated[slider] = number
    return validated


def _parse_adjust_tokens(tokens: list[str] | None) -> dict[str, float]:
    if not tokens:
        return {}
    raw_mapping: dict[str, float] = {}
    for token in tokens:
        if not isinstance(token, str) or not token.strip():
            continue
        parts = [
            part.strip()
            for part in _ADJUST_SPLIT_RE.split(token)
            if part.strip()
        ]
        for part in parts:
            normalized = part.replace("＝", "=")
            if "=" not in normalized:
                raise CliError(
                    f"调光参数格式错误：{part!r}，应为 滑块=数值"
                    "（例如 --adjust 曝光=10）"
                )
            slider_raw, value_raw = normalized.split("=", 1)
            slider = slider_raw.strip()
            value_text = value_raw.strip()
            if not slider or not value_text:
                raise CliError(
                    f"调光参数格式错误：{part!r}，应为 滑块=数值"
                    "（例如 --adjust 曝光=10）"
                )
            try:
                number = float(value_text)
            except ValueError as exc:
                raise CliError(
                    f"滑块「{slider}」的数值无法解析：{value_text!r}"
                ) from exc
            raw_mapping[slider] = number
    if not raw_mapping:
        return {}
    return _validate_adjust_mapping(raw_mapping, "--adjust")


def _load_spec_json(raw: Any) -> Any:
    if not isinstance(raw, str) or not raw.strip():
        raise CliError("--spec-json 不能为空")
    text = raw.strip()
    if not (text.startswith("{") or text.startswith("[")):
        path = Path(text)
        if not path.is_file():
            raise CliError(
                f"未找到 --spec-json 指定的文件：{raw}；"
                "也可以直接传入 JSON 字符串"
            )
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CliError(f"读取 --spec-json 文件失败：{exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CliError(f"--spec-json 不是合法 JSON：{exc}") from exc


def _normalize_clip_entry(item: Any, index: int) -> dict[str, Any]:
    label = f"第 {index} 个片段"
    if not isinstance(item, dict):
        raise CliError(f"{label} 必须为 JSON 对象")
    clip_desc = None
    for key in ("clip_desc", "clip", "desc", "description", "target"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            clip_desc = value.strip()
            break
    if not clip_desc:
        raise CliError(f"{label} 缺少非空的 clip_desc")

    stabilize_level: str | None = None
    for key in ("stabilize_level", "stabilize", "防抖档位", "防抖"):
        if key not in item:
            continue
        value = item.get(key)
        if value is None or value is False:
            stabilize_level = None
        else:
            # 严禁悄悄跳过防抖字段：任何非关闭的防抖请求都直接前置拦截。
            raise CliError(workflows.STABILIZE_DISABLED_MESSAGE)
        break

    adjust: dict[str, float] = {}
    for key in ("adjust", "adjustments", "调节", "sliders"):
        if key not in item:
            continue
        raw_adjust = item.get(key)
        if raw_adjust is None:
            adjust = {}
        elif isinstance(raw_adjust, dict):
            adjust = (
                _validate_adjust_mapping(raw_adjust, f"{label} 的 adjust")
                if raw_adjust
                else {}
            )
        elif isinstance(raw_adjust, list):
            adjust = _parse_adjust_tokens([str(entry) for entry in raw_adjust])
        else:
            raise CliError(f"{label} 的 adjust 必须为对象（滑块名=数值）")
        break

    if not adjust:
        raise CliError(
            f"{label} 至少需要配置调光滑块（adjust 字段）；"
            f"{workflows.STABILIZE_DISABLED_MESSAGE}"
        )
    return {
        "clip_desc": clip_desc,
        "stabilize_level": stabilize_level,
        "adjust": adjust,
    }


def _normalize_polish_clips(args: argparse.Namespace) -> list[dict[str, Any]]:
    # 任何 --stabilize-level 请求都在接触 MCP 之前直接前置拦截。
    if args.stabilize_level is not None:
        raise CliError(workflows.STABILIZE_DISABLED_MESSAGE)
    single_used = (
        args.clip_desc is not None
        or args.stabilize_level is not None
        or bool(args.adjust)
    )
    if args.spec_json is not None:
        if single_used:
            raise CliError(
                "--spec-json 与单条参数（--clip-desc/--stabilize-level/--adjust）"
                "不能同时使用"
            )
        data = _load_spec_json(args.spec_json)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = None
            for key in ("clips", "items", "segments"):
                value = data.get(key)
                if isinstance(value, list):
                    items = value
                    break
            if items is None:
                if any(key in data for key in ("clip_desc", "clip", "desc")):
                    items = [data]
                else:
                    raise CliError(
                        "--spec-json 需为片段列表或包含 clips 列表的对象"
                    )
        else:
            raise CliError("--spec-json 需为片段列表或包含 clips 列表的对象")
        if not items:
            raise CliError("--spec-json 至少需要包含 1 个片段")
        return [
            _normalize_clip_entry(item, index)
            for index, item in enumerate(items, start=1)
        ]

    if not isinstance(args.clip_desc, str) or not args.clip_desc.strip():
        raise CliError("请提供 --clip-desc（单条模式）或 --spec-json（批量模式）")
    adjust = _parse_adjust_tokens(args.adjust)
    if not adjust:
        raise CliError(
            "单条模式必须提供 --adjust 调光参数；"
            f"{workflows.STABILIZE_DISABLED_MESSAGE}"
        )
    return [
        {
            "clip_desc": args.clip_desc.strip(),
            "stabilize_level": None,
            "adjust": adjust,
        }
    ]


def _summarize_clips(clips: list[dict[str, Any]]) -> dict[str, int]:
    stabilize_clip_count = sum(
        1 for clip in clips if clip.get("stabilize_level")
    )
    adjust_clip_count = sum(1 for clip in clips if clip.get("adjust"))
    adjust_param_count = sum(
        len(clip.get("adjust") or {}) for clip in clips
    )
    return {
        "clip_count": len(clips),
        "stabilize_clip_count": stabilize_clip_count,
        "adjust_clip_count": adjust_clip_count,
        "adjust_param_count": adjust_param_count,
    }


def _estimate_polish_credits(clips: list[dict[str, Any]]) -> str:
    del clips
    return "约 24 积分（零历史单轮批量调光 1–12 参数，最终以剪映客户端扣费为准）"


def _build_polish_prompt(clips: list[dict[str, Any]]) -> tuple[str, bool]:
    adjust_items = [clip for clip in clips if clip.get("adjust")]
    uses_exposure = any("曝光" in (clip.get("adjust") or {}) for clip in clips)

    lines: list[str] = [
        "请在同一轮剪映 AI 剪辑任务中一次性完成以下全部单素材「调节」调光，"
        "所有片段和参数必须在本次单轮内全部执行完毕，严禁拆成多轮续聊或分批提交。"
    ]
    lines.append(
        f"一、右侧「调节」选项卡滑块（共 {len(adjust_items)} 个片段）："
    )
    for index, clip in enumerate(adjust_items, start=1):
        slider_text = "，".join(
            f"{name}={_format_adjust_value(value)}"
            for name, value in clip["adjust"].items()
        )
        lines.append(
            f"{index}. 片段：{clip['clip_desc']}；直接修改该片段自身右侧"
            f"「调节」选项卡中的滑块数值：{slider_text}；"
            "未列出的滑块保持原值，不要改到其他片段。"
        )
    lines.append("二、通用红线（必须逐条严格遵守）：")
    lines.append("- 严禁新建滤镜层或调节层（严禁新建滤镜轨或调节层）。")
    lines.append(
        "- 严禁改动、删除、裁剪或错位其他轨道和片段，严禁修改任何片段的入出点。"
    )
    lines.append("- 严禁添加或修改段间转场、字幕、配乐等其他效果。")
    if uses_exposure:
        lines.append(f"- 说明：{EXPOSURE_MAPPING_DETAIL}。")

    extras = [
        "本次为单轮批量合并下发：全部调光参数合并在同一条任务中一次完成，"
        "严禁拆成多轮续聊或分批提交。",
    ]
    if uses_exposure:
        extras.append(
            f"{EXPOSURE_MAPPING_NOTE}，属于正常现象，无需新建滤镜层或调节层。"
        )
    prompt = policy.build_director_prompt(
        "\n".join(lines), extra_constraints=extras
    )
    return prompt, uses_exposure


def _is_absolute_local_path(path_str: str) -> bool:
    if not path_str:
        return False
    if path_str.startswith("/") or path_str.startswith("\\\\"):
        return True
    if _DRIVE_ABS_RE.match(path_str):
        return True
    try:
        return Path(path_str).is_absolute()
    except (OSError, ValueError):
        return False


def _pick_project_id(item: dict[str, Any]) -> str | None:
    for key in ("projectId", "project_id", "draftId", "draft_id", "id"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return None


def _pick_project_name(item: dict[str, Any]) -> str | None:
    for key in (
        "name",
        "projectName",
        "project_name",
        "draftName",
        "draft_name",
        "title",
    ):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _collect_project_candidates(response: Any) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []

    def scan(obj: Any, depth: int) -> None:
        if depth > 6:
            return
        if isinstance(obj, dict):
            project_id = _pick_project_id(obj)
            project_name = _pick_project_name(obj)
            if project_id and project_name:
                found.append({"id": project_id, "name": project_name})
                return
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    scan(value, depth + 1)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, (dict, list)):
                    scan(item, depth + 1)

    scan(response, 0)
    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for candidate in found:
        if candidate["id"] in seen:
            continue
        seen.add(candidate["id"])
        deduped.append(candidate)
    return deduped


def _resolve_project_id(
    client: Any, project_id: Any, project_name: Any
) -> str:
    if isinstance(project_id, str) and project_id.strip():
        return project_id.strip()
    if not isinstance(project_name, str) or not project_name.strip():
        raise CliError(
            "请至少提供 --project-id 或 --project-name 之一。"
        )
    name = project_name.strip()
    list_projects = getattr(client, "list_projects", None)
    if not callable(list_projects):
        raise CliError(
            "未提供 --project-id 且当前客户端不支持按 --project-name 查询草稿，"
            "请补充 --project-id。"
        )
    try:
        response = list_projects(query=name)
    except TypeError:
        response = list_projects(name)
    candidates = _collect_project_candidates(response)
    exact = [item for item in candidates if item["name"] == name]
    if len(exact) == 1:
        return exact[0]["id"]
    if len(exact) > 1:
        raise CliError(
            f"按草稿名「{name}」匹配到多个草稿，请改用 --project-id 精确指定。"
        )
    fuzzy = [
        item
        for item in candidates
        if name in item["name"] or item["name"] in name
    ]
    if fuzzy:
        hint_names = "、".join(item["name"] for item in fuzzy[:3])
        raise CliError(
            f"未找到与「{name}」完全同名的剪映草稿（相近候选：{hint_names}）；"
            "为防误改其他草稿，已拒绝模糊匹配，请改用精确 --project-name 或 --project-id。"
        )
    raise CliError(
        f"未找到名称为「{name}」的剪映草稿，请检查草稿名或改用 --project-id。"
    )


# ---------------------------------------------------------------------------
# 子命令：estimate
# ---------------------------------------------------------------------------


def _cmd_estimate(args: argparse.Namespace) -> int:
    if args.reuse_session:
        scenario = "same_project_reuse_session"
        estimated = CREDITS_REUSE_SESSION
        advice = [
            "同项目多轮续聊会复用项目 activeAgentSessionId，单轮扣分可能涨到 38+ 分。",
            "请先在本地一次性算齐整条片子的防抖与调光方案，再用 polish 单轮批量合并下发。",
        ]
    elif args.stabilize and args.adjust:
        scenario = "zero_history_single_round_merged"
        estimated = (
            "约 24 积分（零历史单轮合并下发：防抖+批量调光合并为 1 条导演单，"
            "避免拆轮续聊；最终以剪映客户端扣费为准）"
        )
        advice = [
            "防抖单测约 18 分，批量调光 1–12 参数实测约 24 分；合并单轮下发可避免 38+ 分会话税。",
            f"防抖说明：{STABILIZE_PLATFORM_LIMIT_NOTE}，已禁止通过引擎 2 下发防抖，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」；"
            "引擎 2 仅保留单素材调光与 0 积分静默导出。",
            f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}。",
        ]
    elif args.stabilize:
        scenario = "zero_history_single_round_stabilize"
        estimated = CREDITS_STABILIZE_SINGLE_ROUND
        advice = [
            "以上为 V0.3-P0 历史实测口径；v0.3.1 结论 B 已实锤防抖报错属于 "
            f"{STABILIZE_PLATFORM_LIMIT_NOTE}，非我方明文路径字段问题，"
            "已禁止通过引擎 2 下发防抖，请在剪映客户端右侧面板手动开启「防抖 → 推荐」。",
        ]
    elif args.adjust:
        scenario = "zero_history_single_round_batch_adjust"
        estimated = CREDITS_ADJUST_BATCH_SINGLE_ROUND
        advice = [
            "1～12 个调节参数建议合并在同一条导演单中一次下发。",
            f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}。",
        ]
    else:
        scenario = "zero_history_single_round_overview"
        estimated = (
            "约 18～24 积分（零历史单轮；防抖约 18 分，批量调光 1–12 参数约 24 分）"
        )
        advice = [
            "优先零历史单轮批量合并下发；同项目多轮续聊约 38+ 分，应尽量避免。",
            f"防抖说明：{STABILIZE_PLATFORM_LIMIT_NOTE}，已禁止通过引擎 2 下发防抖，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」；"
            "引擎 2 仅保留单素材调光与 0 积分静默导出。",
            f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}。",
        ]

    payload: dict[str, Any] = {
        "ok": True,
        "command": "estimate",
        "scenario": scenario,
        "credits_spent": 0,
        "estimated_credits": estimated,
        "tiers": dict(ESTIMATE_TIERS),
        "exposure_mapping": EXPOSURE_MAPPING_NOTE,
        "advice": advice,
    }
    if args.json:
        _print_json(payload)
        return 0

    print("【精修积分预估（纯本地 0 积分，不连接剪映）】")
    print(f"当前场景：{estimated}")
    print("V0.3-P0 实测积分口径：")
    print(f"  - 零历史单轮防抖：{CREDITS_STABILIZE_SINGLE_ROUND}")
    print(f"  - 零历史单轮批量调光（1–12 参数）：{CREDITS_ADJUST_BATCH_SINGLE_ROUND}")
    print(f"  - 同项目续聊：{CREDITS_REUSE_SESSION}")
    print(f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}")
    for line in advice:
        print(f"提示：{line}")
    return 0


# ---------------------------------------------------------------------------
# 子命令：polish
# ---------------------------------------------------------------------------


def _cmd_polish(
    args: argparse.Namespace,
    *,
    client_factory: Any = None,
    transport_factory: Any = None,
) -> int:
    try:
        clips = _normalize_polish_clips(args)
        summary = _summarize_clips(clips)
        director_prompt, uses_exposure = _build_polish_prompt(clips)
        estimated = _estimate_polish_credits(clips)
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(args, message, guide=guide, command="polish")

    if not args.dry_run and not args.project_id and not args.project_name:
        return _fail(
            args,
            "请至少提供 --project-id 或 --project-name 之一。",
            command="polish",
        )

    if args.dry_run:
        preview_payload: dict[str, Any] = {
            "ok": True,
            "command": "polish",
            "dry_run": True,
            "connected": False,
            "credits_spent": 0,
            "project_id": args.project_id,
            "project_name": args.project_name,
            "merged_single_round": True,
            **summary,
            "estimated_credits": estimated,
            "exposure_mapping": EXPOSURE_MAPPING_NOTE,
            "exposure_used": uses_exposure,
            "clips": clips,
            "director_prompt": director_prompt,
            "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
            "notes": [
                "纯预览模式：未连接剪映 MCP、未消耗积分。",
                "真正提交时必须显式传入 --confirm，并仍会经过客户端人工确认门禁。",
                "防抖说明：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
                "video_stable matrix path escapes the draft root），已禁止通过引擎 2 下发，"
                "请在剪映客户端右侧面板手动开启「防抖 → 推荐」。",
            ],
        }
        if args.json:
            _print_json(preview_payload)
            return 0
        print("【纯预览 dry-run：不连接剪映、不消耗积分】")
        target = args.project_id or args.project_name or "（未指定，真实提交前需补 --project-id 或 --project-name）"
        print(f"目标草稿：{target}")
        print(
            f"片段数：{summary['clip_count']}（调光 {summary['adjust_clip_count']} 个 / "
            f"参数 {summary['adjust_param_count']} 个）"
        )
        print(
            "下发策略：零历史单轮批量合并下发（全部调光合并为 1 条 director_prompt，"
            "仅调用 1 次 open_and_submit_task）"
        )
        print(f"积分预估（V0.3-P0 实测口径）：{estimated}")
        print(f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}")
        print(
            "防抖说明：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
            "video_stable matrix path escapes the draft root），已禁止通过引擎 2 下发，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」。"
        )
        print("导演提示词（已注入禁抽帧复核/禁新建滤镜层调节层/禁改其他片段入出点/禁报错反复重试）：")
        print(director_prompt)
        print(workflows.VISUAL_VERIFY_REMINDER)
        return 0

    if not args.confirm:
        return _fail(
            args,
            "已安全拒绝：polish 会提交剪映 AI 剪辑任务并消耗积分，"
            "必须显式传入 --confirm 才允许执行；"
            "如需先查看将下发的导演提示词与积分预估，请加 --dry-run"
            "（纯预览、不连接剪映、0 积分）。",
            command="polish",
            extra={"dry_run": False, "confirmed": False},
        )

    confirmation_handler = _approve_confirmation_handler()
    client = None
    project_id = None
    task_result = None
    try:
        client = _create_client(
            client_factory=client_factory,
            transport_factory=transport_factory,
            confirmation_handler=confirmation_handler,
        )
        project_id = _resolve_project_id(
            client, args.project_id, args.project_name
        )
        task_result = client.open_and_submit_task(
            project_id,
            director_prompt,
            detach_conversation=True,
            project_name=args.project_name,
            estimated_credits=estimated,
            poll=True,
            enforce_director_clauses=True,
        )
        if _contains_bridge_error(task_result):
            return _fail(
                args,
                "暂时无法连接剪映（Bridge 不可达），任务未成功提交。",
                guide=BRIDGE_ERROR_GUIDE,
                command="polish",
                extra={"project_id": project_id, "dry_run": False},
            )
        failure = _extract_response_failure(task_result)
        if failure:
            return _fail(
                args,
                f"剪映任务执行失败：{failure}",
                command="polish",
                extra={
                    "project_id": project_id,
                    "dry_run": False,
                    "task_result": task_result,
                },
            )
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(
            args,
            message,
            guide=guide,
            command="polish",
            extra={"project_id": project_id, "dry_run": False},
        )
    finally:
        if client is not None:
            _close_client(client)

    receipt: dict[str, Any] = {
        "ok": True,
        "command": "polish",
        "dry_run": False,
        "confirmed": True,
        "project_id": project_id,
        "project_name": args.project_name,
        "merged_single_round": True,
        **summary,
        "estimated_credits": estimated,
        "exposure_mapping": EXPOSURE_MAPPING_NOTE,
        "exposure_used": uses_exposure,
        "clips": clips,
        "director_prompt": director_prompt,
        "task_result": task_result,
        "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
        "notes": [
            "零历史单轮批量合并下发：全部调光已合并为同一条导演提示词，"
            "仅提交 1 次 open_and_submit_task。",
            "防抖说明：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
            "video_stable matrix path escapes the draft root），已禁止通过引擎 2 下发，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」。",
            "实际扣分以剪映客户端显示为准。",
        ],
    }
    if args.json:
        _print_json(receipt)
        return 0

    print("精修任务已提交并完成（零历史单轮批量合并下发）。")
    print(
        f"目标草稿：{args.project_name or ''}（草稿编号：{project_id}）"
    )
    print(
        f"片段数：{summary['clip_count']}（调光 {summary['adjust_clip_count']} 个 / "
        f"参数 {summary['adjust_param_count']} 个）"
    )
    print(f"积分预估（V0.3-P0 实测口径）：{estimated}")
    print(f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}")
    print(
        "防抖说明：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
        "video_stable matrix path escapes the draft root），已禁止通过引擎 2 下发，"
        "请在剪映客户端右侧面板手动开启「防抖 → 推荐」。"
    )
    if isinstance(task_result, dict):
        task_id = task_result.get("taskId") or task_result.get("task_id")
        if task_id:
            print(f"任务编号：{task_id}")
        status = task_result.get("status")
        if status:
            print(f"任务状态：{status}")
        final_message = (
            task_result.get("final_message")
            or task_result.get("finalMessage")
            or task_result.get("message")
        )
        if final_message:
            print(f"完成说明：{final_message}")
    print("导演提示词（已注入禁抽帧复核/禁新建滤镜层调节层/禁改其他片段入出点/禁报错反复重试）：")
    print(director_prompt)
    print(workflows.VISUAL_VERIFY_REMINDER)
    return 0


# ---------------------------------------------------------------------------
# 子命令：export
# ---------------------------------------------------------------------------


def _validate_export_args(
    args: argparse.Namespace,
) -> tuple[str, str, str, str, str]:
    project_id = (
        args.project_id.strip()
        if isinstance(args.project_id, str) and args.project_id.strip()
        else ""
    )
    if not project_id:
        raise CliError("必须提供 --project-id（目标草稿编号）。")
    title = (
        args.title.strip()
        if isinstance(args.title, str) and args.title.strip()
        else ""
    )
    if not title:
        raise CliError("必须提供 --title（导出视频标题）。")
    directory = (
        args.directory.strip()
        if isinstance(args.directory, str) and args.directory.strip()
        else ""
    )
    if not directory:
        raise CliError("必须提供 --directory（本地绝对导出目录）。")
    if not _is_absolute_local_path(directory):
        raise CliError(
            f"--directory 必须为本地绝对路径，当前：{directory!r}"
        )
    resolution = (
        args.resolution.strip()
        if isinstance(args.resolution, str) and args.resolution.strip()
        else ""
    )
    if not resolution:
        raise CliError("--resolution 不能为空。")
    fmt = (
        args.format.strip()
        if isinstance(args.format, str) and args.format.strip()
        else ""
    )
    if not fmt:
        raise CliError("--format 不能为空。")
    return project_id, title, directory, resolution, fmt


def _cmd_export(
    args: argparse.Namespace,
    *,
    client_factory: Any = None,
    transport_factory: Any = None,
) -> int:
    try:
        project_id, title, directory, resolution, fmt = _validate_export_args(args)
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(args, message, guide=guide, command="export")

    if args.dry_run:
        preview_payload: dict[str, Any] = {
            "ok": True,
            "command": "export",
            "dry_run": True,
            "connected": False,
            "credits_spent": 0,
            "project_id": project_id,
            "title": title,
            "directory": directory,
            "resolution": resolution,
            "format": fmt,
            "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
            "notes": [
                "纯预览模式：未连接剪映 MCP、未执行导出、未消耗积分。",
                "真正导出必须显式传入 --confirm，并仍会经过客户端人工确认门禁；导出本身 0 积分。",
            ],
        }
        if args.json:
            _print_json(preview_payload)
            return 0
        print("【纯预览 dry-run：不连接剪映、不导出、0 积分】")
        print(f"目标草稿编号：{project_id}")
        print(f"导出标题：{title}")
        print(f"导出目录：{directory}")
        print(f"分辨率：{resolution}，格式：{fmt}")
        print(
            "说明：真正导出需显式传入 --confirm，仍会经过客户端人工确认门禁；"
            "导出本身不消耗剪映 AI 积分。"
        )
        print(workflows.VISUAL_VERIFY_REMINDER)
        return 0

    if not args.confirm:
        return _fail(
            args,
            "已安全拒绝：export 会调用剪映导出成片，虽为 0 积分但仍必须显式传入 "
            "--confirm 并通过人工确认门禁；如需先预览参数，请加 --dry-run"
            "（纯预览、不连接剪映）。",
            command="export",
            extra={"dry_run": False, "confirmed": False},
        )

    confirmation_handler = _approve_confirmation_handler()
    client = None
    result: Any = None
    try:
        client = _create_client(
            client_factory=client_factory,
            transport_factory=transport_factory,
            confirmation_handler=confirmation_handler,
        )
        result = workflows.run_zero_credit_export(
            client,
            project_id,
            title=title,
            directory=directory,
            resolution=resolution,
            fmt=fmt,
        )
        if _contains_bridge_error(result):
            return _fail(
                args,
                "暂时无法连接剪映（Bridge 不可达），导出未完成。",
                guide=BRIDGE_ERROR_GUIDE,
                command="export",
                extra={"project_id": project_id, "dry_run": False},
            )
        export_result = (
            result.get("export_result") if isinstance(result, dict) else result
        )
        failure = _extract_response_failure(export_result)
        if failure:
            return _fail(
                args,
                f"剪映导出失败：{failure}",
                command="export",
                extra={
                    "project_id": project_id,
                    "dry_run": False,
                    "export_result": export_result,
                },
            )
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(
            args,
            message,
            guide=guide,
            command="export",
            extra={"project_id": project_id, "dry_run": False},
        )
    finally:
        if client is not None:
            _close_client(client)

    exported_path = (
        result.get("exported_path") if isinstance(result, dict) else None
    )
    export_result = (
        result.get("export_result") if isinstance(result, dict) else result
    )
    receipt: dict[str, Any] = {
        "ok": True,
        "command": "export",
        "dry_run": False,
        "confirmed": True,
        "project_id": project_id,
        "title": title,
        "directory": directory,
        "resolution": resolution,
        "format": fmt,
        "credits_spent": 0,
        "exported_path": exported_path,
        "export_result": export_result,
        "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
        "notes": [
            "0 积分静默导出已完成，并已通过客户端人工确认门禁。",
            "如回执未返回明确本地路径，请到导出目录查看成片。",
        ],
    }
    if args.json:
        _print_json(receipt)
        return 0

    print("0 积分静默导出完成（已通过人工确认门禁）。")
    print(f"目标草稿编号：{project_id}")
    print(f"导出标题：{title}")
    print(f"导出目录：{directory}")
    print(f"分辨率：{resolution}，格式：{fmt}")
    if exported_path:
        print(f"导出文件：{exported_path}")
    else:
        print("导出文件：回执未返回明确路径，请到导出目录查看。")
    print("消耗积分：0 积分")
    print(workflows.VISUAL_VERIFY_REMINDER)
    return 0


# ---------------------------------------------------------------------------
# 子命令：edit（密文草稿受控中途原地续剪）
# ---------------------------------------------------------------------------


def _load_edit_operations(args: argparse.Namespace) -> list[dict[str, Any]]:
    locator: dict[str, Any] = {}
    if args.track_index is not None:
        locator["track_index"] = args.track_index
    if args.segment_index is not None:
        locator["segment_index"] = args.segment_index
    if args.segment_id is not None:
        locator["segment_id"] = args.segment_id
    shortcut_used = (
        any(
            value is not None
            for value in (
                args.replace_target,
                args.replace_with,
                args.source_start,
                args.source_duration,
                args.delete_target,
                args.add_title,
                args.title_start,
                args.title_duration,
                args.title_style,
                args.track_index,
                args.segment_index,
                args.segment_id,
            )
        )
        or bool(args.ripple)
    )
    if args.spec_json is not None:
        if shortcut_used:
            raise CliError(
                "--spec-json 与单条快捷参数（--replace-target/--delete-target/"
                "--add-title 等）不能同时使用"
            )
        data = _load_spec_json(args.spec_json)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("operations")
            if not isinstance(items, list):
                raise CliError(
                    "--spec-json 需为操作列表，或包含 operations 列表的对象"
                )
        else:
            raise CliError("--spec-json 需为操作列表，或包含 operations 列表的对象")
        if not items:
            raise CliError("--spec-json 至少需要包含 1 条操作")
        return items

    operations: list[dict[str, Any]] = []
    if (
        args.replace_target is not None
        or args.replace_with is not None
        or args.source_start is not None
        or args.source_duration is not None
    ):
        if not args.replace_target or not args.replace_with:
            raise CliError(
                "换镜快捷参数必须同时提供 --replace-target 与 --replace-with"
            )
        op: dict[str, Any] = {
            "op": "replace_clip",
            "clip_desc": args.replace_target,
            "replacement_path": args.replace_with,
            **locator,
        }
        if args.source_start is not None:
            op["source_start_sec"] = args.source_start
        if args.source_duration is not None:
            op["source_duration_sec"] = args.source_duration
        operations.append(op)
    if args.delete_target is not None or args.ripple:
        if not args.delete_target:
            raise CliError("删除快捷参数必须提供 --delete-target")
        operations.append(
            {
                "op": "delete_clip",
                "clip_desc": args.delete_target,
                "ripple": bool(args.ripple),
                **locator,
            }
        )
    if (
        args.add_title is not None
        or args.title_start is not None
        or args.title_duration is not None
    ):
        if (
            not args.add_title
            or args.title_start is None
            or args.title_duration is None
        ):
            raise CliError(
                "标题快捷参数必须同时提供 --add-title、--title-start 与 --title-duration"
            )
        title_op: dict[str, Any] = {
            "op": "add_title",
            "text": args.add_title,
            "target_start_sec": args.title_start,
            "duration_sec": args.title_duration,
            "top_margin_pct": args.title_top_pct,
        }
        if args.title_style:
            title_op["style_hint"] = args.title_style
        operations.append(title_op)
    if not operations:
        raise CliError(
            "请提供 --spec-json，或使用 --replace-target/--replace-with、"
            "--delete-target、--add-title 等快捷参数"
        )
    return operations


def _cmd_edit(
    args: argparse.Namespace,
    *,
    client_factory: Any = None,
    transport_factory: Any = None,
) -> int:
    try:
        raw_operations = _load_edit_operations(args)
        loaded_handoff = (
            workflows.load_handoff_map(args.handoff_map)
            if args.handoff_map
            else None
        )
        effective_project_name = args.project_name
        if (
            not effective_project_name
            and isinstance(loaded_handoff, dict)
        ):
            draft_name = loaded_handoff.get("draft_name")
            if isinstance(draft_name, str) and draft_name.strip():
                effective_project_name = draft_name.strip()
        director_prompt, attachments, operations = (
            workflows.compile_in_place_edit_prompt(
                raw_operations, handoff_map=loaded_handoff
            )
        )
        estimated = CREDITS_EDIT_SINGLE_ROUND
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(args, message, guide=guide, command="edit")

    handoff_map_loaded = loaded_handoff is not None
    if not args.dry_run and not args.project_id and not effective_project_name:
        return _fail(
            args,
            "请至少提供 --project-id 或 --project-name 之一。",
            command="edit",
        )

    if args.dry_run:
        preview_payload: dict[str, Any] = {
            "ok": True,
            "command": "edit",
            "dry_run": True,
            "connected": False,
            "credits_spent": 0,
            "project_id": args.project_id,
            "project_name": effective_project_name,
            "handoff_map_loaded": handoff_map_loaded,
            "operation_count": len(operations),
            "operations": operations,
            "attachments": attachments,
            "director_prompt": director_prompt,
            "estimated_credits": estimated,
            "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
            "notes": [
                "纯预览模式：未连接剪映 MCP、未消耗积分。",
                "真正提交时必须显式传入 --confirm，并仍会经过客户端人工确认门禁。",
                "零历史单轮合并下发：全部原地续剪操作合并为 1 条导演提示词，仅提交 1 次。",
            ],
        }
        if args.json:
            _print_json(preview_payload)
            return 0
        print("【纯预览 dry-run：不连接剪映、不消耗积分】")
        target = (
            args.project_id
            or effective_project_name
            or "（未指定，真实提交前需补 --project-id 或 --project-name）"
        )
        print(f"目标草稿：{target}")
        print(f"操作条数：{len(operations)}，附件数：{len(attachments)}")
        print(f"积分预估：{estimated}")
        print("导演提示词（零历史单轮合并下发）：")
        print(director_prompt)
        print(workflows.VISUAL_VERIFY_REMINDER)
        return 0

    if not args.confirm:
        return _fail(
            args,
            "已安全拒绝：edit 会提交剪映 AI 剪辑任务并消耗积分，"
            "必须显式传入 --confirm 才允许执行；"
            "如需先查看将下发的导演提示词与附件校验结果，请加 --dry-run"
            "（纯预览、不连接剪映、0 积分）。",
            command="edit",
            extra={"dry_run": False, "confirmed": False},
        )

    confirmation_handler = _approve_confirmation_handler()
    client = None
    project_id = None
    task_result = None
    try:
        client = _create_client(
            client_factory=client_factory,
            transport_factory=transport_factory,
            confirmation_handler=confirmation_handler,
        )
        project_id = _resolve_project_id(
            client, args.project_id, effective_project_name
        )
        result = workflows.run_in_place_edit(
            client,
            project_id,
            raw_operations,
            handoff_map=loaded_handoff,
            detach_conversation=True,
            project_name=effective_project_name,
            estimated_credits=estimated,
            poll=True,
        )
        if _contains_bridge_error(result):
            return _fail(
                args,
                "暂时无法连接剪映（Bridge 不可达），任务未成功提交。",
                guide=BRIDGE_ERROR_GUIDE,
                command="edit",
                extra={"project_id": project_id, "dry_run": False},
            )
        task_result = result.get("task_result")
        failure = _extract_response_failure(task_result)
        if failure:
            return _fail(
                args,
                f"剪映任务执行失败：{failure}",
                command="edit",
                extra={
                    "project_id": project_id,
                    "dry_run": False,
                    "task_result": task_result,
                },
            )
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(
            args,
            message,
            guide=guide,
            command="edit",
            extra={"project_id": project_id, "dry_run": False},
        )
    finally:
        if client is not None:
            _close_client(client)

    receipt: dict[str, Any] = {
        "ok": True,
        "command": "edit",
        "dry_run": False,
        "confirmed": True,
        "project_id": project_id,
        "project_name": effective_project_name,
        "handoff_map_loaded": handoff_map_loaded,
        "operation_count": len(operations),
        "operations": operations,
        "attachments": attachments,
        "director_prompt": director_prompt,
        "task_result": task_result,
        "estimated_credits": estimated,
        "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
        "notes": [
            "零历史单轮合并下发：全部原地续剪操作已合并为同一条导演提示词，"
            "仅提交 1 次 open_and_submit_task。",
            "实际扣分以剪映客户端显示为准。",
        ],
    }
    if args.json:
        _print_json(receipt)
        return 0

    print("原地续剪任务已提交并完成（零历史单轮合并下发）。")
    print(f"目标草稿：{effective_project_name or ''}（草稿编号：{project_id}）")
    print(f"操作条数：{len(operations)}，附件数：{len(attachments)}")
    print(f"积分预估：{estimated}")
    if isinstance(task_result, dict):
        task_id = task_result.get("taskId") or task_result.get("task_id")
        if task_id:
            print(f"任务编号：{task_id}")
        status = task_result.get("status")
        if status:
            print(f"任务状态：{status}")
    print(workflows.VISUAL_VERIFY_REMINDER)
    return 0


# ---------------------------------------------------------------------------
# 子命令：append-broll（密文老稿追加 B-roll）
# ---------------------------------------------------------------------------


def _load_broll_spec_items(args: argparse.Namespace) -> list[Any]:
    data = _load_spec_json(args.spec_json)
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = None
        for key in ("broll_items", "clips", "items"):
            value = data.get(key)
            if isinstance(value, list):
                items = value
                break
        if items is None:
            raise CliError(
                "--spec-json 需为 B-roll 列表，或包含 broll_items/clips/items 列表的对象"
            )
    else:
        raise CliError(
            "--spec-json 需为 B-roll 列表，或包含 broll_items/clips/items 列表的对象"
        )
    if not items:
        raise CliError("--spec-json 至少需要包含 1 条 B-roll")
    return items


def _cmd_append_broll(
    args: argparse.Namespace,
    *,
    client_factory: Any = None,
    transport_factory: Any = None,
) -> int:
    try:
        raw_items = _load_broll_spec_items(args)
        specs = workflows.normalize_broll_items(raw_items)
        decision = workflows.choose_broll_route(
            specs, prefer_zero_credits=bool(args.prefer_zero_credits)
        )
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(args, message, guide=guide, command="append-broll")

    if decision.route == workflows.ROUTE_3_NAME:
        reason_msg = (
            f"已前置拦截路线 1：{decision.reason} "
            "超过单批 10 条上限或追求 0 积分请改走路线 3："
            "0 积分导出参考片 + 本地 ASR 听出最新时间码 + "
            "引擎 1 纯 B-roll 对齐新稿 + 10 秒手工贴回老草稿。"
        )
        return _fail(
            args,
            reason_msg,
            guide=workflows.ROUTE_3_PASTE_GUIDE,
            command="append-broll",
            extra={
                "route": "route_3",
                "broll_count": len(specs),
                "recommended_route": "route_3",
                "prefer_zero_credits": bool(args.prefer_zero_credits),
                "decision_reason": decision.reason,
                "paste_guide": workflows.ROUTE_3_PASTE_GUIDE,
            },
        )

    try:
        loaded_handoff = (
            workflows.load_handoff_map(args.handoff_map)
            if args.handoff_map
            else None
        )
        effective_project_name = args.project_name
        if not effective_project_name and isinstance(loaded_handoff, dict):
            draft_name = loaded_handoff.get("draft_name")
            if isinstance(draft_name, str) and draft_name.strip():
                effective_project_name = draft_name.strip()
        director_prompt, attachments, compiled_specs = (
            workflows.compile_broll_route_1_prompt(
                specs, handoff_map=loaded_handoff
            )
        )
        estimated = CREDITS_BROLL_ROUTE_1
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(args, message, guide=guide, command="append-broll")

    handoff_map_loaded = loaded_handoff is not None
    if not args.dry_run and not args.project_id and not effective_project_name:
        return _fail(
            args,
            "请至少提供 --project-id 或 --project-name 之一。",
            command="append-broll",
        )

    if args.dry_run:
        preview_payload: dict[str, Any] = {
            "ok": True,
            "command": "append-broll",
            "route": "route_1",
            "dry_run": True,
            "connected": False,
            "credits_spent": 0,
            "project_id": args.project_id,
            "project_name": effective_project_name,
            "broll_count": len(compiled_specs),
            "handoff_map_loaded": handoff_map_loaded,
            "attachments": attachments,
            "director_prompt": director_prompt,
            "estimated_credits": estimated,
            "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
            "notes": [
                "纯预览模式：未连接剪映 MCP、未消耗积分。",
                "真正提交时必须显式传入 --confirm，并仍会经过客户端人工确认门禁。",
                "路线 1 单批最多 10 条 B-roll；超过 10 条或追求 0 积分请改走路线 3。",
            ],
        }
        if args.json:
            _print_json(preview_payload)
            return 0
        print("【纯预览 dry-run：不连接剪映、不消耗积分】")
        target = (
            args.project_id
            or effective_project_name
            or "（未指定，真实提交前需补 --project-id 或 --project-name）"
        )
        print(f"目标草稿：{target}")
        print(f"路线：路线 1（单批 ≤10 条，共 {len(compiled_specs)} 条 B-roll）")
        print(f"积分预估：{estimated}")
        print("导演提示词（零历史单轮合并下发）：")
        print(director_prompt)
        print(workflows.VISUAL_VERIFY_REMINDER)
        return 0

    if not args.confirm:
        return _fail(
            args,
            "已安全拒绝：append-broll 路线 1 会提交剪映 AI 剪辑任务并消耗积分，"
            "必须显式传入 --confirm 才允许执行；"
            "如需先查看将下发的导演提示词与附件校验结果，请加 --dry-run"
            "（纯预览、不连接剪映、0 积分）。",
            command="append-broll",
            extra={"dry_run": False, "confirmed": False},
        )

    confirmation_handler = _approve_confirmation_handler()
    client = None
    project_id = None
    task_result = None
    try:
        client = _create_client(
            client_factory=client_factory,
            transport_factory=transport_factory,
            confirmation_handler=confirmation_handler,
        )
        project_id = _resolve_project_id(
            client, args.project_id, effective_project_name
        )
        result = workflows.execute_broll_route_1(
            client,
            project_id,
            specs,
            handoff_map=loaded_handoff,
            detach_conversation=True,
            project_name=effective_project_name,
            estimated_credits=estimated,
            poll=True,
        )
        if _contains_bridge_error(result):
            return _fail(
                args,
                "暂时无法连接剪映（Bridge 不可达），任务未成功提交。",
                guide=BRIDGE_ERROR_GUIDE,
                command="append-broll",
                extra={"project_id": project_id, "dry_run": False},
            )
        task_result = result.get("task_result")
        failure = _extract_response_failure(task_result)
        if failure:
            return _fail(
                args,
                f"剪映任务执行失败：{failure}",
                command="append-broll",
                extra={
                    "project_id": project_id,
                    "dry_run": False,
                    "task_result": task_result,
                },
            )
    except Exception as exc:
        message, guide = _friendly_error(exc)
        return _fail(
            args,
            message,
            guide=guide,
            command="append-broll",
            extra={"project_id": project_id, "dry_run": False},
        )
    finally:
        if client is not None:
            _close_client(client)

    receipt: dict[str, Any] = {
        "ok": True,
        "command": "append-broll",
        "route": "route_1",
        "dry_run": False,
        "confirmed": True,
        "project_id": project_id,
        "project_name": effective_project_name,
        "broll_count": len(compiled_specs),
        "handoff_map_loaded": handoff_map_loaded,
        "attachments": attachments,
        "director_prompt": director_prompt,
        "task_result": task_result,
        "estimated_credits": estimated,
        "visual_verify_reminder": workflows.VISUAL_VERIFY_REMINDER,
        "notes": [
            "零历史单轮合并下发：全部 B-roll 已合并为同一条导演提示词，"
            "仅提交 1 次 open_and_submit_task。",
            "实际扣分以剪映客户端显示为准。",
        ],
    }
    if args.json:
        _print_json(receipt)
        return 0

    print("B-roll 追加任务已提交并完成（路线 1，零历史单轮合并下发）。")
    print(f"目标草稿：{effective_project_name or ''}（草稿编号：{project_id}）")
    print(f"B-roll 条数：{len(compiled_specs)}")
    print(f"积分预估：{estimated}")
    if isinstance(task_result, dict):
        task_id = task_result.get("taskId") or task_result.get("task_id")
        if task_id:
            print(f"任务编号：{task_id}")
        status = task_result.get("status")
        if status:
            print(f"任务状态：{status}")
    print(workflows.VISUAL_VERIFY_REMINDER)
    return 0


# ---------------------------------------------------------------------------
# 参数解析器与入口
# ---------------------------------------------------------------------------

_TOP_EPILOG = (
    "积分预估口径（V0.3-P0 实测）：零历史单轮防抖约 18 积分；"
    "零历史单轮批量调光（1–12 参数）约 24 积分；同项目续聊约 38+ 积分。\n"
    "防抖说明：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
    "video_stable matrix path escapes the draft root），"
    "已禁止通过引擎 2 下发防抖，请在剪映客户端右侧面板手动开启「防抖 → 推荐」；"
    "引擎 2 仅保留单素材「调节」调光、中途原地续剪、B-roll 路线 1 与 0 积分静默导出。\n"
    f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}。\n"
    "连接排查：若提示「暂时无法连接剪映」或 bridge 不可达，请确认剪映专业版已打开并完全初始化，"
    "并运行 python scripts/env_check.py --json 检查 bridge。"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/mcp_adapter/cli.py",
        description=(
            "剪映 MCP 引擎 2 极简一行 CLI：纯本地 0 积分预估、"
            "零历史单轮批量合并单素材调光精修、密文草稿中途原地续剪、"
            "密文老稿追加 B-roll 与 0 积分静默导出"
            "（防抖因剪映 12.1+ Agent 内部平台限制 err_code: -100147，"
            "请在剪映客户端手动开启）。"
        ),
        epilog=_TOP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{estimate,polish,edit,append-broll,export}",
    )

    estimate_parser = subparsers.add_parser(
        "estimate",
        help="纯本地 0 积分预估精修积分（不连接剪映）",
        description=(
            "纯本地 0 积分预估精修积分（不连接剪映、不消耗积分）。\n"
            "V0.3-P0 实测口径：零历史单轮防抖约 18 积分；"
            "零历史单轮批量调光（1–12 参数）约 24 积分；"
            "同项目续聊约 38+ 积分。\n"
            "防抖说明：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
            "video_stable matrix path escapes the draft root），已禁止通过引擎 2 下发防抖，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」。\n"
            f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}。"
        ),
        epilog=_TOP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    estimate_parser.add_argument(
        "--stabilize",
        action="store_true",
        help=(
            "预估历史零历史单轮防抖积分口径（防抖因剪映 12.1+ Agent 平台限制 "
            "err_code: -100147 已禁止通过引擎 2 下发）"
        ),
    )
    estimate_parser.add_argument(
        "--adjust",
        action="store_true",
        help="预估零历史单轮批量调光 1–12 参数（约 24 积分）",
    )
    estimate_parser.add_argument(
        "--reuse-session",
        action="store_true",
        help="预估同项目续聊（约 38+ 积分，建议避免）",
    )
    estimate_parser.add_argument(
        "--json",
        action="store_true",
        help="以 UTF-8 JSON 输出预估结果",
    )

    polish_parser = subparsers.add_parser(
        "polish",
        help="零历史单轮批量合并下发单素材调光（需 --confirm 或 --dry-run；防抖受平台限制拦截）",
        description=(
            "零历史单轮批量合并下发单素材右侧「调节」调光（光感/亮度/高光/阴影等）："
            "全部片段合并为 1 条 director_prompt，仅调用 1 次 open_and_submit_task，"
            "避免拆轮续聊触发会话税。\n"
            "防抖限制：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
            "video_stable matrix path escapes the draft root），"
            "已禁止通过引擎 2 下发防抖；任何防抖请求（--stabilize-level 或 spec-json 中的 "
            "stabilize_level）都会被前置拦截并提示在剪映客户端右侧面板手动开启「防抖 → 推荐」。\n"
            "积分预估口径：零历史单轮批量调光（1–12 参数）约 24 积分；"
            "同项目续聊约 38+ 积分（历史防抖口径约 18 积分仅供参考）。\n"
            f"曝光映射说明：{EXPOSURE_MAPPING_NOTE}。\n"
            "--dry-run 纯预览不连接 MCP；未传 --confirm 且非 --dry-run 时会"
            "安全拒绝退出码非 0，绝不自动同意确认门禁。"
        ),
        epilog=(
            "--spec-json 示例（仅调光）：\n"
            '  [{"clip_desc": "片段1", "adjust": {"曝光": 10, "对比度": 5}}, '
            '{"clip_desc": "片段2", "adjust": {"光感": -5}}]\n'
            "也可传 JSON 文件路径或 {\"clips\": [...]} 对象；"
            "单条模式：--clip-desc 片段A --adjust 曝光=10。\n"
            "防抖因剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
            "video_stable matrix path escapes the draft root）已禁止通过引擎 2 下发，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」。\n"
            + _TOP_EPILOG
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    polish_parser.add_argument(
        "--project-id",
        default=None,
        help="目标草稿编号（与 --project-name 至少提供一个）",
    )
    polish_parser.add_argument(
        "--project-name",
        default=None,
        help="目标草稿名称（与 --project-id 至少提供一个；未给编号时按名称查询草稿）",
    )
    polish_parser.add_argument(
        "--spec-json",
        default=None,
        help="多片段批量调光清单（JSON 字符串或 JSON 文件路径；含防抖字段会被前置拦截）",
    )
    polish_parser.add_argument(
        "--clip-desc",
        default=None,
        help="单条模式：目标片段描述",
    )
    polish_parser.add_argument(
        "--stabilize-level",
        default=None,
        help=(
            "已禁止：剪映 12.1+ Agent 内部平台限制（err_code: -100147，"
            "video_stable matrix path escapes the draft root），任何防抖请求都会被前置拦截，"
            "请在剪映客户端右侧面板手动开启「防抖 → 推荐」"
        ),
    )
    polish_parser.add_argument(
        "--adjust",
        action="append",
        default=None,
        metavar="滑块=数值",
        help="单条模式：调光滑块=数值，可重复或逗号分隔（如 --adjust 曝光=10 --adjust 对比度=5）",
    )
    polish_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="纯预览：只构造导演提示词与积分预估，不连接剪映 MCP、不消耗积分",
    )
    polish_parser.add_argument(
        "--confirm",
        action="store_true",
        help="显式授权开关：确认提交会消耗积分并仍经过客户端人工确认门禁",
    )
    polish_parser.add_argument(
        "--json",
        action="store_true",
        help="以 UTF-8 JSON 输出结果",
    )

    edit_parser = subparsers.add_parser(
        "edit",
        help="密文草稿受控中途原地续剪（局部换镜/删除/修剪入出点/顶部避脸花字标题）",
        description=(
            "对已存在的密文草稿执行受控中途原地续剪（零历史单轮合并下发）：\n"
            "支持 4 种受控操作：replace_clip（局部换镜）、delete_clip（局部删除）、"
            "trim_clip（局部删改/修剪入出点）、add_title（顶部 10%–20% 避脸花字标题）；\n"
            "可配合 --handoff-map 明文交接地图精准定位片段；任何防抖请求都会被前置拦截；\n"
            "--dry-run 纯预览不连接 MCP、0 积分；未传 --confirm 且非 --dry-run 时会"
            "安全拒绝退出码非 0，绝不自动同意确认门禁。"
        ),
        epilog=(
            "--spec-json 示例：\n"
            '  {"operations": [{"op": "replace_clip", "segment_id": "seg-1", '
            '"replacement_path": "D:/media/new.mp4"}, '
            '{"op": "add_title", "text": "开场标题", "target_start_sec": 0, '
            '"duration_sec": 3, "top_margin_pct": 15}]}\n'
            "快捷参数示例：--replace-target 片段A --replace-with D:/media/new.mp4 "
            "--track-index 0 --segment-index 1\n"
            + _TOP_EPILOG
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    edit_parser.add_argument(
        "--project-id",
        default=None,
        help="目标草稿编号（与 --project-name 至少提供一个；未传时可用 --handoff-map 的 draft_name 兜底）",
    )
    edit_parser.add_argument(
        "--project-name",
        default=None,
        help="目标草稿名称（未传时可回退使用 --handoff-map 中的 draft_name）",
    )
    edit_parser.add_argument(
        "--handoff-map",
        default=None,
        help="引擎 1 落盘的明文 handoff_map.json 路径（UTF-8 只读，绝不解密密文草稿）",
    )
    edit_parser.add_argument(
        "--spec-json",
        default=None,
        help="批量操作清单（JSON 字符串或文件路径，支持 list 或 {\"operations\": [...]}；与快捷参数互斥）",
    )
    edit_parser.add_argument(
        "--replace-target",
        default=None,
        help="换镜快捷参数：被替换目标片段描述或素材名（需配合 --replace-with）",
    )
    edit_parser.add_argument(
        "--replace-with",
        default=None,
        help="换镜快捷参数：替换用的本地绝对路径新素材（需配合 --replace-target）",
    )
    edit_parser.add_argument(
        "--source-start",
        type=float,
        default=None,
        help="换镜快捷参数：新素材入点秒数（默认 0.0）",
    )
    edit_parser.add_argument(
        "--source-duration",
        type=float,
        default=None,
        help="换镜快捷参数：新素材使用时长秒数（>0；省略时沿用原片段时长）",
    )
    edit_parser.add_argument(
        "--track-index",
        type=int,
        default=None,
        help="handoff_map 定位符：轨道号",
    )
    edit_parser.add_argument(
        "--segment-index",
        type=int,
        default=None,
        help="handoff_map 定位符：轨道内片段序号",
    )
    edit_parser.add_argument(
        "--segment-id",
        default=None,
        help="handoff_map 定位符：片段唯一编号 segment_id",
    )
    edit_parser.add_argument(
        "--delete-target",
        default=None,
        help="删除快捷参数：被删除目标片段描述或素材名",
    )
    edit_parser.add_argument(
        "--ripple",
        action="store_true",
        help="删除快捷参数：删除后波纹前移（默认 false 保持原位留空以防音画错位）",
    )
    edit_parser.add_argument(
        "--add-title",
        default=None,
        help="顶部避脸花字标题快捷参数：标题文字（需配合 --title-start 与 --title-duration）",
    )
    edit_parser.add_argument(
        "--title-start",
        type=float,
        default=None,
        help="标题快捷参数：时间轴起点秒数（>=0）",
    )
    edit_parser.add_argument(
        "--title-duration",
        type=float,
        default=None,
        help="标题快捷参数：持续时长秒数（>0）",
    )
    edit_parser.add_argument(
        "--title-top-pct",
        type=float,
        default=workflows.DEFAULT_TITLE_TOP_PCT,
        help="标题快捷参数：顶部安全区百分比（默认 15.0，必须严格在 10–20 闭区间内）",
    )
    edit_parser.add_argument(
        "--title-style",
        default=None,
        help="标题快捷参数：可选风格提示（如 白色加粗、无描边）",
    )
    edit_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="纯预览：只本地编译导演提示词与校验附件，不连接剪映 MCP、不消耗积分",
    )
    edit_parser.add_argument(
        "--confirm",
        action="store_true",
        help="显式授权开关：确认提交会消耗积分并仍经过客户端人工确认门禁",
    )
    edit_parser.add_argument(
        "--json",
        action="store_true",
        help="以 UTF-8 JSON 输出结果",
    )

    append_broll_parser = subparsers.add_parser(
        "append-broll",
        help="密文老稿追加 B-roll（路线 1 ≤10 条；>10 条或追求 0 积分引导路线 3）",
        description=(
            "对密文老稿追加 B-roll：\n"
            "路线 1：≤10 条时通过官方 MCP 单轮零历史合并下发，追加到原主轨上方独立静音轨；\n"
            "路线 3：超过单批 10 条上限或传入 --prefer-zero-credits 时，"
            "在连接 MCP 之前前置拦截并引导改走 0 积分路线 3"
            "（0 积分导出参考片 + 本地 ASR + 引擎 1 纯 B-roll 对齐新稿 + 10 秒手工贴回）；\n"
            "--dry-run 纯预览不连接 MCP、0 积分；未传 --confirm 且非 --dry-run 时会"
            "安全拒绝退出码非 0。"
        ),
        epilog=(
            "--spec-json 示例：\n"
            '  [{"path": "D:/media/broll1.mp4", "source_duration_sec": 2.0, '
            '"target_start_sec": 5.0}]\n'
            "也支持 {\"broll_items\": [...]} / {\"clips\": [...]} / {\"items\": [...]} 对象。\n"
            + _TOP_EPILOG
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    append_broll_parser.add_argument(
        "--project-id",
        default=None,
        help="目标草稿编号（与 --project-name 至少提供一个；未传时可用 --handoff-map 的 draft_name 兜底）",
    )
    append_broll_parser.add_argument(
        "--project-name",
        default=None,
        help="目标草稿名称（未传时可回退使用 --handoff-map 中的 draft_name）",
    )
    append_broll_parser.add_argument(
        "--handoff-map",
        default=None,
        help="引擎 1 落盘的明文 handoff_map.json 路径（用于草稿上下文只读定位）",
    )
    append_broll_parser.add_argument(
        "--spec-json",
        required=True,
        help="B-roll 列表（JSON 字符串或 JSON 文件路径；支持 list 或含 broll_items/clips/items 的对象）",
    )
    append_broll_parser.add_argument(
        "--prefer-zero-credits",
        action="store_true",
        help="极限省分开关：直接拦截路线 1 并引导走 0 积分路线 3",
    )
    append_broll_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="纯预览：只本地编译导演提示词与校验附件，不连接剪映 MCP、不消耗积分",
    )
    append_broll_parser.add_argument(
        "--confirm",
        action="store_true",
        help="显式授权开关：确认提交会消耗积分并仍经过客户端人工确认门禁",
    )
    append_broll_parser.add_argument(
        "--json",
        action="store_true",
        help="以 UTF-8 JSON 输出结果",
    )

    export_parser = subparsers.add_parser(
        "export",
        help="0 积分静默导出成片（仍需 --confirm 通过人工确认门禁）",
        description=(
            "调用 0 积分静默导出（export_video，不消耗剪映 AI 积分），"
            "仍必过人工确认门禁；--dry-run 纯预览不连接 MCP；"
            "未传 --confirm 且非 --dry-run 时会安全拒绝退出码非 0。"
        ),
        epilog=_TOP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    export_parser.add_argument(
        "--project-id",
        default=None,
        help="目标草稿编号（必填）",
    )
    export_parser.add_argument(
        "--title",
        default=None,
        help="导出视频标题（必填）",
    )
    export_parser.add_argument(
        "--directory",
        default=None,
        help="本地绝对导出目录（必填）",
    )
    export_parser.add_argument(
        "--resolution",
        default="original",
        help="导出分辨率（默认 original）",
    )
    export_parser.add_argument(
        "--format",
        default="MP4",
        help="导出格式（默认 MP4）",
    )
    export_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="纯预览：不连接剪映 MCP、不执行导出",
    )
    export_parser.add_argument(
        "--confirm",
        action="store_true",
        help="显式授权开关：确认导出并仍经过客户端人工确认门禁",
    )
    export_parser.add_argument(
        "--json",
        action="store_true",
        help="以 UTF-8 JSON 输出结果",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    client_factory: Any = None,
    transport_factory: Any = None,
) -> int:
    policy.ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "estimate":
        return _cmd_estimate(args)
    if args.command == "polish":
        return _cmd_polish(
            args,
            client_factory=client_factory,
            transport_factory=transport_factory,
        )
    if args.command == "edit":
        return _cmd_edit(
            args,
            client_factory=client_factory,
            transport_factory=transport_factory,
        )
    if args.command == "append-broll":
        return _cmd_append_broll(
            args,
            client_factory=client_factory,
            transport_factory=transport_factory,
        )
    if args.command == "export":
        return _cmd_export(
            args,
            client_factory=client_factory,
            transport_factory=transport_factory,
        )
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
