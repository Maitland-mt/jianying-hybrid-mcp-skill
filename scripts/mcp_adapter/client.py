# -*- coding: utf-8 -*-
"""剪映官方 MCP 特种兵适配器核心客户端。

纯 Python 标准库实现，UTF-8 无 BOM，零第三方依赖。
基于官方 @capcut/jianying-mcp 的单连接保活传输层，统一落实：
- 人工确认门禁（写操作、耗积分、切草稿、导出、取消、交互、切换会话）；
- project_switch_required 拦截与显式确认切换；
- 严格串行任务队列 + 2~3 秒批次缓冲；
- 任务轮询与交互/终态解析。
"""

from __future__ import annotations

import copy
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:  # 作为包导入
    from . import policy
    from .transport import McpTransport
except ImportError:  # 作为脚本/平铺目录导入
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import policy  # type: ignore
    from transport import McpTransport  # type: ignore

__all__ = [
    "ConfirmationRequest",
    "ConfirmationDecision",
    "BoundSessionState",
    "TaskPollResult",
    "new_request_id",
    "extract_project_switch_info",
    "is_task_terminal_status",
    "JianyingMcpClient",
    "DEFAULT_TASK_ESTIMATED_CREDITS",
    "ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS",
    "ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS",
    "McpAdapterError",
    "BlockedToolError",
    "PolicyViolationError",
    "ConfirmationRequiredError",
    "ProjectSwitchRequiredError",
    "TransportError",
    "TaskFailedError",
]

McpAdapterError = policy.McpAdapterError
BlockedToolError = policy.BlockedToolError
PolicyViolationError = policy.PolicyViolationError
ConfirmationRequiredError = policy.ConfirmationRequiredError
ProjectSwitchRequiredError = policy.ProjectSwitchRequiredError
TransportError = policy.TransportError
TaskFailedError = policy.TaskFailedError

DEFAULT_TASK_ESTIMATED_CREDITS = "约 50～80 积分"
ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS = "0 积分（仅导出视频，不消耗剪映 AI 积分）"
ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS = "0 积分（仅切换草稿，不消耗积分）"

_SWITCH_MARKER = "project_switch_required"

_SWITCH_MARKER_FIELDS = (
    "status",
    "code",
    "error",
    "reason",
    "nextAction",
    "next_action",
    "resumeAction",
    "resume_action",
    "action",
    "type",
    "errorCode",
    "error_code",
    "errorMessage",
    "error_message",
    "detail",
    "details",
    "text",
)

_SWITCH_FROM_KEYS = (
    "switchFromProjectId",
    "switch_from_project_id",
    "fromProjectId",
    "from_project_id",
)
_SWITCH_TO_KEYS = (
    "toProjectId",
    "to_project_id",
    "targetProjectId",
    "target_project_id",
)
_SWITCH_PAGE_TOKEN_KEYS = ("switchFromPageToken", "switch_from_page_token")
_SWITCH_TOKEN_KEYS = ("switchToken", "switch_token")
_SWITCH_RESUME_KEYS = (
    "resumeAction",
    "resume_action",
    "nextAction",
    "next_action",
)
_SWITCH_HINT_KEYS = (
    "switchFromProjectId",
    "switch_from_project_id",
    "switchFromPageToken",
    "switch_from_page_token",
    "switchToken",
    "switch_token",
)

_TASK_SUCCESS_STATUSES = frozenset(
    {"completed", "succeeded", "success", "done", "finished"}
)
_TASK_FAILURE_STATUSES = frozenset(
    {"failed", "error", "cancelled", "canceled", "rejected", "aborted", "timeout"}
)
_TASK_PROGRESS_STATUSES = frozenset(
    {
        "queued",
        "pending",
        "running",
        "in_progress",
        "processing",
        "started",
        "submitted",
    }
)
_TASK_WAITING_STATUSES = frozenset(
    {
        "waiting_interaction",
        "awaiting_confirmation",
        "needs_confirmation",
        "interaction_required",
        "paused",
    }
)
_STATUS_ALIASES = {
    "inprogress": "in_progress",
    "waitinginteraction": "waiting_interaction",
    "awaitingconfirmation": "awaiting_confirmation",
    "needsconfirmation": "needs_confirmation",
    "interactionrequired": "interaction_required",
}


# ---------------------------------------------------------------------------
# 核心数据结构
# ---------------------------------------------------------------------------


@dataclass
class ConfirmationRequest:
    """面向用户的确认请求载荷。"""

    action: str
    tool_name: str
    summary: str
    estimated_credits: Any
    payload: dict[str, Any]
    is_project_switch: bool = False
    switch_info: dict[str, Any] | None = None


@dataclass
class ConfirmationDecision:
    """人工确认决策结果。"""

    approved: bool
    reason: str = ""


@dataclass
class BoundSessionState:
    """当前绑定会话状态快照。"""

    host_conversation_id: str
    project_id: str | None = None
    agent_session_id: str | None = None
    context_version: str | int | None = None
    can_submit: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskPollResult:
    """任务轮询结果。"""

    task_id: str
    status: str
    terminal: bool
    succeeded: bool
    poll_rounds: int
    final_message: str | None = None
    error_message: str | None = None
    interaction: dict[str, Any] | None = None
    project_switch: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def new_request_id() -> str:
    """返回合规 UUID v4 字符串（匹配 ^[A-Za-z0-9_-]{1,128}$）。"""
    return str(uuid.uuid4())


def _iter_nested_dicts(obj: Any, _depth: int = 0):
    if _depth > 4:
        return
    if isinstance(obj, dict):
        yield obj
        for key, value in obj.items():
            if key == "raw":
                continue
            if isinstance(value, (dict, list, tuple)):
                yield from _iter_nested_dicts(value, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                yield from _iter_nested_dicts(item, _depth + 1)


def _value_mentions_switch_marker(value: Any, _depth: int = 0) -> bool:
    if _depth > 5:
        return False
    if isinstance(value, str):
        return _SWITCH_MARKER in value.strip().lower()
    if isinstance(value, dict):
        for nested in value.values():
            if _value_mentions_switch_marker(nested, _depth + 1):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_value_mentions_switch_marker(v, _depth + 1) for v in value)
    return False


def _is_present_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, bool):
        return value
    return True


def _first_present_value(dicts: list[dict[str, Any]], keys: tuple[str, ...]) -> Any:
    for mapping in dicts:
        for key in keys:
            if key in mapping and _is_present_value(mapping.get(key)):
                return mapping.get(key)
    return None


def extract_project_switch_info(response: dict) -> dict | None:
    """识别官方 MCP 返回的 project_switch_required 信号。

    兼容 response 中 status/code/error/reason/nextAction/resumeAction/action/type
    等字段出现 project_switch_required，或存在 switchFromProjectId /
    switchFromPageToken / switchToken 等切换草稿提示字段。
    """
    if not isinstance(response, dict):
        return None

    nested_dicts = list(_iter_nested_dicts(response))

    marker_hit = False
    for mapping in nested_dicts:
        for key in _SWITCH_MARKER_FIELDS:
            if key in mapping and _value_mentions_switch_marker(mapping[key]):
                marker_hit = True
                break
        if marker_hit:
            break
        for flag_key in ("projectSwitchRequired", "project_switch_required"):
            if flag_key in mapping and mapping[flag_key]:
                marker_hit = True
                break
        if marker_hit:
            break

    switch_hint_present = (
        _first_present_value(nested_dicts, _SWITCH_HINT_KEYS) is not None
    )
    if not marker_hit and not switch_hint_present:
        return None

    from_project_id = _first_present_value(nested_dicts, _SWITCH_FROM_KEYS)
    to_project_id = _first_present_value(nested_dicts, _SWITCH_TO_KEYS)
    if to_project_id is None:
        to_project_id = _first_present_value(nested_dicts, ("projectId", "project_id"))
    switch_from_page_token = _first_present_value(
        nested_dicts, _SWITCH_PAGE_TOKEN_KEYS
    )
    switch_token = _first_present_value(nested_dicts, _SWITCH_TOKEN_KEYS)
    resume_action = _first_present_value(nested_dicts, _SWITCH_RESUME_KEYS)
    if resume_action is not None and not isinstance(resume_action, str):
        resume_action = str(resume_action)

    return {
        "from_project_id": from_project_id,
        "to_project_id": to_project_id,
        "switch_from_page_token": switch_from_page_token,
        "switch_token": switch_token,
        "resume_action": resume_action,
        "raw": copy.deepcopy(response),
    }


def _normalize_status(status: Any) -> str:
    if not isinstance(status, str):
        return ""
    normalized = status.strip().lower().replace("-", "_").replace(" ", "_")
    compact = normalized.replace("_", "")
    return _STATUS_ALIASES.get(compact, normalized)


def is_task_terminal_status(status: str) -> tuple[bool, bool]:
    """返回 (is_terminal, is_succeeded)。"""
    normalized = _normalize_status(status)
    if normalized in _TASK_SUCCESS_STATUSES:
        return True, True
    if normalized in _TASK_FAILURE_STATUSES:
        return True, False
    # 进行中与等待交互均为非终态
    if normalized in _TASK_PROGRESS_STATUSES or normalized in _TASK_WAITING_STATUSES:
        return False, False
    return False, False


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "on")
    return bool(value)


def _extract_task_id(response: dict[str, Any]) -> str | None:
    if not isinstance(response, dict):
        return None
    for mapping in _iter_nested_dicts(response):
        for key in ("taskId", "task_id"):
            value = mapping.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return str(value)
    return None


def _extract_task_status(response: dict[str, Any]) -> str | None:
    if not isinstance(response, dict):
        return None
    # 优先读取顶层状态字段，避免误读嵌套 interaction.status 等子对象字段
    for key in ("status", "taskStatus", "task_status", "state"):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for mapping in _iter_nested_dicts(response):
        if mapping is response:
            continue
        for key in ("status", "taskStatus", "task_status", "state"):
            value = mapping.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _message_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("message", "text", "detail", "reason"):
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
    return None


def _extract_message(response: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    if not isinstance(response, dict):
        return None
    for mapping in _iter_nested_dicts(response):
        for key in keys:
            if key in mapping:
                text = _message_text(mapping.get(key))
                if text:
                    return text
    return None


def _extract_final_message(response: dict[str, Any]) -> str | None:
    return _extract_message(
        response,
        (
            "finalMessage",
            "final_message",
            "resultMessage",
            "result_message",
            "summary",
            "message",
            "text",
        ),
    )


def _extract_error_message(response: dict[str, Any]) -> str | None:
    return _extract_message(
        response,
        (
            "errorMessage",
            "error_message",
            "error",
            "message",
            "reason",
            "detail",
        ),
    )


def _extract_interaction(
    response: dict[str, Any], task_id: str, status: str
) -> dict[str, Any]:
    nested: dict[str, Any] | None = None
    for mapping in _iter_nested_dicts(response):
        for key in ("interaction", "interactionInfo", "interaction_info"):
            value = mapping.get(key)
            if isinstance(value, dict):
                nested = value
                break
        if nested is not None:
            break
    if nested is not None:
        interaction = copy.deepcopy(nested)
        interaction.setdefault("status", status)
        interaction.setdefault("taskId", task_id)
        return interaction

    interaction: dict[str, Any] = {"status": status, "taskId": task_id}
    fields = (
        "interactionType",
        "interaction_type",
        "interactionId",
        "interaction_id",
        "type",
        "actionId",
        "action_id",
        "requestId",
        "request_id",
        "answers",
        "expectedRevision",
        "expected_revision",
        "confirmationRevision",
        "confirmation_revision",
        "operationRevision",
        "operation_revision",
    )
    for mapping in _iter_nested_dicts(response):
        for key in fields:
            if key in mapping and mapping.get(key) is not None and key not in interaction:
                interaction[key] = copy.deepcopy(mapping.get(key))
    interaction["raw"] = copy.deepcopy(response)
    return interaction


# ---------------------------------------------------------------------------
# 核心客户端
# ---------------------------------------------------------------------------


class JianyingMcpClient:
    """剪映官方 MCP 特种兵适配器核心客户端。"""

    def __init__(
        self,
        transport: McpTransport,
        *,
        host_conversation_id: str | None = None,
        batch_buffer_seconds: float = policy.DEFAULT_BATCH_BUFFER_SECONDS,
        confirmation_handler: Callable[
            [ConfirmationRequest], bool | ConfirmationDecision
        ]
        | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        poll_interval_seconds: float = 1.0,
        poll_wait_seconds: int = 10,
        max_poll_rounds: int = 60,
        auto_connect: bool = True,
    ) -> None:
        if transport is None:
            raise policy.PolicyViolationError("transport 不能为空")
        self._transport: McpTransport = transport

        normalized_host = (
            host_conversation_id.strip()
            if isinstance(host_conversation_id, str)
            else ""
        )
        self._host_conversation_id: str = normalized_host or new_request_id()
        self._batch_buffer_seconds: float = policy.validate_batch_buffer_seconds(
            batch_buffer_seconds
        )
        self._confirmation_handler = confirmation_handler
        self._sleep_fn = sleep_fn
        self._monotonic_fn = monotonic_fn
        self._poll_interval_seconds = max(0.0, float(poll_interval_seconds))
        self._poll_wait_seconds = self._clamp_wait_seconds(poll_wait_seconds)
        self._max_poll_rounds = max(1, int(max_poll_rounds))
        self._auto_connect = bool(auto_connect)
        self._connected = False

        self._session_state = BoundSessionState(
            host_conversation_id=self._host_conversation_id,
            raw={},
        )

        # 串行任务队列 + 批次缓冲状态
        self._serial_lock = threading.Lock()
        self._slot_cond = threading.Condition(threading.Lock())
        self._task_in_flight = False
        self._task_owner_ident: int | None = None
        self._in_flight_task_id: str | None = None
        self._active_task_id: str | None = None
        self._active_task_status_unknown: bool = False

        self._last_batch_finished_at: float | None = None
        self._batch_execution_log: list[dict[str, Any]] = []
        self._session_lock = threading.Lock()

    # -- 生命周期与只读属性 -------------------------------------------------

    def __enter__(self) -> "JianyingMcpClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> dict[str, Any]:
        """建立或复用唯一长连接，返回 server_info 字典。"""
        if self._transport.is_connected:
            self._connected = True
            info = self._transport.server_info
            return copy.deepcopy(info) if isinstance(info, dict) else {}
        result = self._transport.ensure_connected()
        self._connected = bool(self._transport.is_connected)
        if isinstance(result, dict) and result:
            return copy.deepcopy(result)
        info = self._transport.server_info
        return copy.deepcopy(info) if isinstance(info, dict) else {}

    def close(self) -> None:
        """关闭连接（幂等）。"""
        try:
            self._transport.close()
        finally:
            self._connected = False

    @property
    def host_conversation_id(self) -> str:
        return self._host_conversation_id

    @property
    def batch_buffer_seconds(self) -> float:
        return self._batch_buffer_seconds

    @property
    def session_state(self) -> BoundSessionState:
        with self._session_lock:
            return copy.deepcopy(self._session_state)

    @property
    def batch_execution_log(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._batch_execution_log)

    @property
    def in_flight_task_id(self) -> str | None:
        return self._in_flight_task_id

    @property
    def active_task_id(self) -> str | None:
        """当前已知仍在服务端运行或状态未知的任务 ID（达终态前阻塞新提交）。"""
        return self._active_task_id

    @property
    def has_unknown_active_task(self) -> bool:
        return self._active_task_status_unknown

    @property
    def connection_id(self) -> str | None:
        return self._transport.connection_id

    @property
    def connected(self) -> bool:
        return bool(self._transport.is_connected)

    # -- 内部辅助 -----------------------------------------------------------

    @staticmethod
    def _clamp_wait_seconds(value: Any) -> int:
        if isinstance(value, bool):
            return 0
        try:
            number = int(value)
        except (TypeError, ValueError):
            return 0
        return max(0, min(20, number))

    def _ensure_connected_if_needed(self) -> None:
        if getattr(self._transport, "is_broken", False):
            raise policy.TransportError(
                "剪映 MCP 长连接已异常中断，严禁静默自动重启子进程（原有 cardId 已失效）；"
                "请先人工确认当前任务状态，再显式调用 client.connect() 建立全新会话。"
            )
        if self._auto_connect and not self._transport.is_connected:
            self._transport.ensure_connected()
            self._connected = True

    @staticmethod
    def _build_switch_error(
        switch_info: dict[str, Any], summary: str
    ) -> policy.ProjectSwitchRequiredError:
        return policy.ProjectSwitchRequiredError(
            from_project_id=switch_info.get("from_project_id"),
            to_project_id=switch_info.get("to_project_id"),
            resume_action=switch_info.get("resume_action"),
            switch_info=copy.deepcopy(switch_info),
            summary=summary,
        )

    def _require_confirmation(
        self,
        action: str,
        tool_name: str,
        *,
        project_id: str | None = None,
        project_name: str | None = None,
        estimated_credits: Any = None,
        details: Any = None,
        payload: dict[str, Any] | None = None,
        is_project_switch: bool = False,
        switch_info: dict[str, Any] | None = None,
    ) -> ConfirmationDecision:
        """人工确认门禁：未明确授权时默认拒绝所有需确认操作。"""
        summary = policy.build_confirmation_prompt(
            action,
            tool_name=tool_name,
            project_id=project_id,
            project_name=project_name,
            estimated_credits=estimated_credits,
            details=details,
        )
        safe_info = (
            copy.deepcopy(switch_info) if isinstance(switch_info, dict) else None
        )
        request = ConfirmationRequest(
            action=action,
            tool_name=tool_name,
            summary=summary,
            estimated_credits=estimated_credits,
            payload=copy.deepcopy(payload) if isinstance(payload, dict) else {},
            is_project_switch=is_project_switch,
            switch_info=safe_info,
        )

        if self._confirmation_handler is None:
            if is_project_switch:
                raise self._build_switch_error(safe_info or {}, summary)
            raise policy.ConfirmationRequiredError(
                action, tool_name, summary, estimated_credits
            )

        outcome = self._confirmation_handler(request)
        if isinstance(outcome, ConfirmationDecision):
            approved = outcome.approved is True
            reason = outcome.reason
        elif isinstance(outcome, bool):
            approved = outcome is True
            reason = ""
        else:
            # 严格只接受 bool 或 ConfirmationDecision，拒绝把 "取消"/"no"/1 等真值误判为同意
            approved = False
            reason = f"无效确认返回值类型：{type(outcome).__name__}"

        if not approved:
            if is_project_switch:
                raise self._build_switch_error(safe_info or {}, summary)
            raise policy.ConfirmationRequiredError(
                action, tool_name, summary, estimated_credits
            )
        return ConfirmationDecision(approved=True, reason=reason)

    # -- 统一工具调用 -------------------------------------------------------

    def _call_tool_internal(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        action: str | None = None,
        project_id: str | None = None,
        project_name: str | None = None,
        estimated_credits: Any = None,
        details: Any = None,
        skip_confirmation: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """内部工具调用入口：参数护栏 → 人工确认 → 单连接保活 → 转发 → isError 统一拦截。"""
        safe_args = policy.sanitize_and_validate_arguments(tool_name, arguments)

        if tool_name in policy.CONFIRMATION_REQUIRED_TOOLS and not skip_confirmation:
            action_text = action or f"调用剪映工具 {tool_name}"
            self._require_confirmation(
                action_text,
                tool_name,
                project_id=project_id,
                project_name=project_name,
                estimated_credits=estimated_credits,
                details=details,
                payload=safe_args,
            )

        self._ensure_connected_if_needed()
        response = self._transport.call_tool(tool_name, safe_args, timeout=timeout)
        if isinstance(response, dict) and response.get("isError") is True:
            # 若错误文本携带 project_switch_required 信号，交由上层走切草稿门禁；否则立即抛异常
            if extract_project_switch_info(response) is None:
                err_msg = _extract_error_message(response) or str(
                    response.get("text") or f"工具 {tool_name} 返回错误结果"
                )
                raise policy.TaskFailedError(
                    task_id=_extract_task_id(response) or "",
                    status="error",
                    raw=copy.deepcopy(response),
                    message=err_msg,
                )
        return response

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        action: str | None = None,
        project_id: str | None = None,
        project_name: str | None = None,
        estimated_credits: Any = None,
        details: Any = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """公开工具调用入口：不可跳过人工确认，且严禁绕过串行队列直调耗积分提交工具。"""
        policy.assert_tool_allowed(tool_name)
        if tool_name in policy.CREDIT_SPENDING_TOOLS:
            raise policy.PolicyViolationError(
                f"严禁通过 call_tool 直接调用耗积分任务工具 {tool_name!r} 绕过串行队列与批次缓冲；"
                "请使用 create_and_submit_task / open_and_submit_task / submit_task。"
            )
        return self._call_tool_internal(
            tool_name,
            arguments,
            action=action,
            project_id=project_id,
            project_name=project_name,
            estimated_credits=estimated_credits,
            details=details,
            skip_confirmation=False,
            timeout=timeout,
        )

    # -- project_switch_required 切换门禁 -----------------------------------

    def _handle_project_switch_if_needed(
        self,
        response: dict[str, Any],
        *,
        target_project_id: str | None = None,
        host_conversation_id: str | None = None,
    ) -> dict[str, Any] | None:
        """检测并处理 project_switch_required，绝不静默自动切草稿。"""
        info = extract_project_switch_info(response)
        if info is None:
            return None

        target = (
            target_project_id.strip()
            if isinstance(target_project_id, str) and target_project_id.strip()
            else info.get("to_project_id")
        )
        if target is None or (isinstance(target, str) and not target.strip()):
            raise policy.ProjectSwitchRequiredError(
                from_project_id=info.get("from_project_id"),
                to_project_id=None,
                resume_action=info.get("resume_action"),
                switch_info=copy.deepcopy(info),
                summary="剪映要求切换草稿，但响应中缺少目标草稿编号，无法安全切换。",
            )

        effective_info = copy.deepcopy(info)
        if effective_info.get("to_project_id") in (None, ""):
            effective_info["to_project_id"] = target

        switch_details: dict[str, Any] = {}
        if effective_info.get("from_project_id") is not None:
            switch_details["原草稿编号"] = effective_info["from_project_id"]
        switch_details["目标草稿编号"] = target
        if effective_info.get("resume_action"):
            switch_details["续跑动作"] = effective_info["resume_action"]

        switch_payload = {
            "from_project_id": effective_info.get("from_project_id"),
            "to_project_id": target,
            "switch_from_page_token": effective_info.get("switch_from_page_token"),
            "switch_token": effective_info.get("switch_token"),
            "resume_action": effective_info.get("resume_action"),
        }

        self._require_confirmation(
            "切换剪映当前打开的草稿项目",
            "open_project",
            project_id=str(target),
            estimated_credits=ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS,
            details=switch_details,
            payload=switch_payload,
            is_project_switch=True,
            switch_info=effective_info,
        )

        switch_resp = self._open_project_impl(
            str(target),
            confirmed_switch_from=effective_info.get("from_project_id"),
            switch_from_page_token=effective_info.get("switch_from_page_token"),
            switch_token=effective_info.get("switch_token"),
            project_name=None,
            host_conversation_id=host_conversation_id,
            skip_confirmation=True,
        )
        # 核验切换结果：若 open_project 失败或仍要求切换，绝不盲目重试耗积分提交
        switch_failed = False
        if not isinstance(switch_resp, dict):
            switch_failed = True
        elif switch_resp.get("isError") is True:
            switch_failed = True
        elif switch_resp.get("ok") is False or switch_resp.get("success") is False:
            switch_failed = True
        elif extract_project_switch_info(switch_resp) is not None:
            switch_failed = True
        else:
            resp_status = _extract_task_status(switch_resp) or ""
            is_term, is_ok = is_task_terminal_status(resp_status)
            if is_term and not is_ok:
                switch_failed = True

        if switch_failed:
            err_detail = (
                _extract_error_message(switch_resp)
                if isinstance(switch_resp, dict)
                else None
            )
            raise policy.ProjectSwitchRequiredError(
                from_project_id=effective_info.get("from_project_id"),
                to_project_id=target,
                resume_action=effective_info.get("resume_action"),
                switch_info=effective_info,
                summary=(
                    f"切换目标草稿 {target} 失败，已中止重试提交：{err_detail or switch_resp}"
                ),
            )
        return switch_resp

    # -- 串行队列与批次缓冲 -------------------------------------------------

    def _acquire_task_slot(self) -> None:
        ident = threading.get_ident()
        with self._slot_cond:
            if self._task_in_flight and self._task_owner_ident == ident:
                raise policy.PolicyViolationError(
                    "检测到同一线程重入提交写任务，禁止并发提交与潜在死锁"
                )
            while self._task_in_flight:
                self._slot_cond.wait()
            if self._active_task_id is not None or self._active_task_status_unknown:
                busy_desc = (
                    f"任务 {self._active_task_id}"
                    if self._active_task_id
                    else "上一个状态未知的任务"
                )
                raise policy.PolicyViolationError(
                    f"剪映服务端仍有未确认终态的任务（{busy_desc}），禁止并发或重复提交；"
                    "请先调用 poll_task 确认终态、cancel_task 取消，或在人工核实后调用 confirm_no_running_task。"
                )
            self._task_in_flight = True
            self._task_owner_ident = ident
            if not self._serial_lock.acquire(blocking=False):
                self._task_in_flight = False
                self._task_owner_ident = None
                raise policy.PolicyViolationError(
                    "内部串行任务锁状态异常，拒绝并发提交"
                )

    def _clear_active_task_state(self, task_id: str | None = None) -> None:
        with self._slot_cond:
            if task_id is None or self._active_task_id == task_id:
                self._active_task_id = None
                self._active_task_status_unknown = False

    def confirm_no_running_task(self) -> None:
        """在传输超时等极端状态未知场景下，经人工核实确认剪映无运行中任务后手动解除串行保护。"""
        self._require_confirmation(
            "人工核实剪映客户端已无正在执行的任务，并解除串行防重复提交保护",
            "cancel_task",
            estimated_credits="0 积分（仅解除本地防重复锁）",
            details={
                "当前锁定任务": self._active_task_id or "状态未知（未拿到 taskId）",
            },
        )
        self._clear_active_task_state(None)

    def _release_task_slot(self) -> None:
        with self._slot_cond:
            try:
                if self._serial_lock.locked():
                    self._serial_lock.release()
            except RuntimeError:
                pass
            self._in_flight_task_id = None
            self._task_in_flight = False
            self._task_owner_ident = None
            self._slot_cond.notify_all()

    def _wait_batch_buffer(self) -> float:
        if self._last_batch_finished_at is None:
            return 0.0
        elapsed = self._monotonic_fn() - self._last_batch_finished_at
        if elapsed < 0:
            elapsed = 0.0
        wait_seconds = self._batch_buffer_seconds - elapsed
        if wait_seconds > 0:
            self._sleep_fn(wait_seconds)
            return wait_seconds
        return 0.0

    def _run_serial_submit_task(
        self,
        tool_name: str,
        action: str,
        args: dict[str, Any],
        *,
        project_id: str | None,
        project_name: str | None,
        estimated_credits: Any,
        details: dict[str, Any] | None,
        poll: bool,
        request_id: str,
        host_conversation_id: str,
    ) -> dict[str, Any]:
        safe_args = policy.sanitize_and_validate_arguments(tool_name, args)

        slot_acquired = False
        submitted_to_transport = False
        waited_seconds = 0.0
        started_at = self._monotonic_fn()
        task_id: str | None = None
        status_text = "pending"
        succeeded = False
        poll_rounds = 0
        switched_project = False
        error_text: str | None = None

        try:
            self._acquire_task_slot()
            slot_acquired = True
            started_at = self._monotonic_fn()

            self._require_confirmation(
                action,
                tool_name,
                project_id=project_id,
                project_name=project_name,
                estimated_credits=estimated_credits,
                details=details,
                payload=safe_args,
            )

            waited_seconds = self._wait_batch_buffer()
            submitted_to_transport = True

            try:
                response = self._call_tool_internal(
                    tool_name,
                    safe_args,
                    action=action,
                    project_id=project_id,
                    project_name=project_name,
                    estimated_credits=estimated_credits,
                    details=details,
                    skip_confirmation=True,
                )
            except policy.TransportError:
                with self._slot_cond:
                    self._active_task_status_unknown = True
                raise

            if extract_project_switch_info(response) is not None:
                self._handle_project_switch_if_needed(
                    response,
                    target_project_id=project_id,
                    host_conversation_id=host_conversation_id,
                )
                switched_project = True
                retry_args = policy.sanitize_and_validate_arguments(tool_name, args)
                try:
                    response = self._call_tool_internal(
                        tool_name,
                        retry_args,
                        action=action,
                        project_id=project_id,
                        project_name=project_name,
                        estimated_credits=estimated_credits,
                        details=details,
                        skip_confirmation=True,
                    )
                except policy.TransportError:
                    with self._slot_cond:
                        self._active_task_status_unknown = True
                    raise
                retry_info = extract_project_switch_info(response)
                if retry_info is not None:
                    target = project_id or retry_info.get("to_project_id")
                    effective = copy.deepcopy(retry_info)
                    if target is not None and effective.get("to_project_id") in (
                        None,
                        "",
                    ):
                        effective["to_project_id"] = target
                    raise policy.ProjectSwitchRequiredError(
                        from_project_id=effective.get("from_project_id"),
                        to_project_id=effective.get("to_project_id"),
                        resume_action=effective.get("resume_action"),
                        switch_info=effective,
                        summary="切换草稿后使用原 requestId 重试提交，仍要求切换草稿。",
                    )

            task_id = _extract_task_id(response)
            if task_id is not None:
                self._in_flight_task_id = task_id
                with self._slot_cond:
                    self._active_task_id = task_id
                    self._active_task_status_unknown = False
            response_status = _extract_task_status(response)
            status_text = response_status or "submitted"

            if poll:
                if task_id is None:
                    with self._slot_cond:
                        self._active_task_status_unknown = True
                    raise policy.PolicyViolationError(
                        "任务提交响应缺少 taskId，无法轮询至终态"
                    )
                poll_result = self.poll_task(task_id)
                poll_rounds = poll_result.poll_rounds
                status_text = poll_result.status
                succeeded = poll_result.succeeded
                if poll_result.terminal:
                    self._clear_active_task_state(task_id)
                result = copy.deepcopy(response)
                result["taskId"] = task_id
                result["status"] = poll_result.status
                result["terminal"] = poll_result.terminal
                result["succeeded"] = poll_result.succeeded
                result["poll_rounds"] = poll_result.poll_rounds
                if poll_result.final_message is not None:
                    result["final_message"] = poll_result.final_message
                if poll_result.error_message is not None:
                    result["error_message"] = poll_result.error_message
                if poll_result.interaction is not None:
                    result["interaction"] = copy.deepcopy(poll_result.interaction)
                if poll_result.project_switch is not None:
                    result["project_switch"] = copy.deepcopy(
                        poll_result.project_switch
                    )
                result["poll_result"] = {
                    "task_id": poll_result.task_id,
                    "status": poll_result.status,
                    "terminal": poll_result.terminal,
                    "succeeded": poll_result.succeeded,
                    "poll_rounds": poll_result.poll_rounds,
                    "final_message": poll_result.final_message,
                    "error_message": poll_result.error_message,
                    "interaction": copy.deepcopy(poll_result.interaction),
                    "project_switch": copy.deepcopy(poll_result.project_switch),
                    "raw": copy.deepcopy(poll_result.raw),
                }
                return result

            terminal, is_success = is_task_terminal_status(status_text)
            if terminal:
                self._clear_active_task_state(task_id)
            elif task_id is None:
                with self._slot_cond:
                    self._active_task_status_unknown = True
            succeeded = bool(terminal and is_success)
            result = copy.deepcopy(response)
            if task_id is not None:
                result.setdefault("taskId", task_id)
            result.setdefault("status", status_text)
            result.setdefault("terminal", terminal)
            result.setdefault("succeeded", succeeded)
            if terminal and not is_success:
                error_text = _extract_error_message(response)
                raise policy.TaskFailedError(
                    task_id=task_id or "",
                    status=status_text,
                    raw=copy.deepcopy(response),
                    message=error_text,
                )
            return result
        except Exception as exc:
            error_text = str(exc)
            succeeded = False
            if isinstance(exc, policy.TaskFailedError):
                status_text = str(getattr(exc, "status", "") or "failed")
            elif isinstance(exc, policy.ProjectSwitchRequiredError):
                status_text = "project_switch_required"
            elif isinstance(exc, policy.ConfirmationRequiredError):
                status_text = "confirmation_required"
            elif isinstance(exc, policy.PolicyViolationError) and status_text == "pending":
                status_text = "policy_violation"
            raise
        finally:
            finished_at = self._monotonic_fn()
            if slot_acquired:
                if submitted_to_transport:
                    self._last_batch_finished_at = finished_at
                self._batch_execution_log.append(
                    {
                        "tool_name": tool_name,
                        "action": action,
                        "request_id": request_id,
                        "task_id": task_id,
                        "project_id": project_id,
                        "switched_project": switched_project,
                        "waited_seconds": waited_seconds,
                        "buffer_waited_seconds": waited_seconds,
                        "batch_buffer_seconds": self._batch_buffer_seconds,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "status": status_text,
                        "succeeded": succeeded,
                        "poll_rounds": poll_rounds,
                        "error": error_text,
                    }
                )
                self._release_task_slot()

    # -- 会话与草稿接口 -----------------------------------------------------

    def get_installation(self) -> dict[str, Any]:
        """检查剪映客户端安装状态（只读，不触发确认）。"""
        return self._call_tool_internal(
            "get_jianying_installation",
            {},
            action="检查剪映客户端安装状态",
            skip_confirmation=True,
        )

    def get_state(self) -> dict[str, Any]:
        """查询剪映客户端当前状态（只读，kind=editor）。"""
        return self._call_tool_internal(
            "get_jianying_state",
            {"kind": policy.LOCKED_KIND},
            action="查询剪映客户端状态",
            skip_confirmation=True,
        )

    def list_projects(
        self,
        query: str | None = None,
        page_size: int = 20,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """列出剪映草稿项目（只读，kind=editor）。"""
        args: dict[str, Any] = {
            "kind": policy.LOCKED_KIND,
            "pageSize": page_size,
        }
        if query is not None:
            args["query"] = query
        if cursor is not None:
            args["cursor"] = cursor
        return self._call_tool_internal(
            "list_projects",
            args,
            action="列出剪映草稿项目",
            skip_confirmation=True,
        )

    def _open_project_impl(
        self,
        project_id: str,
        *,
        confirmed_switch_from: str | None = None,
        switch_from_page_token: str | None = None,
        switch_token: str | None = None,
        project_name: str | None = None,
        host_conversation_id: str | None = None,
        skip_confirmation: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(project_id, str) or not project_id.strip():
            raise policy.PolicyViolationError("project_id 必须为非空字符串")
        pid = project_id.strip()
        host = (
            host_conversation_id.strip()
            if isinstance(host_conversation_id, str) and host_conversation_id.strip()
            else self._host_conversation_id
        )
        args: dict[str, Any] = {
            "kind": policy.LOCKED_KIND,
            "projectId": pid,
            "hostConversationId": host,
            "confirmed": True,
            "preserveWindowLayout": True,
        }
        if confirmed_switch_from is not None and str(confirmed_switch_from).strip():
            args["switchFromProjectId"] = confirmed_switch_from
        if switch_from_page_token is not None and str(switch_from_page_token).strip():
            args["switchFromPageToken"] = switch_from_page_token
        if switch_token is not None and str(switch_token).strip():
            args["switchToken"] = switch_token

        safe_args = policy.sanitize_and_validate_arguments("open_project", args)
        details: dict[str, Any] = {"目标草稿编号": pid}
        if confirmed_switch_from:
            details["原草稿编号"] = confirmed_switch_from

        if not skip_confirmation:
            self._require_confirmation(
                "切换剪映当前打开的草稿项目",
                "open_project",
                project_id=pid,
                project_name=project_name,
                estimated_credits=ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS,
                details=details,
                payload=safe_args,
            )

        return self._call_tool_internal(
            "open_project",
            safe_args,
            action="切换剪映当前打开的草稿项目",
            project_id=pid,
            project_name=project_name,
            estimated_credits=ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS,
            details=details,
            skip_confirmation=True,
        )

    def open_project(
        self,
        project_id: str,
        *,
        confirmed_switch_from: str | None = None,
        switch_from_page_token: str | None = None,
        switch_token: str | None = None,
        project_name: str | None = None,
    ) -> dict[str, Any]:
        """切换剪映当前打开的草稿（必过人工确认）。"""
        return self._open_project_impl(
            project_id,
            confirmed_switch_from=confirmed_switch_from,
            switch_from_page_token=switch_from_page_token,
            switch_token=switch_token,
            project_name=project_name,
            host_conversation_id=self._host_conversation_id,
            skip_confirmation=False,
        )

    def _parse_bound_session_state(
        self,
        response: dict[str, Any],
        *,
        project_id: str,
        fallback_agent_session_id: str | None = None,
    ) -> BoundSessionState:
        candidates: list[dict[str, Any]] = []
        if isinstance(response, dict):
            candidates.append(response)
            for key in ("boundSession", "activeSession", "session"):
                value = response.get(key)
                if isinstance(value, dict):
                    candidates.append(value)
            sessions = response.get("sessions")
            if isinstance(sessions, list) and sessions:
                dict_sessions = [s for s in sessions if isinstance(s, dict)]
                selected_session: dict[str, Any] | None = None
                # 优先筛选明确标记绑定/激活，或匹配当前 hostConversationId / fallback_agent_session_id 的会话
                for s in dict_sessions:
                    if (
                        s.get("isBound") is True
                        or s.get("bound") is True
                        or s.get("isActive") is True
                        or s.get("active") is True
                    ):
                        selected_session = s
                        break
                if selected_session is None and fallback_agent_session_id:
                    for s in dict_sessions:
                        sid = s.get("agentSessionId") or s.get("agent_session_id")
                        if sid == fallback_agent_session_id:
                            selected_session = s
                            break
                if selected_session is None:
                    for s in dict_sessions:
                        hid = s.get("hostConversationId") or s.get("host_conversation_id")
                        if hid == self._host_conversation_id:
                            selected_session = s
                            break
                if selected_session is None and len(dict_sessions) == 1:
                    selected_session = dict_sessions[0]
                if selected_session is not None:
                    candidates.append(selected_session)

        agent_session_id: str | None = None
        context_version: Any = None
        parsed_project: str | None = None
        can_submit = False
        can_submit_seen = False

        for candidate in candidates:
            if agent_session_id is None:
                for key in ("agentSessionId", "agent_session_id"):
                    value = candidate.get(key)
                    if isinstance(value, str) and value.strip():
                        agent_session_id = value.strip()
                        break
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        agent_session_id = str(value)
                        break
            if context_version is None:
                for key in ("contextVersion", "context_version"):
                    value = candidate.get(key)
                    if value is not None and not isinstance(value, bool):
                        context_version = value
                        break
            if not can_submit_seen:
                for key in ("canSubmit", "can_submit"):
                    if key in candidate and candidate.get(key) is not None:
                        can_submit = _coerce_bool(candidate.get(key))
                        can_submit_seen = True
                        break
            if parsed_project is None:
                for key in ("projectId", "project_id"):
                    value = candidate.get(key)
                    if isinstance(value, str) and value.strip():
                        parsed_project = value.strip()
                        break
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        parsed_project = str(value)
                        break

        if agent_session_id is None and fallback_agent_session_id:
            agent_session_id = fallback_agent_session_id
        if parsed_project is None:
            parsed_project = project_id

        return BoundSessionState(
            host_conversation_id=self._host_conversation_id,
            project_id=parsed_project,
            agent_session_id=agent_session_id,
            context_version=context_version,
            can_submit=bool(can_submit),
            raw=copy.deepcopy(response) if isinstance(response, dict) else {},
        )

    def sync_bound_session(
        self,
        project_id: str,
        *,
        resume_bound_session: bool = True,
        agent_session_id: str | None = None,
    ) -> BoundSessionState:
        """同步并解析与当前对话绑定的剪映 Agent 会话状态。"""
        if not isinstance(project_id, str) or not project_id.strip():
            raise policy.PolicyViolationError("project_id 必须为非空字符串")
        pid = project_id.strip()
        args: dict[str, Any] = {
            "kind": policy.LOCKED_KIND,
            "projectId": pid,
            "hostConversationId": self._host_conversation_id,
            "resumeBoundSession": bool(resume_bound_session),
        }
        if agent_session_id is not None:
            args["agentSessionId"] = agent_session_id

        safe_args = policy.sanitize_and_validate_arguments(
            "get_agent_sessions", args
        )
        response = self._call_tool_internal(
            "get_agent_sessions",
            safe_args,
            action="同步绑定剪映智能体会话",
            project_id=pid,
            skip_confirmation=True,
        )
        if extract_project_switch_info(response) is not None:
            self._handle_project_switch_if_needed(
                response,
                target_project_id=pid,
                host_conversation_id=self._host_conversation_id,
            )
            retry_args = policy.sanitize_and_validate_arguments(
                "get_agent_sessions", args
            )
            response = self._call_tool_internal(
                "get_agent_sessions",
                retry_args,
                action="同步绑定剪映智能体会话",
                project_id=pid,
                skip_confirmation=True,
            )
        parsed = self._parse_bound_session_state(
            response, project_id=pid, fallback_agent_session_id=agent_session_id
        )
        with self._session_lock:
            self._session_state = parsed
        return copy.deepcopy(parsed)

    # -- 任务提交（统一串行原语 + 批次缓冲） --------------------------------

    @staticmethod
    def _validate_director_or_raise(user_request: Any) -> None:
        text = user_request if isinstance(user_request, str) else ""
        missing = policy.validate_director_prompt(text)
        if missing:
            raise policy.PolicyViolationError(
                "导演提示词缺少必要强约束：" + "；".join(missing)
            )

    def create_and_submit_task(
        self,
        user_request: str,
        *,
        name: str | None = None,
        attachments: Any = None,
        context: str | None = None,
        request_id: str | None = None,
        estimated_credits: Any = DEFAULT_TASK_ESTIMATED_CREDITS,
        poll: bool = True,
        enforce_director_clauses: bool = True,
    ) -> dict[str, Any]:
        """创建新草稿并提交剪映 AI 剪辑任务。"""
        if enforce_director_clauses:
            self._validate_director_or_raise(user_request)
        req_id = (
            request_id
            if isinstance(request_id, str) and request_id.strip()
            else new_request_id()
        )
        args: dict[str, Any] = {
            "user_request": user_request,
            "requestId": req_id,
            "hostConversationId": self._host_conversation_id,
        }
        if name is not None:
            args["name"] = name
        if attachments is not None:
            args["attachments"] = attachments
        if context is not None:
            args["context"] = context

        details: dict[str, Any] = {"请求编号": req_id}
        if name:
            details["草稿名称"] = name
        if attachments is not None:
            details["附件数量"] = (
                len(attachments) if isinstance(attachments, (list, tuple)) else "未知"
            )

        return self._run_serial_submit_task(
            "create_and_submit_task",
            "创建新草稿并提交剪映 AI 剪辑任务（会消耗积分）",
            args,
            project_id=None,
            project_name=name,
            estimated_credits=estimated_credits,
            details=details,
            poll=bool(poll),
            request_id=req_id,
            host_conversation_id=self._host_conversation_id,
        )

    def open_and_submit_task(
        self,
        project_id: str,
        user_request: str,
        *,
        attachments: Any = None,
        context: str | None = None,
        request_id: str | None = None,
        detach_conversation: bool = False,
        project_name: str | None = None,
        estimated_credits: Any = DEFAULT_TASK_ESTIMATED_CREDITS,
        poll: bool = True,
        enforce_director_clauses: bool = True,
    ) -> dict[str, Any]:
        """在指定草稿中打开并提交剪映 AI 剪辑任务。"""
        if enforce_director_clauses:
            self._validate_director_or_raise(user_request)
        if not isinstance(project_id, str) or not project_id.strip():
            raise policy.PolicyViolationError("project_id 必须为非空字符串")
        pid = project_id.strip()
        req_id = (
            request_id
            if isinstance(request_id, str) and request_id.strip()
            else new_request_id()
        )
        effective_host = (
            new_request_id() if detach_conversation else self._host_conversation_id
        )
        args: dict[str, Any] = {
            "user_request": user_request,
            "projectId": pid,
            "requestId": req_id,
            "hostConversationId": effective_host,
        }
        if attachments is not None:
            args["attachments"] = attachments
        if context is not None:
            args["context"] = context

        details: dict[str, Any] = {"请求编号": req_id, "目标草稿编号": pid}
        if detach_conversation:
            details["会话隔离"] = "本次提交使用独立随机会话 ID，不污染主会话"
        if attachments is not None:
            details["附件数量"] = (
                len(attachments) if isinstance(attachments, (list, tuple)) else "未知"
            )

        return self._run_serial_submit_task(
            "open_and_submit_task",
            "在指定草稿中提交剪映 AI 剪辑任务（会消耗积分）",
            args,
            project_id=pid,
            project_name=project_name,
            estimated_credits=estimated_credits,
            details=details,
            poll=bool(poll),
            request_id=req_id,
            host_conversation_id=effective_host,
        )

    def submit_task(
        self,
        user_request: str,
        *,
        project_id: str | None = None,
        agent_session_id: str | None = None,
        context_version: str | int | None = None,
        attachments: Any = None,
        context: str | None = None,
        auto_sync: bool = True,
        request_id: str | None = None,
        project_name: str | None = None,
        estimated_credits: Any = DEFAULT_TASK_ESTIMATED_CREDITS,
        poll: bool = True,
        enforce_director_clauses: bool = True,
    ) -> dict[str, Any]:
        """向已绑定会话提交剪映 AI 剪辑任务。"""
        if enforce_director_clauses:
            self._validate_director_or_raise(user_request)

        effective_project_id = (
            project_id.strip()
            if isinstance(project_id, str) and project_id.strip()
            else None
        )
        effective_agent_session_id = (
            agent_session_id.strip()
            if isinstance(agent_session_id, str) and agent_session_id.strip()
            else None
        )
        effective_context_version = context_version

        if auto_sync and (
            not effective_agent_session_id or effective_context_version is None
        ):
            sync_pid = effective_project_id or self._session_state.project_id
            if not sync_pid:
                raise policy.PolicyViolationError(
                    "自动同步绑定会话需要 project_id，但当前未提供且会话状态中无已绑定草稿"
                )
            state = self.sync_bound_session(sync_pid, resume_bound_session=True)
            if not effective_agent_session_id and state.agent_session_id:
                effective_agent_session_id = state.agent_session_id
            if effective_context_version is None and state.context_version is not None:
                effective_context_version = state.context_version
            if effective_project_id is None:
                effective_project_id = state.project_id or sync_pid

        if not effective_agent_session_id or effective_context_version is None:
            raise policy.PolicyViolationError(
                "提交 submit_task 必须提供 agentSessionId 与 contextVersion，无法安全提交任务"
            )

        req_id = (
            request_id
            if isinstance(request_id, str) and request_id.strip()
            else new_request_id()
        )
        args: dict[str, Any] = {
            "user_request": user_request,
            "requestId": req_id,
            "hostConversationId": self._host_conversation_id,
        }
        if effective_project_id is not None:
            args["projectId"] = effective_project_id
        if effective_agent_session_id is not None:
            args["agentSessionId"] = effective_agent_session_id
        if effective_context_version is not None:
            args["contextVersion"] = effective_context_version
        if attachments is not None:
            args["attachments"] = attachments
        if context is not None:
            args["context"] = context

        details: dict[str, Any] = {"请求编号": req_id}
        if effective_project_id:
            details["目标草稿编号"] = effective_project_id
        if attachments is not None:
            details["附件数量"] = (
                len(attachments) if isinstance(attachments, (list, tuple)) else "未知"
            )

        return self._run_serial_submit_task(
            "submit_task",
            "向已绑定会话提交剪映 AI 剪辑任务（会消耗积分）",
            args,
            project_id=effective_project_id,
            project_name=project_name,
            estimated_credits=estimated_credits,
            details=details,
            poll=bool(poll),
            request_id=req_id,
            host_conversation_id=self._host_conversation_id,
        )

    # -- 任务轮询 -----------------------------------------------------------

    def poll_task(
        self,
        task_id: str,
        *,
        wait_seconds: int | None = None,
        max_rounds: int | None = None,
        on_interaction: Callable[[dict[str, Any]], Any] | None = None,
    ) -> TaskPollResult:
        """轮询 get_task 直至终态；遇等待交互绝不静默代点确认。"""
        if not isinstance(task_id, str) or not task_id.strip():
            raise policy.PolicyViolationError("task_id 必须为非空字符串")
        tid = task_id.strip()
        effective_wait = (
            self._poll_wait_seconds
            if wait_seconds is None
            else self._clamp_wait_seconds(wait_seconds)
        )
        rounds_limit = (
            self._max_poll_rounds if max_rounds is None else max(1, int(max_rounds))
        )

        cursor: int | str | None = None
        sync_token: str | None = None
        last_response: dict[str, Any] = {}
        latest_switch: dict[str, Any] | None = None

        for round_index in range(1, rounds_limit + 1):
            args: dict[str, Any] = {
                "kind": policy.LOCKED_KIND,
                "taskId": tid,
                "waitSeconds": effective_wait,
            }
            if cursor is not None:
                args["cursor"] = cursor
            if sync_token is not None:
                args["syncToken"] = sync_token

            safe_args = policy.sanitize_and_validate_arguments("get_task", args)
            response = self._call_tool_internal(
                "get_task",
                safe_args,
                action="查询剪映任务进度",
                skip_confirmation=True,
            )
            if not isinstance(response, dict):
                response = {"result": response}
            last_response = response

            next_cursor = response.get("cursor")
            if next_cursor is None or next_cursor == "":
                next_cursor = response.get("nextCursor")
            if isinstance(next_cursor, int) and not isinstance(next_cursor, bool) and next_cursor >= 0:
                cursor = next_cursor
            elif isinstance(next_cursor, str) and next_cursor:
                cursor = next_cursor

            next_sync = response.get("syncToken")
            if isinstance(next_sync, str) and next_sync:
                sync_token = next_sync
            elif next_sync is not None and not isinstance(next_sync, bool):
                sync_token = str(next_sync)

            info = extract_project_switch_info(response)
            if info is not None:
                latest_switch = info

            raw_status = _extract_task_status(response)
            status_text = raw_status or ""
            normalized = _normalize_status(status_text)
            terminal, is_success = is_task_terminal_status(status_text)
            final_message = _extract_final_message(response)
            error_message = _extract_error_message(response)
            raw_copy = copy.deepcopy(response)

            if terminal and is_success:
                self._clear_active_task_state(tid)
                return TaskPollResult(
                    task_id=tid,
                    status=status_text,
                    terminal=True,
                    succeeded=True,
                    poll_rounds=round_index,
                    final_message=final_message,
                    error_message=None,
                    interaction=None,
                    project_switch=latest_switch,
                    raw=raw_copy,
                )
            if terminal and not is_success:
                self._clear_active_task_state(tid)
                raise policy.TaskFailedError(
                    task_id=tid,
                    status=status_text or "failed",
                    raw=raw_copy,
                    message=error_message,
                )
            if normalized in _TASK_WAITING_STATUSES:
                interaction = _extract_interaction(
                    response, tid, status_text or normalized
                )
                if callable(on_interaction):
                    on_interaction(copy.deepcopy(interaction))
                    if self._poll_interval_seconds > 0:
                        self._sleep_fn(self._poll_interval_seconds)
                    continue
                return TaskPollResult(
                    task_id=tid,
                    status=status_text or normalized,
                    terminal=False,
                    succeeded=False,
                    poll_rounds=round_index,
                    final_message=final_message,
                    error_message=None,
                    interaction=interaction,
                    project_switch=latest_switch,
                    raw=raw_copy,
                )
            if info is not None and not (
                normalized in _TASK_PROGRESS_STATUSES
                or normalized in _TASK_WAITING_STATUSES
            ):
                return TaskPollResult(
                    task_id=tid,
                    status=status_text or _SWITCH_MARKER,
                    terminal=False,
                    succeeded=False,
                    poll_rounds=round_index,
                    final_message=final_message,
                    error_message=None,
                    interaction=None,
                    project_switch=latest_switch,
                    raw=raw_copy,
                )

            if round_index < rounds_limit and self._poll_interval_seconds > 0:
                self._sleep_fn(self._poll_interval_seconds)

        raise policy.TaskFailedError(
            task_id=tid,
            status="timeout",
            raw=copy.deepcopy(last_response),
            message=(
                f"轮询剪映任务 {tid} 超过最大轮次 {rounds_limit} 仍未到达终态（任务状态未知，可能仍在运行）；"
                "已锁定串行保护防止重复扣费，请继续调用 poll_task 核实终态或调用 cancel_task 取消。"
            ),
        )

    # -- 导出与交互类强确认接口 ---------------------------------------------

    def export_video(
        self,
        project_id: str,
        *,
        title: str | None = None,
        directory: str | None = None,
        resolution: str | None = None,
        fmt: str | None = None,
        outputs: list[str] | None = None,
        frame_rate: float | int | None = None,
        request_id: str | None = None,
        project_name: str | None = None,
        poll: bool = True,
        max_poll_rounds: int = 120,
    ) -> dict[str, Any]:
        """导出剪映成片（0 积分，但仍必须人工确认；自动跟随官方 heartbeat 轮询至终态）。"""
        if not isinstance(project_id, str) or not project_id.strip():
            raise policy.PolicyViolationError("project_id 必须为非空字符串")
        pid = project_id.strip()
        req_id = (
            request_id
            if isinstance(request_id, str) and request_id.strip()
            else new_request_id()
        )
        args: dict[str, Any] = {
            "projectId": pid,
            "requestId": req_id,
            "confirmed": True,
        }
        if title is not None:
            args["title"] = title
        if directory is not None:
            args["directory"] = directory
        if resolution is not None:
            args["resolution"] = resolution
        if fmt is not None:
            args["format"] = fmt
        if outputs is not None:
            args["outputs"] = list(outputs) if isinstance(outputs, (list, tuple)) else outputs
        if frame_rate is not None:
            args["frameRate"] = frame_rate

        safe_args = policy.sanitize_and_validate_arguments("export_video", args)
        details: dict[str, Any] = {}
        if title is not None:
            details["视频标题"] = title
        if directory is not None:
            details["导出目录"] = directory
        if resolution is not None:
            details["分辨率"] = resolution
        if fmt is not None:
            details["格式"] = fmt

        self._require_confirmation(
            "导出剪映成片视频",
            "export_video",
            project_id=pid,
            project_name=project_name,
            estimated_credits=ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS,
            details=details or None,
            payload=safe_args,
        )
        response = self._call_tool_internal(
            "export_video",
            safe_args,
            action="导出剪映成片视频",
            project_id=pid,
            project_name=project_name,
            estimated_credits=ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS,
            details=details or None,
            skip_confirmation=True,
        )
        if extract_project_switch_info(response) is not None:
            self._handle_project_switch_if_needed(
                response, target_project_id=pid
            )
            retry_args = policy.sanitize_and_validate_arguments("export_video", args)
            response = self._call_tool_internal(
                "export_video",
                retry_args,
                action="导出剪映成片视频",
                project_id=pid,
                project_name=project_name,
                estimated_credits=ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS,
                details=details or None,
                skip_confirmation=True,
            )

        if not poll:
            return response

        rounds_limit = max(1, int(max_poll_rounds))
        for _ in range(rounds_limit):
            if not isinstance(response, dict):
                return response
            if response.get("terminal") is not False:
                status_text = _extract_task_status(response) or ""
                terminal, is_success = is_task_terminal_status(status_text)
                if terminal and not is_success:
                    raise policy.TaskFailedError(
                        task_id=str(response.get("jobId") or req_id),
                        status=status_text or "failed",
                        raw=copy.deepcopy(response),
                        message=_extract_error_message(response),
                    )
                return response
            heartbeat = response.get("heartbeat")
            poll_ms = 3000
            next_args = dict(args)
            if isinstance(heartbeat, dict):
                raw_ms = heartbeat.get("pollAfterMs")
                if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) and raw_ms >= 0:
                    poll_ms = int(raw_ms)
                hb_args = heartbeat.get("arguments")
                if isinstance(hb_args, dict) and hb_args:
                    next_args = dict(hb_args)
                    next_args["projectId"] = pid
                    next_args["requestId"] = req_id
                    next_args["confirmed"] = True
            wait_sec = min(10.0, max(0.0, poll_ms / 1000.0))
            if wait_sec > 0:
                self._sleep_fn(wait_sec)
            poll_safe_args = policy.sanitize_and_validate_arguments("export_video", next_args)
            response = self._call_tool_internal(
                "export_video",
                poll_safe_args,
                action="查询剪映导出进度",
                project_id=pid,
                project_name=project_name,
                estimated_credits=ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS,
                details=details or None,
                skip_confirmation=True,
            )
        return response

    def respond_interaction(
        self,
        interaction_type: str,
        *,
        task_id: str | None = None,
        interaction_id: str | None = None,
        request_id: str | None = None,
        confirmed: bool | None = None,
        action_id: str | None = None,
        answers: Any = None,
        expected_revision: int | None = None,
        confirmation_revision: str | None = None,
        operation_revision: str | None = None,
        voice: str | None = None,
    ) -> dict[str, Any]:
        """回应剪映任务交互（必过人工确认，绝不静默代点确认）。"""
        if not isinstance(interaction_type, str) or not interaction_type.strip():
            raise policy.PolicyViolationError("interaction_type 必须为非空字符串")
        req_id = (
            request_id
            if isinstance(request_id, str) and request_id.strip()
            else new_request_id()
        )
        args: dict[str, Any] = {
            "kind": policy.LOCKED_KIND,
            "interactionType": interaction_type.strip(),
            "requestId": req_id,
        }
        if task_id is not None:
            args["taskId"] = task_id
        if interaction_id is not None:
            args["interactionId"] = interaction_id
        if confirmed is not None:
            args["confirmed"] = bool(confirmed)
        if action_id is not None:
            args["actionId"] = action_id
        if answers is not None:
            args["answers"] = copy.deepcopy(answers)
        if expected_revision is not None:
            args["expectedRevision"] = expected_revision
        if confirmation_revision is not None:
            args["confirmationRevision"] = confirmation_revision
        if operation_revision is not None:
            args["operationRevision"] = operation_revision
        if voice is not None:
            args["voice"] = voice

        safe_args = policy.sanitize_and_validate_arguments(
            "respond_interaction", args
        )
        details: dict[str, Any] = {"交互类型": interaction_type.strip()}
        if task_id is not None:
            details["任务编号"] = task_id
        if interaction_id is not None:
            details["交互编号"] = interaction_id

        self._require_confirmation(
            "回应剪映任务交互并继续执行",
            "respond_interaction",
            estimated_credits="0 积分（仅回应交互，不额外扣费）",
            details=details,
            payload=safe_args,
        )
        return self._call_tool_internal(
            "respond_interaction",
            safe_args,
            action="回应剪映任务交互并继续执行",
            estimated_credits="0 积分（仅回应交互，不额外扣费）",
            details=details,
            skip_confirmation=True,
        )

    def cancel_task(self, task_id: str) -> dict[str, Any]:
        """取消剪映正在执行的 AI 任务（必过人工确认）。"""
        if not isinstance(task_id, str) or not task_id.strip():
            raise policy.PolicyViolationError("task_id 必须为非空字符串")
        tid = task_id.strip()
        args: dict[str, Any] = {
            "kind": policy.LOCKED_KIND,
            "taskId": tid,
            "confirmed": True,
        }
        safe_args = policy.sanitize_and_validate_arguments("cancel_task", args)
        details = {"任务编号": tid}
        self._require_confirmation(
            "取消剪映正在执行的 AI 任务",
            "cancel_task",
            estimated_credits="0 积分（取消任务不额外扣费）",
            details=details,
            payload=safe_args,
        )
        result = self._call_tool_internal(
            "cancel_task",
            safe_args,
            action="取消剪映正在执行的 AI 任务",
            estimated_credits="0 积分（取消任务不额外扣费）",
            details=details,
            skip_confirmation=True,
        )
        # 核验取消回执：仅确认取消成功后才解除串行锁定，防止服务端取消失败后发生并发提交
        cancel_failed = False
        if not isinstance(result, dict):
            cancel_failed = True
        elif (
            result.get("isError") is True
            or result.get("ok") is False
            or result.get("success") is False
            or result.get("cancelled") is False
            or result.get("canceled") is False
        ):
            cancel_failed = True
        else:
            resp_status = _normalize_status(_extract_task_status(result) or "")
            if resp_status in _TASK_PROGRESS_STATUSES or resp_status in _TASK_WAITING_STATUSES:
                cancel_failed = True
            elif resp_status in _TASK_FAILURE_STATUSES and resp_status not in ("cancelled", "canceled"):
                cancel_failed = True

        if cancel_failed:
            err_msg = (
                _extract_error_message(result)
                if isinstance(result, dict)
                else None
            )
            raise policy.TaskFailedError(
                task_id=tid,
                status=(_extract_task_status(result) if isinstance(result, dict) else None) or "cancel_failed",
                raw=copy.deepcopy(result) if isinstance(result, dict) else {"result": result},
                message=(
                    f"取消剪映任务 {tid} 失败，已保持串行保护防重复扣费：{err_msg or result}"
                ),
            )

        self._clear_active_task_state(tid)
        return result

    def switch_agent_session(
        self,
        project_id: str,
        agent_session_id: str,
        expected_agent_session_id: str,
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """切换绑定的剪映智能体会话（必过人工确认）。"""
        for name, value in (
            ("project_id", project_id),
            ("agent_session_id", agent_session_id),
            ("expected_agent_session_id", expected_agent_session_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise policy.PolicyViolationError(f"{name} 必须为非空字符串")
        pid = project_id.strip()
        req_id = (
            request_id
            if isinstance(request_id, str) and request_id.strip()
            else new_request_id()
        )
        args: dict[str, Any] = {
            "kind": policy.LOCKED_KIND,
            "projectId": pid,
            "hostConversationId": self._host_conversation_id,
            "agentSessionId": agent_session_id.strip(),
            "expectedAgentSessionId": expected_agent_session_id.strip(),
            "requestId": req_id,
            "confirmed": True,
        }
        safe_args = policy.sanitize_and_validate_arguments(
            "switch_agent_session", args
        )
        details = {
            "目标草稿编号": pid,
            "当前会话": expected_agent_session_id.strip(),
            "目标会话": agent_session_id.strip(),
        }
        self._require_confirmation(
            "切换绑定的剪映智能体会话",
            "switch_agent_session",
            project_id=pid,
            estimated_credits="0 积分（仅切换会话，不消耗积分）",
            details=details,
            payload=safe_args,
        )
        return self._call_tool_internal(
            "switch_agent_session",
            safe_args,
            action="切换绑定的剪映智能体会话",
            project_id=pid,
            estimated_credits="0 积分（仅切换会话，不消耗积分）",
            details=details,
            skip_confirmation=True,
        )
