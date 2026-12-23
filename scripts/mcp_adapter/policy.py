# -*- coding: utf-8 -*-
"""剪映官方 MCP 适配层安全策略护栏与提示词构造器。

纯 Python 标准库实现，零第三方依赖。
锁定官方包 @capcut/jianying-mcp@0.8.118，仅允许 editor 桥接与合法剪辑工具，
对参数、批次附件、缓冲时长、导演强约束与用户确认文案进行统一守卫。
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "LOCKED_MCP_PACKAGE",
    "LOCKED_MCP_VERSION",
    "LOCKED_KIND",
    "DEFAULT_PRESERVE_WINDOW_LAYOUT",
    "MAX_ATTACHMENTS_PER_BATCH",
    "MIN_BATCH_BUFFER_SECONDS",
    "MAX_BATCH_BUFFER_SECONDS",
    "DEFAULT_BATCH_BUFFER_SECONDS",
    "MAX_USER_REQUEST_LEN",
    "FORBIDDEN_PARAMS",
    "BLOCKED_APP_ONLY_TOOLS",
    "BLOCKED_NON_EDITING_TOOLS",
    "BLOCKED_TOOLS",
    "ALLOWED_TOOLS",
    "READONLY_TOOLS",
    "CONFIRMATION_REQUIRED_TOOLS",
    "CREDIT_SPENDING_TOOLS",
    "ZERO_CREDIT_EXPORT_TOOLS",
    "EDITOR_KIND_TOOLS",
    "PRESERVE_LAYOUT_TOOLS",
    "DIRECTOR_IRONCLAD_CLAUSES",
    "McpAdapterError",
    "BlockedToolError",
    "PolicyViolationError",
    "ConfirmationRequiredError",
    "ProjectSwitchRequiredError",
    "TransportError",
    "TaskFailedError",
    "ensure_utf8_stdio",
    "verify_locked_mcp_package",
    "assert_tool_allowed",
    "validate_batch_buffer_seconds",
    "validate_attachments",
    "sanitize_and_validate_arguments",
    "build_director_prompt",
    "validate_director_prompt",
    "build_confirmation_prompt",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

LOCKED_MCP_PACKAGE = "@capcut/jianying-mcp"
LOCKED_MCP_VERSION = "0.8.118"
LOCKED_KIND = "editor"
DEFAULT_PRESERVE_WINDOW_LAYOUT = True
MAX_ATTACHMENTS_PER_BATCH = 10
MIN_BATCH_BUFFER_SECONDS = 2.0
MAX_BATCH_BUFFER_SECONDS = 3.0
DEFAULT_BATCH_BUFFER_SECONDS = 2.5
MAX_USER_REQUEST_LEN = 2999

FORBIDDEN_PARAMS = frozenset({"skillVersion"})

BLOCKED_APP_ONLY_TOOLS = frozenset(
    {
        "video_card_action",
        "interaction_card_action",
        "video_card_player",
    }
)

BLOCKED_NON_EDITING_TOOLS = frozenset(
    {
        "set_editor_window_layout",
        "claim_invite_reward",
        "get_deeplink",
        "resume_open_and_submit_task",
        "find_nodes",
        "show_task_interaction",
        "show_client_update",
        "show_client_install",
        "preview_export_artifact",
        "get_jianying_login_state",
        "install_jianying",
    }
)

BLOCKED_TOOLS = BLOCKED_APP_ONLY_TOOLS | BLOCKED_NON_EDITING_TOOLS

ALLOWED_TOOLS = frozenset(
    {
        "get_jianying_installation",
        "get_jianying_state",
        "list_projects",
        "get_task",
        "create_project",
        "open_project",
        "set_assistant",
        "create_and_submit_task",
        "open_and_submit_task",
        "submit_task",
        "cancel_task",
        "respond_interaction",
        "get_agent_sessions",
        "switch_agent_session",
        "preview_video",
        "export_video",
    }
)

READONLY_TOOLS = frozenset(
    {
        "get_jianying_installation",
        "get_jianying_state",
        "list_projects",
        "get_task",
        "get_agent_sessions",
    }
)

CONFIRMATION_REQUIRED_TOOLS = frozenset(
    {
        "create_project",
        "open_project",
        "create_and_submit_task",
        "open_and_submit_task",
        "submit_task",
        "cancel_task",
        "respond_interaction",
        "switch_agent_session",
        "export_video",
    }
)

CREDIT_SPENDING_TOOLS = frozenset(
    {
        "create_and_submit_task",
        "open_and_submit_task",
        "submit_task",
    }
)

ZERO_CREDIT_EXPORT_TOOLS = frozenset({"export_video"})

# 所有接受 kind 参数且在 ALLOWED_TOOLS 中的工具
EDITOR_KIND_TOOLS = frozenset(
    {
        "set_assistant",
        "list_projects",
        "get_jianying_state",
        "create_project",
        "open_project",
        "create_and_submit_task",
        "open_and_submit_task",
        "submit_task",
        "get_task",
        "cancel_task",
        "respond_interaction",
        "get_agent_sessions",
        "switch_agent_session",
    }
)

PRESERVE_LAYOUT_TOOLS = frozenset(
    {
        "open_project",
        "create_and_submit_task",
        "open_and_submit_task",
        "submit_task",
    }
)

DIRECTOR_IRONCLAD_CLAUSES = (
    {
        "key": "no_auto_transition",
        "title": "禁止自动添加段间转场",
        "clause_text": (
            "严禁自动添加任何段间转场；所有段间转场一律保持留空，"
            "由用户在剪映客户端中手动补加。"
        ),
        "required_keywords": ("自动", "转场", "手动"),
    },
    {
        "key": "top_safe_zone_title",
        "title": "片头标题必须放在顶部安全区",
        "clause_text": (
            "如涉及片头或标题花字，必须放在画面顶部 10%～20% 留白安全区，"
            "严禁遮挡人脸。"
        ),
        "required_keywords": ("片头", "标题", "顶部", "10%", "20%", "留白安全区", "人脸"),
    },
    {
        "key": "clip_adjust_no_filter_layer",
        "title": "调光调色仅改单素材调节滑块",
        "clause_text": (
            "如需调光调色，仅修改目标单素材右侧「调节」选项卡滑块，"
            "严禁新建滤镜轨或调节层。"
        ),
        "required_keywords": ("调光调色", "调节", "单素材", "滤镜轨", "调节层"),
    },
    {
        "key": "no_multi_round_self_check",
        "title": "禁止多轮抽帧复核与反复自检",
        "clause_text": (
            "严禁多轮抽帧复核与反复自检，一次性精准执行完工；"
            "严禁改动、删除或错位已有前轨片段。"
        ),
        "required_keywords": ("多轮抽帧", "自检", "一次性", "前轨片段"),
    },
)


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class McpAdapterError(Exception):
    """剪映 MCP 适配层所有异常的基类。"""


class BlockedToolError(McpAdapterError):
    """工具被安全策略禁止调用。"""

    def __init__(self, tool_name: str, category: str = "unknown", message: str | None = None):
        self.tool_name = tool_name
        self.category = category
        if message is None:
            category_desc = {
                "app_only": "仅限剪映客户端界面内部使用的应用层工具",
                "non_editing": "非剪辑类工具，安全策略禁止调用",
                "unknown": "不在允许清单内的未知工具",
            }.get(category, "被安全策略禁止的工具")
            message = f"工具 {tool_name!r} 被禁止调用（{category}）：{category_desc}"
        super().__init__(message)


class PolicyViolationError(McpAdapterError):
    """参数或环境违反安全策略。"""


class ConfirmationRequiredError(McpAdapterError):
    """执行该操作前必须获得用户明确确认。"""

    def __init__(
        self,
        action: str,
        tool_name: str,
        summary: str,
        estimated_credits: Any = None,
    ):
        self.action = action
        self.tool_name = tool_name
        self.summary = summary
        self.estimated_credits = estimated_credits
        super().__init__(summary or f"操作 {action}（工具 {tool_name}）需要用户确认后才能执行")


class ProjectSwitchRequiredError(McpAdapterError):
    """需要先切换剪映当前打开的目标草稿项目。"""

    def __init__(
        self,
        from_project_id: Any,
        to_project_id: Any,
        resume_action: Any = None,
        switch_info: Any = None,
        summary: str | None = None,
    ):
        self.from_project_id = from_project_id
        self.to_project_id = to_project_id
        self.resume_action = resume_action
        self.switch_info = switch_info
        if summary is None:
            summary = (
                f"需要从当前草稿 {from_project_id!r} 切换到目标草稿 {to_project_id!r}，"
                "请先确认切换操作。"
            )
        self.summary = summary
        super().__init__(summary)


class TransportError(McpAdapterError):
    """与剪映 MCP 服务通信或传输失败。"""


class TaskFailedError(McpAdapterError):
    """剪映异步任务执行失败。"""

    def __init__(
        self,
        task_id: Any,
        status: Any,
        raw: Any = None,
        message: str | None = None,
    ):
        self.task_id = task_id
        self.status = status
        self.raw = raw
        if message is None:
            message = f"剪映任务 {task_id!r} 执行失败，状态：{status!r}"
        super().__init__(message)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def ensure_utf8_stdio() -> None:
    """将标准输出与标准错误安全地重配置为 UTF-8（非法字符替换）。"""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def _default_repo_root() -> Path:
    # policy.py -> mcp_adapter -> scripts -> 仓库根（向上三级）
    return Path(__file__).resolve().parents[2]


def verify_locked_mcp_package(repo_root: str | Path | None = None) -> dict[str, str]:
    """校验仓库 package.json 锁定官方 @capcut/jianying-mcp@0.8.118。"""
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    package_json_path = root / "package.json"
    if not package_json_path.is_file():
        raise PolicyViolationError(f"未找到 package.json：{package_json_path}")
    try:
        with package_json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise PolicyViolationError(f"读取或解析 package.json 失败：{exc}") from exc

    if not isinstance(data, dict):
        raise PolicyViolationError("package.json 顶层必须是 JSON 对象")

    deps = data.get("dependencies")
    dev_deps = data.get("devDependencies")
    deps = deps if isinstance(deps, dict) else {}
    dev_deps = dev_deps if isinstance(dev_deps, dict) else {}

    found_values: list[Any] = []
    if LOCKED_MCP_PACKAGE in deps:
        found_values.append(deps[LOCKED_MCP_PACKAGE])
    if LOCKED_MCP_PACKAGE in dev_deps:
        found_values.append(dev_deps[LOCKED_MCP_PACKAGE])

    if not found_values:
        raise PolicyViolationError(
            f"package.json 的 dependencies/devDependencies 中缺少锁定依赖 "
            f"{LOCKED_MCP_PACKAGE}@{LOCKED_MCP_VERSION}"
        )
    for value in found_values:
        if value != LOCKED_MCP_VERSION:
            raise PolicyViolationError(
                f"{LOCKED_MCP_PACKAGE} 版本必须精确锁定为 {LOCKED_MCP_VERSION!r}，"
                f"当前为 {value!r}（不允许使用 ^、~ 或其它版本范围）"
            )

    entrypoint_path = (
        root / "node_modules" / "@capcut" / "jianying-mcp" / "bin" / "jianying-mcp.cjs"
    )
    return {
        "package_name": LOCKED_MCP_PACKAGE,
        "version": LOCKED_MCP_VERSION,
        "package_json_path": str(package_json_path),
        "entrypoint_path": str(entrypoint_path),
    }


def assert_tool_allowed(tool_name: str) -> None:
    """确认工具在允许清单内，否则抛出带分类的 BlockedToolError。"""
    if tool_name in BLOCKED_APP_ONLY_TOOLS:
        raise BlockedToolError(tool_name, category="app_only")
    if tool_name in BLOCKED_NON_EDITING_TOOLS:
        raise BlockedToolError(tool_name, category="non_editing")
    if tool_name not in ALLOWED_TOOLS:
        raise BlockedToolError(tool_name, category="unknown")


def validate_batch_buffer_seconds(seconds: float) -> float:
    """校验批次缓冲秒数：有限数值且在 [2.0, 3.0] 闭区间内。"""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise PolicyViolationError(
            f"batch buffer seconds 必须为数字，当前类型：{type(seconds).__name__}"
        )
    value = float(seconds)
    if not math.isfinite(value):
        raise PolicyViolationError(f"batch buffer seconds 必须为有限数值，当前：{seconds!r}")
    if value < MIN_BATCH_BUFFER_SECONDS or value > MAX_BATCH_BUFFER_SECONDS:
        raise PolicyViolationError(
            f"batch buffer seconds 必须在 [{MIN_BATCH_BUFFER_SECONDS}, "
            f"{MAX_BATCH_BUFFER_SECONDS}] 闭区间内，当前：{value}"
        )
    return value


_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_absolute_path(path_str: str) -> bool:
    if not path_str:
        return False
    if path_str.startswith("/"):
        return True
    if _DRIVE_ABS_RE.match(path_str):
        return True
    try:
        if Path(path_str).is_absolute():
            return True
    except (OSError, ValueError):
        return False
    # Windows UNC 路径（\\server\share）
    if path_str.startswith("\\\\"):
        return True
    return False


def validate_attachments(attachments: Any) -> list[dict[str, str]]:
    """校验并标准化本批附件：最多 10 个，仅接受本地绝对路径，禁止网络链接。"""
    if attachments is None:
        return []
    if not isinstance(attachments, (list, tuple)):
        raise PolicyViolationError("attachments 必须为列表或元组")
    if len(attachments) > MAX_ATTACHMENTS_PER_BATCH:
        raise PolicyViolationError(
            f"单批附件数量不得超过 {MAX_ATTACHMENTS_PER_BATCH} 个，当前：{len(attachments)}"
        )

    normalized: list[dict[str, str]] = []
    for index, item in enumerate(attachments):
        if isinstance(item, (str, Path)):
            raw_path = str(item).strip()
            raw_name: Any = None
        elif isinstance(item, dict):
            if "url" in item:
                raise PolicyViolationError(
                    f"attachments[{index}] 禁止直接传入网络链接 url，请先下载为本地文件"
                )
            raw_path_val = item.get("path")
            if raw_path_val is None:
                raise PolicyViolationError(f"attachments[{index}] 缺少 path 字段")
            if not isinstance(raw_path_val, (str, Path)):
                raise PolicyViolationError(f"attachments[{index}].path 必须为字符串路径")
            raw_path = str(raw_path_val).strip()
            raw_name = item.get("name")
        else:
            raise PolicyViolationError(
                f"attachments[{index}] 类型不支持：{type(item).__name__}"
            )

        if not raw_path:
            raise PolicyViolationError(f"attachments[{index}] 的 path 不能为空")
        if not _is_absolute_path(raw_path):
            raise PolicyViolationError(
                f"attachments[{index}] 必须提供本地绝对路径，当前：{raw_path!r}"
            )

        if raw_name is not None:
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise PolicyViolationError(
                    f"attachments[{index}].name 必须为非空字符串（或省略）"
                )
            name = raw_name.strip()
        else:
            name = Path(raw_path).name
            if not name:
                name = raw_path

        entry: dict[str, str] = {"path": raw_path, "name": name}
        if isinstance(item, dict):
            unknown_keys = [k for k in item.keys() if k not in ("path", "name", "url")]
            if unknown_keys:
                raise PolicyViolationError(
                    f"attachments[{index}] 包含官方 Schema 不允许的字段：{unknown_keys}"
                )
        normalized.append(entry)

    return normalized


def sanitize_and_validate_arguments(
    tool_name: str, arguments: dict | None
) -> dict[str, Any]:
    """校验工具名与参数并返回安全标准化后的新参数字典（不修改原字典）。"""
    assert_tool_allowed(tool_name)

    if arguments is None:
        args: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        args = copy.deepcopy(arguments)
    else:
        raise PolicyViolationError(
            f"arguments 必须为字典或 None，当前类型：{type(arguments).__name__}"
        )

    for forbidden in FORBIDDEN_PARAMS:
        if forbidden in args:
            raise PolicyViolationError(f"禁止传递参数 {forbidden!r}（无论取值是否为 None）")

    if tool_name in EDITOR_KIND_TOOLS:
        if "kind" not in args or args["kind"] is None:
            args["kind"] = LOCKED_KIND
        elif args["kind"] != LOCKED_KIND:
            raise PolicyViolationError(
                f"工具 {tool_name} 的 kind 必须为 {LOCKED_KIND!r}，"
                f"当前为 {args['kind']!r}"
            )

    if tool_name in PRESERVE_LAYOUT_TOOLS:
        if "preserveWindowLayout" not in args:
            args["preserveWindowLayout"] = DEFAULT_PRESERVE_WINDOW_LAYOUT
        else:
            value = args["preserveWindowLayout"]
            if not isinstance(value, bool) or value is not True:
                raise PolicyViolationError(
                    f"工具 {tool_name} 的 preserveWindowLayout 必须为 True，"
                    f"当前为 {value!r}"
                )
            args["preserveWindowLayout"] = True

    if "attachments" in args:
        args["attachments"] = validate_attachments(args["attachments"])

    if "user_request" in args:
        user_request = args["user_request"]
        if not isinstance(user_request, str) or not user_request.strip():
            raise PolicyViolationError("user_request 必须为非空字符串")
        if len(user_request) > MAX_USER_REQUEST_LEN:
            raise PolicyViolationError(
                f"user_request 长度不得超过 {MAX_USER_REQUEST_LEN} 字符，"
                f"当前：{len(user_request)}"
            )

    if tool_name == "export_video" and "confirmed" in args:
        if args["confirmed"] is not True:
            raise PolicyViolationError(
                f"export_video 的 confirmed 仅允许显式传 True，当前为 {args['confirmed']!r}"
            )

    return args


# ---------------------------------------------------------------------------
# 导演强约束提示词
# ---------------------------------------------------------------------------


def validate_director_prompt(prompt: str) -> list[str]:
    """检查导演提示词是否完整包含全部 4 条强约束原文（杜绝否定句关键词绕过）。"""
    text = prompt if isinstance(prompt, str) else ""
    missing: list[str] = []
    for clause in DIRECTOR_IRONCLAD_CLAUSES:
        clause_text = clause["clause_text"]
        if clause_text in text:
            continue
        missing.append(
            f"缺少强约束条款原文 {clause['key']}（{clause['title']}）："
            f"必须完整包含「{clause_text}」"
        )
    return missing


def _clause_covered(text: str, clause: dict[str, Any]) -> bool:
    """仅当精确条款原文已完整存在时才视为已覆盖，严禁仅靠零散关键词跳过。"""
    return clause["clause_text"] in text


def build_director_prompt(
    core_instructions: str,
    *,
    include_header: bool = True,
    extra_constraints: list[str] | None = None,
) -> str:
    """将核心剪辑指令与 4 条导演强约束组装成最终提示词（<= 2999 字符）。"""
    if not isinstance(core_instructions, str) or not core_instructions.strip():
        raise PolicyViolationError("core_instructions 必须为非空字符串")

    extras: list[str] = []
    if extra_constraints is not None:
        if not isinstance(extra_constraints, (list, tuple)):
            raise PolicyViolationError("extra_constraints 必须为字符串列表")
        for index, item in enumerate(extra_constraints):
            if not isinstance(item, str) or not item.strip():
                raise PolicyViolationError(
                    f"extra_constraints[{index}] 必须为非空字符串"
                )
            extras.append(item.strip())

    core = core_instructions.strip()
    parts: list[str] = [core]

    clause_lines: list[str] = []
    for index, clause in enumerate(DIRECTOR_IRONCLAD_CLAUSES, start=1):
        if _clause_covered(core, clause):
            continue
        clause_lines.append(f"{index}. 【{clause['title']}】{clause['clause_text']}")

    header = "【导演铁律（必须逐条严格遵守，严禁违反）】" if include_header else ""

    if extras:
        extra_header = "【补充约束】" if include_header else ""
        extra_lines = [f"- {item}" for item in extras]
        extra_block = "\n".join(([extra_header] if extra_header else []) + extra_lines)
    else:
        extra_block = ""

    if clause_lines:
        clause_block = "\n".join(([header] if header else []) + clause_lines)
    else:
        clause_block = ""

    if clause_block and extra_block:
        prompt = "\n\n".join([parts[0], clause_block, extra_block])
    elif clause_block:
        prompt = "\n\n".join([parts[0], clause_block])
    elif extra_block:
        prompt = "\n\n".join([parts[0], extra_block])
    else:
        prompt = parts[0]

    missing = validate_director_prompt(prompt)
    if missing:
        raise PolicyViolationError("导演提示词缺少必要强约束：" + "；".join(missing))

    if len(prompt) > MAX_USER_REQUEST_LEN:
        raise PolicyViolationError(
            f"导演提示词总长度不得超过 {MAX_USER_REQUEST_LEN} 字符，"
            f"当前：{len(prompt)}"
        )

    return prompt


# ---------------------------------------------------------------------------
# 大白话确认提示词
# ---------------------------------------------------------------------------


def build_confirmation_prompt(
    action: str,
    *,
    tool_name: str,
    project_id: Any = None,
    project_name: Any = None,
    estimated_credits: Any = None,
    details: Any = None,
) -> str:
    """生成面向非程序员用户的简体中文大白话确认说明。"""
    if not isinstance(action, str) or not action.strip():
        raise PolicyViolationError("action 必须为非空字符串")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise PolicyViolationError("tool_name 必须为非空字符串")

    lines: list[str] = ["【请确认】即将在剪映中执行以下操作：", ""]
    lines.append(f"1. 操作目的：{action.strip()}")
    lines.append(f"2. 技术工具：{tool_name}")

    if project_name and project_id:
        lines.append(f"3. 目标草稿：{project_name}（草稿编号：{project_id}）")
    elif project_name:
        lines.append(f"3. 目标草稿：{project_name}")
    elif project_id:
        lines.append(f"3. 目标草稿：草稿编号 {project_id}")
    else:
        lines.append("3. 目标草稿：未单独指定（以剪映当前打开的草稿为准，请先核对）")

    if estimated_credits is None or (
        isinstance(estimated_credits, str)
        and estimated_credits.strip() in ("", "未知", "unknown", "UNKNOWN")
    ):
        if tool_name in ZERO_CREDIT_EXPORT_TOOLS:
            credits_text = "0 积分（仅导出视频，不消耗剪映 AI 积分，最终以客户端显示为准）"
        else:
            credits_text = "未知（以剪映客户端实际提示与扣费为准）"
    else:
        if isinstance(estimated_credits, bool):
            credits_text = "未知（以剪映客户端实际提示与扣费为准）"
        elif isinstance(estimated_credits, str) and "积分" in estimated_credits:
            credits_text = f"{estimated_credits.strip()}（最终以剪映客户端实际扣费为准）"
        else:
            credits_text = f"约 {estimated_credits} 积分（最终以剪映客户端实际扣费为准）"
    lines.append(f"4. 预估积分：{credits_text}")

    lines.append("5. 注意事项：")
    notes: list[str] = []
    if tool_name in CREDIT_SPENDING_TOOLS:
        notes.append(
            "本操作会提交 AI 剪辑任务并消耗剪映积分；任务提交后不能并发，需按顺序排队等待完成。"
        )
        notes.append("请确认草稿素材与要求已核对无误，避免重复提交造成重复扣费。")
    if tool_name in ZERO_CREDIT_EXPORT_TOOLS:
        notes.append(
            "导出会在本地生成视频文件到指定目录，请确认磁盘空间充足且目标草稿正是你要导出的版本。"
        )
    if tool_name in PRESERVE_LAYOUT_TOOLS:
        notes.append("操作会保留剪映窗口布局，不会打乱你当前的客户端界面。")
    if tool_name == "open_project":
        notes.append("打开草稿会切换剪映当前显示的草稿，不会删除原草稿文件。")
    if tool_name in CONFIRMATION_REQUIRED_TOOLS and not notes:
        notes.append("本操作会改动剪映草稿或客户端当前状态，请确认操作目的无误后再继续。")
    if not notes:
        notes.append("请确认操作目的与目标草稿无误后再继续。")

    for note in notes:
        lines.append(f"   - {note}")

    if details is not None:
        lines.append("6. 补充信息：")
        if isinstance(details, dict):
            if details:
                for key, value in details.items():
                    lines.append(f"   - {key}：{value}")
            else:
                lines.append("   - （无）")
        elif isinstance(details, (list, tuple)):
            if details:
                for item in details:
                    lines.append(f"   - {item}")
            else:
                lines.append("   - （无）")
        else:
            lines.append(f"   - {details}")

    lines.append("")
    lines.append("请回复「确认」继续执行；如不想执行，请回复「取消」。")
    return "\n".join(lines)
