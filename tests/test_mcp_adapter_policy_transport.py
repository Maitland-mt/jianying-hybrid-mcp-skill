# -*- coding: utf-8 -*-
"""策略护栏与纯 Mock 传输层单元测试（全程不启动真实 node / 不连剪映真机）。"""

from __future__ import annotations

import ast
import copy
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MCP_ADAPTER_DIR = REPO_ROOT / "scripts" / "mcp_adapter"
if str(MCP_ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_ADAPTER_DIR))

import policy  # noqa: E402
import transport  # noqa: E402


# ---------------------------------------------------------------------------
# 纯内存 Fake Popen 基础设施
# ---------------------------------------------------------------------------


class FakeStream:
    """内存字节流：支持阻塞 read、EOF 关闭与按块喂数据。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._buf = bytearray()
        self._closed = False

    def feed(self, data: bytes | str) -> None:
        if isinstance(data, str):
            data = data.encode("utf-8")
        with self._cond:
            self._buf.extend(data)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def read(self, n: int = -1) -> bytes:
        with self._cond:
            while not self._buf and not self._closed:
                self._cond.wait(timeout=0.2)
            if not self._buf:
                return b""
            size = len(self._buf) if n is None or n < 0 else min(n, len(self._buf))
            data = bytes(self._buf[:size])
            del self._buf[:size]
            return data


class FakeStdin:
    def __init__(self, proc: "FakeProcess") -> None:
        self._proc = proc
        self.closed = False
        self._buf = b""

    def write(self, data: bytes) -> int:
        if self.closed:
            raise ValueError("write to closed stdin")
        if isinstance(data, str):
            data = data.encode("utf-8")
        self._buf += bytes(data)
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            if line.strip():
                self._proc._on_line(line)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def ndjson_frame(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def content_length_frame(obj: dict) -> bytes:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body


def rpc_response(msg: dict, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": msg.get("id"), "result": result}


def make_responder(version: str = policy.LOCKED_MCP_VERSION, on_tool_call=None):
    def responder(msg: dict):
        method = msg.get("method")
        if method == "initialize":
            return rpc_response(
                msg,
                {
                    "protocolVersion": transport.MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "serverInfo": {"name": "fake-jianying-mcp", "version": version},
                },
            )
        if method == "notifications/initialized":
            return None
        if method == "tools/call":
            if on_tool_call is not None:
                return on_tool_call(msg)
            tool = (msg.get("params") or {}).get("name")
            payload = {"ok": True, "tool": tool}
            return rpc_response(
                msg,
                {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
            )
        if method == "tools/list":
            return rpc_response(msg, {"tools": []})
        return None

    return responder


class FakeProcess:
    def __init__(self, responder=None) -> None:
        self.stdin = FakeStdin(self)
        self.stdout = FakeStream()
        self.stderr = FakeStream()
        self.responder = responder or make_responder()
        self.messages: list[dict] = []
        self._returncode: int | None = None
        self.wait_calls = 0
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._returncode

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self._returncode is None:
            self._returncode = 0
        self.stdout.close()
        self.stderr.close()
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        if self._returncode is None:
            self._returncode = -15
        self.stdout.close()
        self.stderr.close()

    def kill(self) -> None:
        self.killed = True
        if self._returncode is None:
            self._returncode = -9
        self.stdout.close()
        self.stderr.close()

    def _on_line(self, line: bytes) -> None:
        msg = json.loads(line.decode("utf-8"))
        self.messages.append(msg)
        out = self.responder(msg)
        self._emit(out)

    def _emit(self, out) -> None:
        if out is None:
            return
        if isinstance(out, (bytes, bytearray)):
            self.stdout.feed(bytes(out))
            return
        if isinstance(out, list):
            for item in out:
                self._emit(item)
            return
        if isinstance(out, dict):
            self.stdout.feed(ndjson_frame(out))
            return
        raise AssertionError(f"FakeProcess 不支持的响应类型：{type(out).__name__}")

    def simulate_eof(self, returncode: int = 9) -> None:
        self._returncode = returncode
        self.stdout.close()


class FakePopenFactory:
    def __init__(self, responder=None) -> None:
        self.responder = responder
        self.calls: list[tuple[list[str], dict]] = []
        self.processes: list[FakeProcess] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((list(cmd), dict(kwargs)))
        proc = FakeProcess(self.responder)
        self.processes.append(proc)
        return proc


def wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


# ---------------------------------------------------------------------------
# 1. 版本锁与静态合规审计
# ---------------------------------------------------------------------------


class VersionLockAndComplianceTests(unittest.TestCase):
    def test_real_repo_package_json_is_locked_to_exact_version(self):
        result = policy.verify_locked_mcp_package()
        self.assertEqual(result["package_name"], "@capcut/jianying-mcp")
        self.assertEqual(result["version"], "0.8.118")

    def _write_package(self, root: Path, content: dict) -> None:
        (root / "package.json").write_text(
            json.dumps(content, ensure_ascii=False), encoding="utf-8"
        )

    def test_missing_package_json_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(policy.PolicyViolationError):
                policy.verify_locked_mcp_package(tmp)

    def test_non_exact_versions_raise(self):
        for bad_version in ("^0.8.118", "~0.8.118", "0.9.0"):
            with self.subTest(version=bad_version):
                with tempfile.TemporaryDirectory() as tmp:
                    self._write_package(
                        Path(tmp),
                        {"dependencies": {"@capcut/jianying-mcp": bad_version}},
                    )
                    with self.assertRaises(policy.PolicyViolationError):
                        policy.verify_locked_mcp_package(tmp)

    def test_static_audit_stdlib_only_utf8_lf(self):
        py_files = sorted(MCP_ADAPTER_DIR.glob("*.py"))
        self.assertTrue(py_files, "scripts/mcp_adapter 下应存在 .py 文件")
        allowed_roots = (
            set(sys.stdlib_module_names)
            | {p.stem for p in py_files}
            | {"scripts"}
        )
        for py_file in py_files:
            with self.subTest(file=py_file.name):
                raw = py_file.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "禁止 UTF-8 BOM")
                self.assertNotIn(b"\r", raw, "禁止 CRLF / CR 换行，必须 LF")
                text = raw.decode("utf-8")
                tree = ast.parse(text, filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            self.assertIn(root, allowed_roots, f"禁止第三方导入：{alias.name}")
                    elif isinstance(node, ast.ImportFrom):
                        if node.level and node.level > 0:
                            continue
                        module = node.module or ""
                        root = module.split(".")[0]
                        self.assertIn(root, allowed_roots, f"禁止第三方导入：{module}")


# ---------------------------------------------------------------------------
# 2. 工具硬屏蔽与参数防呆守卫
# ---------------------------------------------------------------------------


class PolicyGuardTests(unittest.TestCase):
    def test_app_only_tools_blocked(self):
        for tool in (
            "video_card_action",
            "interaction_card_action",
            "video_card_player",
        ):
            with self.subTest(tool=tool):
                with self.assertRaises(policy.BlockedToolError) as ctx:
                    policy.assert_tool_allowed(tool)
                self.assertEqual(ctx.exception.category, "app_only")

    def test_non_editing_tools_blocked(self):
        for tool in (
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
        ):
            with self.subTest(tool=tool):
                with self.assertRaises(policy.BlockedToolError) as ctx:
                    policy.assert_tool_allowed(tool)
                self.assertEqual(ctx.exception.category, "non_editing")

    def test_install_jianying_blocked_as_non_editing(self):
        self.assertIn("install_jianying", policy.BLOCKED_NON_EDITING_TOOLS)
        self.assertIn("install_jianying", policy.BLOCKED_TOOLS)
        self.assertNotIn("install_jianying", policy.ALLOWED_TOOLS)
        self.assertNotIn("install_jianying", policy.CONFIRMATION_REQUIRED_TOOLS)
        with self.assertRaises(policy.BlockedToolError) as ctx:
            policy.assert_tool_allowed("install_jianying")
        self.assertEqual(ctx.exception.category, "non_editing")

    def test_unknown_tool_blocked(self):
        with self.assertRaises(policy.BlockedToolError) as ctx:
            policy.assert_tool_allowed("definitely_not_a_tool")
        self.assertEqual(ctx.exception.category, "unknown")

    def test_blocked_tool_custom_message_preserved(self):
        err = policy.BlockedToolError(
            "video_card_action", category="app_only", message="自定义禁用提示"
        )
        self.assertEqual(str(err), "自定义禁用提示")
        self.assertEqual(err.tool_name, "video_card_action")
        self.assertEqual(err.category, "app_only")

    def test_skill_version_forbidden_any_value(self):
        for value in ("1.0.0", "", None):
            with self.subTest(value=value):
                with self.assertRaises(policy.PolicyViolationError):
                    policy.sanitize_and_validate_arguments(
                        "submit_task", {"skillVersion": value}
                    )

    def test_kind_locked_to_editor(self):
        result = policy.sanitize_and_validate_arguments("open_project", {})
        self.assertEqual(result["kind"], "editor")
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments("open_project", {"kind": "hub"})

    def test_preserve_window_layout_injected_and_strict(self):
        for tool in (
            "open_project",
            "create_and_submit_task",
            "open_and_submit_task",
            "submit_task",
        ):
            with self.subTest(tool=tool):
                result = policy.sanitize_and_validate_arguments(tool, {})
                self.assertIs(result["preserveWindowLayout"], True)
                with self.assertRaises(policy.PolicyViolationError):
                    policy.sanitize_and_validate_arguments(
                        tool, {"preserveWindowLayout": False}
                    )
                for bad in ("true", 1, None, []):
                    with self.assertRaises(policy.PolicyViolationError):
                        policy.sanitize_and_validate_arguments(
                            tool, {"preserveWindowLayout": bad}
                        )

    def test_attachments_valid_ten_with_chinese_windows_paths(self):
        paths = [
            "D:/素材/中文视频.mp4",
            "C:\\Users\\测试用户\\Videos\\clip01.mp4",
        ] + [f"D:/素材/clip_{i:02d}.mp4" for i in range(2, 10)]
        self.assertEqual(len(paths), 10)
        result = policy.sanitize_and_validate_arguments(
            "submit_task", {"attachments": list(paths)}
        )
        self.assertEqual(len(result["attachments"]), 10)
        for entry in result["attachments"]:
            self.assertEqual(set(entry.keys()), {"path", "name"})
        self.assertEqual(result["attachments"][0]["path"], "D:/素材/中文视频.mp4")
        self.assertEqual(result["attachments"][0]["name"], "中文视频.mp4")
        self.assertEqual(result["attachments"][1]["name"], "clip01.mp4")

    def test_attachments_rejections(self):
        eleven = [f"D:/素材/clip_{i:02d}.mp4" for i in range(11)]
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments(
                "submit_task", {"attachments": eleven}
            )
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments(
                "submit_task", {"attachments": ["videos/relative.mp4"]}
            )
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments(
                "submit_task",
                {
                    "attachments": [
                        {"path": "D:/素材/a.mp4", "url": "https://example.com/a.mp4"}
                    ]
                },
            )
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments(
                "submit_task",
                {"attachments": [{"path": "D:/素材/a.mp4", "unexpected": 123}]},
            )

    def test_batch_buffer_seconds_bounds(self):
        for value in (2.0, 2.5, 3.0):
            with self.subTest(valid=value):
                self.assertEqual(policy.validate_batch_buffer_seconds(value), value)
        for bad in (1.99, 3.01, True, math.nan, math.inf):
            with self.subTest(invalid=bad):
                with self.assertRaises(policy.PolicyViolationError):
                    policy.validate_batch_buffer_seconds(bad)

    def test_user_request_length_guard(self):
        for bad in ("", "   "):
            with self.assertRaises(policy.PolicyViolationError):
                policy.sanitize_and_validate_arguments(
                    "submit_task", {"user_request": bad}
                )
        ok = policy.sanitize_and_validate_arguments(
            "submit_task", {"user_request": "剪" * 2999}
        )
        self.assertEqual(len(ok["user_request"]), 2999)
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments(
                "submit_task", {"user_request": "剪" * 3000}
            )

    def test_export_video_confirmed_false_rejected(self):
        with self.assertRaises(policy.PolicyViolationError):
            policy.sanitize_and_validate_arguments("export_video", {"confirmed": False})
        ok = policy.sanitize_and_validate_arguments("export_video", {"confirmed": True})
        self.assertIs(ok["confirmed"], True)

    def test_sanitize_does_not_mutate_input_dict(self):
        original = {
            "attachments": ["D:/素材/中文.mp4"],
            "user_request": "测试请求",
            "nested": {"items": [1, 2]},
        }
        snapshot = copy.deepcopy(original)
        result = policy.sanitize_and_validate_arguments("submit_task", original)
        self.assertEqual(original, snapshot)
        self.assertIsNot(result, original)
        self.assertIsInstance(result["attachments"][0], dict)
        self.assertEqual(result["kind"], "editor")
        self.assertIs(result["preserveWindowLayout"], True)


# ---------------------------------------------------------------------------
# 3. 中文导演单 2 条强约束与大白话确认词
# ---------------------------------------------------------------------------


class DirectorPromptTests(unittest.TestCase):
    def test_build_prompt_injects_all_three_clauses(self):
        prompt = policy.build_director_prompt("请把这段旅行素材剪成 30 秒短片")
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        self.assertEqual(len(policy.DIRECTOR_IRONCLAD_CLAUSES), 3)
        self.assertEqual(
            {clause["key"] for clause in policy.DIRECTOR_IRONCLAD_CLAUSES},
            {
                "no_auto_transition",
                "no_multi_round_self_check",
                "no_retry_on_error",
            },
        )
        for clause in policy.DIRECTOR_IRONCLAD_CLAUSES:
            self.assertIn(clause["clause_text"], prompt)
            for keyword in clause["required_keywords"]:
                self.assertIn(keyword, prompt)

    def test_third_engineering_clause_forbids_retry_on_error(self):
        clauses = {
            clause["key"]: clause for clause in policy.DIRECTOR_IRONCLAD_CLAUSES
        }
        self.assertIn("no_retry_on_error", clauses)
        clause = clauses["no_retry_on_error"]
        self.assertIn(
            "任一工具或片段执行报错时，立即中止该项并原样回报失败原因，"
            "严禁在同一任务内反复重试",
            clause["clause_text"],
        )
        for keyword in ("报错", "立即中止", "原样回报", "反复重试"):
            self.assertIn(keyword, clause["required_keywords"])
        prompt = policy.build_director_prompt("请给这段素材调光")
        self.assertIn(clause["clause_text"], prompt)
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        stripped = prompt.replace(clause["clause_text"], "")
        missing = policy.validate_director_prompt(stripped)
        self.assertTrue(any("no_retry_on_error" in item for item in missing))

    def test_aesthetic_clauses_no_longer_required(self):
        prompt = policy.build_director_prompt("请把这段旅行素材剪成 30 秒短片")
        self.assertNotIn("top_safe_zone_title", prompt)
        self.assertNotIn("clip_adjust_no_filter_layer", prompt)
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        # 即使显式省略顶部安全区与滤镜层条款，也不再被判定缺少强约束
        only_ironclad = "\n".join(
            clause["clause_text"] for clause in policy.DIRECTOR_IRONCLAD_CLAUSES
        )
        self.assertEqual(policy.validate_director_prompt(only_ironclad), [])

    def test_omitting_either_engineering_red_line_still_rejected(self):
        prompt = policy.build_director_prompt("请把这段旅行素材剪成 30 秒短片")
        for clause in policy.DIRECTOR_IRONCLAD_CLAUSES:
            with self.subTest(clause=clause["key"]):
                stripped = prompt.replace(clause["clause_text"], "")
                missing = policy.validate_director_prompt(stripped)
                self.assertTrue(missing)
                self.assertTrue(any(clause["key"] in item for item in missing))

    def test_removing_each_clause_keyword_reports_exact_missing_clause(self):
        prompt = policy.build_director_prompt("请把这段旅行素材剪成 30 秒短片")
        for clause in policy.DIRECTOR_IRONCLAD_CLAUSES:
            with self.subTest(clause=clause["key"]):
                keyword = clause["required_keywords"][0]
                broken = prompt.replace(keyword, "")
                missing = policy.validate_director_prompt(broken)
                self.assertEqual(len(missing), 1)
                self.assertIn(clause["key"], missing[0])
                self.assertIn(clause["title"], missing[0])

    def test_prompt_over_2999_chars_rejected(self):
        with self.assertRaises(policy.PolicyViolationError):
            policy.build_director_prompt("剪" * 2999)

    def test_confirmation_prompt_plain_language_and_no_duplicate_words(self):
        credit_text = policy.build_confirmation_prompt(
            "将这段旅行素材剪成 30 秒短片",
            tool_name="submit_task",
            project_id="draft-123",
            project_name="旅行短片",
            estimated_credits="约 30 积分",
            details={"批次": "第 1 批"},
        )
        self.assertIn("将这段旅行素材剪成 30 秒短片", credit_text)
        self.assertIn("旅行短片", credit_text)
        self.assertIn("draft-123", credit_text)
        self.assertIn("积分", credit_text)
        self.assertIn("注意事项", credit_text)
        self.assertIn("约 30 积分", credit_text)
        self.assertIn("消耗剪映积分", credit_text)
        self.assertNotIn("约约", credit_text)
        self.assertNotIn("约 约", credit_text)
        self.assertNotIn("积分积分", credit_text)
        self.assertNotIn("积分 积分", credit_text)

        export_text = policy.build_confirmation_prompt(
            "把剪好的视频导出到本地文件夹",
            tool_name="export_video",
            project_id="draft-123",
            project_name="旅行短片",
        )
        self.assertIn("把剪好的视频导出到本地文件夹", export_text)
        self.assertIn("旅行短片", export_text)
        self.assertIn("draft-123", export_text)
        self.assertIn("0 积分", export_text)
        self.assertIn("注意事项", export_text)
        self.assertNotIn("积分积分", export_text)
        self.assertNotIn("约 约", export_text)

        numeric_text = policy.build_confirmation_prompt(
            "提交 AI 剪辑任务",
            tool_name="submit_task",
            project_name="旅行短片",
            estimated_credits=42,
        )
        self.assertIn("约 42 积分", numeric_text)
        self.assertNotIn("约 约", numeric_text)
        self.assertNotIn("积分积分", numeric_text)


# ---------------------------------------------------------------------------
# 4a. 单连接 STDIO 保活与纯内存 Mock 传输层
# ---------------------------------------------------------------------------


class StdioTransportTests(unittest.TestCase):
    def _make_transport(self, factory, request_timeout=2.0):
        return transport.StdioMcpTransport(
            node_executable="fake-node",
            verify_package=False,
            request_timeout=request_timeout,
            popen_factory=factory,
        )

    def test_handshake_and_no_shell_or_npx(self):
        factory = FakePopenFactory()
        tr = self._make_transport(factory)
        try:
            info = tr.connect()
            self.assertTrue(tr.is_connected)
            self.assertEqual(tr.connect_count, 1)
            self.assertEqual(info["version"], "0.8.118")
            cmd, kwargs = factory.calls[0]
            self.assertIs(kwargs.get("shell"), False)
            self.assertTrue(all("npx" not in str(part).lower() for part in cmd))
            self.assertTrue(cmd[1].endswith("jianying-mcp.cjs"))
            proc = factory.processes[0]
            methods = [m.get("method") for m in proc.messages]
            self.assertIn("initialize", methods)
            self.assertIn("notifications/initialized", methods)
            init_msg = next(
                m for m in proc.messages if m.get("method") == "initialize"
            )
            self.assertEqual(
                init_msg["params"]["protocolVersion"], "2025-11-25"
            )
        finally:
            tr.close()

    def test_repeated_connect_reuses_single_connection(self):
        factory = FakePopenFactory()
        tr = self._make_transport(factory)
        try:
            tr.connect()
            cid = tr.connection_id
            tr.connect()
            tr.ensure_connected()
            tr.connect()
            self.assertEqual(tr.connect_count, 1)
            self.assertEqual(tr.connection_id, cid)
            self.assertEqual(len(factory.calls), 1)
            self.assertEqual(len(factory.processes), 1)
        finally:
            tr.close()

    def test_wrong_server_version_cleans_up_and_raises(self):
        factory = FakePopenFactory(responder=make_responder(version="0.9.0"))
        tr = self._make_transport(factory)
        with self.assertRaises(policy.PolicyViolationError):
            tr.connect()
        proc = factory.processes[0]
        self.assertFalse(tr.is_connected)
        self.assertIsNone(tr.connection_id)
        self.assertEqual(tr.connect_count, 0)
        self.assertTrue(proc.stdin.closed)
        self.assertGreaterEqual(proc.wait_calls, 1)
        self.assertEqual(len(factory.calls), 1)

    def test_ndjson_and_content_length_frames_skip_notifications(self):
        def responder(msg):
            method = msg.get("method")
            if method == "initialize":
                resp = rpc_response(
                    msg,
                    {
                        "protocolVersion": transport.MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "serverInfo": {"name": "fake", "version": "0.8.118"},
                    },
                )
                notification = {
                    "jsonrpc": "2.0",
                    "method": "notifications/message",
                    "params": {"level": "info", "data": "starting"},
                }
                return [ndjson_frame(notification), content_length_frame(resp)]
            if method == "notifications/initialized":
                return None
            if method == "tools/call":
                payload = {"ok": True, "via": "framing"}
                resp = rpc_response(
                    msg,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False),
                            }
                        ]
                    },
                )
                extra_notification = {
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progress": 1},
                }
                return [ndjson_frame(extra_notification), ndjson_frame(resp)]
            return None

        factory = FakePopenFactory(responder=responder)
        tr = self._make_transport(factory)
        try:
            tr.connect()
            result = tr.call_tool(
                "submit_task",
                {"user_request": "剪辑一个短片"},
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["via"], "framing")
            proc = factory.processes[0]
            call_msg = next(
                m for m in proc.messages if m.get("method") == "tools/call"
            )
            sent_args = call_msg["params"]["arguments"]
            self.assertEqual(sent_args["kind"], "editor")
            self.assertIs(sent_args["preserveWindowLayout"], True)
        finally:
            tr.close()

    def test_eof_marks_broken_without_silent_restart(self):
        factory = FakePopenFactory()
        tr = self._make_transport(factory)
        try:
            tr.connect()
            proc = factory.processes[0]
            proc.stderr.feed("fake node fatal crash detail\n")
            self.assertTrue(
                wait_until(lambda: "fake node fatal crash detail" in tr._stderr_tail_text())
            )
            proc.simulate_eof(returncode=9)
            self.assertTrue(wait_until(lambda: not tr.is_connected))
            with self.assertRaises(transport.TransportError) as ctx:
                tr.call_tool("get_jianying_state", {})
            message = str(ctx.exception)
            self.assertIn("cardId", message)
            self.assertIn("stale_interaction", message)
            self.assertIn("fake node fatal crash detail", message)
            self.assertEqual(len(factory.calls), 1)
            self.assertFalse(tr.is_connected)
        finally:
            tr.close()

    def test_request_timeout_raises_transport_error(self):
        responder = make_responder(on_tool_call=lambda msg: None)
        factory = FakePopenFactory(responder=responder)
        tr = self._make_transport(factory, request_timeout=2.0)
        try:
            tr.connect()
            with self.assertRaises(transport.TransportError) as ctx:
                tr.call_tool("get_jianying_state", {}, timeout=0.05)
            self.assertIn("超时", str(ctx.exception))
        finally:
            tr.close()

    def test_transport_blocks_blocked_tools_and_skill_version(self):
        factory = FakePopenFactory()
        tr = self._make_transport(factory)
        try:
            tr.connect()
            proc = factory.processes[0]
            before = len(proc.messages)
            with self.assertRaises(policy.BlockedToolError) as ctx:
                tr.call_tool("video_card_action", {})
            self.assertEqual(ctx.exception.category, "app_only")
            with self.assertRaises(policy.PolicyViolationError):
                tr.call_tool("submit_task", {"skillVersion": "1.0.0"})
            self.assertEqual(tr.call_count, 0)
            self.assertEqual(len(proc.messages), before)
        finally:
            tr.close()

    def test_close_is_idempotent(self):
        factory = FakePopenFactory()
        tr = self._make_transport(factory)
        tr.connect()
        tr.close()
        tr.close()
        self.assertFalse(tr.is_connected)
        self.assertIsNone(tr.connection_id)
        self.assertEqual(len(factory.calls), 1)


class InMemoryMockTransportTests(unittest.TestCase):
    def test_unconnected_call_raises(self):
        tr = transport.InMemoryMockTransport()
        self.assertFalse(tr.is_connected)
        self.assertIsNone(tr.connection_id)
        with self.assertRaises(transport.TransportError):
            tr.call_tool("get_jianying_state", {})

    def test_connect_and_reuse_connection_with_history(self):
        tr = transport.InMemoryMockTransport()
        tr.register_tool("get_jianying_state", {"state": "ready"})
        tr.register_tool("list_projects", lambda args: {"projects": [], "args": args})
        info1 = tr.connect()
        cid = tr.connection_id
        info2 = tr.connect()
        self.assertEqual(info1["version"], "0.8.118")
        self.assertEqual(info2["version"], "0.8.118")
        self.assertEqual(tr.connect_count, 1)
        r1 = tr.call_tool("get_jianying_state", {})
        r2 = tr.call_tool("list_projects", {})
        self.assertEqual(r1["state"], "ready")
        self.assertEqual(r2["projects"], [])
        self.assertEqual(r2["args"]["kind"], "editor")
        self.assertEqual(tr.connection_id, cid)
        self.assertEqual(tr.call_count, 2)
        self.assertEqual(len(tr.call_history), 2)
        self.assertEqual(tr.call_history[0]["tool_name"], "get_jianying_state")
        self.assertEqual(tr.call_history[1]["tool_name"], "list_projects")
        for record in tr.call_history:
            self.assertEqual(record["connection_id"], cid)
            self.assertIn("arguments", record)
        self.assertTrue(tr.is_connected)

    def test_enqueue_tool_responses_order_dict_callable_exception(self):
        tr = transport.InMemoryMockTransport()
        tr.connect()
        tr.enqueue_tool_responses(
            "list_projects",
            [
                {"step": "dict"},
                lambda args: {"step": "callable", "args": args},
                RuntimeError("queue boom"),
                ValueError,
            ],
        )
        r1 = tr.call_tool("list_projects", {})
        self.assertEqual(r1, {"step": "dict"})
        r2 = tr.call_tool("list_projects", {})
        self.assertEqual(r2["step"], "callable")
        self.assertEqual(r2["args"]["kind"], "editor")
        with self.assertRaises(RuntimeError) as ctx:
            tr.call_tool("list_projects", {})
        self.assertIn("queue boom", str(ctx.exception))
        with self.assertRaises(ValueError):
            tr.call_tool("list_projects", {})
        self.assertEqual(tr.call_count, 4)

    def test_simulate_disconnect_stops_calls(self):
        tr = transport.InMemoryMockTransport()
        tr.register_tool("get_jianying_state", {"state": "ready"})
        tr.connect()
        self.assertTrue(tr.is_connected)
        tr.simulate_disconnect()
        self.assertFalse(tr.is_connected)
        self.assertIsNone(tr.connection_id)
        with self.assertRaises(transport.TransportError):
            tr.call_tool("get_jianying_state", {})

    def test_mock_transport_blocks_tools_and_invalid_arguments(self):
        tr = transport.InMemoryMockTransport()
        tr.register_tool("video_card_action", {"should": "never"})
        tr.register_tool("submit_task", {"should": "never"})
        tr.connect()
        with self.assertRaises(policy.BlockedToolError) as ctx:
            tr.call_tool("video_card_action", {})
        self.assertEqual(ctx.exception.category, "app_only")
        with self.assertRaises(policy.PolicyViolationError):
            tr.call_tool("submit_task", {"skillVersion": "1.0.0"})
        with self.assertRaises(policy.PolicyViolationError):
            tr.call_tool("submit_task", {"kind": "hub"})
        with self.assertRaises(policy.PolicyViolationError):
            tr.call_tool("submit_task", {"attachments": ["relative/file.mp4"]})
        self.assertEqual(tr.call_count, 0)
        self.assertEqual(tr.call_history, [])


if __name__ == "__main__":
    unittest.main()
