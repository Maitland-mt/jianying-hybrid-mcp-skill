# -*- coding: utf-8 -*-
"""剪映 MCP 适配器核心客户端与特种兵工作流的纯标准库 Mock 单元测试。

全程不启动真实 node 进程、不连接剪映真机、不消耗任何剪映积分。
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.mcp_adapter import policy
from scripts.mcp_adapter.client import (
    DEFAULT_TASK_ESTIMATED_CREDITS,
    ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS,
    ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS,
    BoundSessionState,
    ConfirmationDecision,
    ConfirmationRequest,
    ConfirmationRequiredError,
    JianyingMcpClient,
    PolicyViolationError,
    ProjectSwitchRequiredError,
    TaskFailedError,
    TransportError,
)
from scripts.mcp_adapter.transport import (
    InMemoryMockTransport,
    StdioMcpTransport,
)
from scripts.mcp_adapter.workflows import (
    ALLOWED_IN_PLACE_EDIT_OPS,
    BrollClipSpec,
    DEFAULT_TITLE_TOP_PCT,
    HANDOFF_MAP_SCHEMA_VERSION,
    ROUTE_1_MAX_BROLL,
    ROUTE_1_NAME,
    ROUTE_3_NAME,
    ROUTE_3_PASTE_GUIDE,
    STABILIZE_DISABLED_MESSAGE,
    TITLE_TOP_MAX_PCT,
    TITLE_TOP_MIN_PCT,
    RouteDecision,
    VISUAL_VERIFY_REMINDER,
    _coerce_aligner_start,
    _parse_aligner_result,
    choose_broll_route,
    compile_broll_route_1_prompt,
    compile_in_place_edit_prompt,
    execute_broll_append,
    execute_broll_route_1,
    execute_broll_route_3,
    load_handoff_map,
    normalize_broll_items,
    resolve_handoff_segment,
    run_clip_color_adjust,
    run_clip_stabilization,
    run_in_place_edit,
    run_zero_credit_export,
)
from scripts.plain_draft.engine import build_and_write_draft


DIRECTOR_CLAUSES = (
    "禁止自动添加段间转场",
    "禁止多轮抽帧复核与反复自检",
)


def director_prompt(core: str) -> str:
    """用 policy.build_director_prompt 构造带全部 2 条导演强约束的合规提示词。"""
    return policy.build_director_prompt(core)


class FakeTransport:
    """纯内存 MCP 传输层替身：可注入应答函数并记录连接与调用时序。"""

    def __init__(self, responder=None):
        self._responder = responder or (lambda tool, args, index: {})
        self._connected = False
        self._server_info = {"server": "fake-jianying-mcp", "version": "test"}
        self._connection_id = None
        self.connect_count = 0
        self.call_count = 0
        self.calls = []
        self.active_calls = 0
        self.max_active_calls = 0
        self._lock = threading.Lock()

    @property
    def is_connected(self):
        return self._connected

    @property
    def server_info(self):
        return self._server_info

    @property
    def connection_id(self):
        return self._connection_id

    def ensure_connected(self):
        with self._lock:
            if not self._connected:
                self.connect_count += 1
                self._connected = True
                self._connection_id = f"conn-{self.connect_count}"
            return dict(self._server_info)

    def close(self):
        self._connected = False

    def call_tool(self, tool_name, arguments=None, timeout=None):
        args = copy.deepcopy(arguments) if isinstance(arguments, dict) else {}
        with self._lock:
            if not self._connected:
                raise AssertionError("call_tool 在未建立连接时被调用")
            self.call_count += 1
            index = self.call_count
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            record = {
                "tool": tool_name,
                "args": copy.deepcopy(args),
                "connection_id": self._connection_id,
                "index": index,
                "started_at": time.monotonic(),
                "finished_at": None,
            }
            self.calls.append(record)
        try:
            result = self._responder(tool_name, copy.deepcopy(args), index)
        finally:
            with self._lock:
                record["finished_at"] = time.monotonic()
                self.active_calls -= 1
        return copy.deepcopy(result)


class FakeClock:
    """虚拟时钟：sleep 立即推进虚拟时间并记录每次等待秒数。"""

    def __init__(self, start=100.0):
        self.now = float(start)
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(float(seconds))
        self.now += float(seconds)

    def advance(self, seconds):
        self.now += float(seconds)


def tools_called(transport):
    return [call["tool"] for call in transport.calls]


def calls_for(transport, tool_name):
    return [call for call in transport.calls if call["tool"] == tool_name]


def make_switch_response(
    *,
    from_project_id="proj-old",
    to_project_id="proj-new",
    switch_token="tok-xyz",
    resume_action="resume_original_action",
):
    return {
        "status": "project_switch_required",
        "error": {
            "code": "project_switch_required",
            "switchFromProjectId": from_project_id,
            "toProjectId": to_project_id,
            "switchToken": switch_token,
            "resumeAction": resume_action,
        },
    }


class AdapterTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="capcut_mcp_test_")
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make_client(self, transport=None, handler=None, **kwargs):
        if transport is None:
            transport = FakeTransport()
        kwargs.setdefault("poll_interval_seconds", 0)
        if handler is not None:
            kwargs["confirmation_handler"] = handler
        return JianyingMcpClient(transport, **kwargs)

    def make_approved_client(self, transport, requests=None, **kwargs):
        def handler(request):
            if requests is not None:
                requests.append(request)
            return True

        return self.make_client(transport, handler=handler, **kwargs)

    def make_media_files(self, count, prefix="broll"):
        paths = []
        for index in range(1, count + 1):
            path = self.tmp_path / f"{prefix}_{index:02d}.mp4"
            path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            paths.append(str(path))
        return paths

    @staticmethod
    def fake_media_prober(path):
        return {
            "width": 1920,
            "height": 1080,
            "duration_us": 10_000_000,
            "fps": 30.0,
            "has_audio": False,
        }


class TestConfirmationGate(AdapterTestBase):
    def test_readonly_tools_bypass_confirmation_and_reuse_single_connection(self):
        responses = {
            "get_jianying_installation": {"installed": True, "version": "11.9.1"},
            "get_jianying_state": {"kind": "editor", "projectId": "p1"},
            "list_projects": {"projects": [{"projectId": "p1"}]},
            "get_agent_sessions": {
                "projectId": "p1",
                "agentSessionId": "sess-1",
                "contextVersion": 5,
                "canSubmit": True,
            },
        }
        transport = FakeTransport(lambda tool, args, index: responses[tool])
        client = self.make_client(transport, handler=None)

        self.assertTrue(client.get_installation()["installed"])
        self.assertEqual(client.get_state()["kind"], "editor")
        self.assertEqual(
            client.list_projects(query="口播", page_size=10)["projects"][0]["projectId"],
            "p1",
        )
        state = client.sync_bound_session("p1")
        self.assertIsInstance(state, BoundSessionState)
        self.assertEqual(state.agent_session_id, "sess-1")
        self.assertEqual(state.context_version, 5)
        self.assertTrue(state.can_submit)

        self.assertEqual(transport.connect_count, 1)
        self.assertEqual(transport.connection_id, "conn-1")
        self.assertEqual(transport.call_count, 4)
        self.assertEqual([c["connection_id"] for c in transport.calls], ["conn-1"] * 4)
        self.assertEqual(
            tools_called(transport),
            [
                "get_jianying_installation",
                "get_jianying_state",
                "list_projects",
                "get_agent_sessions",
            ],
        )
        self.assertEqual(transport.calls[1]["args"].get("kind"), "editor")
        list_args = transport.calls[2]["args"]
        self.assertEqual(list_args["kind"], "editor")
        self.assertEqual(list_args["pageSize"], 10)
        self.assertEqual(list_args["query"], "口播")
        sync_args = transport.calls[3]["args"]
        self.assertEqual(sync_args["kind"], "editor")
        self.assertEqual(sync_args["projectId"], "p1")
        self.assertEqual(sync_args["hostConversationId"], client.host_conversation_id)
        self.assertTrue(sync_args["resumeBoundSession"])

    def test_all_confirmation_write_operations_are_blocked_before_transport(self):
        handlers = (
            ("none", None),
            ("bool_false", lambda request: False),
            (
                "decision_false",
                lambda request: ConfirmationDecision(approved=False, reason="用户拒绝"),
            ),
        )
        operations = (
            (
                "create_and_submit_task",
                lambda c: c.create_and_submit_task(director_prompt("写操作"), poll=False),
            ),
            (
                "open_and_submit_task",
                lambda c: c.open_and_submit_task(
                    "p1", director_prompt("写操作"), poll=False
                ),
            ),
            (
                "submit_task",
                lambda c: c.submit_task(
                    director_prompt("写操作"),
                    project_id="p1",
                    agent_session_id="s1",
                    context_version=1,
                    auto_sync=False,
                    poll=False,
                ),
            ),
            (
                "export_video",
                lambda c: c.export_video(
                    "p1", title="成片", directory=str(self.tmp_path)
                ),
            ),
            ("open_project", lambda c: c.open_project("p1")),
            ("cancel_task", lambda c: c.cancel_task("task-1")),
            (
                "respond_interaction",
                lambda c: c.respond_interaction("confirm", task_id="task-1"),
            ),
            (
                "switch_agent_session",
                lambda c: c.switch_agent_session("p1", "sess-new", "sess-old"),
            ),
        )

        for handler_label, handler in handlers:
            for op_name, operation in operations:
                with self.subTest(handler=handler_label, operation=op_name):
                    transport = FakeTransport()
                    client = self.make_client(transport, handler=handler)
                    with self.assertRaises(ConfirmationRequiredError) as ctx:
                        operation(client)
                    self.assertEqual(ctx.exception.tool_name, op_name)
                    self.assertEqual(transport.call_count, 0)
                    self.assertEqual(transport.calls, [])
                    self.assertIsNone(client._last_batch_finished_at)

    def test_confirmation_callback_metadata_and_approved_execution(self):
        requests = []

        def handler(request):
            requests.append(request)
            self.assertIsInstance(request, ConfirmationRequest)
            return ConfirmationDecision(approved=True, reason="允许执行")

        transport = FakeTransport(
            lambda tool, args, index: (
                {"taskId": "task-ok", "status": "completed"}
                if tool == "create_and_submit_task"
                else {}
            )
        )
        client = self.make_client(transport, handler=handler)
        result = client.create_and_submit_task(
            director_prompt("请剪辑开场口播"),
            name="测试草稿",
            poll=False,
            request_id="req-confirm-1",
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(request.action, "创建新草稿并提交剪映 AI 剪辑任务（会消耗积分）")
        self.assertEqual(request.tool_name, "create_and_submit_task")
        self.assertEqual(request.estimated_credits, DEFAULT_TASK_ESTIMATED_CREDITS)
        self.assertIsInstance(request.summary, str)
        self.assertIn("确认", request.summary)
        self.assertIn("创建新草稿", request.summary)
        self.assertIn("积分", request.summary)
        self.assertEqual(request.payload["requestId"], "req-confirm-1")
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(transport.calls[0]["tool"], "create_and_submit_task")
        self.assertEqual(transport.calls[0]["args"]["requestId"], "req-confirm-1")

        export_requests = []

        def export_handler(request):
            export_requests.append(request)
            return True

        export_transport = FakeTransport(
            lambda tool, args, index: {"outputPath": str(self.tmp_path / "out.mp4")}
        )
        export_client = self.make_client(export_transport, handler=export_handler)
        export_result = export_client.export_video(
            "p1", title="成片", directory=str(self.tmp_path)
        )
        self.assertEqual(export_result["outputPath"], str(self.tmp_path / "out.mp4"))
        self.assertEqual(len(export_requests), 1)
        export_req = export_requests[0]
        self.assertEqual(export_req.tool_name, "export_video")
        self.assertEqual(
            export_req.estimated_credits, ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS
        )
        self.assertIn("0 积分", export_req.summary)
        self.assertIs(export_transport.calls[0]["args"]["confirmed"], True)


class TestProjectSwitchGate(AdapterTestBase):
    def _switch_responder(self, target_tool, success_response):
        counts = {}

        def responder(tool, args, index):
            counts[tool] = counts.get(tool, 0) + 1
            if tool == target_tool:
                if counts[tool] == 1:
                    return make_switch_response()
                return copy.deepcopy(success_response)
            if tool == "open_project":
                return {"ok": True, "projectId": args.get("projectId")}
            return {}

        return responder

    def _assert_open_project_switch_args(self, transport):
        open_calls = calls_for(transport, "open_project")
        self.assertEqual(len(open_calls), 1)
        args = open_calls[0]["args"]
        self.assertEqual(args["kind"], "editor")
        self.assertEqual(args["projectId"], "proj-new")
        self.assertTrue(args["confirmed"])
        self.assertTrue(args["preserveWindowLayout"])
        self.assertEqual(args["switchFromProjectId"], "proj-old")
        self.assertEqual(args["switchToken"], "tok-xyz")

    def test_project_switch_declined_or_missing_handler_raises_and_never_opens(self):
        operations = (
            (
                "open_and_submit_task",
                "open_and_submit_task",
                lambda c: c.open_and_submit_task(
                    "proj-new",
                    director_prompt("测试切换"),
                    poll=False,
                    request_id="req-open-decline",
                ),
                {"taskId": "t-ok", "status": "completed"},
            ),
            (
                "export_video",
                "export_video",
                lambda c: c.export_video(
                    "proj-new",
                    title="成片",
                    directory=str(self.tmp_path),
                    request_id="req-export-decline",
                ),
                {"outputPath": str(self.tmp_path / "out.mp4")},
            ),
            (
                "sync_bound_session",
                "get_agent_sessions",
                lambda c: c.sync_bound_session("proj-new"),
                {
                    "projectId": "proj-new",
                    "agentSessionId": "sess-after",
                    "contextVersion": 9,
                    "canSubmit": True,
                },
            ),
        )

        for op_name, target_tool, operation, success in operations:
            with self.subTest(operation=op_name):
                transport = FakeTransport(self._switch_responder(target_tool, success))
                requests = []

                def handler(request, requests=requests):
                    requests.append(request)
                    return not request.is_project_switch

                client = self.make_client(transport, handler=handler)
                with self.assertRaises(ProjectSwitchRequiredError) as ctx:
                    operation(client)
                exc = ctx.exception
                self.assertEqual(exc.from_project_id, "proj-old")
                self.assertEqual(exc.to_project_id, "proj-new")
                self.assertEqual(exc.resume_action, "resume_original_action")
                self.assertEqual(calls_for(transport, "open_project"), [])
                self.assertNotIn("open_project", tools_called(transport))
                switch_requests = [r for r in requests if r.is_project_switch]
                self.assertEqual(len(switch_requests), 1)
                self.assertEqual(switch_requests[0].tool_name, "open_project")
                self.assertEqual(
                    switch_requests[0].estimated_credits,
                    ZERO_CREDIT_PROJECT_SWITCH_ESTIMATED_CREDITS,
                )
                self.assertIn("切换", switch_requests[0].summary)

        # 无 handler 时，只读同步接口收到切换信号也必须拒绝且不调 open_project。
        transport = FakeTransport(
            self._switch_responder(
                "get_agent_sessions",
                {
                    "projectId": "proj-new",
                    "agentSessionId": "sess-after",
                    "contextVersion": 9,
                    "canSubmit": True,
                },
            )
        )
        client = self.make_client(transport, handler=None)
        with self.assertRaises(ProjectSwitchRequiredError) as ctx:
            client.sync_bound_session("proj-new")
        self.assertEqual(ctx.exception.from_project_id, "proj-old")
        self.assertEqual(ctx.exception.to_project_id, "proj-new")
        self.assertEqual(ctx.exception.resume_action, "resume_original_action")
        self.assertEqual(calls_for(transport, "open_project"), [])
        self.assertEqual(transport.call_count, 1)

    def test_project_switch_approved_opens_project_then_retries_same_request_id(self):
        # open_and_submit_task：确认切换后 open_project，再复用原 requestId 重试。
        transport = FakeTransport(
            self._switch_responder(
                "open_and_submit_task", {"taskId": "t-switch-ok", "status": "completed"}
            )
        )
        requests = []
        client = self.make_approved_client(transport, requests=requests)
        result = client.open_and_submit_task(
            "proj-new",
            director_prompt("请追加开场镜头"),
            poll=False,
            request_id="req-open-switch",
        )
        self.assertEqual(
            tools_called(transport),
            ["open_and_submit_task", "open_project", "open_and_submit_task"],
        )
        self._assert_open_project_switch_args(transport)
        submit_calls = calls_for(transport, "open_and_submit_task")
        self.assertEqual(
            [call["args"]["requestId"] for call in submit_calls],
            ["req-open-switch", "req-open-switch"],
        )
        self.assertEqual(
            submit_calls[0]["args"]["user_request"],
            submit_calls[1]["args"]["user_request"],
        )
        self.assertEqual(result["taskId"], "t-switch-ok")
        self.assertTrue(result["succeeded"])
        switch_requests = [r for r in requests if r.is_project_switch]
        self.assertEqual(len(switch_requests), 1)
        self.assertEqual(switch_requests[0].tool_name, "open_project")
        self.assertEqual(
            switch_requests[0].switch_info["from_project_id"], "proj-old"
        )
        self.assertEqual(switch_requests[0].switch_info["to_project_id"], "proj-new")
        self.assertEqual(switch_requests[0].switch_info["switch_token"], "tok-xyz")

        # export_video：同样先切草稿再用相同 requestId 重试导出。
        export_target = str(self.tmp_path / "after_switch.mp4")
        export_transport = FakeTransport(
            self._switch_responder("export_video", {"outputPath": export_target})
        )
        export_requests = []
        export_client = self.make_approved_client(
            export_transport, requests=export_requests
        )
        export_result = export_client.export_video(
            "proj-new",
            title="成片",
            directory=str(self.tmp_path),
            request_id="req-export-switch",
        )
        self.assertEqual(
            tools_called(export_transport),
            ["export_video", "open_project", "export_video"],
        )
        self._assert_open_project_switch_args(export_transport)
        export_calls = calls_for(export_transport, "export_video")
        self.assertEqual(
            [call["args"]["requestId"] for call in export_calls],
            ["req-export-switch", "req-export-switch"],
        )
        self.assertEqual(export_result["outputPath"], export_target)
        self.assertEqual(len([r for r in export_requests if r.is_project_switch]), 1)

        # sync_bound_session：切换后复用原参数重试会话同步。
        sync_transport = FakeTransport(
            self._switch_responder(
                "get_agent_sessions",
                {
                    "projectId": "proj-new",
                    "agentSessionId": "sess-after",
                    "contextVersion": 9,
                    "canSubmit": True,
                },
            )
        )
        sync_requests = []
        sync_client = self.make_approved_client(
            sync_transport, requests=sync_requests
        )
        state = sync_client.sync_bound_session("proj-new")
        self.assertEqual(
            tools_called(sync_transport),
            ["get_agent_sessions", "open_project", "get_agent_sessions"],
        )
        self._assert_open_project_switch_args(sync_transport)
        sync_calls = calls_for(sync_transport, "get_agent_sessions")
        self.assertEqual(
            [call["args"]["projectId"] for call in sync_calls],
            ["proj-new", "proj-new"],
        )
        self.assertEqual(
            [call["args"]["hostConversationId"] for call in sync_calls],
            [sync_client.host_conversation_id, sync_client.host_conversation_id],
        )
        self.assertEqual(state.agent_session_id, "sess-after")
        self.assertEqual(state.context_version, 9)
        self.assertEqual(len(sync_requests), 1)
        self.assertTrue(sync_requests[0].is_project_switch)


class TestSerialQueueAndBatchBuffer(AdapterTestBase):
    def _completed_responder(self, tool, args, index):
        return {
            "taskId": "task-" + str(args.get("requestId", index)),
            "status": "completed",
        }

    def test_batch_buffer_exact_waits_and_execution_log(self):
        clock = FakeClock(100.0)
        transport = FakeTransport(self._completed_responder)
        client = JianyingMcpClient(
            transport,
            confirmation_handler=lambda request: True,
            batch_buffer_seconds=2.5,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
            poll_interval_seconds=0,
        )

        for index in (1, 2, 3):
            result = client.open_and_submit_task(
                "p1",
                director_prompt(f"第 {index} 批写任务"),
                poll=False,
                request_id=f"req-batch-{index}",
            )
            self.assertEqual(result["status"], "completed")

        self.assertEqual(len(clock.sleeps), 2)
        self.assertAlmostEqual(clock.sleeps[0], 2.5, places=6)
        self.assertAlmostEqual(clock.sleeps[1], 2.5, places=6)

        log = client.batch_execution_log
        self.assertEqual(len(log), 3)
        self.assertEqual(
            [entry["request_id"] for entry in log],
            ["req-batch-1", "req-batch-2", "req-batch-3"],
        )
        self.assertEqual(
            [entry["tool_name"] for entry in log],
            ["open_and_submit_task"] * 3,
        )
        self.assertAlmostEqual(log[0]["waited_seconds"], 0.0, places=6)
        self.assertAlmostEqual(log[1]["waited_seconds"], 2.5, places=6)
        self.assertAlmostEqual(log[2]["waited_seconds"], 2.5, places=6)
        self.assertAlmostEqual(log[1]["started_at"], log[0]["finished_at"], places=6)
        self.assertAlmostEqual(log[2]["started_at"], log[1]["finished_at"], places=6)
        required_keys = (
            "tool_name",
            "action",
            "request_id",
            "task_id",
            "project_id",
            "switched_project",
            "waited_seconds",
            "buffer_waited_seconds",
            "batch_buffer_seconds",
            "started_at",
            "finished_at",
            "status",
            "succeeded",
            "poll_rounds",
            "error",
        )
        for entry in log:
            for key in required_keys:
                self.assertIn(key, entry)
            self.assertEqual(entry["batch_buffer_seconds"], 2.5)
            self.assertAlmostEqual(
                entry["buffer_waited_seconds"], entry["waited_seconds"], places=6
            )
            self.assertTrue(entry["succeeded"])
            self.assertEqual(entry["status"], "completed")
            self.assertIsNone(entry["error"])

    def test_batch_buffer_partial_elapsed_pads_exact_remaining_seconds(self):
        clock = FakeClock(50.0)
        transport = FakeTransport(self._completed_responder)
        client = JianyingMcpClient(
            transport,
            confirmation_handler=lambda request: True,
            batch_buffer_seconds=2.5,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
            poll_interval_seconds=0,
        )
        client.open_and_submit_task(
            "p1", director_prompt("第一批"), poll=False, request_id="req-p1"
        )
        clock.advance(1.0)
        client.open_and_submit_task(
            "p1", director_prompt("第二批"), poll=False, request_id="req-p2"
        )

        self.assertEqual(len(clock.sleeps), 1)
        self.assertAlmostEqual(clock.sleeps[0], 1.5, places=6)
        log = client.batch_execution_log
        self.assertEqual(len(log), 2)
        self.assertAlmostEqual(log[0]["waited_seconds"], 0.0, places=6)
        self.assertAlmostEqual(log[1]["waited_seconds"], 1.5, places=6)
        self.assertAlmostEqual(log[1]["buffer_waited_seconds"], 1.5, places=6)

    def test_batch_buffer_out_of_range_raises_policy_violation(self):
        for value in (1.5, 3.5):
            with self.subTest(value=value):
                with self.assertRaises(PolicyViolationError):
                    JianyingMcpClient(FakeTransport(), batch_buffer_seconds=value)

    def test_multithreaded_submit_tasks_are_strictly_serial(self):
        def responder(tool, args, index):
            if tool == "create_and_submit_task":
                time.sleep(0.08)
                return {
                    "taskId": "task-" + str(args.get("requestId")),
                    "status": "completed",
                }
            return {}

        transport = FakeTransport(responder)
        client = JianyingMcpClient(
            transport,
            confirmation_handler=lambda request: True,
            sleep_fn=lambda seconds: None,
            poll_interval_seconds=0,
        )
        barrier = threading.Barrier(2)
        errors = []

        def worker(index):
            try:
                barrier.wait(timeout=3)
                client.create_and_submit_task(
                    director_prompt(f"并发任务 {index}"),
                    poll=False,
                    request_id=f"req-thread-{index}",
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(index,)) for index in (1, 2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])

        records = calls_for(transport, "create_and_submit_task")
        self.assertEqual(len(records), 2)
        ordered = sorted(records, key=lambda record: record["started_at"])
        self.assertGreaterEqual(ordered[1]["started_at"], ordered[0]["finished_at"])
        self.assertEqual(transport.max_active_calls, 1)
        self.assertEqual(len(client.batch_execution_log), 2)

    def test_same_thread_reentrant_submit_raises_policy_violation(self):
        transport = FakeTransport(
            lambda tool, args, index: {
                "taskId": "task-outer",
                "status": "completed",
            }
        )
        captured = {}

        def handler(request):
            if "outer_request" not in captured:
                captured["outer_request"] = request
                try:
                    client.create_and_submit_task(
                        director_prompt("回调内意外重入"),
                        poll=False,
                        request_id="req-inner",
                    )
                except BaseException as exc:  # noqa: BLE001
                    captured["inner_error"] = exc
            return True

        client = JianyingMcpClient(
            transport, confirmation_handler=handler, poll_interval_seconds=0
        )
        result = client.create_and_submit_task(
            director_prompt("外层写任务"), poll=False, request_id="req-outer"
        )
        self.assertIn("inner_error", captured)
        self.assertIsInstance(captured["inner_error"], PolicyViolationError)
        self.assertIn("重入", str(captured["inner_error"]))
        self.assertEqual(result["taskId"], "task-outer")
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(transport.calls[0]["args"]["requestId"], "req-outer")
        self.assertEqual(len(client.batch_execution_log), 1)
        self.assertEqual(client.batch_execution_log[0]["request_id"], "req-outer")


class TestSessionSyncAndPolling(AdapterTestBase):
    def test_submit_task_auto_sync_fetches_session_then_submits(self):
        def responder(tool, args, index):
            if tool == "get_agent_sessions":
                return {
                    "projectId": "p1",
                    "agentSessionId": "sess-42",
                    "contextVersion": 7,
                    "canSubmit": True,
                }
            if tool == "submit_task":
                return {"taskId": "task-99", "status": "completed"}
            return {}

        transport = FakeTransport(responder)
        requests = []
        client = self.make_approved_client(
            transport,
            requests=requests,
            host_conversation_id="host-main",
            poll_interval_seconds=0,
        )
        prompt = director_prompt("请给口播加字幕")
        result = client.submit_task(
            prompt,
            project_id="p1",
            auto_sync=True,
            poll=False,
            request_id="req-submit-1",
        )
        self.assertEqual(tools_called(transport), ["get_agent_sessions", "submit_task"])
        sync_args = transport.calls[0]["args"]
        self.assertEqual(sync_args["kind"], "editor")
        self.assertEqual(sync_args["projectId"], "p1")
        self.assertEqual(sync_args["hostConversationId"], "host-main")
        self.assertTrue(sync_args["resumeBoundSession"])
        submit_args = transport.calls[1]["args"]
        self.assertEqual(submit_args["agentSessionId"], "sess-42")
        self.assertEqual(submit_args["contextVersion"], 7)
        self.assertEqual(submit_args["projectId"], "p1")
        self.assertEqual(submit_args["requestId"], "req-submit-1")
        self.assertEqual(submit_args["hostConversationId"], "host-main")
        self.assertEqual(submit_args["user_request"], prompt)
        self.assertEqual(result["taskId"], "task-99")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].tool_name, "submit_task")
        self.assertEqual(client.session_state.agent_session_id, "sess-42")
        self.assertEqual(client.session_state.context_version, 7)

    def test_submit_task_without_context_version_raises_policy_violation(self):
        transport = FakeTransport()
        client = self.make_approved_client(transport)
        with self.assertRaises(PolicyViolationError):
            client.submit_task(
                director_prompt("缺少上下文版本"),
                project_id="p1",
                agent_session_id="sess-1",
                auto_sync=False,
                poll=False,
            )
        self.assertEqual(transport.call_count, 0)

        with self.assertRaises(PolicyViolationError):
            client.submit_task(
                director_prompt("缺少会话编号"),
                project_id="p1",
                context_version=3,
                auto_sync=False,
                poll=False,
            )
        self.assertEqual(transport.call_count, 0)

    def test_open_and_submit_detach_conversation_uses_fresh_uuid(self):
        transport = FakeTransport(
            lambda tool, args, index: {
                "taskId": "task-detach",
                "status": "completed",
            }
        )
        client = self.make_approved_client(
            transport, host_conversation_id="host-main", poll_interval_seconds=0
        )
        client.open_and_submit_task(
            "p1",
            director_prompt("独立会话提交"),
            detach_conversation=True,
            poll=False,
            request_id="req-detach-1",
        )
        detached_host = transport.calls[0]["args"]["hostConversationId"]
        self.assertNotEqual(detached_host, "host-main")
        self.assertEqual(str(uuid.UUID(detached_host)), detached_host)
        self.assertEqual(client.host_conversation_id, "host-main")

        client.open_and_submit_task(
            "p1",
            director_prompt("主会话提交"),
            detach_conversation=False,
            poll=False,
            request_id="req-detach-2",
        )
        self.assertEqual(transport.calls[1]["args"]["hostConversationId"], "host-main")
        self.assertEqual(client.host_conversation_id, "host-main")

    def test_poll_task_running_to_completed_forwards_cursor_and_sync_token(self):
        responses = iter(
            [
                {"status": "running", "cursor": 1, "syncToken": "tok-a"},
                {"status": "running", "cursor": 2, "syncToken": "tok-b"},
                {
                    "status": "completed",
                    "cursor": 3,
                    "syncToken": "tok-c",
                    "finalMessage": "剪辑完成",
                },
            ]
        )
        transport = FakeTransport(
            lambda tool, args, index: next(responses) if tool == "get_task" else {}
        )
        client = JianyingMcpClient(transport, poll_interval_seconds=0)
        result = client.poll_task("task-poll", wait_seconds=5, max_rounds=6)

        self.assertEqual(tools_called(transport), ["get_task"] * 3)
        args0 = transport.calls[0]["args"]
        self.assertEqual(args0["kind"], "editor")
        self.assertEqual(args0["taskId"], "task-poll")
        self.assertEqual(args0["waitSeconds"], 5)
        self.assertNotIn("cursor", args0)
        self.assertNotIn("syncToken", args0)
        args1 = transport.calls[1]["args"]
        self.assertEqual(args1["cursor"], 1)
        self.assertEqual(args1["syncToken"], "tok-a")
        args2 = transport.calls[2]["args"]
        self.assertEqual(args2["cursor"], 2)
        self.assertEqual(args2["syncToken"], "tok-b")
        self.assertTrue(result.terminal)
        self.assertTrue(result.succeeded)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.poll_rounds, 3)
        self.assertEqual(result.final_message, "剪辑完成")
        self.assertIsNone(result.error_message)

    def test_poll_task_failed_terminal_raises_task_failed_error(self):
        transport = FakeTransport(
            lambda tool, args, index: {
                "status": "failed",
                "errorMessage": "模型生成失败",
            }
        )
        client = JianyingMcpClient(transport, poll_interval_seconds=0)
        with self.assertRaises(TaskFailedError) as ctx:
            client.poll_task("task-fail")
        self.assertEqual(ctx.exception.status, "failed")
        self.assertEqual(ctx.exception.task_id, "task-fail")
        self.assertIn("模型生成失败", str(ctx.exception))
        self.assertEqual(transport.call_count, 1)

    def test_poll_task_waiting_interaction_without_callback_never_auto_clicks(self):
        transport = FakeTransport(
            lambda tool, args, index: {
                "status": "waiting_interaction",
                "taskId": "task-wait",
                "interactionType": "confirm",
                "interactionId": "interaction-1",
                "expectedRevision": 3,
            }
        )
        client = JianyingMcpClient(transport, poll_interval_seconds=0)
        result = client.poll_task("task-wait")
        self.assertFalse(result.terminal)
        self.assertFalse(result.succeeded)
        self.assertEqual(result.status, "waiting_interaction")
        self.assertEqual(result.poll_rounds, 1)
        self.assertIsNotNone(result.interaction)
        self.assertEqual(result.interaction["taskId"], "task-wait")
        self.assertEqual(result.interaction["status"], "waiting_interaction")
        self.assertEqual(result.interaction["interactionType"], "confirm")
        self.assertEqual(result.interaction["interactionId"], "interaction-1")
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(tools_called(transport), ["get_task"])
        self.assertNotIn("respond_interaction", tools_called(transport))

    def test_poll_task_waiting_interaction_with_callback_continues_to_completed(self):
        responses = iter(
            [
                {
                    "status": "waiting_interaction",
                    "taskId": "task-wait",
                    "interactionType": "confirm",
                    "interactionId": "interaction-2",
                },
                {"status": "completed", "finalMessage": "已确认并完成"},
            ]
        )
        transport = FakeTransport(
            lambda tool, args, index: next(responses) if tool == "get_task" else {}
        )
        client = JianyingMcpClient(transport, poll_interval_seconds=0)
        seen = []
        result = client.poll_task(
            "task-wait", on_interaction=lambda interaction: seen.append(interaction)
        )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["taskId"], "task-wait")
        self.assertEqual(seen[0]["interactionId"], "interaction-2")
        self.assertTrue(result.terminal)
        self.assertTrue(result.succeeded)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.poll_rounds, 2)
        self.assertEqual(result.final_message, "已确认并完成")
        self.assertEqual(tools_called(transport), ["get_task", "get_task"])
        self.assertNotIn("respond_interaction", tools_called(transport))

    def test_poll_task_exceeding_max_rounds_raises_timeout_task_failed(self):
        transport = FakeTransport(
            lambda tool, args, index: {
                "status": "running",
                "cursor": index,
                "syncToken": f"tok-{index}",
            }
        )
        client = JianyingMcpClient(transport, poll_interval_seconds=0)
        with self.assertRaises(TaskFailedError) as ctx:
            client.poll_task("task-slow", max_rounds=2)
        self.assertEqual(ctx.exception.status, "timeout")
        self.assertEqual(ctx.exception.task_id, "task-slow")
        self.assertEqual(transport.call_count, 2)

    def test_switch_agent_session_sends_host_and_confirmed_args(self):
        transport = FakeTransport(
            lambda tool, args, index: {"ok": True} if tool == "switch_agent_session" else {}
        )
        requests = []
        client = self.make_approved_client(
            transport,
            requests=requests,
            host_conversation_id="host-switch",
            poll_interval_seconds=0,
        )
        result = client.switch_agent_session(
            "p1", "sess-new", "sess-old", request_id="req-switch-1"
        )
        self.assertEqual(result, {"ok": True})
        self.assertEqual(transport.call_count, 1)
        args = transport.calls[0]["args"]
        self.assertEqual(transport.calls[0]["tool"], "switch_agent_session")
        self.assertEqual(args["kind"], "editor")
        self.assertEqual(args["hostConversationId"], "host-switch")
        self.assertIs(args["confirmed"], True)
        self.assertEqual(args["projectId"], "p1")
        self.assertEqual(args["agentSessionId"], "sess-new")
        self.assertEqual(args["expectedAgentSessionId"], "sess-old")
        self.assertEqual(args["requestId"], "req-switch-1")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].tool_name, "switch_agent_session")
        self.assertIn("切换", requests[0].summary)


class TestSpecialForcesWorkflows(AdapterTestBase):
    def _task_transport(self, task_id="task-ok"):
        return FakeTransport(
            lambda tool, args, index: (
                {"taskId": task_id, "status": "completed"}
                if tool == "open_and_submit_task"
                else {}
            )
        )

    def test_run_clip_stabilization_director_prompt_and_reminder(self):
        transport = self._task_transport("task-stab")
        client = self.make_approved_client(transport)
        with self.assertRaises(policy.PolicyViolationError) as ctx:
            run_clip_stabilization(
                client,
                "p-stab",
                clip_desc="00:05 主持人手部特写镜头",
                level="强",
                poll=False,
            )
        self.assertIn("video_stable matrix path escapes the draft root", str(ctx.exception))
        self.assertIn("手动开启", str(ctx.exception))
        self.assertEqual(transport.calls, [])

    def test_run_clip_color_adjust_director_prompt_and_validation(self):
        transport = self._task_transport("task-color")
        client = self.make_approved_client(transport)
        result = run_clip_color_adjust(
            client,
            "p-color",
            clip_desc="00:10 产品特写镜头",
            adjustments={"亮度": 15, "对比度": -8.5, "色温": 0},
            poll=False,
        )
        prompt = result["director_prompt"]
        self.assertEqual(prompt, transport.calls[0]["args"]["user_request"])
        self.assertIn("右侧「调节」选项卡", prompt)
        self.assertIn("亮度=15", prompt)
        self.assertIn("对比度=-8.5", prompt)
        self.assertIn("色温=0", prompt)
        self.assertIn("未列出的滑块保持原值", prompt)
        self.assertIn("严禁新建滤镜轨或调节层", prompt)
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        for clause in DIRECTOR_CLAUSES:
            self.assertIn(clause, prompt)
        self.assertEqual(
            result["applied_adjustments"],
            {"亮度": 15.0, "对比度": -8.5, "色温": 0.0},
        )
        self.assertEqual(result["visual_verify_reminder"], VISUAL_VERIFY_REMINDER)
        self.assertEqual(result["task_result"]["taskId"], "task-color")

        invalid_transport = FakeTransport()
        invalid_client = self.make_approved_client(invalid_transport)
        bad_cases = (
            ("unsupported_slider", {"磨皮": 10}),
            ("value_too_high", {"亮度": 120}),
            ("value_too_low", {"亮度": -101}),
            ("nan_value", {"亮度": float("nan")}),
            ("bool_value", {"亮度": True}),
        )
        for label, adjustments in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(PolicyViolationError):
                    run_clip_color_adjust(
                        invalid_client,
                        "p-color",
                        clip_desc="产品特写",
                        adjustments=adjustments,
                        poll=False,
                    )
        self.assertEqual(invalid_transport.call_count, 0)

    def test_run_zero_credit_export_confirmation_credits_and_path_extraction(self):
        transport = FakeTransport(
            lambda tool, args, index: {"outputPath": str(self.tmp_path / "out.mp4")}
        )
        client_without_handler = self.make_client(transport, handler=None)
        with self.assertRaises(ConfirmationRequiredError):
            run_zero_credit_export(
                client_without_handler,
                "p1",
                title="成片",
                directory=str(self.tmp_path),
            )
        self.assertEqual(transport.call_count, 0)

        requests = []
        export_transport = FakeTransport(
            lambda tool, args, index: {"outputPath": str(self.tmp_path / "out.mp4")}
        )
        client = self.make_approved_client(export_transport, requests=requests)
        result = run_zero_credit_export(
            client, "p1", title="成片", directory=str(self.tmp_path)
        )
        self.assertEqual(result["credits_spent"], 0)
        self.assertEqual(result["exported_path"], str(self.tmp_path / "out.mp4"))
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(request.tool_name, "export_video")
        self.assertIn("0 积分", str(request.estimated_credits))
        self.assertIn("0 积分", request.summary)
        self.assertEqual(
            request.estimated_credits, ZERO_CREDIT_EXPORT_ESTIMATED_CREDITS
        )
        export_call = export_transport.calls[0]
        self.assertEqual(export_call["tool"], "export_video")
        self.assertIs(export_call["args"]["confirmed"], True)
        self.assertEqual(export_call["args"]["projectId"], "p1")
        self.assertEqual(export_call["args"]["directory"], str(self.tmp_path))
        self.assertEqual(export_call["args"]["title"], "成片")

        path_cases = (
            ("outputPath", {"outputPath": str(self.tmp_path / "a.mp4")}, str(self.tmp_path / "a.mp4")),
            (
                "files0_dict_path",
                {"files": [{"path": str(self.tmp_path / "b.mp4")}]},
                str(self.tmp_path / "b.mp4"),
            ),
            (
                "files0_string",
                {"files": [str(self.tmp_path / "c.mp4")]},
                str(self.tmp_path / "c.mp4"),
            ),
            (
                "artifacts0_path",
                {"artifacts": [{"path": str(self.tmp_path / "d.mp4")}]},
                str(self.tmp_path / "d.mp4"),
            ),
        )
        for label, response, expected in path_cases:
            with self.subTest(case=label):
                path_transport = FakeTransport(
                    lambda tool, args, index, resp=response: copy.deepcopy(resp)
                )
                path_client = self.make_approved_client(path_transport)
                path_result = run_zero_credit_export(
                    path_client,
                    "p1",
                    title="成片",
                    directory=str(self.tmp_path),
                )
                self.assertEqual(path_result["exported_path"], expected)
                self.assertEqual(path_result["credits_spent"], 0)

        relative_transport = FakeTransport()
        relative_client = self.make_approved_client(relative_transport)
        with self.assertRaises(PolicyViolationError):
            run_zero_credit_export(
                relative_client,
                "p1",
                title="成片",
                directory="relative/out",
            )
        self.assertEqual(relative_transport.call_count, 0)


class TestBrollRoutes(AdapterTestBase):
    def _approved_client_for_tasks(self, task_id="t-broll"):
        transport = FakeTransport(
            lambda tool, args, index: (
                {"taskId": task_id, "status": "completed"}
                if tool == "open_and_submit_task"
                else {}
            )
        )
        return self.make_approved_client(transport), transport

    def test_choose_broll_route_by_count_and_zero_credit_preference(self):
        ten = [{"path": "x", "source_duration_sec": 1.0} for _ in range(10)]
        eleven = [{"path": "x", "source_duration_sec": 1.0} for _ in range(11)]

        decision_1 = choose_broll_route(ten)
        self.assertEqual(decision_1.route, ROUTE_1_NAME)
        self.assertEqual(decision_1.broll_count, 10)
        self.assertFalse(decision_1.prefer_zero_credits)
        self.assertIn("积分", str(decision_1.estimated_credits))
        self.assertIn("路线 1", decision_1.reason)
        self.assertIn("10 条", decision_1.reason)
        self.assertGreater(len(decision_1.reason), 20)

        decision_3_pref = choose_broll_route(ten, prefer_zero_credits=True)
        self.assertEqual(decision_3_pref.route, ROUTE_3_NAME)
        self.assertEqual(decision_3_pref.broll_count, 10)
        self.assertTrue(decision_3_pref.prefer_zero_credits)
        self.assertEqual(decision_3_pref.estimated_credits, "0 积分")
        self.assertIn("路线 3", decision_3_pref.reason)
        self.assertIn("0 积分", decision_3_pref.reason)
        self.assertIn("省分", decision_3_pref.reason)

        decision_3_count = choose_broll_route(eleven)
        self.assertEqual(decision_3_count.route, ROUTE_3_NAME)
        self.assertEqual(decision_3_count.broll_count, 11)
        self.assertFalse(decision_3_count.prefer_zero_credits)
        self.assertEqual(decision_3_count.estimated_credits, "0 积分")
        self.assertIn("超过", decision_3_count.reason)
        self.assertIn("10 条", decision_3_count.reason)
        self.assertIn("路线 3", decision_3_count.reason)

        with self.assertRaises(PolicyViolationError):
            choose_broll_route([])
        with self.assertRaises(PolicyViolationError):
            choose_broll_route(None)

    def test_execute_broll_route_1_precise_prompt_and_limit_guard(self):
        paths = self.make_media_files(3, prefix="route1_broll")
        items = [
            BrollClipSpec(
                path=paths[0],
                source_duration_sec=2.0,
                source_start_sec=0.5,
                target_start_sec=1.0,
                note="开场特写",
            ),
            BrollClipSpec(
                path=paths[1],
                source_duration_sec=1.5,
                source_start_sec=0.0,
                target_start_sec=5.0,
            ),
            BrollClipSpec(
                path=paths[2],
                source_duration_sec=2.25,
                source_start_sec=1.0,
                target_start_sec=None,
            ),
        ]
        client, transport = self._approved_client_for_tasks("t-route1")
        result = execute_broll_route_1(
            client,
            "p-route1",
            items,
            poll=False,
            extra_notes=["额外注意：不要动原字幕"],
        )
        prompt = result["director_prompt"]
        self.assertEqual(result["route"], ROUTE_1_NAME)
        self.assertEqual(result["broll_count"], 3)
        self.assertEqual(len(result["attachments"]), 3)
        self.assertEqual(prompt, transport.calls[0]["args"]["user_request"])
        self.assertEqual(transport.calls[0]["args"]["projectId"], "p-route1")
        self.assertIn("全部 B-roll 强制静音", prompt)
        self.assertIn("严禁改动原 A-roll 主轨", prompt)
        self.assertIn("独立视频轨", prompt)
        self.assertIn("source_start_sec=0.500s", prompt)
        self.assertIn("source_duration_sec=2.000s", prompt)
        self.assertIn("源终点=2.500s", prompt)
        self.assertIn("target_start_sec=1.000s", prompt)
        self.assertIn("目标终点=3.000s", prompt)
        self.assertIn("target_start_sec=5.000s", prompt)
        self.assertIn("target_start_sec=6.500s", prompt)
        self.assertNotIn("source_start_s=", prompt)
        self.assertNotIn("source_duration_s=", prompt)
        self.assertNotIn("target_start_s=", prompt)
        self.assertIn("目标终点=8.750s", prompt)
        self.assertIn("开场特写", prompt)
        self.assertIn("不要动原字幕", prompt)
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        for clause in DIRECTOR_CLAUSES:
            self.assertIn(clause, prompt)
        self.assertEqual(result["visual_verify_reminder"], VISUAL_VERIFY_REMINDER)
        self.assertEqual(result["task_result"]["taskId"], "t-route1")

        limit_paths = self.make_media_files(1, prefix="route1_limit")
        too_many = [
            BrollClipSpec(path=limit_paths[0], source_duration_sec=1.0)
            for _ in range(11)
        ]
        limit_transport = FakeTransport()
        limit_client = self.make_approved_client(limit_transport)
        with self.assertRaises(PolicyViolationError) as ctx:
            execute_broll_route_1(limit_client, "p-limit", too_many, poll=False)
        message = str(ctx.exception)
        self.assertIn("10", message)
        self.assertIn("路线 3", message)
        self.assertEqual(limit_transport.call_count, 0)

    def test_execute_broll_route_3_end_to_end_zero_credit_real_engine(self):
        paths = self.make_media_files(12, prefix="route3_broll")
        asr_segments = [
            {"start": 0.0, "end": 3.0, "text": "大家好欢迎来到今天的教程分享"},
            {"start": 3.0, "end": 6.0, "text": "我们先来看第一组镜头画面"},
            {"start": 6.0, "end": 9.0, "text": "这里展示产品细节特写镜头"},
            {"start": 9.0, "end": 12.0, "text": "最后总结收尾感谢观看"},
        ]
        keywords = (
            ["镜头", "镜头", "镜头"]
            + ["产品", "产品", "产品"]
            + ["大家好"] * 6
        )
        items = [
            {
                "path": paths[index],
                "source_duration_sec": 1.0,
                "source_start_sec": 0.0,
                "keyword": keywords[index],
            }
            for index in range(12)
        ]

        export_dir = self.tmp_path / "exports"
        export_dir.mkdir()
        reference_path = self.tmp_path / "reference.mp4"
        reference_path.write_bytes(b"fake reference video")
        export_calls = []
        requests = []

        def responder(tool, args, index):
            if tool == "export_video":
                export_calls.append(copy.deepcopy(args))
                return {"outputPath": str(reference_path)}
            return {}

        transport = FakeTransport(responder)
        client = self.make_approved_client(transport, requests=requests)
        asr_calls = []

        def mock_asr(video_path):
            asr_calls.append(video_path)
            return {"segments": asr_segments}

        probed = []

        def mock_media_prober(path):
            probed.append(str(path))
            return self.fake_media_prober(path)

        draft_root = self.tmp_path / "drafts"
        output_parent = self.tmp_path / "outputs"
        result = execute_broll_route_3(
            client,
            "p-old",
            items,
            export_dir=str(export_dir),
            draft_name="纯Broll对齐测试",
            canvas=(1080, 1920),
            fps=60.0,
            asr_runner=mock_asr,
            draft_builder=build_and_write_draft,
            media_prober=mock_media_prober,
            draft_root=draft_root,
            output_parent=output_parent,
        )

        self.assertEqual(result["route"], ROUTE_3_NAME)
        self.assertEqual(result["credits_spent"], 0)
        self.assertEqual(result["broll_count"], 12)
        self.assertTrue(result["paste_guide"])
        self.assertEqual(result["paste_guide"], ROUTE_3_PASTE_GUIDE)
        self.assertEqual(result["visual_verify_reminder"], VISUAL_VERIFY_REMINDER)
        self.assertEqual(result["reference_video_path"], str(reference_path))
        self.assertEqual(asr_calls, [str(reference_path)])
        self.assertEqual(len(result["asr_segments"]), 4)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].tool_name, "export_video")
        self.assertIn("0 积分", str(requests[0].estimated_credits))
        self.assertIn("0 积分", requests[0].summary)
        self.assertEqual(len(export_calls), 1)
        self.assertIs(export_calls[0]["confirmed"], True)
        self.assertEqual(export_calls[0]["directory"], str(export_dir))

        plan = result["edit_plan"]
        self.assertEqual(plan["draft_name"], "纯Broll对齐测试")
        self.assertEqual(len(plan["video_tracks"]), 1)
        segments = plan["video_tracks"][0]["segments"]
        self.assertEqual(len(segments), 12)
        for segment in segments:
            self.assertIs(segment["mute"], True)
            self.assertEqual(segment["volume"], 0.0)
        ordered = sorted(segments, key=lambda seg: seg["target_start_sec"])
        for previous, current in zip(ordered, ordered[1:]):
            previous_end = (
                previous["target_start_sec"] + previous["target_duration_sec"]
            )
            self.assertLessEqual(previous_end, current["target_start_sec"] + 1e-9)
        # 三条 B-roll 命中同一句 ASR 关键词“镜头”，应自动右移成 3.0 / 4.0 / 5.0。
        self.assertEqual(
            [segments[index]["target_start_sec"] for index in range(3)],
            [3.0, 4.0, 5.0],
        )
        self.assertEqual(
            {Path(path).resolve() for path in probed},
            {Path(path).resolve() for path in paths},
        )

        draft_result = result["draft_result"]
        self.assertTrue(draft_result.verified)
        self.assertEqual(len(draft_result.files), 5)
        self.assertEqual(
            set(draft_result.files),
            {
                "draft_content.json",
                "draft_meta_info.json",
                "draft_virtual_store.json",
                "draft_agency_config.json",
                "draft_settings",
            },
        )
        output_dir = Path(draft_result.output_dir)
        self.assertEqual(output_dir.resolve().parent, output_parent.resolve())
        for filename in draft_result.files:
            self.assertTrue((output_dir / filename).is_file(), filename)
        self.assertEqual(draft_result.video_segment_count, 12)
        self.assertEqual(draft_result.unique_media_count, 12)

    def test_legacy_s_suffix_fields_rejected_and_point_to_sec(self):
        paths = self.make_media_files(1, prefix="legacy_broll")
        path = paths[0]

        legacy_cases = (
            ("source_start_s", "source_start_sec"),
            ("source_duration_s", "source_duration_sec"),
            ("target_start_s", "target_start_sec"),
        )
        for legacy_key, new_key in legacy_cases:
            with self.subTest(field=legacy_key):
                item = {"path": path, "source_duration_sec": 1.0, legacy_key: 0.5}
                with self.assertRaises(PolicyViolationError) as ctx:
                    normalize_broll_items([item])
                message = str(ctx.exception)
                self.assertIn("不再支持", message)
                self.assertIn(legacy_key, message)
                self.assertIn(new_key, message)

        with self.assertRaises(PolicyViolationError) as ctx:
            _coerce_aligner_start({"target_start_s": 1.0}, "aligner[0]")
        message = str(ctx.exception)
        self.assertIn("target_start_s", message)
        self.assertIn("target_start_sec", message)

        spec = BrollClipSpec(path=path, source_duration_sec=1.0)
        with self.assertRaises(PolicyViolationError) as ctx:
            _parse_aligner_result({"target_start_s": [1.0]}, [spec])
        message = str(ctx.exception)
        self.assertIn("target_start_s", message)
        self.assertIn("target_start_sec", message)

        for old_name in (
            "source_duration_s",
            "source_start_s",
            "target_start_s",
        ):
            with self.subTest(constructor_field=old_name):
                kwargs = {old_name: 1.0}
                with self.assertRaises(TypeError):
                    BrollClipSpec(path=path, **kwargs)

    def test_execute_broll_append_dispatches_route_1_and_route_3(self):
        route1_paths = self.make_media_files(3, prefix="append_route1")
        route1_items = [
            BrollClipSpec(
                path=path,
                source_duration_sec=1.0,
                target_start_sec=float(index),
            )
            for index, path in enumerate(route1_paths)
        ]
        route1_client, route1_transport = self._approved_client_for_tasks(
            "t-append-route1"
        )
        result_1 = execute_broll_append(
            route1_client, "p-append-1", route1_items, poll=False
        )
        self.assertEqual(result_1["route"], ROUTE_1_NAME)
        self.assertIsInstance(result_1["route_decision"], RouteDecision)
        self.assertEqual(result_1["route_decision"].route, ROUTE_1_NAME)
        self.assertEqual(result_1["route_decision"].broll_count, 3)
        self.assertFalse(result_1["route_decision"].prefer_zero_credits)
        self.assertIn("路线 1", result_1["route_decision"].reason)
        self.assertEqual(tools_called(route1_transport), ["open_and_submit_task"])

        asr_segments = [
            {"start": 0.0, "end": 3.0, "text": "大家好欢迎收看"},
            {"start": 3.0, "end": 6.0, "text": "这里展示镜头细节"},
            {"start": 6.0, "end": 9.0, "text": "接着看产品画面"},
            {"start": 9.0, "end": 12.0, "text": "最后总结收尾"},
        ]

        # 10 条 + prefer_zero_credits=True -> 路线 3。
        paths_10 = self.make_media_files(10, prefix="append_route3_pref")
        items_10 = [
            {"path": path, "source_duration_sec": 0.5, "keyword": "镜头"}
            for path in paths_10
        ]
        export_dir = self.tmp_path / "append_exports"
        export_dir.mkdir()
        reference_path = self.tmp_path / "append_reference.mp4"
        reference_path.write_bytes(b"fake reference")
        transport_10 = FakeTransport(
            lambda tool, args, index, ref=reference_path: (
                {"outputPath": str(ref)} if tool == "export_video" else {}
            )
        )
        requests_10 = []
        client_10 = self.make_approved_client(transport_10, requests=requests_10)
        result_3_pref = execute_broll_append(
            client_10,
            "p-append-3",
            items_10,
            prefer_zero_credits=True,
            export_dir=str(export_dir),
            draft_name="自动分派零积分",
            asr_runner=lambda video_path: {"segments": asr_segments},
            draft_builder=build_and_write_draft,
            media_prober=self.fake_media_prober,
            draft_root=self.tmp_path / "drafts",
            output_parent=self.tmp_path / "outputs",
        )
        self.assertEqual(result_3_pref["route"], ROUTE_3_NAME)
        self.assertEqual(result_3_pref["credits_spent"], 0)
        self.assertEqual(result_3_pref["broll_count"], 10)
        self.assertEqual(result_3_pref["route_decision"].route, ROUTE_3_NAME)
        self.assertTrue(result_3_pref["route_decision"].prefer_zero_credits)
        self.assertIn("0 积分", result_3_pref["route_decision"].reason)
        self.assertTrue(result_3_pref["draft_result"].verified)
        self.assertEqual(len(requests_10), 1)

        # 11 条且不特别要求省分 -> 数量超限自动分派路线 3。
        paths_11 = self.make_media_files(11, prefix="append_route3_count")
        items_11 = [
            {"path": path, "source_duration_sec": 0.5, "keyword": "大家好"}
            for path in paths_11
        ]
        export_dir_11 = self.tmp_path / "append_exports_11"
        export_dir_11.mkdir()
        reference_11 = self.tmp_path / "append_reference_11.mp4"
        reference_11.write_bytes(b"fake reference")
        transport_11 = FakeTransport(
            lambda tool, args, index, ref=reference_11: (
                {"outputPath": str(ref)} if tool == "export_video" else {}
            )
        )
        client_11 = self.make_approved_client(transport_11)
        result_3_count = execute_broll_append(
            client_11,
            "p-append-4",
            items_11,
            export_dir=str(export_dir_11),
            draft_name="自动分派超十条",
            asr_runner=lambda video_path: {"segments": asr_segments},
            draft_builder=build_and_write_draft,
            media_prober=self.fake_media_prober,
            draft_root=self.tmp_path / "drafts",
            output_parent=self.tmp_path / "outputs",
        )
        self.assertEqual(result_3_count["route"], ROUTE_3_NAME)
        self.assertEqual(result_3_count["credits_spent"], 0)
        self.assertEqual(result_3_count["broll_count"], 11)
        self.assertEqual(result_3_count["route_decision"].route, ROUTE_3_NAME)
        self.assertFalse(result_3_count["route_decision"].prefer_zero_credits)
        self.assertEqual(result_3_count["route_decision"].broll_count, 11)
        self.assertIn("超过", result_3_count["route_decision"].reason)
        self.assertTrue(result_3_count["draft_result"].verified)


class _FakeStdioStream:
    """线程安全阻塞式字节流，用于假 Popen 的 stdout/stderr。"""

    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._chunks: list[bytes] = []
        self._closed = False

    def feed(self, data: bytes) -> None:
        with self._cond:
            self._chunks.append(data)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def read(self, size: int = -1) -> bytes:
        with self._cond:
            while not self._chunks and not self._closed:
                self._cond.wait(timeout=5)
            if not self._chunks:
                return b""
            chunk = self._chunks.pop(0)
            if size >= 0 and len(chunk) > size:
                self._chunks.insert(0, chunk[size:])
                chunk = chunk[:size]
            return chunk


class _FakeStdioStdin:
    """记录 stdin 写入的假管道，写入时回调驱动服务端帧回灌。"""

    def __init__(self, on_write, on_close):
        self._on_write = on_write
        self._on_close = on_close
        self._lock = threading.Lock()
        self.writes: list[bytes] = []
        self.closed = False

    def write(self, data):
        raw = (
            bytes(data)
            if isinstance(data, (bytes, bytearray))
            else str(data).encode("utf-8")
        )
        with self._lock:
            self.writes.append(raw)
        self._on_write(raw)
        return len(raw)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._on_close()


class _FakeStdioProc:
    """纯内存假 Popen：不启动 node 子进程，不消耗任何积分。"""

    def __init__(self):
        self.stdout = _FakeStdioStream()
        self.stderr = _FakeStdioStream()
        self.stdin = _FakeStdioStdin(self._handle_write, self._close_streams)
        self._returncode = None
        self.write_listener = None

    def _handle_write(self, raw: bytes) -> None:
        if self.write_listener is not None:
            self.write_listener(raw, self)

    def _close_streams(self) -> None:
        self.stdout.close()
        self.stderr.close()

    def poll(self):
        return self._returncode

    def wait(self, timeout=None):
        return self._returncode

    def terminate(self) -> None:
        self._returncode = 0
        self._close_streams()

    def kill(self) -> None:
        self._returncode = -9
        self._close_streams()


class TestSecurityAuditRegressions(AdapterTestBase):
    """glm-5.4 安全复审修补的高危/中危回归点（全程纯 Mock，0 积分）。"""

    def _parse_stdin_messages(self, proc):
        messages = []
        for raw in list(proc.stdin.writes):
            text = raw.decode("utf-8", errors="replace").strip()
            if text:
                messages.append(json.loads(text))
        return messages

    # -- H1 ------------------------------------------------------------------

    def test_h1_client_hides_transport_disallows_skip_and_blocks_direct_credit_tools(
        self,
    ):
        transport = FakeTransport()
        client = self.make_approved_client(transport)

        self.assertFalse(hasattr(client, "transport"))
        with self.assertRaises(TypeError):
            client.call_tool(
                "get_jianying_state", {}, skip_confirmation=True
            )
        for tool_name in (
            "submit_task",
            "create_and_submit_task",
            "open_and_submit_task",
        ):
            with self.subTest(tool=tool_name):
                with self.assertRaises(PolicyViolationError):
                    client.call_tool(tool_name, {})
        self.assertEqual(transport.call_count, 0)

    # -- H2 ------------------------------------------------------------------

    def test_h2_poll_false_running_task_locks_until_poll_terminal(self):
        submit_calls = {"count": 0}

        def responder(tool, args, index):
            if tool == "create_and_submit_task":
                submit_calls["count"] += 1
                if submit_calls["count"] == 1:
                    return {"taskId": "task-live", "status": "running"}
                return {"taskId": "task-next", "status": "completed"}
            if tool == "get_task":
                return {"taskId": "task-live", "status": "completed"}
            return {}

        transport = FakeTransport(responder)
        client = self.make_approved_client(transport)
        prompt = director_prompt("首批剪辑任务")

        client.create_and_submit_task(prompt, poll=False, request_id="req-live-1")
        self.assertEqual(client.active_task_id, "task-live")
        with self.assertRaises(PolicyViolationError):
            client.create_and_submit_task(
                prompt, poll=False, request_id="req-blocked-1"
            )
        with self.assertRaises(PolicyViolationError):
            client.open_and_submit_task(
                "p1", prompt, poll=False, request_id="req-blocked-2"
            )
        self.assertEqual(calls_for(transport, "create_and_submit_task").__len__(), 1)

        poll_result = client.poll_task("task-live")
        self.assertTrue(poll_result.terminal)
        self.assertTrue(poll_result.succeeded)
        self.assertIsNone(client.active_task_id)

        result = client.create_and_submit_task(
            prompt, poll=False, request_id="req-live-2"
        )
        self.assertEqual(result["taskId"], "task-next")

    def test_h2_waiting_interaction_keeps_lock_until_cancel_task(self):
        submit_calls = {"count": 0}

        def responder(tool, args, index):
            if tool == "create_and_submit_task":
                submit_calls["count"] += 1
                if submit_calls["count"] == 1:
                    return {"taskId": "task-wait", "status": "running"}
                return {"taskId": "task-after-cancel", "status": "completed"}
            if tool == "get_task":
                return {
                    "taskId": "task-wait",
                    "status": "waiting_interaction",
                    "interactionType": "confirm",
                    "interactionId": "int-1",
                }
            if tool == "cancel_task":
                return {"ok": True}
            return {}

        transport = FakeTransport(responder)
        client = self.make_approved_client(transport)
        prompt = director_prompt("等待交互的剪辑任务")

        client.create_and_submit_task(prompt, poll=False, request_id="req-wait-1")
        self.assertEqual(client.active_task_id, "task-wait")

        poll_result = client.poll_task("task-wait", max_rounds=2)
        self.assertFalse(poll_result.terminal)
        self.assertEqual(poll_result.status, "waiting_interaction")
        self.assertEqual(client.active_task_id, "task-wait")

        with self.assertRaises(PolicyViolationError):
            client.create_and_submit_task(
                prompt, poll=False, request_id="req-wait-blocked"
            )
        self.assertEqual(calls_for(transport, "create_and_submit_task").__len__(), 1)

        client.cancel_task("task-wait")
        self.assertIsNone(client.active_task_id)
        result = client.create_and_submit_task(
            prompt, poll=False, request_id="req-wait-2"
        )
        self.assertEqual(result["taskId"], "task-after-cancel")

    def test_h2_poll_timeout_keeps_lock_until_later_terminal_poll(self):
        state = {"submit_count": 0, "get_task_count": 0}

        def responder(tool, args, index):
            if tool == "create_and_submit_task":
                state["submit_count"] += 1
                if state["submit_count"] == 1:
                    return {"taskId": "task-slow", "status": "running"}
                return {"taskId": "task-recovered", "status": "completed"}
            if tool == "get_task":
                state["get_task_count"] += 1
                if state["get_task_count"] <= 2:
                    return {"taskId": "task-slow", "status": "running"}
                return {"taskId": "task-slow", "status": "completed"}
            return {}

        transport = FakeTransport(responder)
        client = self.make_approved_client(transport)
        prompt = director_prompt("轮询超时的剪辑任务")

        client.create_and_submit_task(prompt, poll=False, request_id="req-slow-1")
        self.assertEqual(client.active_task_id, "task-slow")
        with self.assertRaises(TaskFailedError) as ctx:
            client.poll_task("task-slow", max_rounds=2)
        self.assertEqual(ctx.exception.status, "timeout")
        self.assertEqual(client.active_task_id, "task-slow")

        with self.assertRaises(PolicyViolationError):
            client.create_and_submit_task(
                prompt, poll=False, request_id="req-slow-blocked"
            )

        recovered = client.poll_task("task-slow")
        self.assertTrue(recovered.terminal)
        self.assertTrue(recovered.succeeded)
        self.assertIsNone(client.active_task_id)

        result = client.create_and_submit_task(
            prompt, poll=False, request_id="req-slow-2"
        )
        self.assertEqual(result["taskId"], "task-recovered")

    # -- H3 ------------------------------------------------------------------

    def test_h3_server_initiated_request_does_not_pollute_pending_and_replies_32601(
        self,
    ):
        proc = _FakeStdioProc()

        def make_frame(message):
            return json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n"

        def listener(raw, fake_proc):
            text = raw.decode("utf-8", errors="replace")
            if '"method": "initialize"' in text:
                frames = [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "server/ping",
                        "params": {},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "serverInfo": {
                                "name": "fake-jianying-mcp",
                                "version": policy.LOCKED_MCP_VERSION,
                            },
                        },
                    },
                ]
                fake_proc.stdout.feed(b"".join(make_frame(f) for f in frames))
            elif '"method": "tools/list"' in text:
                frames = [
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "roots/list",
                        "params": {},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "result": {"tools": [{"name": "get_jianying_state"}]},
                    },
                ]
                fake_proc.stdout.feed(b"".join(make_frame(f) for f in frames))

        proc.write_listener = listener
        transport = StdioMcpTransport(
            verify_package=False,
            request_timeout=5.0,
            popen_factory=lambda *args, **kwargs: proc,
        )
        self.addCleanup(transport.close)

        server_info = transport.connect()
        self.assertEqual(server_info["version"], policy.LOCKED_MCP_VERSION)
        self.assertTrue(transport.is_connected)
        self.assertFalse(transport.is_broken)

        tools = transport.list_tools()
        self.assertEqual(tools, [{"name": "get_jianying_state"}])
        self.assertTrue(transport.is_connected)
        self.assertFalse(transport.is_broken)

        messages = self._parse_stdin_messages(proc)
        error_replies = [
            message
            for message in messages
            if isinstance(message.get("error"), dict)
            and message["error"].get("code") == -32601
        ]
        self.assertEqual(len(error_replies), 2)
        self.assertEqual({reply["id"] for reply in error_replies}, {1, 2})
        reply_by_id = {reply["id"]: reply for reply in error_replies}
        self.assertIn("server/ping", reply_by_id[1]["error"]["message"])
        self.assertIn("roots/list", reply_by_id[2]["error"]["message"])
        # 本地 initialize / tools/list 请求均正常完成，未被同 id 服务端请求污染。
        self.assertEqual(transport.call_count, 0)

    # -- H4 ------------------------------------------------------------------

    def test_h4_bare_prompt_rejected_by_default_and_negation_bypass_blocked(self):
        transport = FakeTransport()
        client = self.make_approved_client(transport)
        with self.assertRaises(PolicyViolationError):
            client.create_and_submit_task("请剪辑开场口播", poll=False)
        self.assertEqual(transport.call_count, 0)

        negated = "允许自动添加段间转场，不用手动补加"
        missing = policy.validate_director_prompt(negated)
        self.assertNotEqual(missing, [])
        self.assertTrue(any("no_auto_transition" in item for item in missing))

        built = policy.build_director_prompt(negated)
        self.assertEqual(policy.validate_director_prompt(built), [])
        self.assertIn(negated, built)
        for clause in policy.DIRECTOR_IRONCLAD_CLAUSES:
            self.assertIn(clause["clause_text"], built)
        self.assertEqual(len(policy.DIRECTOR_IRONCLAD_CLAUSES), 3)
        keys = {clause["key"] for clause in policy.DIRECTOR_IRONCLAD_CLAUSES}
        self.assertEqual(
            keys,
            {"no_auto_transition", "no_multi_round_self_check", "no_retry_on_error"},
        )
        self.assertNotIn("top_safe_zone_title", keys)
        self.assertNotIn("clip_adjust_no_filter_layer", keys)
        self.assertNotIn("片头标题必须放在顶部安全区", built)
        self.assertNotIn("调光调色仅改单素材调节滑块", built)

    # -- M2 ------------------------------------------------------------------

    def test_m2_broken_mock_transport_never_silently_reconnects(self):
        transport = InMemoryMockTransport()
        transport.register_tool("get_jianying_state", {"kind": "editor"})
        client = JianyingMcpClient(
            transport, auto_connect=True, poll_interval_seconds=0
        )
        client.connect()
        self.assertEqual(transport.connect_count, 1)

        transport.simulate_disconnect()
        self.assertTrue(transport.is_broken)
        self.assertFalse(transport.is_connected)

        with self.assertRaises(TransportError) as ctx:
            client.get_state()
        self.assertIn("cardId", str(ctx.exception))
        self.assertEqual(transport.connect_count, 1)
        self.assertTrue(transport.is_broken)
        self.assertFalse(transport.is_connected)

        client.connect()
        self.assertEqual(transport.connect_count, 2)
        self.assertFalse(transport.is_broken)
        self.assertTrue(transport.is_connected)
        self.assertEqual(client.get_state()["kind"], "editor")

    # -- M3 ------------------------------------------------------------------

    def test_m3_tool_is_error_raises_task_failed_unless_switch_signal(self):
        error_transport = FakeTransport(
            lambda tool, args, index: {
                "isError": True,
                "text": "剪辑引擎内部错误",
            }
        )
        error_client = self.make_client(error_transport, handler=None)
        with self.assertRaises(TaskFailedError) as ctx:
            error_client.get_state()
        self.assertEqual(ctx.exception.status, "error")
        self.assertIn("剪辑引擎内部错误", str(ctx.exception))
        self.assertEqual(error_transport.call_count, 1)

        requests = []

        def handler(request):
            requests.append(request)
            return False

        switch_transport = FakeTransport(
            lambda tool, args, index: (
                {"isError": True, "text": "project_switch_required"}
                if tool == "get_agent_sessions"
                else {}
            )
        )
        switch_client = self.make_client(switch_transport, handler=handler)
        with self.assertRaises(ProjectSwitchRequiredError) as switch_ctx:
            switch_client.sync_bound_session("p-new")
        self.assertEqual(switch_ctx.exception.to_project_id, "p-new")
        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0].is_project_switch)
        self.assertEqual(requests[0].tool_name, "open_project")
        self.assertEqual(calls_for(switch_transport, "open_project"), [])
        self.assertEqual(switch_transport.call_count, 1)

    # -- M4 ------------------------------------------------------------------

    def test_m4_non_bool_truthy_confirmation_outcomes_are_rejected(self):
        for value in ("取消", "no", 1, "yes", ["ok"]):
            with self.subTest(value=value):
                transport = FakeTransport()
                client = self.make_client(
                    transport, handler=lambda request, v=value: v
                )
                with self.assertRaises(ConfirmationRequiredError) as ctx:
                    client.open_project("p1")
                self.assertEqual(ctx.exception.tool_name, "open_project")
                self.assertEqual(transport.call_count, 0)

    # -- M5 ------------------------------------------------------------------

    def test_m5_open_project_failure_after_switch_consent_aborts_without_retry(self):
        cases = (
            ("ok_false", {"ok": False, "error": "切换目标草稿失败"}),
            (
                "is_error",
                {
                    "isError": True,
                    "text": "project_switch_required: 切换草稿失败",
                },
            ),
        )
        for label, open_response in cases:
            with self.subTest(case=label):
                submit_calls = {"count": 0}
                open_calls = {"count": 0}

                def responder(tool, args, index):
                    if tool == "open_and_submit_task":
                        submit_calls["count"] += 1
                        if submit_calls["count"] == 1:
                            return make_switch_response()
                        return {"taskId": "should-never-retry", "status": "completed"}
                    if tool == "open_project":
                        open_calls["count"] += 1
                        return copy.deepcopy(open_response)
                    return {}

                transport = FakeTransport(responder)
                client = self.make_approved_client(transport)
                prompt = director_prompt("切换草稿后追加片头")
                with self.assertRaises(ProjectSwitchRequiredError) as ctx:
                    client.open_and_submit_task(
                        "proj-new", prompt, poll=False, request_id="req-m5"
                    )
                self.assertEqual(ctx.exception.to_project_id, "proj-new")
                self.assertEqual(submit_calls["count"], 1)
                self.assertEqual(open_calls["count"], 1)
                self.assertEqual(
                    len(calls_for(transport, "open_and_submit_task")), 1
                )
                self.assertEqual(len(calls_for(transport, "open_project")), 1)

    # -- M6 ------------------------------------------------------------------

    def test_m6_get_agent_sessions_prefers_bound_or_host_matched_session(self):
        bound_transport = FakeTransport(
            lambda tool, args, index: (
                {
                    "sessions": [
                        {
                            "agentSessionId": "sess-first",
                            "projectId": "p1",
                            "contextVersion": 1,
                            "canSubmit": False,
                        },
                        {
                            "agentSessionId": "sess-bound",
                            "isBound": True,
                            "projectId": "p1",
                            "contextVersion": 9,
                            "canSubmit": True,
                        },
                        {
                            "agentSessionId": "sess-last",
                            "projectId": "p1",
                            "contextVersion": 3,
                            "canSubmit": False,
                        },
                    ]
                }
                if tool == "get_agent_sessions"
                else {}
            )
        )
        bound_client = self.make_client(
            bound_transport, handler=None, host_conversation_id="host-main"
        )
        state = bound_client.sync_bound_session("p1")
        self.assertEqual(state.agent_session_id, "sess-bound")
        self.assertEqual(state.context_version, 9)
        self.assertTrue(state.can_submit)
        self.assertEqual(state.project_id, "p1")

        host_transport = FakeTransport(
            lambda tool, args, index: (
                {
                    "sessions": [
                        {
                            "agentSessionId": "sess-first",
                            "projectId": "p1",
                            "contextVersion": 1,
                            "canSubmit": False,
                        },
                        {
                            "agentSessionId": "sess-host",
                            "hostConversationId": "host-main",
                            "projectId": "p1",
                            "contextVersion": 6,
                            "canSubmit": True,
                        },
                    ]
                }
                if tool == "get_agent_sessions"
                else {}
            )
        )
        host_client = self.make_client(
            host_transport, handler=None, host_conversation_id="host-main"
        )
        host_state = host_client.sync_bound_session("p1")
        self.assertEqual(host_state.agent_session_id, "sess-host")
        self.assertEqual(host_state.context_version, 6)
        self.assertTrue(host_state.can_submit)

    def test_h2_cancel_task_failure_keeps_lock_until_verified(self):
        transport = InMemoryMockTransport()
        transport.enqueue_tool_responses(
            "create_and_submit_task",
            [
                {"taskId": "task-cancel-guard-1", "status": "running"},
                {"taskId": "task-cancel-guard-2", "status": "completed"},
            ],
        )
        transport.enqueue_tool_responses(
            "cancel_task",
            [
                {"ok": False, "message": "任务暂无法中止"},
                {"ok": True, "status": "cancelled"},
            ],
        )
        client = self.make_approved_client(transport)
        client.create_and_submit_task(
            policy.build_director_prompt("待取消任务"), poll=False
        )
        self.assertEqual(client.active_task_id, "task-cancel-guard-1")

        # 第一次 cancel_task 返回 ok=False：必须抛 TaskFailedError 且保留串行锁定
        with self.assertRaises(TaskFailedError):
            client.cancel_task("task-cancel-guard-1")
        self.assertEqual(client.active_task_id, "task-cancel-guard-1")
        with self.assertRaises(PolicyViolationError):
            client.create_and_submit_task(
                policy.build_director_prompt("试图并发"), poll=False
            )

        # 第二次 cancel_task 返回 ok=True & status=cancelled：正确解锁并允许下一批提交
        cancel_ok = client.cancel_task("task-cancel-guard-1")
        self.assertTrue(cancel_ok.get("ok"))
        self.assertIsNone(client.active_task_id)
        second = client.create_and_submit_task(
            policy.build_director_prompt("解锁后第二批"), poll=False
        )
        self.assertEqual(second["taskId"], "task-cancel-guard-2")

    def test_export_video_polls_heartbeat_until_terminal_with_single_confirmation(self) -> None:
        transport = InMemoryMockTransport()
        transport.connect()
        transport.enqueue_tool_responses(
            "export_video",
            [
                {
                    "status": "running",
                    "terminal": False,
                    "jobId": "job-exp-1",
                    "progress": 20,
                    "heartbeat": {
                        "pollAfterMs": 1000,
                        "tool": "export_video",
                        "arguments": {
                            "projectId": "proj-exp-1",
                            "requestId": "req-exp-1",
                            "confirmed": True,
                        },
                    },
                },
                {
                    "status": "completed",
                    "terminal": True,
                    "jobId": "job-exp-1",
                    "progress": 100,
                    "outputPath": "D:/out/final.mp4",
                },
            ],
        )
        confirm_count = 0

        def approve(_req: ConfirmationRequest) -> bool:
            nonlocal confirm_count
            confirm_count += 1
            return True

        sleeps: list[float] = []
        client = JianyingMcpClient(
            transport,
            confirmation_handler=approve,
            sleep_fn=sleeps.append,
        )
        res = client.export_video(
            "proj-exp-1",
            title="final",
            directory="D:/out",
            request_id="req-exp-1",
        )
        self.assertTrue(res["terminal"])
        self.assertEqual(res["outputPath"], "D:/out/final.mp4")
        self.assertEqual(confirm_count, 1)
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(len(transport.call_history), 2)
        self.assertEqual(
            transport.call_history[0]["arguments"]["requestId"],
            transport.call_history[1]["arguments"]["requestId"],
        )


class TestInPlaceEditAndHandoff(AdapterTestBase):
    """v0.3.1 中途原地续剪、交接地图与防抖结论 B（全程纯 Mock，0 积分）。"""

    def make_handoff_map(self, *, duplicate_name=False):
        second_name = "clip_02.mp4"
        return {
            "schema_version": HANDOFF_MAP_SCHEMA_VERSION,
            "draft_name": "口播精剪老稿",
            "draft_id": "draft-001",
            "output_dir": str(self.tmp_path),
            "canvas": {"width": 1080, "height": 1920},
            "fps": 60.0,
            "total_duration_sec": 18.5,
            "export_range": {"start_sec": 0.0, "duration_sec": 18.5, "end_sec": 18.5},
            "video_tracks": [
                {
                    "track_index": 0,
                    "name": "main",
                    "visible": True,
                    "segments": [
                        {
                            "segment_index": 0,
                            "segment_id": "seg-main-0",
                            "material_id": "mat-0",
                            "name": "clip_01.mp4",
                            "path": "D:/media/clip_01.mp4",
                            "role": "main",
                            "bucket": "main",
                            "visible": True,
                            "mute": False,
                            "volume": 1.0,
                            "is_backup": False,
                            "source_start_sec": 0.0,
                            "source_duration_sec": 6.0,
                            "source_end_sec": 6.0,
                            "target_start_sec": 0.0,
                            "target_duration_sec": 6.0,
                            "target_end_sec": 6.0,
                        },
                        {
                            "segment_index": 1,
                            "segment_id": "seg-main-1",
                            "material_id": "mat-1",
                            "name": second_name,
                            "path": "D:/media/clip_02.mp4",
                            "role": "main",
                            "bucket": "main",
                            "visible": True,
                            "mute": False,
                            "volume": 1.0,
                            "is_backup": False,
                            "source_start_sec": 1.0,
                            "source_duration_sec": 5.5,
                            "source_end_sec": 6.5,
                            "target_start_sec": 6.0,
                            "target_duration_sec": 5.5,
                            "target_end_sec": 11.5,
                        },
                    ],
                },
                {
                    "track_index": 1,
                    "name": "B-roll对齐轨",
                    "visible": True,
                    "segments": [
                        {
                            "segment_index": 0,
                            "segment_id": "seg-overlay-0",
                            "material_id": "mat-2",
                            "name": second_name if duplicate_name else "broll_01.mp4",
                            "path": (
                                "D:/media/broll_dup.mp4"
                                if duplicate_name
                                else "D:/media/broll_01.mp4"
                            ),
                            "role": "overlay",
                            "bucket": "broll",
                            "visible": True,
                            "mute": True,
                            "volume": 0.0,
                            "is_backup": False,
                            "source_start_sec": 0.0,
                            "source_duration_sec": 2.0,
                            "source_end_sec": 2.0,
                            "target_start_sec": 12.0,
                            "target_duration_sec": 2.0,
                            "target_end_sec": 14.0,
                        }
                    ],
                },
            ],
            "subtitles": [],
            "backup_segments": [],
            "pending_refinements": [],
        }

    def test_stabilize_message_conclusion_b_and_zero_transport(self):
        for token in (
            "-100147",
            "video_stable matrix path escapes the draft root",
            "手动开启",
            "12.1+",
            "防抖 → 推荐",
        ):
            self.assertIn(token, STABILIZE_DISABLED_MESSAGE)

        transport = FakeTransport()
        client = self.make_approved_client(transport)
        with self.assertRaises(PolicyViolationError) as ctx:
            run_clip_stabilization(
                client, "p-stab", clip_desc="片段A", level="推荐", poll=False
            )
        self.assertEqual(str(ctx.exception), STABILIZE_DISABLED_MESSAGE)
        self.assertEqual(transport.call_count, 0)
        self.assertEqual(transport.connect_count, 0)

    def test_load_handoff_map_from_dict_and_file_and_errors(self):
        hm = self.make_handoff_map()
        loaded = load_handoff_map(hm)
        self.assertEqual(loaded["draft_name"], "口播精剪老稿")
        self.assertIs(loaded["video_tracks"], hm["video_tracks"])

        path = self.tmp_path / "handoff_map.json"
        path.write_text(json.dumps(hm, ensure_ascii=False), encoding="utf-8")
        loaded_path = load_handoff_map(str(path))
        self.assertEqual(loaded_path["draft_id"], "draft-001")

        with self.assertRaises(PolicyViolationError) as ctx:
            load_handoff_map(str(self.tmp_path / "missing.json"))
        self.assertIn("未找到 handoff_map 文件", str(ctx.exception))

        bad_json = self.tmp_path / "bad.json"
        bad_json.write_text("{not-json", encoding="utf-8")
        with self.assertRaises(PolicyViolationError) as ctx:
            load_handoff_map(bad_json)
        self.assertIn("不是合法 JSON", str(ctx.exception))

        with self.assertRaises(PolicyViolationError) as ctx:
            load_handoff_map({"draft_name": "缺轨道"})
        self.assertIn("video_tracks", str(ctx.exception))

        with self.assertRaises(PolicyViolationError):
            load_handoff_map(123)

    def test_resolve_handoff_segment_by_id_pair_and_clip_name(self):
        hm = self.make_handoff_map()

        by_id = resolve_handoff_segment(hm, segment_id="seg-main-1")
        self.assertEqual(by_id["track_index"], 0)
        self.assertEqual(by_id["track_name"], "main")
        self.assertEqual(by_id["segment"]["segment_id"], "seg-main-1")
        self.assertIn("轨道 0", by_id["target_desc"])
        self.assertIn("main", by_id["target_desc"])
        self.assertIn("clip_02.mp4", by_id["target_desc"])
        self.assertIn("6.000~11.500s", by_id["target_desc"])
        self.assertIn("1.000~6.500s", by_id["target_desc"])

        by_pair = resolve_handoff_segment(hm, track_index=1, segment_index=0)
        self.assertEqual(by_pair["segment"]["segment_id"], "seg-overlay-0")
        self.assertIn("broll_01.mp4", by_pair["target_desc"])

        by_name = resolve_handoff_segment(hm, clip_name="clip_02.mp4")
        self.assertEqual(by_name["segment"]["segment_id"], "seg-main-1")

        with self.assertRaises(PolicyViolationError) as ctx:
            resolve_handoff_segment(hm, clip_name="no_such.mp4")
        self.assertIn("未找到", str(ctx.exception))

        with self.assertRaises(PolicyViolationError) as ctx:
            resolve_handoff_segment(
                self.make_handoff_map(duplicate_name=True), clip_name="clip_02.mp4"
            )
        message = str(ctx.exception)
        self.assertIn("多条片段", message)
        self.assertIn("track_index", message)
        self.assertIn("segment_id", message)

        with self.assertRaises(PolicyViolationError):
            resolve_handoff_segment(hm)

    def test_compile_in_place_edit_prompt_mixed_ops_and_rules(self):
        hm = self.make_handoff_map()
        replacement_a = self.tmp_path / "new_a.mp4"
        replacement_b = self.tmp_path / "new_b.mp4"
        replacement_a.write_bytes(b"fake")
        replacement_b.write_bytes(b"fake")

        operations = [
            {
                "op": "replace_clip",
                "segment_id": "seg-main-1",
                "replacement_path": str(replacement_a),
                "source_start_sec": 0.5,
                "mute": True,
                "note": "换新镜头",
            },
            {
                "type": "delete_clip",
                "track_index": 1,
                "segment_index": 0,
                "ripple": False,
            },
            {
                "action": "trim_clip",
                "clip_name": "clip_01.mp4",
                "trim_start_sec": 0.5,
                "trim_end_sec": 1.0,
            },
            {
                "op": "add_title",
                "text": "三步搞定",
                "target_start_sec": 1.0,
                "duration_sec": 2.5,
                "top_margin_pct": 12.0,
                "style_hint": "白色加粗",
            },
            {
                "op": "replace_clip",
                "clip_desc": "片段X",
                "replacement_path": str(replacement_a),
                "source_duration_sec": 3.0,
            },
            {
                "op": "replace_clip",
                "clip_desc": "片段Y",
                "replacement_path": str(replacement_b),
                "source_duration_sec": 2.0,
            },
        ]
        prompt, attachments, normalized = compile_in_place_edit_prompt(
            operations, handoff_map=hm
        )
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        for clause in (
            "禁止自动添加段间转场",
            "禁止多轮抽帧复核与反复自检",
            "禁止执行报错后反复重试",
        ):
            self.assertIn(clause, prompt)
        self.assertIn("草稿名「口播精剪老稿」", prompt)
        self.assertIn("画布 1080x1920", prompt)
        self.assertIn("帧率 60fps", prompt)
        self.assertIn("总时长 18.500s", prompt)
        self.assertIn("局部换镜（replace_clip）", prompt)
        self.assertIn("原地替换目标片段", prompt)
        self.assertIn("严禁改动其他轨道和前后片段位置", prompt)
        self.assertIn("局部删除（delete_clip）", prompt)
        self.assertIn("保持原位留空", prompt)
        self.assertIn("防音画错位", prompt)
        self.assertIn("局部删改/修剪入出点（trim_clip）", prompt)
        self.assertIn("trim_start_sec=0.500s", prompt)
        self.assertIn("严禁改动未点名的其他片段", prompt)
        self.assertIn("顶部避脸花字标题（add_title）", prompt)
        self.assertIn("三步搞定", prompt)
        self.assertIn("12%", prompt)
        self.assertIn("避开人物面部", prompt)
        self.assertIn("底部字幕区", prompt)
        self.assertIn("严禁改动任何已有音视频与字幕轨", prompt)
        self.assertIn("白色加粗", prompt)
        self.assertIn("换新镜头", prompt)
        self.assertEqual(len(prompt), len(prompt.strip()))
        self.assertLessEqual(len(prompt), policy.MAX_USER_REQUEST_LEN)
        # 附件按路径去重保序
        self.assertEqual(
            [item["path"] for item in attachments],
            [str(replacement_a), str(replacement_b)],
        )
        self.assertEqual(
            [op["op"] for op in normalized],
            [
                "replace_clip",
                "delete_clip",
                "trim_clip",
                "add_title",
                "replace_clip",
                "replace_clip",
            ],
        )
        self.assertEqual(normalized[0]["source_duration_sec"], 5.5)
        self.assertEqual(normalized[3]["target_end_sec"], 3.5)
        self.assertEqual(ALLOWED_IN_PLACE_EDIT_OPS, {
            "replace_clip", "delete_clip", "trim_clip", "add_title"
        })

    def test_compile_in_place_edit_rejects_title_pct_stabilize_and_attachments(self):
        hm = self.make_handoff_map()
        media = self.make_media_files(11, prefix="edit_attach")

        for pct in (5.0, 9.99, 20.01, 30.0):
            with self.subTest(pct=pct):
                with self.assertRaises(PolicyViolationError) as ctx:
                    compile_in_place_edit_prompt(
                        [
                            {
                                "op": "add_title",
                                "text": "标题",
                                "target_start_sec": 0.0,
                                "duration_sec": 2.0,
                                "top_margin_pct": pct,
                            }
                        ]
                    )
                self.assertIn("top_margin_pct", str(ctx.exception))
                self.assertIn("10", str(ctx.exception))
                self.assertIn("20", str(ctx.exception))

        # 边界值 10.0 / 20.0 允许
        for pct in (TITLE_TOP_MIN_PCT, TITLE_TOP_MAX_PCT):
            with self.subTest(boundary=pct):
                prompt, _, _ = compile_in_place_edit_prompt(
                    [
                        {
                            "op": "add_title",
                            "text": "标题",
                            "target_start_sec": 0.0,
                            "duration_sec": 2.0,
                            "top_margin_pct": pct,
                        }
                    ]
                )
                self.assertIn("10%–20%", prompt)

        with self.assertRaises(PolicyViolationError) as ctx:
            compile_in_place_edit_prompt(
                [
                    {
                        "op": "delete_clip",
                        "clip_desc": "片段A",
                        "stabilize_level": "推荐",
                    }
                ]
            )
        self.assertEqual(str(ctx.exception), STABILIZE_DISABLED_MESSAGE)

        with self.assertRaises(PolicyViolationError) as ctx:
            compile_in_place_edit_prompt([{"op": "video_stabilize"}])
        self.assertEqual(str(ctx.exception), STABILIZE_DISABLED_MESSAGE)

        # 自由文本字段暗夹防抖同样必须被前置拦截（glm-5.4 中危 1 回归）
        for field_case, bad_op in (
            ("note_zh", {"op": "delete_clip", "clip_desc": "片段A", "note": "顺便对该片段开启防抖"}),
            ("note_en", {"op": "delete_clip", "clip_desc": "片段A", "note": "please apply video stabilize"}),
            ("clip_desc", {"op": "delete_clip", "clip_desc": "需要防抖的片段A"}),
            ("style_hint", {"op": "add_title", "text": "标题", "target_start_sec": 0.0, "duration_sec": 2.0, "style_hint": "顺便做画面防抖"}),
            ("text", {"op": "add_title", "text": "开启防抖测试", "target_start_sec": 0.0, "duration_sec": 2.0}),
        ):
            with self.subTest(free_text_bypass=field_case):
                with self.assertRaises(PolicyViolationError) as ctx:
                    compile_in_place_edit_prompt([bad_op])
                self.assertEqual(str(ctx.exception), STABILIZE_DISABLED_MESSAGE)

        with self.assertRaises(PolicyViolationError) as ctx:
            compile_in_place_edit_prompt(
                [{"op": "delete_clip", "clip_desc": "片段A"}],
                extra_notes=["请顺手开启防抖"],
            )
        self.assertEqual(str(ctx.exception), STABILIZE_DISABLED_MESSAGE)

        with self.assertRaises(PolicyViolationError) as ctx:
            compile_broll_route_1_prompt(
                [BrollClipSpec(path=media[0], source_duration_sec=1.0, note="顺便帮主轨开防抖")]
            )
        self.assertEqual(str(ctx.exception), STABILIZE_DISABLED_MESSAGE)

        with self.assertRaises(PolicyViolationError) as ctx:
            compile_in_place_edit_prompt([{"op": "trim_clip", "clip_desc": "A"}])
        self.assertIn("至少需要提供", str(ctx.exception))

        too_many = [
            {
                "op": "replace_clip",
                "clip_desc": f"片段{index}",
                "replacement_path": path,
                "source_duration_sec": 1.0,
            }
            for index, path in enumerate(media, start=1)
        ]
        with self.assertRaises(PolicyViolationError) as ctx:
            compile_in_place_edit_prompt(too_many)
        message = str(ctx.exception)
        self.assertIn("10", message)
        self.assertIn("分批", message)
        self.assertIn("引擎 1", message)

        self.assertEqual(DEFAULT_TITLE_TOP_PCT, 15.0)
        self.assertEqual(ROUTE_1_MAX_BROLL, 10)

    def test_run_in_place_edit_confirmation_gate_and_single_submission(self):
        replacement = self.tmp_path / "new_clip.mp4"
        replacement.write_bytes(b"fake")
        operations = [
            {
                "op": "replace_clip",
                "clip_desc": "片段A",
                "replacement_path": str(replacement),
                "source_duration_sec": 2.0,
            },
            {
                "op": "add_title",
                "text": "标题",
                "target_start_sec": 0.0,
                "duration_sec": 2.0,
            },
        ]

        # 未获确认：零传输
        denied_transport = FakeTransport()
        denied_client = self.make_client(denied_transport, handler=None)
        with self.assertRaises(ConfirmationRequiredError):
            run_in_place_edit(denied_client, "p-edit", operations, poll=False)
        self.assertEqual(denied_transport.call_count, 0)
        self.assertEqual(denied_transport.connect_count, 0)

        # 同意后：仅 1 次 open_and_submit_task，且安全护栏完整
        transport = FakeTransport(
            lambda tool, args, index: (
                {"taskId": "task-edit-1", "status": "completed"}
                if tool == "open_and_submit_task"
                else {}
            )
        )
        client = self.make_approved_client(transport)
        hm_path = self.tmp_path / "handoff_map.json"
        hm_path.write_text(
            json.dumps(self.make_handoff_map(), ensure_ascii=False), encoding="utf-8"
        )
        result = run_in_place_edit(
            client,
            "p-edit",
            operations,
            handoff_map=hm_path,
            project_name="口播精剪老稿",
            estimated_credits="约 50～80 积分",
            poll=False,
        )
        self.assertEqual(tools_called(transport), ["open_and_submit_task"])
        submit_args = transport.calls[0]["args"]
        self.assertEqual(submit_args["kind"], "editor")
        self.assertTrue(submit_args["preserveWindowLayout"])
        self.assertNotIn("skillVersion", submit_args)
        self.assertEqual(submit_args["user_request"], result["director_prompt"])
        self.assertEqual(
            [item["path"] for item in submit_args["attachments"]],
            [str(replacement)],
        )
        self.assertTrue(result["handoff_map_loaded"])
        self.assertEqual(len(result["operations"]), 2)
        self.assertEqual(result["task_result"]["taskId"], "task-edit-1")
        self.assertEqual(result["visual_verify_reminder"], VISUAL_VERIFY_REMINDER)

    def test_execute_broll_route_1_with_handoff_map_context_and_limit(self):
        paths = self.make_media_files(2, prefix="route1_hm")
        items = [
            BrollClipSpec(path=paths[0], source_duration_sec=1.0, target_start_sec=1.0),
            BrollClipSpec(path=paths[1], source_duration_sec=2.0, target_start_sec=4.0),
        ]
        hm = self.make_handoff_map()
        prompt, attachments, specs = compile_broll_route_1_prompt(
            items, handoff_map=hm
        )
        self.assertEqual(len(specs), 2)
        self.assertEqual(len(attachments), 2)
        self.assertIn("草稿名「口播精剪老稿」", prompt)
        self.assertIn("画布 1080x1920", prompt)
        self.assertIn("帧率 60fps", prompt)
        self.assertIn("总时长 18.500s", prompt)
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        self.assertIn("全部 B-roll 强制静音", prompt)

        transport = FakeTransport(
            lambda tool, args, index: (
                {"taskId": "t-broll-hm", "status": "completed"}
                if tool == "open_and_submit_task"
                else {}
            )
        )
        client = self.make_approved_client(transport)
        result = execute_broll_route_1(
            client,
            "p-broll-hm",
            items,
            handoff_map=hm,
            estimated_credits="约 50～80 积分",
            poll=False,
        )
        self.assertEqual(tools_called(transport), ["open_and_submit_task"])
        submit_args = transport.calls[0]["args"]
        self.assertEqual(submit_args["user_request"], result["director_prompt"])
        self.assertEqual(submit_args["kind"], "editor")
        self.assertTrue(submit_args["preserveWindowLayout"])
        self.assertNotIn("skillVersion", submit_args)
        self.assertIn("草稿名「口播精剪老稿」", submit_args["user_request"])

        too_many = [
            BrollClipSpec(path=paths[0], source_duration_sec=1.0)
            for _ in range(11)
        ]
        boom = FakeTransport()
        boom_client = self.make_approved_client(boom)
        with self.assertRaises(PolicyViolationError) as ctx:
            compile_broll_route_1_prompt(too_many, handoff_map=hm)
        self.assertIn("10", str(ctx.exception))
        self.assertIn("路线 3", str(ctx.exception))
        self.assertEqual(boom.call_count, 0)
        with self.assertRaises(PolicyViolationError):
            execute_broll_route_1(boom_client, "p", too_many, handoff_map=hm, poll=False)
        self.assertEqual(boom.call_count, 0)


if __name__ == "__main__":
    unittest.main()
