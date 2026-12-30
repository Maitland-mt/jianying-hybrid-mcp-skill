# -*- coding: utf-8 -*-
"""scripts/mcp_adapter/cli.py 的纯 Mock 单元测试（0 真机连接、0 积分）。

所有写操作与导出测试均使用内存 FakeClient 或 InMemoryMockTransport，
绝不启动真实 node/剪映进程，也不消耗任何剪映积分。
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.mcp_adapter import cli, policy, workflows
from scripts.mcp_adapter.transport import InMemoryMockTransport


SCRIPT_PATH = _ROOT / "scripts" / "mcp_adapter" / "cli.py"


def run_cli(argv, *, client_factory=None, transport_factory=None):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli.main(
            argv,
            client_factory=client_factory,
            transport_factory=transport_factory,
        )
    return code, stdout.getvalue(), stderr.getvalue()


class BoomFactory:
    """一旦被调用即失败的工厂，用于证明 dry-run / 未确认路径零连接。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("不应创建客户端或传输层，也不应连接剪映")


class FakeClient:
    """纯内存客户端替身，记录所有提交与导出调用。"""

    def __init__(
        self,
        *,
        task_result=None,
        export_result=None,
        projects=None,
        raise_on_submit=None,
        raise_on_export=None,
    ) -> None:
        self.task_result = (
            task_result
            if task_result is not None
            else {
                "taskId": "task-001",
                "status": "completed",
                "succeeded": True,
                "terminal": True,
                "finalMessage": "精修完成",
            }
        )
        self.export_result = (
            export_result
            if export_result is not None
            else {"status": "completed", "outputPath": "D:/exports/out.mp4"}
        )
        self.projects = projects
        self.raise_on_submit = raise_on_submit
        self.raise_on_export = raise_on_export
        self.submit_calls = []
        self.export_calls = []
        self.list_calls = []
        self.closed = False

    def list_projects(self, query=None, page_size=20, cursor=None):
        self.list_calls.append(
            {"query": query, "page_size": page_size, "cursor": cursor}
        )
        if self.projects is not None:
            return self.projects
        return {"projects": []}

    def open_and_submit_task(self, project_id, user_request, **kwargs):
        if self.raise_on_submit is not None:
            raise self.raise_on_submit
        self.submit_calls.append(
            {
                "project_id": project_id,
                "user_request": user_request,
                **kwargs,
            }
        )
        return self.task_result

    def export_video(self, project_id, **kwargs):
        if self.raise_on_export is not None:
            raise self.raise_on_export
        self.export_calls.append({"project_id": project_id, **kwargs})
        return self.export_result

    def close(self):
        self.closed = True


class CliTestCase(unittest.TestCase):
    def assert_prompt_red_lines(self, prompt: str) -> None:
        self.assertEqual(policy.validate_director_prompt(prompt), [])
        # 禁抽帧复核（由 policy 导演铁律注入）
        self.assertIn("多轮抽帧", prompt)
        self.assertIn("自检", prompt)
        self.assertIn("禁止多轮抽帧复核与反复自检", prompt)
        # 禁自动转场
        self.assertIn("禁止自动添加段间转场", prompt)
        # 禁新建滤镜层/调节层
        self.assertIn("调节层", prompt)
        self.assertIn("滤镜层", prompt)
        self.assertIn("严禁新建滤镜层或调节层", prompt)
        # 禁改其他片段入出点
        self.assertIn("入出点", prompt)
        self.assertIn("严禁修改任何片段的入出点", prompt)


class TestHelpOutput(CliTestCase):
    def test_script_help_is_clear_chinese_with_credit_and_exposure_notes(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--help"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        output = proc.stdout
        for expected in (
            "estimate",
            "polish",
            "export",
            "积分",
            "18",
            "24",
            "38+",
            "曝光",
            "光感",
            "light_sensation",
            "暂时无法连接剪映",
            "scripts/env_check.py --json",
            "bridge",
        ):
            self.assertIn(expected, output)

    def test_subcommand_help_and_package_import(self):
        self.assertTrue(callable(cli.main))
        self.assertEqual(cli.__name__, "scripts.mcp_adapter.cli")

        polish_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "polish", "--help"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(polish_proc.returncode, 0, polish_proc.stderr)
        for expected in (
            "--project-id",
            "--project-name",
            "--spec-json",
            "--clip-desc",
            "--stabilize-level",
            "--adjust",
            "--dry-run",
            "--confirm",
            "--json",
            "光感",
            "light_sensation",
            "单轮",
        ):
            self.assertIn(expected, polish_proc.stdout)

        export_proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "export", "--help"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(export_proc.returncode, 0, export_proc.stderr)
        for expected in (
            "--project-id",
            "--title",
            "--directory",
            "--resolution",
            "--format",
            "--confirm",
            "--dry-run",
            "--json",
            "0 积分",
        ):
            self.assertIn(expected, export_proc.stdout)

    def test_module_mode_help_works_as_package(self):
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.mcp_adapter.cli", "--help"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("polish", proc.stdout)
        self.assertIn("light_sensation", proc.stdout)


class TestEstimateCommand(CliTestCase):
    def test_estimate_json_tiers_and_exposure_mapping(self):
        code, stdout, stderr = run_cli(["estimate", "--stabilize", "--json"])
        self.assertEqual(code, 0, stderr)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["credits_spent"], 0)
        self.assertIn("18", payload["estimated_credits"])
        tiers = payload["tiers"]
        self.assertIn("18", tiers["zero_history_single_round_stabilize"])
        self.assertIn(
            "24",
            tiers["zero_history_single_round_batch_adjust_1_to_12_params"],
        )
        self.assertIn("38+", tiers["same_project_reuse_session"])
        self.assertIn("曝光", payload["exposure_mapping"])
        self.assertIn("光感", payload["exposure_mapping"])
        self.assertIn("light_sensation", payload["exposure_mapping"])

        code, stdout, _ = run_cli(["estimate", "--adjust", "--json"])
        self.assertEqual(code, 0)
        self.assertIn("24", json.loads(stdout)["estimated_credits"])

        code, stdout, _ = run_cli(["estimate", "--reuse-session", "--json"])
        self.assertEqual(code, 0)
        self.assertIn("38+", json.loads(stdout)["estimated_credits"])

        code, stdout, _ = run_cli(
            ["estimate", "--stabilize", "--adjust", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertIn("24", payload["estimated_credits"])
        self.assertIn("合并", payload["estimated_credits"])

    def test_estimate_text_output_contains_all_tiers_and_mapping(self):
        code, stdout, stderr = run_cli(["estimate"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("0 积分", stdout)
        self.assertIn("18", stdout)
        self.assertIn("24", stdout)
        self.assertIn("38+", stdout)
        self.assertIn("曝光", stdout)
        self.assertIn("光感", stdout)
        self.assertIn("light_sensation", stdout)


class TestPolishCommand(CliTestCase):
    def test_dry_run_batch_preview_zero_connection_and_prompt_constraints(self):
        spec = [
            {
                "clip_desc": "片段A（采访）",
                "stabilize_level": "推荐",
                "adjust": {"曝光": 10, "对比度": 5},
            },
            {
                "clip_desc": "片段B（空镜）",
                "adjust": {"光感": -5},
            },
        ]
        spec = [
            {
                "clip_desc": "片段A（采访）",
                "adjust": {"曝光": 10, "对比度": 5},
            },
            {
                "clip_desc": "片段B（空镜）",
                "adjust": {"光感": -5},
            },
        ]
        boom = BoomFactory()
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-name",
                "测试草稿",
                "--spec-json",
                json.dumps(spec, ensure_ascii=False),
                "--dry-run",
                "--json",
            ],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(boom.calls, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dry_run"])
        self.assertFalse(payload["connected"])
        self.assertEqual(payload["credits_spent"], 0)
        self.assertTrue(payload["merged_single_round"])
        self.assertEqual(payload["clip_count"], 2)
        self.assertEqual(payload["stabilize_clip_count"], 0)
        self.assertEqual(payload["adjust_clip_count"], 2)
        self.assertEqual(payload["adjust_param_count"], 3)
        self.assertIn("24", payload["estimated_credits"])
        self.assertIn("曝光", payload["exposure_mapping"])
        self.assertIn("光感", payload["exposure_mapping"])
        self.assertIn("light_sensation", payload["exposure_mapping"])

        prompt = payload["director_prompt"]
        self.assert_prompt_red_lines(prompt)
        self.assertIn("片段A（采访）", prompt)
        self.assertIn("片段B（空镜）", prompt)
        self.assertIn("曝光=10", prompt)
        self.assertIn("对比度=5", prompt)
        self.assertIn("光感=-5", prompt)
        self.assertIn("单轮", prompt)
        self.assertIn("严禁拆成多轮续聊", prompt)
        self.assertIn("严禁在同一任务内反复重试", prompt)
        self.assertIn("光感（light_sensation）", prompt)
        self.assertEqual(payload["visual_verify_reminder"], workflows.VISUAL_VERIFY_REMINDER)

    def test_polish_stabilize_request_blocked_before_connect(self):
        boom = BoomFactory()
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--clip-desc",
                "片段A",
                "--stabilize-level",
                "推荐",
                "--dry-run",
                "--json",
            ],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("video_stable matrix path escapes the draft root", payload["error"])
        self.assertIn("手动开启", payload["error"])

    def test_dry_run_single_clip_text_mode_and_adjust_comma_tokens(self):
        boom = BoomFactory()
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--clip-desc",
                "片段C",
                "--adjust",
                "曝光=10,饱和度=3",
                "--dry-run",
            ],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(boom.calls, 0)
        self.assertIn("纯预览", stdout)
        self.assertIn("不连接剪映", stdout)
        self.assertIn("不消耗积分", stdout)
        self.assertIn("单轮", stdout)
        self.assertIn("片段C", stdout)
        self.assertIn("曝光=10", stdout)
        self.assertIn("饱和度=3", stdout)
        self.assertIn("光感（light_sensation）", stdout)
        self.assertIn("入出点", stdout)
        self.assertIn("调节层", stdout)

    def test_polish_without_confirm_safely_refused(self):
        boom = BoomFactory()
        argv = [
            "polish",
            "--project-id",
            "pid-1",
            "--clip-desc",
            "片段A",
            "--adjust",
            "曝光=10",
        ]
        code, stdout, stderr = run_cli(
            argv, client_factory=boom, transport_factory=boom
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        self.assertIn("安全拒绝", stderr)
        self.assertIn("--confirm", stderr)
        self.assertIn("--dry-run", stderr)

        code, stdout, stderr = run_cli(
            argv + ["--json"], client_factory=boom, transport_factory=boom
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("--confirm", payload["error"])

    def test_polish_confirm_with_mock_client_submits_one_merged_task(self):
        fake = FakeClient()
        spec = [
            {
                "clip_desc": "片段A",
                "adjust": {"曝光": 10, "对比度": 5},
            },
            {
                "clip_desc": "片段B",
                "adjust": {"光感": -5},
            },
        ]
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--project-name",
                "草稿A",
                "--spec-json",
                json.dumps(spec, ensure_ascii=False),
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(fake.submit_calls), 1)
        call = fake.submit_calls[0]
        self.assertEqual(call["project_id"], "pid-1")
        self.assertTrue(call["detach_conversation"])
        self.assertEqual(call["project_name"], "草稿A")
        self.assertTrue(call["poll"])
        self.assertTrue(call["enforce_director_clauses"])
        self.assertIn("24", call["estimated_credits"])
        self.assert_prompt_red_lines(call["user_request"])
        self.assertIn("片段A", call["user_request"])
        self.assertIn("片段B", call["user_request"])
        self.assertIn("光感（light_sensation）", call["user_request"])
        self.assertTrue(fake.closed)

        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["dry_run"])
        self.assertTrue(payload["merged_single_round"])
        self.assertEqual(payload["project_id"], "pid-1")
        self.assertIn("光感", payload["exposure_mapping"])
        self.assertIn("light_sensation", payload["exposure_mapping"])
        self.assertEqual(payload["task_result"]["taskId"], "task-001")

    def test_polish_confirm_real_client_with_mock_transport_submits_once(self):
        transport = InMemoryMockTransport(auto_connect=False)
        transport.register_tool(
            "open_and_submit_task",
            {"taskId": "task-123", "status": "running"},
        )
        transport.register_tool(
            "get_task",
            {"status": "completed", "finalMessage": "单轮批量完成"},
        )
        spec = [
            {"clip_desc": "片段A", "adjust": {"对比度": 4}},
            {"clip_desc": "片段B", "adjust": {"曝光": 8}},
        ]
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-9",
                "--spec-json",
                json.dumps(spec, ensure_ascii=False),
                "--confirm",
                "--json",
            ],
            transport_factory=lambda: transport,
        )
        self.assertEqual(code, 0, stderr)
        tool_names = [record["tool_name"] for record in transport.call_history]
        self.assertEqual(tool_names, ["open_and_submit_task", "get_task"])
        submit_args = transport.call_history[0]["arguments"]
        self.assertEqual(submit_args["projectId"], "pid-9")
        self.assert_prompt_red_lines(submit_args["user_request"])
        self.assertIn("片段A", submit_args["user_request"])
        self.assertIn("片段B", submit_args["user_request"])
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["task_result"]["status"], "completed")
        self.assertEqual(payload["task_result"]["final_message"], "单轮批量完成")

    def test_polish_project_name_resolution(self):
        fake = FakeClient(
            projects={
                "projects": [
                    {"projectId": "pid-by-name", "name": "我的测试草稿"},
                    {"projectId": "pid-other", "name": "别的草稿"},
                ]
            }
        )
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-name",
                "我的测试草稿",
                "--clip-desc",
                "片段A",
                "--adjust",
                "光感=5",
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(fake.list_calls), 1)
        self.assertEqual(fake.list_calls[0]["query"], "我的测试草稿")
        self.assertEqual(len(fake.submit_calls), 1)
        self.assertEqual(fake.submit_calls[0]["project_id"], "pid-by-name")
        self.assertIn("24", json.loads(stdout)["estimated_credits"])

    def test_invalid_slider_and_out_of_range_values_are_rejected(self):
        boom = BoomFactory()
        cases = [
            (
                ["--adjust", "美颜=10"],
                ("不支持的滑块名称", "美颜"),
            ),
            (
                ["--adjust", "曝光=101"],
                ("越界", "[-100, 100]"),
            ),
            (
                ["--adjust", "对比度=-100.5"],
                ("越界",),
            ),
            (
                ["--adjust", "曝光"],
                ("格式错误",),
            ),
        ]
        for extra_args, expected_fragments in cases:
            with self.subTest(extra_args=extra_args):
                code, stdout, stderr = run_cli(
                    [
                        "polish",
                        "--project-id",
                        "pid-1",
                        "--clip-desc",
                        "片段A",
                        *extra_args,
                        "--dry-run",
                        "--json",
                    ],
                    client_factory=boom,
                    transport_factory=boom,
                )
                self.assertNotEqual(code, 0)
                self.assertEqual(boom.calls, 0)
                payload = json.loads(stdout)
                self.assertFalse(payload["ok"])
                for fragment in expected_fragments:
                    self.assertIn(fragment, payload["error"])

        bad_spec = [
            {"clip_desc": "片段A", "adjust": {"磨皮": 1}},
        ]
        code, stdout, _ = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--spec-json",
                json.dumps(bad_spec, ensure_ascii=False),
                "--dry-run",
                "--json",
            ],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        self.assertIn("不支持的滑块名称", json.loads(stdout)["error"])

        code, stdout, _ = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--spec-json",
                "{not-json",
                "--dry-run",
                "--json",
            ],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("不是合法 JSON", json.loads(stdout)["error"])


class TestExportCommand(CliTestCase):
    def test_export_confirm_gate_and_dry_run(self):
        boom = BoomFactory()
        base = [
            "export",
            "--project-id",
            "pid-1",
            "--title",
            "成片标题",
            "--directory",
            "D:/exports",
            "--resolution",
            "1080P",
            "--format",
            "MP4",
        ]
        code, stdout, stderr = run_cli(
            base, client_factory=boom, transport_factory=boom
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        self.assertIn("安全拒绝", stderr)
        self.assertIn("--confirm", stderr)

        code, stdout, _ = run_cli(
            base + ["--json"], client_factory=boom, transport_factory=boom
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("--confirm", payload["error"])

        code, stdout, stderr = run_cli(
            base + ["--dry-run", "--json"],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(boom.calls, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dry_run"])
        self.assertFalse(payload["connected"])
        self.assertEqual(payload["credits_spent"], 0)
        self.assertEqual(payload["project_id"], "pid-1")
        self.assertEqual(payload["title"], "成片标题")
        self.assertEqual(payload["directory"], "D:/exports")
        self.assertEqual(payload["resolution"], "1080P")
        self.assertEqual(payload["format"], "MP4")

        code, stdout, _ = run_cli(
            base + ["--dry-run"],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertEqual(code, 0)
        self.assertIn("纯预览", stdout)
        self.assertIn("不导出", stdout)
        self.assertIn("0 积分", stdout)
        self.assertIn("D:/exports", stdout)

    def test_export_confirm_with_mock_client_success(self):
        fake = FakeClient(
            export_result={
                "status": "completed",
                "outputPath": "D:/exports/成片标题.mp4",
            }
        )
        code, stdout, stderr = run_cli(
            [
                "export",
                "--project-id",
                "pid-1",
                "--title",
                "成片标题",
                "--directory",
                "D:/exports",
                "--resolution",
                "1080P",
                "--format",
                "MP4",
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(fake.export_calls), 1)
        call = fake.export_calls[0]
        self.assertEqual(call["project_id"], "pid-1")
        self.assertEqual(call["title"], "成片标题")
        self.assertEqual(call["directory"], "D:/exports")
        self.assertEqual(call["resolution"], "1080P")
        self.assertEqual(call["fmt"], "MP4")
        self.assertTrue(fake.closed)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["dry_run"])
        self.assertEqual(payload["credits_spent"], 0)
        self.assertEqual(payload["exported_path"], "D:/exports/成片标题.mp4")

    def test_export_confirm_real_client_with_mock_transport_success(self):
        transport = InMemoryMockTransport(auto_connect=False)
        transport.register_tool(
            "export_video",
            {"status": "completed", "outputPath": "D:/exports/mock.mp4"},
        )
        code, stdout, stderr = run_cli(
            [
                "export",
                "--project-id",
                "pid-2",
                "--title",
                "Mock成片",
                "--directory",
                "D:/exports",
                "--confirm",
                "--json",
            ],
            transport_factory=lambda: transport,
        )
        self.assertEqual(code, 0, stderr)
        tool_names = [record["tool_name"] for record in transport.call_history]
        self.assertEqual(tool_names, ["export_video"])
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["credits_spent"], 0)
        self.assertEqual(payload["exported_path"], "D:/exports/mock.mp4")

    def test_export_relative_directory_rejected(self):
        boom = BoomFactory()
        code, stdout, _ = run_cli(
            [
                "export",
                "--project-id",
                "pid-1",
                "--title",
                "成片",
                "--directory",
                "relative/exports",
                "--dry-run",
                "--json",
            ],
            client_factory=boom,
            transport_factory=boom,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(boom.calls, 0)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("绝对路径", payload["error"])


class TestBridgeErrorGuidance(CliTestCase):
    def assert_bridge_guide(self, text: str) -> None:
        self.assertIn("确认剪映专业版已打开并完全初始化", text)
        self.assertIn("python scripts/env_check.py --json", text)
        self.assertIn("bridge", text)

    def test_bridge_error_exception_gives_friendly_chinese_guide(self):
        fake = FakeClient(
            raise_on_submit=policy.TransportError(
                "暂时无法连接剪映，请稍后重试"
            )
        )
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--clip-desc",
                "片段A",
                "--adjust",
                "曝光=10",
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("暂时无法连接剪映", stderr)
        self.assert_bridge_guide(stderr)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assert_bridge_guide(payload["troubleshooting"])

    def test_bridge_error_response_text_gives_friendly_chinese_guide(self):
        fake = FakeClient(
            task_result={"status": "completed", "text": "暂时无法连接剪映"}
        )
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--clip-desc",
                "片段A",
                "--adjust",
                "光感=5",
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertNotEqual(code, 0)
        self.assert_bridge_guide(stderr)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assert_bridge_guide(payload["troubleshooting"])

    def test_bridge_error_on_export_response_gives_guide(self):
        fake = FakeClient(
            export_result={"status": "completed", "message": "bridge 不可达"}
        )
        code, stdout, stderr = run_cli(
            [
                "export",
                "--project-id",
                "pid-1",
                "--title",
                "成片",
                "--directory",
                "D:/exports",
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertNotEqual(code, 0)
        self.assert_bridge_guide(stderr)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assert_bridge_guide(payload["troubleshooting"])

    def test_non_bridge_policy_error_has_friendly_chinese_message(self):
        fake = FakeClient(
            raise_on_submit=policy.PolicyViolationError("测试策略拦截")
        )
        code, stdout, stderr = run_cli(
            [
                "polish",
                "--project-id",
                "pid-1",
                "--clip-desc",
                "片段A",
                "--adjust",
                "曝光=10",
                "--confirm",
                "--json",
            ],
            client_factory=lambda: fake,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("参数或安全策略校验未通过", stderr)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("测试策略拦截", payload["error"])


if __name__ == "__main__":
    unittest.main()
