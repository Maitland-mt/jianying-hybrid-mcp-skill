#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/plain_draft 开源合规性与 guards.py / plan.py 全边界离线单测。

全部用例离线运行、0 积分、不依赖 temp_media，也不触碰真实剪映草稿目录。
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plain_draft import cli  # noqa: E402
from scripts.plain_draft import guards  # noqa: E402
from scripts.plain_draft import plan as pm  # noqa: E402

PLAIN_DRAFT_DIR = REPO_ROOT / "scripts" / "plain_draft"
INTERNAL_MODULES = {
    "__future__",
    "guards",
    "plan",
    "engine",
    "verifier",
    "cli",
    "plain_draft",
}
FORBIDDEN_THIRD_PARTY = {
    "pyJianYingDraft",
    "PIL",
    "cv2",
    "numpy",
    "requests",
    "aes",
    "AES",
    "Cryptodome",
    "Crypto",
    "cryptography",
    "Fernet",
}
FORBIDDEN_CRYPTO_TOKENS = ("aes", "fernet", "crypto", "decrypt")


def _iter_parser_options(parser: argparse.ArgumentParser) -> list[str]:
    options: list[str] = []
    stack = [parser]
    while stack:
        current = stack.pop()
        for action in current._actions:
            options.extend(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                stack.extend(action.choices.values())
    return options


class TestComplianceAndEncoding(unittest.TestCase):
    """静态审计 scripts/plain_draft/*.py 的开源合规底线。"""

    def _py_files(self) -> list[Path]:
        files = sorted(PLAIN_DRAFT_DIR.glob("*.py"))
        self.assertTrue(files, "scripts/plain_draft 下至少应存在 .py 源文件")
        return files

    def test_all_files_utf8_no_bom_and_lf(self) -> None:
        for path in self._py_files():
            with self.subTest(file=path.name):
                raw = path.read_bytes()
                self.assertFalse(
                    raw.startswith(b"\xef\xbb\xbf"),
                    "{} 不能带 UTF-8 BOM".format(path.name),
                )
                self.assertNotIn(b"\r", raw, "{} 必须是纯 LF 换行".format(path.name))
                raw.decode("utf-8")

    def test_only_stdlib_and_internal_imports(self) -> None:
        allowed = set(sys.stdlib_module_names) | INTERNAL_MODULES
        found_roots: set[str] = set()
        for path in self._py_files():
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        found_roots.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        found_roots.add(node.module.split(".")[0])
        self.assertTrue(found_roots)
        self.assertEqual(
            found_roots - allowed,
            set(),
            "发现非标准库/非包内导入：{}".format(sorted(found_roots - allowed)),
        )
        self.assertEqual(
            found_roots & FORBIDDEN_THIRD_PARTY,
            set(),
            "发现禁止的第三方/加密库导入",
        )
        for forbidden in ("pyJianYingDraft", "PIL", "cv2", "numpy", "requests"):
            self.assertNotIn(forbidden, found_roots)

    def test_no_decrypt_implementation(self) -> None:
        for path in self._py_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            names: list[str] = []
            for node in ast.walk(tree):
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    names.append(node.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        names.append(alias.name)
                        if alias.asname:
                            names.append(alias.asname)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        names.append(node.module)
                    for alias in node.names:
                        names.append(alias.name)
                        if alias.asname:
                            names.append(alias.asname)
            for name in names:
                lowered = name.lower()
                for token in FORBIDDEN_CRYPTO_TOKENS:
                    self.assertNotIn(
                        token,
                        lowered,
                        "{} 中发现疑似解密实现或导入：{}".format(path.name, name),
                    )

    def test_cli_parser_has_no_force_option(self) -> None:
        parser = cli.build_parser()
        options = _iter_parser_options(parser)
        self.assertTrue(options)
        self.assertNotIn("--force", options)
        self.assertEqual(
            [opt for opt in options if "force" in opt.lower()],
            [],
            "cli parser 不允许包含任何 force 覆盖参数",
        )


class TestGuard1RotationAndProbe(unittest.TestCase):
    """guards.py 护栏①：旋转角、显示宽高、封面流过滤与 ffprobe 安全查找。"""

    def _base_video(self, **extra: object) -> dict[str, object]:
        stream: dict[str, object] = {
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "avg_frame_rate": "30/1",
        }
        stream.update(extra)
        return stream

    def _payload(
        self,
        streams: list[dict[str, object]] | None = None,
        duration: str | None = "10.0",
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        if streams is None:
            streams = [self._base_video()]
        payload: dict[str, object] = {"streams": streams}
        if duration is not None:
            payload["format"] = {"duration": duration}
        else:
            payload["format"] = {}
        if extra:
            payload.update(extra)
        return payload

    def test_rotation_90_swaps_dimensions_via_side_data(self) -> None:
        for rotation in (90, -90, 270, -270):
            with self.subTest(rotation=rotation):
                stream = self._base_video(
                    side_data_list=[{"rotation": rotation}]
                )
                result = guards.parse_ffprobe_payload(self._payload([stream]))
                self.assertEqual(result["width"], 1080)
                self.assertEqual(result["height"], 1920)
                self.assertEqual(result["rotation"], float(rotation))

    def test_rotation_90_swaps_dimensions_via_tags_rotate(self) -> None:
        for rotation in (90, -90, 270, -270):
            with self.subTest(rotation=rotation):
                stream = self._base_video(tags={"rotate": str(rotation)})
                result = guards.parse_ffprobe_payload(self._payload([stream]))
                self.assertEqual(result["width"], 1080)
                self.assertEqual(result["height"], 1920)
                self.assertEqual(result["rotation"], float(rotation))

    def test_rotation_0_and_180_do_not_swap(self) -> None:
        for rotation in (0, 180, -180):
            with self.subTest(rotation=rotation):
                stream = self._base_video(
                    side_data_list=[{"rotation": rotation}]
                )
                result = guards.parse_ffprobe_payload(self._payload([stream]))
                self.assertEqual((result["width"], result["height"]), (1920, 1080))

    def test_filter_attached_pic_cover_stream(self) -> None:
        cover = {
            "codec_type": "video",
            "width": 600,
            "height": 600,
            "disposition": {"attached_pic": 1},
        }
        real = self._base_video()
        result = guards.parse_ffprobe_payload(self._payload([cover, real]))
        self.assertEqual((result["width"], result["height"]), (1920, 1080))

    def test_missing_valid_video_or_duration_raises(self) -> None:
        with self.assertRaises(guards.MediaProbeError):
            guards.parse_ffprobe_payload(self._payload([]))
        with self.assertRaises(guards.MediaProbeError):
            guards.parse_ffprobe_payload(
                self._payload([{"codec_type": "audio"}])
            )
        with self.assertRaises(guards.MediaProbeError):
            guards.parse_ffprobe_payload(
                self._payload(
                    [
                        {
                            "codec_type": "video",
                            "width": 1920,
                            "height": 1080,
                            "disposition": {"attached_pic": 1},
                        }
                    ]
                )
            )
        with self.assertRaises(guards.MediaProbeError):
            guards.parse_ffprobe_payload(
                self._payload([self._base_video()], duration=None)
            )
        with self.assertRaises(guards.MediaProbeError):
            guards.parse_ffprobe_payload(
                self._payload([self._base_video()], duration="0")
            )

    def test_has_audio_and_fps_fraction(self) -> None:
        no_audio = guards.parse_ffprobe_payload(self._payload([self._base_video()]))
        self.assertFalse(no_audio["has_audio"])
        with_audio = guards.parse_ffprobe_payload(
            self._payload([self._base_video(), {"codec_type": "audio"}])
        )
        self.assertTrue(with_audio["has_audio"])

        fps_ntsc = guards.parse_ffprobe_payload(
            self._payload(
                [self._base_video(avg_frame_rate="60000/1001")]
            )
        )
        self.assertAlmostEqual(fps_ntsc["fps"], 60000 / 1001, places=6)
        fps_sixty = guards.parse_ffprobe_payload(
            self._payload([self._base_video(avg_frame_rate="60/1")])
        )
        self.assertEqual(fps_sixty["fps"], 60.0)

    def test_is_builtin_jianying_path(self) -> None:
        self.assertTrue(
            guards.is_builtin_jianying_path(
                r"C:\Users\someone\AppData\Local\JianyingPro\Apps\ffprobe.exe"
            )
        )
        self.assertTrue(
            guards.is_builtin_jianying_path("/opt/jianyingpro/bin/ffprobe")
        )
        self.assertFalse(
            guards.is_builtin_jianying_path(r"C:\ffmpeg\bin\ffprobe.exe")
        )
        self.assertFalse(guards.is_builtin_jianying_path(None))
        self.assertFalse(guards.is_builtin_jianying_path(""))

    def test_find_ffprobe_empty_builtin_and_independent_dir(self) -> None:
        with self.assertRaises(guards.MediaProbeError):
            guards.find_ffprobe(path_env="")
        with self.assertRaises(guards.MediaProbeError):
            guards.find_ffprobe(path_env=[""])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            builtin_bin = tmp / "JianyingPro" / "Apps" / "bin"
            builtin_bin.mkdir(parents=True)
            if os.name == "nt":
                (builtin_bin / "ffprobe.exe").write_bytes(b"fake")
            else:
                (builtin_bin / "ffprobe").write_bytes(b"fake")
            with self.assertRaises(guards.MediaProbeError):
                guards.find_ffprobe(path_env=str(builtin_bin))

            independent = tmp / "ffmpeg" / "bin"
            independent.mkdir(parents=True)
            if os.name == "nt":
                expected = independent / "ffprobe.exe"
                expected.write_bytes(b"fake")
            else:
                expected = independent / "ffprobe"
                expected.write_bytes(b"fake")
                os.chmod(expected, 0o755)
            result = guards.find_ffprobe(path_env=str(independent))
            self.assertEqual(Path(result), expected.resolve())


class TestGuard2NoOverwriteAndProcess(unittest.TestCase):
    """guards.py 护栏②：命名校验、唯一草稿名、防覆盖、进程检测与安全删除。"""

    def test_validate_draft_base_name_rejects_invalid(self) -> None:
        for bad in (
            "",
            "   ",
            ".",
            "..",
            "a/b",
            "a\\b",
            "bad:name",
            "bad*name",
            "bad?name",
            'bad"name',
            "bad<name",
            "bad>name",
            "bad|name",
            "bad\x00name",
            "bad\nname",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(guards.DraftGuardError):
                    guards.validate_draft_base_name(bad)
        self.assertEqual(guards.validate_draft_base_name("我的草稿_01"), "我的草稿_01")

    def test_make_unique_draft_name_suffix_and_increment(self) -> None:
        fixed_now = datetime(2026, 1, 2, 3, 4, 5)
        with tempfile.TemporaryDirectory() as tmp_dir:
            parent = Path(tmp_dir)
            first = guards.make_unique_draft_name(
                "my_draft", parent_dir=parent, now=fixed_now
            )
            self.assertEqual(first, "my_draft_20260102_030405")

            (parent / first).mkdir()
            second = guards.make_unique_draft_name(
                "my_draft", parent_dir=parent, now=fixed_now
            )
            self.assertEqual(second, "my_draft_20260102_030405_01")

            (parent / second).mkdir()
            third = guards.make_unique_draft_name(
                "my_draft", parent_dir=parent, now=fixed_now
            )
            self.assertEqual(third, "my_draft_20260102_030405_02")

    def test_prepare_new_draft_dir_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            root = tmp / "drafts_root"
            root.mkdir()

            with self.assertRaises(guards.DraftGuardError):
                guards.prepare_new_draft_dir(root, draft_root=root)

            existing_plain = root / "existing_plain"
            existing_plain.mkdir()
            with self.assertRaises(FileExistsError):
                guards.prepare_new_draft_dir(existing_plain, draft_root=root)

            existing_old = root / "existing_old"
            (existing_old / "Timelines").mkdir(parents=True)
            with self.assertRaises(FileExistsError) as ctx:
                guards.prepare_new_draft_dir(existing_old, draft_root=root)
            self.assertIn("Timelines", str(ctx.exception))

            fresh = root / "fresh_draft"
            created = guards.prepare_new_draft_dir(fresh, draft_root=root)
            self.assertEqual(created, fresh.resolve())
            self.assertTrue(fresh.is_dir())

    def test_running_jianying_processes_case_insensitive(self) -> None:
        running = guards.get_running_jianying_processes(
            process_lister=lambda: [
                "chrome.exe",
                "jianyingpro.exe",
                "JIANYINGPROTRAY.EXE",
            ]
        )
        self.assertEqual(running, ["JianyingPro.exe", "JianyingProTray.exe"])
        with self.assertRaises(guards.DraftGuardError):
            guards.assert_jianying_not_running(
                process_lister=lambda: ["JIANYINGPRO.EXE"]
            )
        with self.assertRaises(guards.DraftGuardError):
            guards.assert_jianying_not_running(
                process_lister=lambda: ["jianyingprotray.exe"]
            )
        self.assertEqual(
            guards.get_running_jianying_processes(
                process_lister=lambda: ["notepad.exe", "explorer.exe"]
            ),
            [],
        )
        guards.assert_jianying_not_running(
            process_lister=lambda: ["notepad.exe"]
        )

    def test_safe_remove_draft_dir_guards_and_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            root = tmp / "draft_root"
            root.mkdir()

            protected = root / "draft_with_timelines"
            (protected / "Timelines").mkdir(parents=True)
            plain = root / "draft_plain"
            plain.mkdir()
            (plain / "note.txt").write_text("hello", encoding="utf-8")
            with_meta = root / "draft_with_meta"
            with_meta.mkdir()
            (with_meta / "root_meta_info.json").write_text("{}", encoding="utf-8")

            # 剪映运行中：即使普通目录也拒绝删除
            with self.assertRaises(guards.DraftGuardError):
                guards.safe_remove_draft_dir(
                    plain,
                    draft_root=root,
                    process_lister=lambda: ["JianyingPro.exe"],
                )
            self.assertTrue(plain.exists())

            not_running = lambda: ["explorer.exe"]  # noqa: E731
            # 草稿根目录本身
            with self.assertRaises(guards.DraftGuardError):
                guards.safe_remove_draft_dir(
                    root, draft_root=root, process_lister=not_running
                )
            self.assertTrue(root.exists())
            # 含 Timelines 的旧草稿
            with self.assertRaises(guards.DraftGuardError):
                guards.safe_remove_draft_dir(
                    protected, draft_root=root, process_lister=not_running
                )
            self.assertTrue(protected.exists())
            # 含 root_meta_info.json 的目录
            with self.assertRaises(guards.DraftGuardError):
                guards.safe_remove_draft_dir(
                    with_meta, draft_root=root, process_lister=not_running
                )
            self.assertTrue(with_meta.exists())

            # 普通明文测试目录允许删除
            guards.safe_remove_draft_dir(
                plain, draft_root=root, process_lister=not_running
            )
            self.assertFalse(plain.exists())

            empty_dir = root / "empty_test_dir"
            empty_dir.mkdir()
            guards.safe_remove_draft_dir(
                empty_dir, draft_root=root, process_lister=not_running
            )
            self.assertFalse(empty_dir.exists())


class TestGuard4DraftStateReadOnly(unittest.TestCase):
    """guards.py 护栏④：草稿状态只读判定，判定前后文件字节完全不变。"""

    def _assert_readonly_state(
        self,
        path: Path,
        expected_state: str,
        has_timelines: bool | None = None,
    ) -> guards.DraftState:
        draft_file = path / "draft_content.json" if path.is_dir() else path
        before = draft_file.read_bytes() if draft_file.is_file() else None
        state = guards.inspect_draft_state(path)
        after = draft_file.read_bytes() if draft_file.is_file() else None
        self.assertEqual(state.state, expected_state)
        self.assertEqual(before, after, "状态判定前后草稿字节必须 100% 不变")
        if has_timelines is not None:
            self.assertEqual(state.has_timelines_dir, has_timelines)
        return state

    def test_plaintext_with_and_without_timelines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            draft_a = tmp / "plain_with_timelines"
            (draft_a / "Timelines").mkdir(parents=True)
            (draft_a / "draft_content.json").write_bytes(
                json.dumps({"name": "demo", "duration": 1000000}).encode("utf-8")
            )
            state_a = self._assert_readonly_state(
                draft_a, guards.DRAFT_PLAINTEXT, has_timelines=True
            )
            self.assertEqual(state_a.size_bytes, (draft_a / "draft_content.json").stat().st_size)

            draft_b = tmp / "plain_without_timelines"
            draft_b.mkdir()
            content_b = b'  \n{"name": "demo"}\n'
            (draft_b / "draft_content.json").write_bytes(content_b)
            self._assert_readonly_state(
                draft_b, guards.DRAFT_PLAINTEXT, has_timelines=False
            )

    def test_encrypted_binary_and_base64(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            binary_draft = tmp / "binary_encrypted"
            binary_draft.mkdir()
            (binary_draft / "draft_content.json").write_bytes(
                b"\xff\xfe\x00\x01\x02cipher-bytes"
            )
            self._assert_readonly_state(
                binary_draft, guards.DRAFT_ENCRYPTED, has_timelines=False
            )

            base64_draft = tmp / "base64_encrypted"
            base64_draft.mkdir()
            base64_payload = (
                b"QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkw"
            )
            (base64_draft / "draft_content.json").write_bytes(base64_payload)
            self._assert_readonly_state(
                base64_draft, guards.DRAFT_ENCRYPTED, has_timelines=False
            )

    def test_corrupted_empty_truncated_and_garbled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cases = {
                "empty": b"",
                "truncated": b'{"name": "demo", "duration": 100',
                "garbled": "###非Base64乱码???@@@".encode("utf-8"),
            }
            for name, content in cases.items():
                with self.subTest(case=name):
                    draft = tmp / name
                    draft.mkdir()
                    (draft / "draft_content.json").write_bytes(content)
                    self._assert_readonly_state(
                        draft, guards.DRAFT_CORRUPTED, has_timelines=False
                    )

    def test_missing_dir_and_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            missing_dir = tmp / "not_exists_at_all"
            state = guards.inspect_draft_state(missing_dir)
            self.assertEqual(state.state, guards.DRAFT_MISSING)

            empty_dir = tmp / "empty_draft_dir"
            empty_dir.mkdir()
            state = guards.inspect_draft_state(empty_dir)
            self.assertEqual(state.state, guards.DRAFT_MISSING)

            # 路径指向不存在的单独文件
            missing_file = tmp / "nope" / "draft_content.json"
            state = guards.inspect_draft_state(missing_file)
            self.assertEqual(state.state, guards.DRAFT_MISSING)


class TestGuard3EditPlanValidator(unittest.TestCase):
    """plan.py 护栏③：edit_plan.json v1.0 正向归一化与反向硬拦截。"""

    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp_obj.name)
        (self.tmp / "a.mp4").write_bytes(b"fake-a")
        (self.tmp / "b.mp4").write_bytes(b"fake-b")
        self.calls: list[str] = []
        self.infos: dict[str, dict[str, object]] = {
            "a.mp4": {
                "duration_us": 10_000_000,
                "width": 1920,
                "height": 1080,
                "fps": 30.0,
                "has_audio": True,
            },
            "b.mp4": {
                "duration_us": 10_000_000,
                "width": 1080,
                "height": 1920,
                "fps": 30.0,
                "has_audio": False,
            },
        }

    def tearDown(self) -> None:
        self._tmp_obj.cleanup()

    def prober(self, abs_path: str) -> dict[str, object]:
        self.calls.append(abs_path)
        name = Path(abs_path).name
        if name not in self.infos:
            raise guards.MediaProbeError("未配置模拟探测信息: {}".format(name))
        return dict(self.infos[name])

    def _segment(self, **overrides: object) -> dict[str, object]:
        segment: dict[str, object] = {
            "path": "a.mp4",
            "source_start_us": 0,
            "source_duration_us": 1_000_000,
            "target_start_us": 0,
        }
        segment.update(overrides)
        return segment

    def _valid_plan(self) -> dict[str, object]:
        return {
            "schema_version": "1.0",
            "draft_name": "demo_draft",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "main",
                    "segments": [self._segment()],
                }
            ],
            "subtitles": [],
        }

    def _subtitle(self, **overrides: object) -> dict[str, object]:
        subtitle: dict[str, object] = {
            "text": "你好世界",
            "target_start_us": 0,
            "target_duration_us": 1_000_000,
        }
        subtitle.update(overrides)
        return subtitle

    def _long_plan(self, duration_us: int = 5_000_000) -> dict[str, object]:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"] = [
            self._segment(source_duration_us=duration_us)
        ]
        return plan

    def _validate(self, plan: dict[str, object]) -> pm.ValidationResult:
        return pm.validate_edit_plan(
            plan, media_prober=self.prober, base_dir=self.tmp
        )

    def _assert_invalid(self, plan: dict[str, object]) -> None:
        result = self._validate(plan)
        self.assertFalse(result.ok)
        self.assertTrue(result.errors)
        self.assertIsNone(result.normalized_plan)
        with self.assertRaises(pm.PlanValidationError):
            pm.validate_or_raise(
                plan, media_prober=self.prober, base_dir=self.tmp
            )

    # ------------------------------------------------------------- 正向用例

    def test_supports_us_and_sec_time_fields(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"] = [
            {
                "name": "main",
                "segments": [
                    self._segment(
                        path="a.mp4",
                        source_start_us=100_000,
                        source_duration_us=1_000_000,
                        target_start_us=0,
                    ),
                    {
                        "path": "b.mp4",
                        "source_start_sec": 0.5,
                        "source_duration_sec": 1.0,
                        "target_start_sec": 1.0,
                    },
                ],
            }
        ]
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        seg1, seg2 = result.normalized_plan["video_tracks"][0]["segments"]
        self.assertEqual(seg1["source_start_us"], 100_000)
        self.assertEqual(seg1["source_duration_us"], 1_000_000)
        self.assertEqual(seg1["target_duration_us"], 1_000_000)
        self.assertEqual(seg2["source_start_us"], 500_000)
        self.assertEqual(seg2["source_duration_us"], 1_000_000)
        self.assertEqual(seg2["target_start_us"], 1_000_000)
        self.assertEqual(seg2["target_duration_us"], 1_000_000)
        self.assertEqual(result.normalized_plan["total_duration_us"], 2_000_000)

    def test_auto_landscape_fill_scale(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"] = [
            self._segment(auto_landscape_fill=True)
        ]
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        norm_seg = result.normalized_plan["video_tracks"][0]["segments"][0]
        self.assertEqual(norm_seg["scale_x"], 3.160494)
        self.assertEqual(norm_seg["scale_y"], 3.160494)

    def test_volume_db_and_mute_normalization(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"] = [
            self._segment(
                path="a.mp4",
                source_duration_us=1_000_000,
                target_start_us=0,
                volume_db=12.0,
            ),
            self._segment(
                path="b.mp4",
                source_duration_us=1_000_000,
                target_start_us=1_000_000,
                volume_db=12.0,
                mute=True,
            ),
        ]
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        seg1, seg2 = result.normalized_plan["video_tracks"][0]["segments"]
        self.assertEqual(seg1["volume"], 3.981072)
        self.assertFalse(seg1["mute"])
        self.assertEqual(seg2["volume"], 0.0)
        self.assertTrue(seg2["mute"])

    def test_media_probe_cache_called_once_for_same_file(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"] = [
            {
                "name": "main",
                "segments": [
                    self._segment(
                        path="a.mp4",
                        source_start_us=0,
                        source_duration_us=1_000_000,
                        target_start_us=0,
                    ),
                    self._segment(
                        path="a.mp4",
                        source_start_us=1_000_000,
                        source_duration_us=1_000_000,
                        target_start_us=1_000_000,
                    ),
                ],
            }
        ]
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(len(self.calls), 1)
        assert result.normalized_plan is not None
        self.assertEqual(
            len(result.normalized_plan["video_tracks"][0]["segments"]), 2
        )
        self.assertEqual(len(result.media_info), 1)

    def test_schema_version_string_and_float_both_pass(self) -> None:
        for version in ("1.0", 1.0):
            with self.subTest(version=version):
                plan = self._valid_plan()
                plan["schema_version"] = version
                result = self._validate(plan)
                self.assertTrue(result.ok, result.errors)
                assert result.normalized_plan is not None
                self.assertEqual(result.normalized_plan["schema_version"], "1.0")
                normalized, media_info = pm.validate_or_raise(
                    plan, media_prober=self.prober, base_dir=self.tmp
                )
                self.assertEqual(normalized["schema_version"], "1.0")
                self.assertIn(str((self.tmp / "a.mp4").resolve()), media_info)

    def test_subtitle_default_transform_y(self) -> None:
        plan = self._valid_plan()
        plan["subtitles"] = [
            {
                "text": "你好世界",
                "target_start_us": 0,
                "target_duration_us": 1_000_000,
            }
        ]
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        sub = result.normalized_plan["subtitles"][0]
        self.assertEqual(sub["text"], "你好世界")
        self.assertEqual(
            sub["transform_y"], pm.DEFAULT_SUBTITLE_TRANSFORM_Y
        )
        self.assertEqual(sub["transform_y"], -0.78)

    # ------------------------------------------------------------- 反向硬拦截

    def test_missing_media_file_rejected(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"] = [self._segment(path="missing.mp4")]
        self._assert_invalid(plan)

    def test_source_range_out_of_bounds_rejected(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"] = [
            self._segment(
                source_start_us=9_500_000, source_duration_us=1_000_000
            )
        ]
        self._assert_invalid(plan)

    def test_main_track_overlap_rejected(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"] = [
            self._segment(
                path="a.mp4",
                source_duration_us=2_000_000,
                target_start_us=0,
            ),
            self._segment(
                path="a.mp4",
                source_duration_us=1_000_000,
                target_start_us=1_000_000,
            ),
        ]
        self._assert_invalid(plan)

    def test_overlay_track_overlap_rejected(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"] = [
            {"name": "main", "segments": [self._segment()]},
            {
                "name": "overlay_1",
                "is_overlay": True,
                "segments": [
                    self._segment(
                        path="b.mp4",
                        source_duration_us=2_000_000,
                        target_start_us=0,
                    ),
                    self._segment(
                        path="b.mp4",
                        source_duration_us=1_000_000,
                        target_start_us=1_000_000,
                    ),
                ],
            },
        ]
        self._assert_invalid(plan)

    def test_subtitle_track_overlap_rejected(self) -> None:
        plan = self._valid_plan()
        plan["subtitles"] = [
            {"text": "第一条", "target_start_us": 0, "target_duration_us": 2_000_000},
            {
                "text": "第二条",
                "target_start_us": 1_000_000,
                "target_duration_us": 1_000_000,
            },
        ]
        self._assert_invalid(plan)

    def test_invalid_fps_rejected(self) -> None:
        for bad_fps in (0, 10, 240, float("nan"), True):
            with self.subTest(fps=bad_fps):
                plan = self._valid_plan()
                plan["fps"] = bad_fps
                self._assert_invalid(plan)

    def test_invalid_canvas_dimensions_rejected(self) -> None:
        for width, height in (
            (100, 1920),
            (1080, 100),
            (99999, 1920),
            (1080, 99999),
        ):
            with self.subTest(width=width, height=height):
                plan = self._valid_plan()
                plan["canvas"] = {"width": width, "height": height}
                self._assert_invalid(plan)

    def test_invalid_volume_db_and_volume_rejected(self) -> None:
        for bad_db in (25.0, -70.0, float("nan")):
            with self.subTest(volume_db=bad_db):
                plan = self._valid_plan()
                plan["video_tracks"][0]["segments"][0]["volume_db"] = bad_db
                self._assert_invalid(plan)
        for bad_volume in (-0.1, 20.0):
            with self.subTest(volume=bad_volume):
                plan = self._valid_plan()
                plan["video_tracks"][0]["segments"][0]["volume"] = bad_volume
                self._assert_invalid(plan)

    def test_invalid_scale_and_transform_rejected(self) -> None:
        for overrides in (
            {"scale": 0.01},
            {"scale": 11.0},
            {"transform_x": 2.5},
            {"transform_y": -3.0},
        ):
            with self.subTest(overrides=overrides):
                plan = self._valid_plan()
                plan["video_tracks"][0]["segments"][0].update(overrides)
                self._assert_invalid(plan)

    def test_invalid_draft_name_rejected(self) -> None:
        for bad_name in ("", "..", "bad/name", "bad:name"):
            with self.subTest(draft_name=bad_name):
                plan = self._valid_plan()
                plan["draft_name"] = bad_name
                self._assert_invalid(plan)

    def test_target_duration_mismatch_rejected(self) -> None:
        plan = self._valid_plan()
        plan["video_tracks"][0]["segments"][0]["target_duration_us"] = 500_000
        self._assert_invalid(plan)

    def test_empty_subtitle_text_rejected(self) -> None:
        for bad_text in ("", "   "):
            with self.subTest(text=bad_text):
                plan = self._valid_plan()
                plan["subtitles"] = [
                    {
                        "text": bad_text,
                        "target_start_us": 0,
                        "target_duration_us": 1_000_000,
                    }
                ]
                self._assert_invalid(plan)

    def test_unknown_or_misspelled_segment_keys_rejected(self) -> None:
        for bad_key, bad_val, expected_hint in (
            ("gain_db", 12.0, "volume_db"),
            ("auto_fill_landscape", True, "auto_landscape_fill"),
            ("mystery_option", 123, "未识别字段"),
        ):
            with self.subTest(bad_key=bad_key):
                plan = self._valid_plan()
                plan["video_tracks"][0]["segments"][0][bad_key] = bad_val
                self._assert_invalid(plan)
                result = self._validate(plan)
                joined = "\n".join(result.errors)
                self.assertIn(bad_key, joined)
                self.assertIn(expected_hint, joined)

    # ------------------------------------------------------------- V0.2-H2 字段

    def test_subtitle_hex_colors_accept_valid_formats(self) -> None:
        valid_colors = (
            "#FFF",
            "#fff",
            "#FFFFFF",
            "#ffffff",
            "#aBcDeF",
            "#000",
            "#123456",
        )
        for field in ("text_color", "border_color"):
            for color in valid_colors:
                with self.subTest(field=field, color=color):
                    plan = self._valid_plan()
                    plan["subtitles"] = [self._subtitle(**{field: color})]
                    result = self._validate(plan)
                    self.assertTrue(result.ok, result.errors)
                    assert result.normalized_plan is not None
                    sub = result.normalized_plan["subtitles"][0]
                    self.assertEqual(sub[field], color)

    def test_subtitle_hex_colors_reject_invalid_formats(self) -> None:
        bad_colors = (
            "red",
            "#12345",
            "#GGGGGG",
            "123456",
            "",
            "#12",
            "#1234",
            "#1234567",
            "#12G",
            None,
            123,
        )
        for field in ("text_color", "border_color"):
            for color in bad_colors:
                with self.subTest(field=field, color=color):
                    plan = self._valid_plan()
                    plan["subtitles"] = [self._subtitle(**{field: color})]
                    self._assert_invalid(plan)
                    result = self._validate(plan)
                    joined = "\n".join(result.errors)
                    self.assertIn(field, joined)
                    self.assertIn("十六进制颜色", joined)

    def test_subtitle_unknown_keys_rejected_with_chinese_error(self) -> None:
        for bad_key, bad_val in (
            ("alignment", 1),
            ("color", "#FFFFFF"),
            ("mystery_option", "x"),
        ):
            with self.subTest(bad_key=bad_key):
                self.assertNotIn(bad_key, pm.ALLOWED_SUBTITLE_KEYS)
                plan = self._valid_plan()
                plan["subtitles"] = [self._subtitle(**{bad_key: bad_val})]
                self._assert_invalid(plan)
                result = self._validate(plan)
                joined = "\n".join(result.errors)
                self.assertIn(bad_key, joined)
                self.assertIn("未识别字段", joined)
                self.assertIn("subtitles[0]", joined)

    def test_segment_visible_optional_bool(self) -> None:
        plan = self._valid_plan()
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        self.assertIs(
            result.normalized_plan["video_tracks"][0]["segments"][0]["visible"],
            True,
        )

        for value in (False, True):
            with self.subTest(visible=value):
                plan = self._valid_plan()
                plan["video_tracks"][0]["segments"][0]["visible"] = value
                result = self._validate(plan)
                self.assertTrue(result.ok, result.errors)
                assert result.normalized_plan is not None
                self.assertIs(
                    result.normalized_plan["video_tracks"][0]["segments"][0][
                        "visible"
                    ],
                    value,
                )

        for bad_value in (0, 1, "false", None, []):
            with self.subTest(bad_value=bad_value):
                plan = self._valid_plan()
                plan["video_tracks"][0]["segments"][0]["visible"] = bad_value
                self._assert_invalid(plan)
                result = self._validate(plan)
                joined = "\n".join(result.errors)
                self.assertIn("visible", joined)
                self.assertIn("布尔值", joined)

    def test_video_track_visible_optional_bool(self) -> None:
        plan = self._valid_plan()
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        self.assertIs(result.normalized_plan["video_tracks"][0]["visible"], True)

        for value in (False, True):
            with self.subTest(visible=value):
                plan = self._valid_plan()
                plan["video_tracks"][0]["visible"] = value
                result = self._validate(plan)
                self.assertTrue(result.ok, result.errors)
                assert result.normalized_plan is not None
                self.assertIs(result.normalized_plan["video_tracks"][0]["visible"], value)

        for bad_value in (0, 1, "false", None, {}):
            with self.subTest(bad_value=bad_value):
                plan = self._valid_plan()
                plan["video_tracks"][0]["visible"] = bad_value
                self._assert_invalid(plan)
                result = self._validate(plan)
                joined = "\n".join(result.errors)
                self.assertIn("visible", joined)
                self.assertIn("布尔值", joined)

    def test_export_range_omitted_or_none_normalizes_to_none(self) -> None:
        omitted = self._long_plan()
        result = self._validate(omitted)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        self.assertIsNone(result.normalized_plan["export_range"])

        explicit_none = self._long_plan()
        explicit_none["export_range"] = None
        result = self._validate(explicit_none)
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        self.assertIsNone(result.normalized_plan["export_range"])

    def test_export_range_sec_and_us_forms_normalized(self) -> None:
        cases = (
            (
                {"start_sec": 1.0, "duration_sec": 2.0},
                {"start_us": 1_000_000, "duration_us": 2_000_000},
            ),
            (
                {"start_us": 500_000, "end_us": 2_500_000},
                {"start_us": 500_000, "duration_us": 2_000_000},
            ),
            (
                {"start_sec": 0.25, "end_sec": 1.75},
                {"start_us": 250_000, "duration_us": 1_500_000},
            ),
        )
        for export_range, expected in cases:
            with self.subTest(export_range=export_range):
                plan = self._long_plan()
                plan["export_range"] = export_range
                result = self._validate(plan)
                self.assertTrue(result.ok, result.errors)
                assert result.normalized_plan is not None
                self.assertEqual(result.normalized_plan["export_range"], expected)
                self.assertEqual(set(result.normalized_plan["export_range"]), {"start_us", "duration_us"})

    def test_export_range_invalid_forms_rejected(self) -> None:
        cases = (
            ([], "必须是对象"),
            ("bad", "必须是对象"),
            (123, "必须是对象"),
            (
                {"start_us": 0, "duration_us": 1_000_000, "fps": 30},
                "未识别字段",
            ),
            (
                {"start_us": 0, "duration_us": 1_000_000, "end_us": 1_000_000},
                "不能同时提供 duration 与 end",
            ),
            ({"start_us": 0}, "缺少 duration"),
            ({"start_sec": 0.0}, "缺少 duration"),
            ({"start_us": -1, "duration_us": 1_000_000}, "start 必须 >= 0"),
            ({"start_sec": -0.5, "duration_sec": 1.0}, "start 必须 >= 0"),
            ({"start_us": 0, "duration_us": 0}, "duration 必须 > 0"),
            ({"start_us": 0, "duration_sec": -1.0}, "duration 必须 > 0"),
            ({"start_us": 1_000_000, "end_us": 1_000_000}, "end 必须大于 start"),
            ({"start_us": 2_000_000, "end_us": 1_000_000}, "end 必须大于 start"),
            (
                {"start_us": 4_500_000, "duration_us": 1_000_000},
                "超出总时长",
            ),
            (
                {"start_us": 4_500_000, "end_us": 6_000_000},
                "超出总时长",
            ),
        )
        for export_range, expected_hint in cases:
            with self.subTest(export_range=export_range):
                plan = self._long_plan()
                plan["export_range"] = export_range
                self._assert_invalid(plan)
                result = self._validate(plan)
                joined = "\n".join(result.errors)
                self.assertIn("export_range", joined)
                self.assertIn(expected_hint, joined)

    # ------------------------------------------------------------- V0.2-P4 非阻塞提示

    def _subtitle_warnings(self, result: pm.ValidationResult) -> list[str]:
        return [w for w in result.warnings if "字幕样式" in w]

    def _fps_warnings(self, result: pm.ValidationResult) -> list[str]:
        return [w for w in result.warnings if "帧率模式" in w]

    def _backup_warnings(self, result: pm.ValidationResult) -> list[str]:
        return [w for w in result.warnings if "未检测到默认备选布局" in w]

    def test_warning_subtitle_style_and_split(self) -> None:
        cases = (
            ("omit_both", {}),
            ("omit_font_size", {"transform_y": -0.55}),
            ("omit_transform_y", {"font_size": 10.0}),
            (
                "long_text",
                {
                    "text": "一二三四五六七八九十一二三四五",
                    "font_size": 10.0,
                    "transform_y": -0.55,
                },
            ),
            (
                "ascii_comma",
                {"text": "你好,世界", "font_size": 10.0, "transform_y": -0.55},
            ),
            (
                "chinese_comma",
                {"text": "你好，世界", "font_size": 10.0, "transform_y": -0.55},
            ),
        )
        for name, overrides in cases:
            with self.subTest(case=name):
                plan = self._valid_plan()
                plan["subtitles"] = [self._subtitle(**overrides)]
                result = self._validate(plan)
                self.assertTrue(result.ok, result.errors)
                self.assertEqual(len(self._subtitle_warnings(result)), 1)
                self.assertIn("预设字幕默认值", self._subtitle_warnings(result)[0])

    def test_warning_fps_mode_majority_high_fps(self) -> None:
        self.infos["a.mp4"]["fps"] = 60.0
        plan = self._valid_plan()
        plan["fps"] = 30
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        fps_warnings = self._fps_warnings(result)
        self.assertEqual(len(fps_warnings), 1)
        self.assertIn("60fps", fps_warnings[0])

        # 一半高帧率不构成“严格超过一半”，不应触发
        plan_half = self._valid_plan()
        plan_half["fps"] = 30
        plan_half["video_tracks"][0]["segments"] = [
            self._segment(
                path="a.mp4",
                source_start_us=0,
                source_duration_us=1_000_000,
                target_start_us=0,
            ),
            self._segment(
                path="b.mp4",
                source_start_us=0,
                source_duration_us=1_000_000,
                target_start_us=1_000_000,
            ),
        ]
        half_result = self._validate(plan_half)
        self.assertTrue(half_result.ok, half_result.errors)
        self.assertEqual(self._fps_warnings(half_result), [])

    def test_warning_backup_layout_absent(self) -> None:
        result = self._validate(self._valid_plan())
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(len(self._backup_warnings(result)), 1)
        self.assertIn("visible: false", self._backup_warnings(result)[0])

        # 有 export_range 但右侧无备用片段，仍提示
        plan = self._long_plan()
        plan["export_range"] = {"start_us": 0, "duration_us": 2_000_000}
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(len(self._backup_warnings(result)), 1)

        # 片段 visible=False 视为已具备备选布局
        plan_hidden_seg = self._valid_plan()
        plan_hidden_seg["video_tracks"][0]["segments"][0]["visible"] = False
        result = self._validate(plan_hidden_seg)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(self._backup_warnings(result), [])

    def test_clean_plan_has_zero_warnings(self) -> None:
        plan = self._valid_plan()
        plan["fps"] = 30
        plan["subtitles"] = [
            self._subtitle(
                text="今日要闻",
                font_size=10.0,
                transform_y=-0.55,
            )
        ]
        plan["video_tracks"].append(
            {
                "name": "backup",
                "is_overlay": True,
                "visible": False,
                "segments": [
                    self._segment(
                        path="b.mp4",
                        source_start_us=0,
                        source_duration_us=1_000_000,
                        target_start_us=0,
                    )
                ],
            }
        )
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        # V0.3-P3：未传 --motion-report 时仅允许出现 1 条非阻塞催跑轻告警
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("--motion-report", result.warnings[0])

    def test_clean_plan_post_export_range_clip_has_zero_warnings(self) -> None:
        plan = self._valid_plan()
        plan["fps"] = 30
        plan["subtitles"] = []
        plan["video_tracks"][0]["segments"] = [
            self._segment(
                path="a.mp4",
                source_start_us=0,
                source_duration_us=1_000_000,
                target_start_us=0,
            ),
            self._segment(
                path="a.mp4",
                source_start_us=1_000_000,
                source_duration_us=1_000_000,
                target_start_us=2_000_000,
            ),
        ]
        plan["export_range"] = {"start_us": 0, "duration_us": 1_000_000}
        result = self._validate(plan)
        self.assertTrue(result.ok, result.errors)
        # V0.3-P3：未传 --motion-report 时仅允许出现 1 条非阻塞催跑轻告警
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("--motion-report", result.warnings[0])


class TestCliValidateJsonContract(unittest.TestCase):
    """cli.py validate --json 的 next_action 协议契约。"""

    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)
        (self.tmp / "a.mp4").write_bytes(b"fake-a")

    def prober(self, abs_path: str) -> dict[str, object]:
        name = Path(abs_path).name
        if name != "a.mp4":
            raise guards.MediaProbeError("未配置模拟探测信息: {}".format(name))
        return {
            "duration_us": 10_000_000,
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "has_audio": True,
        }

    def _plan(self) -> dict[str, object]:
        return {
            "schema_version": "1.0",
            "draft_name": "cli契约草稿",
            "canvas": {"width": 1080, "height": 1920},
            "fps": 30,
            "video_tracks": [
                {
                    "name": "main",
                    "segments": [
                        {
                            "path": "a.mp4",
                            "source_start_us": 0,
                            "source_duration_us": 1_000_000,
                            "target_start_us": 0,
                        }
                    ],
                }
            ],
            "subtitles": [],
        }

    def _run_validate_json(self, plan: dict[str, object]) -> tuple[int, dict[str, object]]:
        plan_path = self.tmp / "plan.json"
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                code = cli.main(
                    [
                        "validate",
                        str(plan_path),
                        "--base-dir",
                        str(self.tmp),
                        "--json",
                    ]
                )
        return code, json.loads(stdout.getvalue())

    def test_valid_plan_json_ends_with_exact_next_action(self) -> None:
        code, payload = self._run_validate_json(self._plan())
        self.assertEqual(code, 0)
        self.assertIs(payload["ok"], True)
        self.assertEqual(list(payload.keys())[-1], "next_action")
        self.assertEqual(
            payload["next_action"],
            "STOP_IF_UNCONFIRMED: 若你尚未向用户展示确认卡并获明确同意，请立即停止调用工具、"
            "发方案摘要等待确认；若用户在上一轮已明确确认本方案且本次校验 0 错误，"
            "请直接执行 cli.py build，严禁重复要求确认。",
        )
        self.assertNotIn("STOP_TOOL_LOOP", payload["next_action"])

    def test_invalid_plan_json_omits_next_action(self) -> None:
        plan = self._plan()
        plan["video_tracks"][0]["segments"][0]["path"] = "missing.mp4"
        code, payload = self._run_validate_json(plan)
        self.assertEqual(code, 1)
        self.assertIs(payload["ok"], False)
        self.assertNotIn("next_action", payload)
        self.assertTrue(payload["errors"])

    def test_build_json_includes_delivery_checklist(self) -> None:
        plan_path = self.tmp / "build_plan.json"
        plan_path.write_text(
            json.dumps(self._plan(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        out_dir = self.tmp / "cli_build_out"
        out_dir.mkdir()
        root_dir = self.tmp / "cli_build_root"
        root_dir.mkdir()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                code = cli.main(
                    [
                        "build",
                        str(plan_path),
                        "--base-dir",
                        str(self.tmp),
                        "--output-parent",
                        str(out_dir),
                        "--draft-root",
                        str(root_dir),
                        "--json",
                    ]
                )
        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertIs(payload["ok"], True)
        checklist = payload["delivery_checklist"]
        self.assertIsInstance(checklist, list)
        self.assertEqual(len(checklist), 3)
        for item in checklist:
            self.assertIsInstance(item, str)
            self.assertTrue(item.strip())
        self.assertIn("EV", checklist[0])
        self.assertIn("帧", checklist[0])
        self.assertIn("Engine 2", checklist[0])
        self.assertIn("积分", checklist[0])
        self.assertIn("转场", checklist[1])
        self.assertIn("BGM", checklist[1])
        self.assertIn("register", checklist[2])
        self.assertIn("退出", checklist[2])
        self.assertIn("同意", checklist[2])

    def test_build_plain_text_includes_delivery_checklist(self) -> None:
        plan_path = self.tmp / "build_plain_plan.json"
        plan_path.write_text(
            json.dumps(self._plan(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        out_dir = self.tmp / "cli_build_plain_out"
        out_dir.mkdir()
        root_dir = self.tmp / "cli_build_plain_root"
        root_dir.mkdir()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                code = cli.main(
                    [
                        "build",
                        str(plan_path),
                        "--base-dir",
                        str(self.tmp),
                        "--output-parent",
                        str(out_dir),
                        "--draft-root",
                        str(root_dir),
                    ]
                )
        self.assertEqual(code, 0, stderr.getvalue())
        output = stdout.getvalue()
        self.assertIn("校验状态：", output)
        self.assertIn("交付提醒（共 3 项）：", output)
        for index, item in enumerate(cli.DELIVERY_CHECKLIST, start=1):
            self.assertIn("{}. {}".format(index, item), output)
        self.assertIn("EV", output)
        self.assertIn("Engine 2", output)
        self.assertIn("转场", output)
        self.assertIn("BGM", output)
        self.assertIn("register", output)
        self.assertIn("mcp_adapter/cli.py polish", output)
        self.assertIn("待精修片段：无", output)

    def test_v03_h2_subtitle_visible_and_motion_warnings_non_blocking(self) -> None:
        plan = self._plan()
        plan["subtitles_visible"] = False
        plan["subtitles"] = [
            {
                "text": "结构条A",
                "target_start_us": 0,
                "target_duration_us": 1_000_000,
                "font_size": 10.0,
                "transform_y": -0.55,
                "visible": False,
            }
        ]
        plan["video_tracks"][0]["segments"] = [
            {
                "path": "a.mp4",
                "source_start_us": 0,
                "source_duration_us": 1_000_000,
                "target_start_us": 0,
                "motion": "pan_left",
                "motion_magnitude": "strong",
                "needs_stabilize": True,
            },
            {
                "path": "a.mp4",
                "source_start_us": 1_000_000,
                "source_duration_us": 1_000_000,
                "target_start_us": 1_000_000,
                "motion": "pan_right",
                "motion_magnitude": "static",
                "exposure_delta_ev": 0.8,
            },
        ]
        result = pm.validate_edit_plan(
            plan, media_prober=self.prober, base_dir=self.tmp
        )
        self.assertTrue(result.ok, result.errors)
        assert result.normalized_plan is not None
        self.assertIs(result.normalized_plan["subtitles_visible"], False)
        self.assertIs(result.normalized_plan["subtitles"][0]["visible"], False)
        joined_warnings = "\n".join(result.warnings)
        self.assertIn("运镜衔接提示", joined_warnings)
        self.assertIn("pan_left → pan_right", joined_warnings)
        self.assertIn("运动衔接提示", joined_warnings)

    def test_v03_h2_build_pending_refinements_dual_mode(self) -> None:
        plan = self._plan()
        plan["video_tracks"][0]["segments"] = [
            {
                "path": "a.mp4",
                "source_start_us": 0,
                "source_duration_us": 1_000_000,
                "target_start_us": 0,
                "name": "抖动镜头",
                "needs_stabilize": True,
                "exposure_alert": "absolute",
            }
        ]
        plan_path = self.tmp / "pending_plan.json"
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        out_dir = self.tmp / "pending_out"
        out_dir.mkdir()
        root_dir = self.tmp / "pending_root"
        root_dir.mkdir()

        stdout_json = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout_json):
                code = cli.main(
                    [
                        "build",
                        str(plan_path),
                        "--base-dir",
                        str(self.tmp),
                        "--output-parent",
                        str(out_dir),
                        "--draft-root",
                        str(root_dir),
                        "--json",
                    ]
                )
        self.assertEqual(code, 0)
        payload = json.loads(stdout_json.getvalue())
        self.assertIs(payload["ok"], True)
        self.assertEqual(len(payload["pending_refinements"]), 1)
        item = payload["pending_refinements"][0]
        self.assertEqual(item["name"], "抖动镜头")
        self.assertTrue(any("needs_stabilize" in r for r in item["reasons"]))
        self.assertTrue(any("exposure_alert" in r for r in item["reasons"]))

        stdout_text = io.StringIO()
        with mock.patch.object(pm, "probe_media", side_effect=self.prober):
            with contextlib.redirect_stdout(stdout_text):
                code = cli.main(
                    [
                        "build",
                        str(plan_path),
                        "--base-dir",
                        str(self.tmp),
                        "--output-parent",
                        str(out_dir),
                        "--draft-root",
                        str(root_dir),
                    ]
                )
        self.assertEqual(code, 0)
        output = stdout_text.getvalue()
        self.assertIn("待精修片段（共 1 个）", output)
        self.assertIn("抖动镜头", output)
        self.assertIn("python scripts/mcp_adapter/cli.py polish", output)


if __name__ == "__main__":
    unittest.main()
