#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/plain_draft 开源合规性与 guards.py / plan.py 全边界离线单测。

全部用例离线运行、0 积分、不依赖 temp_media，也不触碰真实剪映草稿目录。
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
