#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/plain_draft/register.py 与 register CLI 的离线单测。

全部用例离线运行、0 积分、使用 tempfile.TemporaryDirectory 隔离，
并显式传入 index_path / draft_root，绝不触碰任何真实剪映草稿目录。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plain_draft import cli  # noqa: E402
from scripts.plain_draft import engine  # noqa: E402
from scripts.plain_draft import guards  # noqa: E402
from scripts.plain_draft import register  # noqa: E402


def make_plan(draft_name: str = "登记测试草稿") -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "draft_name": draft_name,
        "canvas": {"width": 1080, "height": 1920},
        "fps": 60.0,
        "video_tracks": [
            {
                "name": "main",
                "segments": [
                    {
                        "path": "media/clip.mp4",
                        "source_start_us": 0,
                        "source_duration_us": 1_000_000,
                        "target_start_us": 0,
                    }
                ],
            }
        ],
        "subtitles": [],
    }


class _RegisterFixtureMixin:
    """临时目录 + 合法明文草稿 + 显式路径隔离的公共夹具。"""

    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)

        running_patcher = mock.patch.object(
            register.guards,
            "assert_jianying_not_running",
            lambda *args, **kwargs: None,
        )
        running_patcher.start()
        self.addCleanup(running_patcher.stop)

        find_patcher = mock.patch.object(
            register.guards,
            "find_draft_root",
            side_effect=AssertionError("测试禁止自动探测真实剪映草稿根目录"),
        )
        find_patcher.start()
        self.addCleanup(find_patcher.stop)

    def _history(self, count: int) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        for index in range(count):
            entries.append(
                {
                    "draft_id": "OLD-DRAFT-ID-{:03d}".format(index),
                    "draft_name": "历史草稿{:03d}".format(index),
                    "draft_fold_path": "D:/OldDrafts/draft_{:03d}".format(index),
                    "draft_cover": "D:/OldDrafts/cover_{:03d}.jpg".format(index),
                    "draft_cloud_purchase_info": "历史私有购买信息-{}".format(index),
                    "draft_cloud_materials": ["历史私有云素材-{}".format(index)],
                    "custom_legacy_field": "LEGACY-PRIVATE-{:03d}".format(index),
                    "tm_duration": 1000 + index,
                }
            )
        return entries

    def _write_index(self, path: Path, payload: object) -> bytes:
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        raw = text.encode("utf-8")
        path.write_bytes(raw)
        return raw

    def _read_index(self, path: Path) -> dict[str, object]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _read_draft_meta(self, draft_dir: Path) -> dict[str, object]:
        return json.loads(
            (draft_dir / "draft_meta_info.json").read_text(encoding="utf-8")
        )

    def _tmp_files(self, directory: Path) -> list[Path]:
        return [p for p in directory.iterdir() if p.name.endswith(".tmp")]

    def _backup_files(self, directory: Path) -> list[Path]:
        return sorted(
            p for p in directory.iterdir() if ".bak_" in p.name
        )

    def _make_env(
        self,
        case_dir: Path,
        *,
        history_count: int = 0,
        index_payload: object | None = None,
        index_bytes: bytes | None = None,
        create_index: bool = True,
        cover: bool = False,
        draft_name: str = "登记测试草稿",
    ) -> types.SimpleNamespace:
        case_dir.mkdir(parents=True, exist_ok=True)
        media_dir = case_dir / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        media_file = media_dir / "clip.mp4"
        media_bytes = b"fake-video-bytes-for-register-test"
        media_file.write_bytes(media_bytes)
        media_key = str(media_file.resolve())
        media_info = {
            "duration_us": 5_000_000,
            "width": 1080,
            "height": 1920,
            "has_audio": True,
            "file_size_bytes": len(media_bytes),
        }

        def prober(abs_path: str) -> dict[str, object]:
            key = str(Path(abs_path).resolve())
            if key != media_key:
                raise guards.MediaProbeError(
                    "未配置模拟探测信息: {}".format(abs_path)
                )
            return dict(media_info)

        root = case_dir / "draft_root"
        root.mkdir(parents=True, exist_ok=True)
        result = engine.build_and_write_draft(
            make_plan(draft_name),
            draft_root=root,
            output_parent=root,
            media_prober=prober,
            base_dir=case_dir,
            verify=True,
        )
        if not result.verified:
            raise AssertionError("测试夹具草稿未通过自校验")
        draft_dir = result.output_dir
        if cover:
            (draft_dir / "draft_cover.jpg").write_bytes(b"fake-jpeg-cover")

        index_path = root / "root_meta_info.json"
        if create_index:
            if index_bytes is not None:
                index_path.write_bytes(index_bytes)
            elif index_payload is not None:
                self._write_index(index_path, index_payload)
            else:
                self._write_index(
                    index_path,
                    {
                        "all_draft_store": self._history(history_count),
                        "root_meta_version": "1.0",
                        "draft_cloud_config": {"keep": True},
                    },
                )

        return types.SimpleNamespace(
            case_dir=case_dir,
            root=root,
            draft_dir=draft_dir,
            index_path=index_path,
            draft_meta=self._read_draft_meta(draft_dir),
            media_file=media_file,
        )


class TestPlainDraftRegisterCore(_RegisterFixtureMixin, unittest.TestCase):
    """register.py 追加、幂等、原子写盘、边界防呆与元数据对齐。"""

    def test_append_after_100_history_entries_preserved(self) -> None:
        env = self._make_env(self.tmp / "append100", history_count=100)
        original_payload = self._read_index(env.index_path)
        original_history = original_payload["all_draft_store"]
        original_bytes = env.index_path.read_bytes()
        self.assertEqual(len(original_history), 100)

        result = register.register_draft_to_index(
            env.draft_dir,
            draft_root=env.root,
            index_path=env.index_path,
            now=datetime(2026, 12, 25, 12, 0, 0),
        )

        self.assertEqual(result.status, "registered")
        self.assertEqual(result.previous_count, 100)
        self.assertEqual(result.new_count, 101)
        self.assertIsNotNone(result.backup_path)
        self.assertTrue(result.backup_path.is_file())
        self.assertEqual(result.backup_path.parent, env.root.resolve())
        self.assertTrue(
            result.backup_path.name.startswith(
                "root_meta_info.json.bak_20261225_120000"
            )
        )
        self.assertEqual(result.backup_path.read_bytes(), original_bytes)

        new_payload = self._read_index(env.index_path)
        new_history = new_payload["all_draft_store"]
        self.assertEqual(len(new_history), 101)
        self.assertEqual(new_history[:100], original_history)
        self.assertEqual(new_history[:100], original_payload["all_draft_store"])
        self.assertIsInstance(new_history[-1], dict)
        self.assertEqual(new_payload["root_meta_version"], "1.0")
        self.assertEqual(new_payload["draft_cloud_config"], {"keep": True})
        self.assertEqual(self._tmp_files(env.root), [])

    def test_metadata_alignment_and_no_history_private_copy(self) -> None:
        env = self._make_env(self.tmp / "metadata", history_count=2)
        original_history = self._read_index(env.index_path)["all_draft_store"]

        result = register.register_draft_to_index(
            env.draft_dir,
            draft_root=env.root,
            index_path=env.index_path,
            now=datetime(2026, 12, 25, 12, 0, 0),
        )
        self.assertEqual(result.status, "registered")

        entry = self._read_index(env.index_path)["all_draft_store"][-1]
        meta = env.draft_meta
        resolved_draft = env.draft_dir.resolve()
        resolved_root = env.root.resolve()

        self.assertEqual(entry["draft_id"], meta["draft_id"])
        self.assertEqual(entry["draft_name"], meta["draft_name"])
        self.assertEqual(entry["tm_duration"], meta["tm_duration"])
        self.assertEqual(entry["tm_draft_create"], meta["tm_draft_create"])
        self.assertEqual(entry["tm_draft_modified"], meta["tm_draft_modified"])
        self.assertEqual(
            entry["draft_timeline_materials_size_"],
            meta["draft_timeline_materials_size_"],
        )
        self.assertEqual(entry["draft_fold_path"], resolved_draft.as_posix())
        self.assertEqual(entry["draft_root_path"], resolved_root.as_posix())
        self.assertEqual(
            entry["draft_json_file"],
            (resolved_draft / "draft_content.json").as_posix(),
        )
        json_file = Path(entry["draft_json_file"])
        self.assertTrue(json_file.is_absolute())
        self.assertEqual(json_file.name, "draft_content.json")
        self.assertTrue(json_file.is_file())
        self.assertEqual(entry["draft_cover"], "")

        # 绝不复制历史条目的私有字段值
        self.assertNotIn("custom_legacy_field", entry)
        self.assertEqual(entry["draft_cloud_purchase_info"], "")
        self.assertEqual(entry["draft_cloud_materials"], [])
        self.assertEqual(entry["draft_cover"], "")
        self.assertNotEqual(entry["draft_id"], original_history[0]["draft_id"])
        self.assertNotEqual(entry["draft_name"], original_history[0]["draft_name"])
        self.assertNotEqual(
            entry["draft_fold_path"], original_history[0]["draft_fold_path"]
        )
        self.assertNotIn(
            original_history[0]["custom_legacy_field"],
            json.dumps(entry, ensure_ascii=False),
        )

    def test_metadata_cover_path_filled_when_cover_exists(self) -> None:
        env = self._make_env(self.tmp / "cover", history_count=1, cover=True)
        result = register.register_draft_to_index(
            env.draft_dir,
            draft_root=env.root,
            index_path=env.index_path,
            now=datetime(2026, 12, 25, 12, 0, 0),
        )
        self.assertEqual(result.status, "registered")
        entry = self._read_index(env.index_path)["all_draft_store"][-1]
        expected_cover = (
            env.draft_dir.resolve() / "draft_cover.jpg"
        ).as_posix()
        self.assertEqual(entry["draft_cover"], expected_cover)
        self.assertTrue(Path(entry["draft_cover"]).is_file())

    def test_repeat_register_skipped_bytes_unchanged_no_new_backup(self) -> None:
        env = self._make_env(self.tmp / "repeat", history_count=100)
        first = register.register_draft_to_index(
            env.draft_dir,
            draft_root=env.root,
            index_path=env.index_path,
            now=datetime(2026, 12, 25, 12, 0, 0),
        )
        self.assertEqual(first.status, "registered")
        bytes_after_first = env.index_path.read_bytes()
        backups_after_first = self._backup_files(env.root)
        self.assertEqual(len(backups_after_first), 1)

        second = register.register_draft_to_index(
            env.draft_dir,
            draft_root=env.root,
            index_path=env.index_path,
            now=datetime(2026, 12, 25, 12, 0, 5),
        )
        self.assertEqual(second.status, "skipped")
        self.assertIsNone(second.backup_path)
        self.assertEqual(second.previous_count, 101)
        self.assertEqual(second.new_count, 101)
        self.assertIn("跳过", second.reason)
        self.assertEqual(env.index_path.read_bytes(), bytes_after_first)
        self.assertEqual(self._backup_files(env.root), backups_after_first)
        self.assertEqual(self._tmp_files(env.root), [])

    def test_duplicate_path_variants_skipped_on_windows(self) -> None:
        base_dir = self.tmp / "variants"
        base_dir.mkdir(parents=True, exist_ok=True)

        variant_names = ["mixed_slashes", "extra_slashes"]
        if os.name == "nt":
            variant_names.append("drive_case")
        else:
            self.skipTest("路径变体测试需要 Windows 盘符路径")

        def make_variant(name: str, raw_path: str) -> str:
            if name == "mixed_slashes":
                parts = raw_path.split("/")
                mixed = parts[0]
                for index, part in enumerate(parts[1:]):
                    separator = "\\" if index % 2 == 0 else "/"
                    mixed += separator + part
                return mixed
            if name == "extra_slashes":
                return raw_path.replace("/", "//")
            if name == "drive_case":
                if len(raw_path) < 2 or raw_path[1] != ":":
                    raise AssertionError("测试路径缺少盘符: {}".format(raw_path))
                return raw_path[0].swapcase() + raw_path[1:]
            raise AssertionError("未知路径变体: {}".format(name))

        for name in variant_names:
            with self.subTest(variant=name):
                case_dir = base_dir / name
                env = self._make_env(case_dir, create_index=False)
                raw_path = env.draft_dir.resolve().as_posix()
                variant = make_variant(name, raw_path)
                self.assertNotEqual(variant, raw_path)

                history = self._history(3)
                history.append(
                    {
                        "draft_id": "VARIANT-EXISTING-ID",
                        "draft_name": "路径变体旧草稿",
                        "draft_fold_path": variant,
                    }
                )
                self._write_index(
                    env.index_path,
                    {
                        "all_draft_store": history,
                        "root_meta_version": "1.0",
                    },
                )
                before_bytes = env.index_path.read_bytes()
                before_backups = self._backup_files(env.root)

                result = register.register_draft_to_index(
                    env.draft_dir,
                    draft_root=env.root,
                    index_path=env.index_path,
                    now=datetime(2026, 12, 25, 12, 0, 0),
                )

                self.assertEqual(result.status, "skipped")
                self.assertIsNone(result.backup_path)
                self.assertEqual(result.previous_count, 4)
                self.assertEqual(result.new_count, 4)
                self.assertEqual(env.index_path.read_bytes(), before_bytes)
                self.assertEqual(self._backup_files(env.root), before_backups)
                self.assertEqual(self._tmp_files(env.root), [])

    def test_atomic_readback_json_loads_error_keeps_original(self) -> None:
        env = self._make_env(self.tmp / "readback_error", history_count=100)
        original_bytes = env.index_path.read_bytes()
        target_id = env.draft_meta["draft_id"]
        real_loads = json.loads

        def failing_loads(text: str, *args: object, **kwargs: object) -> object:
            if (
                isinstance(text, str)
                and '"all_draft_store"' in text
                and target_id in text
            ):
                raise ValueError("mock 回读阶段 json.loads 抛错")
            return real_loads(text, *args, **kwargs)

        with mock.patch.object(
            register.json, "loads", side_effect=failing_loads
        ):
            with self.assertRaises(register.DraftRegisterError):
                register.register_draft_to_index(
                    env.draft_dir,
                    draft_root=env.root,
                    index_path=env.index_path,
                    now=datetime(2026, 12, 25, 12, 0, 0),
                )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._tmp_files(env.root), [])

    def test_atomic_readback_tampered_length_keeps_original(self) -> None:
        env = self._make_env(self.tmp / "readback_len", history_count=100)
        original_bytes = env.index_path.read_bytes()
        target_id = env.draft_meta["draft_id"]
        real_loads = json.loads

        def tampered_length_loads(
            text: str, *args: object, **kwargs: object
        ) -> object:
            data = real_loads(text, *args, **kwargs)
            if (
                isinstance(text, str)
                and '"all_draft_store"' in text
                and target_id in text
            ):
                data["all_draft_store"] = data["all_draft_store"][:-1]
            return data

        with mock.patch.object(
            register.json, "loads", side_effect=tampered_length_loads
        ):
            with self.assertRaises(register.DraftRegisterError):
                register.register_draft_to_index(
                    env.draft_dir,
                    draft_root=env.root,
                    index_path=env.index_path,
                    now=datetime(2026, 12, 25, 12, 0, 0),
                )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._tmp_files(env.root), [])

    def test_atomic_readback_tampered_history_keeps_original(self) -> None:
        env = self._make_env(self.tmp / "readback_history", history_count=100)
        original_bytes = env.index_path.read_bytes()
        target_id = env.draft_meta["draft_id"]
        real_loads = json.loads

        def tampered_history_loads(
            text: str, *args: object, **kwargs: object
        ) -> object:
            data = real_loads(text, *args, **kwargs)
            if (
                isinstance(text, str)
                and '"all_draft_store"' in text
                and target_id in text
            ):
                data["all_draft_store"][0]["draft_name"] = "被篡改的历史条目"
            return data

        with mock.patch.object(
            register.json, "loads", side_effect=tampered_history_loads
        ):
            with self.assertRaises(register.DraftRegisterError):
                register.register_draft_to_index(
                    env.draft_dir,
                    draft_root=env.root,
                    index_path=env.index_path,
                    now=datetime(2026, 12, 25, 12, 0, 0),
                )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._tmp_files(env.root), [])

    def test_atomic_replace_oserror_keeps_original_and_cleans_tmp(self) -> None:
        env = self._make_env(self.tmp / "replace_error", history_count=100)
        original_bytes = env.index_path.read_bytes()

        with mock.patch.object(
            register.os, "replace", side_effect=OSError("mock replace 失败")
        ):
            with self.assertRaises(register.DraftRegisterError):
                register.register_draft_to_index(
                    env.draft_dir,
                    draft_root=env.root,
                    index_path=env.index_path,
                    now=datetime(2026, 12, 25, 12, 0, 0),
                )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._tmp_files(env.root), [])

    # ------------------------------------------------------------ 边界防呆

    def test_missing_index_file_rejected_without_creating(self) -> None:
        env = self._make_env(self.tmp / "missing_index", create_index=False)
        self.assertFalse(env.index_path.exists())

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                env.draft_dir,
                draft_root=env.root,
                index_path=env.index_path,
                now=datetime(2026, 12, 25, 12, 0, 0),
            )

        self.assertFalse(env.index_path.exists())
        self.assertEqual(self._backup_files(env.root), [])
        self.assertEqual(self._tmp_files(env.root), [])

    def test_bom_index_rejected_and_unchanged(self) -> None:
        valid = json.dumps(
            {"all_draft_store": []}, ensure_ascii=False, indent=2
        ).encode("utf-8")
        bom_bytes = b"\xef\xbb\xbf" + valid
        env = self._make_env(
            self.tmp / "bom_index", index_bytes=bom_bytes
        )
        self.assertEqual(env.index_path.read_bytes(), bom_bytes)

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                env.draft_dir,
                draft_root=env.root,
                index_path=env.index_path,
                now=datetime(2026, 12, 25, 12, 0, 0),
            )

        self.assertEqual(env.index_path.read_bytes(), bom_bytes)
        self.assertEqual(self._backup_files(env.root), [])
        self.assertEqual(self._tmp_files(env.root), [])

    def test_invalid_json_index_rejected_and_unchanged(self) -> None:
        bad_bytes = b'{"all_draft_store": ['
        env = self._make_env(
            self.tmp / "invalid_json", index_bytes=bad_bytes
        )

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                env.draft_dir,
                draft_root=env.root,
                index_path=env.index_path,
                now=datetime(2026, 12, 25, 12, 0, 0),
            )

        self.assertEqual(env.index_path.read_bytes(), bad_bytes)
        self.assertEqual(self._backup_files(env.root), [])
        self.assertEqual(self._tmp_files(env.root), [])

    def test_top_level_list_index_rejected_and_unchanged(self) -> None:
        env = self._make_env(
            self.tmp / "top_level_list",
            index_payload=[{"draft_id": "NOT-A-DICT"}],
        )
        original_bytes = env.index_path.read_bytes()

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                env.draft_dir,
                draft_root=env.root,
                index_path=env.index_path,
                now=datetime(2026, 12, 25, 12, 0, 0),
            )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._backup_files(env.root), [])
        self.assertEqual(self._tmp_files(env.root), [])

    def test_missing_all_draft_store_rejected_and_unchanged(self) -> None:
        env = self._make_env(
            self.tmp / "missing_store",
            index_payload={"root_meta_version": "1.0"},
        )
        original_bytes = env.index_path.read_bytes()

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                env.draft_dir,
                draft_root=env.root,
                index_path=env.index_path,
                now=datetime(2026, 12, 25, 12, 0, 0),
            )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._backup_files(env.root), [])
        self.assertEqual(self._tmp_files(env.root), [])

    def test_non_list_all_draft_store_rejected_and_unchanged(self) -> None:
        env = self._make_env(
            self.tmp / "non_list_store",
            index_payload={"all_draft_store": {"0": {"draft_id": "X"}}},
        )
        original_bytes = env.index_path.read_bytes()

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                env.draft_dir,
                draft_root=env.root,
                index_path=env.index_path,
                now=datetime(2026, 12, 25, 12, 0, 0),
            )

        self.assertEqual(env.index_path.read_bytes(), original_bytes)
        self.assertEqual(self._backup_files(env.root), [])
        self.assertEqual(self._tmp_files(env.root), [])

    def test_explicit_paths_isolated_in_tmp_never_autodetect(self) -> None:
        env = self._make_env(self.tmp / "isolated", history_count=1)
        result = register.register_draft_to_index(
            env.draft_dir,
            draft_root=env.root,
            index_path=env.index_path,
            now=datetime(2026, 12, 25, 12, 0, 0),
        )
        self.assertEqual(result.status, "registered")
        tmp_resolved = self.tmp.resolve()
        self.assertEqual(result.draft_root, env.root.resolve())
        self.assertEqual(result.index_path, env.index_path.resolve())
        self.assertEqual(result.draft_dir, env.draft_dir.resolve())
        for path in (result.draft_root, result.index_path, result.draft_dir):
            path.resolve().relative_to(tmp_resolved)
        if result.backup_path is not None:
            result.backup_path.resolve().relative_to(tmp_resolved)
        # 测试夹具已把 find_draft_root 替换为抛错桩，若发生自动探测会直接失败
        with self.assertRaises(AssertionError):
            guards.find_draft_root()


class TestPlainDraftRegisterCli(_RegisterFixtureMixin, unittest.TestCase):
    """cli.py register 子命令 JSON / 文本 / help 集成测试。"""

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
            stderr
        ):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _register_argv(
        self, env: types.SimpleNamespace, *, as_json: bool = True
    ) -> list[str]:
        argv = [
            "register",
            str(env.draft_dir),
            "--draft-root",
            str(env.root),
            "--index-path",
            str(env.index_path),
        ]
        if as_json:
            argv.append("--json")
        return argv

    def test_cli_register_json_registered_then_skipped(self) -> None:
        env = self._make_env(self.tmp / "cli_json", history_count=100)

        code, stdout, stderr = self._run_cli(
            self._register_argv(env, as_json=True)
        )
        self.assertEqual(code, 0, stderr)
        payload = json.loads(stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["status"], "registered")
        self.assertEqual(payload["draft_id"], env.draft_meta["draft_id"])
        self.assertEqual(payload["draft_name"], env.draft_meta["draft_name"])
        self.assertEqual(payload["previous_count"], 100)
        self.assertEqual(payload["new_count"], 101)
        self.assertIsNotNone(payload["backup_path"])
        self.assertTrue(Path(payload["backup_path"]).is_file())
        self.assertEqual(Path(payload["draft_root"]), env.root.resolve())

        bytes_after_first = env.index_path.read_bytes()
        backups_after_first = self._backup_files(env.root)

        code2, stdout2, stderr2 = self._run_cli(
            self._register_argv(env, as_json=True)
        )
        self.assertEqual(code2, 0, stderr2)
        payload2 = json.loads(stdout2)
        self.assertTrue(payload2["ok"])
        self.assertEqual(payload2["status"], "skipped")
        self.assertIsNone(payload2["backup_path"])
        self.assertEqual(payload2["previous_count"], 101)
        self.assertEqual(payload2["new_count"], 101)
        self.assertEqual(env.index_path.read_bytes(), bytes_after_first)
        self.assertEqual(self._backup_files(env.root), backups_after_first)

    def test_cli_register_json_failure_returns_1_ok_false(self) -> None:
        env = self._make_env(self.tmp / "cli_fail", create_index=False)

        code, stdout, stderr = self._run_cli(
            self._register_argv(env, as_json=True)
        )
        self.assertEqual(code, 1)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("error", payload)
        self.assertIn("登记草稿到剪映首页索引失败", payload["error"])
        self.assertIn("登记草稿到剪映首页索引失败", stderr)
        self.assertFalse(env.index_path.exists())

    def test_cli_register_text_mode_success_output(self) -> None:
        env = self._make_env(self.tmp / "cli_text", history_count=2)

        code, stdout, stderr = self._run_cli(
            self._register_argv(env, as_json=False)
        )
        self.assertEqual(code, 0, stderr)
        self.assertIn("草稿登记完成。", stdout)
        self.assertIn("状态：registered", stdout)
        self.assertIn("草稿名：", stdout)
        self.assertIn(env.draft_meta["draft_name"], stdout)
        self.assertIn("索引路径：", stdout)
        self.assertIn("备份路径：", stdout)
        self.assertIn("条目数：登记前 2，登记后 3", stdout)
        self.assertIn("说明：", stdout)
        self.assertEqual(
            len(self._read_index(env.index_path)["all_draft_store"]), 3
        )

    def test_register_help_contains_expected_options(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                cli.main(["register", "--help"])
        self.assertEqual(cm.exception.code, 0)
        help_text = stdout.getvalue()
        for token in ("draft_dir", "--draft-root", "--index-path", "--json"):
            self.assertIn(token, help_text)

    def test_build_help_excludes_register_and_index_path(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                cli.main(["build", "--help"])
        self.assertEqual(cm.exception.code, 0)
        help_text = stdout.getvalue()
        lowered = help_text.lower()
        self.assertIn("--draft-root", help_text)
        self.assertIn("--json", help_text)
        self.assertNotIn("register", lowered)
        self.assertNotIn("auto-register", lowered)
        self.assertNotIn("index-path", lowered)


class TestPlainDraftRegisterGuards(unittest.TestCase):
    """5 道防写坏铁律中存活进程拦截、残稿门禁与同秒备份避让（不屏蔽进程护栏）。"""

    def setUp(self) -> None:
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_obj.cleanup)
        self.tmp = Path(self._tmp_obj.name)
        find_patcher = mock.patch.object(
            register.guards,
            "find_draft_root",
            side_effect=AssertionError("测试禁止自动探测真实剪映草稿根目录"),
        )
        find_patcher.start()
        self.addCleanup(find_patcher.stop)

    def _build_draft(self, case_dir: Path, draft_name: str) -> tuple[Path, Path, Path, Path]:
        case_dir.mkdir(parents=True, exist_ok=True)
        media_dir = case_dir / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        media_file = media_dir / "clip.mp4"
        media_bytes = b"fake-video-bytes-for-guard-test"
        media_file.write_bytes(media_bytes)
        media_key = str(media_file.resolve())

        def prober(abs_path: str) -> dict[str, object]:
            if str(Path(abs_path).resolve()) != media_key:
                raise guards.MediaProbeError("未配置模拟探测信息: {}".format(abs_path))
            return {
                "duration_us": 5_000_000,
                "width": 1080,
                "height": 1920,
                "has_audio": True,
                "file_size_bytes": len(media_bytes),
            }

        root = case_dir / "draft_root"
        root.mkdir(parents=True, exist_ok=True)
        result = engine.build_and_write_draft(
            make_plan(draft_name),
            draft_root=root,
            output_parent=root,
            media_prober=prober,
            base_dir=case_dir,
            verify=True,
        )
        self.assertTrue(result.verified)
        index_path = root / "root_meta_info.json"
        if not index_path.exists():
            index_path.write_text(
                json.dumps(
                    {
                        "all_draft_store": [
                            {
                                "draft_id": "HIST-001",
                                "draft_name": "历史稿",
                                "draft_fold_path": "D:/History/HIST-001",
                            }
                        ]
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return root, result.output_dir, index_path, media_file

    def _backups(self, directory: Path) -> list[Path]:
        return sorted(p for p in directory.iterdir() if ".bak_" in p.name)

    def test_running_jianying_processes_rejected(self) -> None:
        root, draft_dir, index_path, _ = self._build_draft(self.tmp / "proc", "进程测试")
        original = index_path.read_bytes()
        for proc_list in (
            ["explorer.exe", "JianyingPro.exe"],
            ["jianyingpro.exe"],
            ["JianyingProTray.exe"],
            ["JIANYINGPROTRAY.EXE"],
        ):
            with self.subTest(proc_list=proc_list):
                with self.assertRaises(guards.DraftGuardError) as ctx:
                    register.register_draft_to_index(
                        draft_dir,
                        draft_root=root,
                        index_path=index_path,
                        process_lister=lambda items=proc_list: list(items),
                        now=datetime(2026, 12, 25, 13, 0, 0),
                    )
                self.assertIn("托盘", str(ctx.exception))
                self.assertEqual(index_path.read_bytes(), original)
                self.assertEqual(self._backups(root), [])

    def test_broken_draft_missing_settings_rejected(self) -> None:
        root, draft_dir, index_path, _ = self._build_draft(self.tmp / "no_settings", "缺设置")
        (draft_dir / "draft_settings").unlink()
        original = index_path.read_bytes()

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                draft_dir,
                draft_root=root,
                index_path=index_path,
                process_lister=lambda: [],
                now=datetime(2026, 12, 25, 13, 0, 0),
            )
        self.assertEqual(index_path.read_bytes(), original)
        self.assertEqual(self._backups(root), [])

    def test_broken_draft_corrupted_content_rejected(self) -> None:
        root, draft_dir, index_path, _ = self._build_draft(self.tmp / "bad_json", "坏内容")
        (draft_dir / "draft_content.json").write_text("{broken json", encoding="utf-8")
        original = index_path.read_bytes()

        with self.assertRaises(register.DraftRegisterError):
            register.register_draft_to_index(
                draft_dir,
                draft_root=root,
                index_path=index_path,
                process_lister=lambda: [],
                now=datetime(2026, 12, 25, 13, 0, 0),
            )
        self.assertEqual(index_path.read_bytes(), original)
        self.assertEqual(self._backups(root), [])

    def test_broken_draft_missing_media_file_rejected(self) -> None:
        root, draft_dir, index_path, media_file = self._build_draft(
            self.tmp / "missing_media", "缺素材"
        )
        media_file.unlink()
        original = index_path.read_bytes()

        with self.assertRaises(register.DraftRegisterError) as ctx:
            register.register_draft_to_index(
                draft_dir,
                draft_root=root,
                index_path=index_path,
                process_lister=lambda: [],
                now=datetime(2026, 12, 25, 13, 0, 0),
            )
        self.assertIn("素材文件缺失", str(ctx.exception))
        self.assertEqual(index_path.read_bytes(), original)
        self.assertEqual(self._backups(root), [])

    def test_same_second_backup_collision_uses_suffix_01(self) -> None:
        case_dir = self.tmp / "same_sec"
        root, draft1, index_path, _ = self._build_draft(case_dir, "同秒草稿甲")
        bytes_before_first = index_path.read_bytes()
        fixed_now = datetime(2026, 12, 25, 13, 5, 9)

        # 同目录下再生成第二份独立草稿
        media_file = case_dir / "media" / "clip.mp4"
        media_key = str(media_file.resolve())
        media_size = media_file.stat().st_size
        res2 = engine.build_and_write_draft(
            make_plan("同秒草稿乙"),
            draft_root=root,
            output_parent=root,
            media_prober=lambda p: (
                {
                    "duration_us": 5_000_000,
                    "width": 1080,
                    "height": 1920,
                    "has_audio": True,
                    "file_size_bytes": media_size,
                }
                if str(Path(p).resolve()) == media_key
                else (_ for _ in ()).throw(guards.MediaProbeError(p))
            ),
            base_dir=case_dir,
            verify=True,
        )
        draft2 = res2.output_dir

        r1 = register.register_draft_to_index(
            draft1,
            draft_root=root,
            index_path=index_path,
            process_lister=lambda: [],
            now=fixed_now,
        )
        bytes_before_second = index_path.read_bytes()
        r2 = register.register_draft_to_index(
            draft2,
            draft_root=root,
            index_path=index_path,
            process_lister=lambda: [],
            now=fixed_now,
        )

        self.assertEqual(r1.backup_path.name, "root_meta_info.json.bak_20261225_130509")
        self.assertEqual(r2.backup_path.name, "root_meta_info.json.bak_20261225_130509_01")
        self.assertEqual(r1.backup_path.read_bytes(), bytes_before_first)
        self.assertEqual(r2.backup_path.read_bytes(), bytes_before_second)
        self.assertEqual(r1.new_count, 2)
        self.assertEqual(r2.new_count, 3)


if __name__ == "__main__":
    unittest.main()
