# -*- coding: utf-8 -*-
"""scripts/build_bundle.py 打包与校验单元测试（0 积分）。"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_bundle as bb  # noqa: E402


def _rewrite_zip(
    src: Path,
    dst: Path,
    *,
    replace: dict[str, bytes] | None = None,
    add: dict[str, bytes] | None = None,
    remove: tuple[str, ...] = (),
) -> None:
    replace = replace or {}
    add = add or {}
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename in remove:
                continue
            data = replace[info.filename] if info.filename in replace else zin.read(info.filename)
            zout.writestr(info.filename, data)
        for name, data in add.items():
            zout.writestr(name, data)


class TestBundleMetadata(unittest.TestCase):
    def test_project_constants(self) -> None:
        self.assertEqual(bb.PROJECT_NAME, "jianying-hybrid-mcp-skill")
        self.assertEqual(bb.PROJECT_VERSION, "0.3.2")
        self.assertEqual(bb.DEFAULT_BUNDLE_FILENAME, "jianying-hybrid-mcp-skill-v0.3.2-bundle.zip")
        self.assertEqual(bb.default_bundle_filename(), bb.DEFAULT_BUNDLE_FILENAME)
        self.assertEqual(bb.default_bundle_filename(), "jianying-hybrid-mcp-skill-v0.3.2-bundle.zip")

    def test_arg_parser_default_out(self) -> None:
        parser = bb.build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.out, bb.DEFAULT_BUNDLE_FILENAME)
        self.assertIn("jianying-hybrid-mcp-skill", parser.description or "")
        self.assertIn("0.3.2", parser.description or "")


class TestShouldIncludeEntry(unittest.TestCase):
    def test_whitelist_entries(self) -> None:
        included = (
            "SKILL.md",
            "skills/EDITING_RULES.md",
            "skills/ENV_SETUP.md",
            "skills/presets/short_news.md",
            "skills/presets/scenic.md",
            "skills/presets/default.md",
            "scripts/env_check.py",
            "scripts/brain/asr.py",
            "scripts/brain/frame.py",
            "scripts/brain/motion.py",
            "scripts/mcp_adapter/cli.py",
            "scripts/mcp_adapter/client.py",
            "scripts/plain_draft/engine.py",
            "scripts/plain_draft/snap.py",
            "tests/smoke_test.py",
            "package.json",
            "package-lock.json",
            "requirements.txt",
        )
        for name in included:
            self.assertTrue(bb.should_include_entry(name), f"应收录：{name}")

    def test_blacklist_entries(self) -> None:
        excluded = (
            "AGENTS.md",
            "ARCHITECTURE.md",
            "TASKS.md",
            "LEGACY_AUDIT.md",
            "MCP_CAPABILITY_REPORT.md",
            "docs/mcp_tools_inventory.md",
            "tests/test_skill_docs.py",
            "tests/test_build_bundle.py",
            "tests/test_plain_draft_snap.py",
            "legacy/p0_7_plain_draft_smoke.py",
            "legacy/note.md",
            "scripts/p0_7_plain_draft_smoke.py",
            ".git/config",
            ".gitattributes",
            ".gitignore",
            "node_modules/@capcut/jianying-mcp/package.json",
            "temp_media/sample.mp4",
            "scripts/__pycache__/env_check.cpython-312.pyc",
            "scripts/.gitkeep",
            "tests/.gitkeep",
            ".env",
            "skills/SKILL.md",
            "README_TEST.md",
            "../outside.txt",
            "/abs/path.txt",
        )
        for name in excluded:
            self.assertFalse(bb.should_include_entry(name), f"不应收录：{name}")


class TestEnvSetupContract(unittest.TestCase):
    def test_repo_env_setup_contract(self) -> None:
        env_setup_path = REPO_ROOT / "skills" / "ENV_SETUP.md"
        self.assertTrue(env_setup_path.is_file(), "仓库应存在 skills/ENV_SETUP.md")
        raw = env_setup_path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "ENV_SETUP.md 不允许 UTF-8 BOM")
        self.assertNotIn(b"\r", raw, "ENV_SETUP.md 必须统一 LF 换行")
        text = raw.decode("utf-8")

        for anchor in bb.REQUIRED_ENV_SETUP_ANCHORS:
            self.assertTrue(
                f'id="{anchor}"' in text or f"id='{anchor}'" in text,
                f"ENV_SETUP.md 缺少必要锚点：{anchor!r}",
            )
        for phrase in bb.REQUIRED_ENV_SETUP_PHRASES:
            self.assertIn(phrase, text, f"ENV_SETUP.md 缺少必要说明：{phrase!r}")

        self.assertNotIn("p0_7", text, "ENV_SETUP.md 不应残留 p0_7 旧脚本引用")
        self.assertNotIn("README_TEST.md", text, "ENV_SETUP.md 不应再引用废弃的 README_TEST.md")


class TestBuildAndVerifyBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="capcut_build_bundle_test_"))
        cls.zip_path = cls.tmp_dir / "bundle.zip"
        cls.build_info = bb.build_bundle(
            cls.zip_path,
            ref="HEAD",
            repo_root=REPO_ROOT,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_build_and_verify_current_head(self) -> None:
        self.assertEqual(self.build_info["project_name"], bb.PROJECT_NAME)
        self.assertEqual(self.build_info["version"], bb.PROJECT_VERSION)
        self.assertTrue(self.zip_path.is_file())
        result = bb.verify_bundle(self.zip_path, run_runtime_checks=False)
        self.assertTrue(result["ok"])
        self.assertTrue(result["root_skill_only"])
        self.assertTrue(result["env_setup_utf8_no_bom_lf"])

        with zipfile.ZipFile(self.zip_path, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("SKILL.md", names)
            self.assertIn("skills/ENV_SETUP.md", names)
            self.assertIn("skills/presets/short_news.md", names)
            self.assertIn("skills/presets/scenic.md", names)
            self.assertIn("skills/presets/default.md", names)
            self.assertIn("scripts/brain/motion.py", names)
            self.assertIn("scripts/mcp_adapter/cli.py", names)
            self.assertIn("scripts/plain_draft/snap.py", names)
            self.assertNotIn("README_TEST.md", names)
            self.assertNotIn("skills/SKILL.md", names)
            self.assertIn("tests/smoke_test.py", names)
            self.assertIn("scripts/env_check.py", names)
            self.assertIn("package.json", names)
            self.assertIn("package-lock.json", names)
            self.assertIn("requirements.txt", names)
            self.assertEqual(zf.read("SKILL.md"), (REPO_ROOT / "SKILL.md").read_bytes())
            self.assertEqual(
                zf.read("skills/ENV_SETUP.md"),
                (REPO_ROOT / "skills" / "ENV_SETUP.md").read_bytes(),
            )

            self.assertNotIn("scripts/p0_7_plain_draft_smoke.py", names)
            self.assertNotIn("legacy/p0_7_plain_draft_smoke.py", names)
            self.assertFalse(any(name.startswith("legacy/") for name in names))
            self.assertNotIn("AGENTS.md", names)
            self.assertNotIn("ARCHITECTURE.md", names)
            self.assertNotIn("TASKS.md", names)
            self.assertNotIn("LEGACY_AUDIT.md", names)
            self.assertNotIn("MCP_CAPABILITY_REPORT.md", names)
            self.assertFalse(any(name.startswith("tests/test_") for name in names))
            self.assertFalse(any(name.startswith("docs/") for name in names))
            self.assertFalse(any(name.startswith("node_modules/") for name in names))
            self.assertFalse(any(name.startswith("temp_media/") for name in names))

        # 仓库只保留根目录 SKILL.md，无旧路径 skills/SKILL.md
        self.assertTrue((REPO_ROOT / "SKILL.md").is_file())
        self.assertFalse((REPO_ROOT / "skills" / "SKILL.md").exists())

    def test_extracted_smoke_test_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="capcut_bundle_extract_") as tmp:
            extract_root = Path(tmp)
            with zipfile.ZipFile(self.zip_path, "r") as zf:
                zf.extractall(extract_root)
            self.assertTrue((extract_root / "SKILL.md").is_file())
            self.assertFalse((extract_root / "skills" / "SKILL.md").exists())
            proc = subprocess.run(
                [sys.executable, "tests/smoke_test.py"],
                cwd=str(extract_root),
                capture_output=True,
                check=False,
                timeout=180,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"解压目录 smoke_test.py 退出码非 0\nSTDOUT:\n{proc.stdout.decode('utf-8', errors='replace')}\nSTDERR:\n{proc.stderr.decode('utf-8', errors='replace')}",
            )

    def test_verify_bundle_runtime_checks_pass(self) -> None:
        result = bb.verify_bundle(self.zip_path, run_runtime_checks=True)
        self.assertTrue(result["ok"])
        self.assertTrue(result["runtime_checks"])
        self.assertEqual(result["smoke_test_exit"], 0)
        self.assertEqual(result["env_check_exit"], 0)

    def test_verify_rejects_nested_legacy_skill(self) -> None:
        nested = self.tmp_dir / "nested_skill.zip"
        _rewrite_zip(self.zip_path, nested, add={"skills/SKILL.md": b"# legacy copy\n"})
        with self.assertRaises(bb.BundleVerificationError):
            bb.verify_bundle(nested)

    def test_verify_rejects_missing_top_skill(self) -> None:
        missing = self.tmp_dir / "missing_skill.zip"
        _rewrite_zip(self.zip_path, missing, remove=("SKILL.md",))
        with self.assertRaises(bb.BundleVerificationError):
            bb.verify_bundle(missing)

    def test_verify_rejects_forbidden_entries(self) -> None:
        cases = {
            "with_agents.zip": {"AGENTS.md": b"# dev only\n"},
            "with_readme_test.zip": {"README_TEST.md": b"# deprecated\n"},
            "with_p0_7.zip": {"scripts/p0_7_plain_draft_smoke.py": b"print('legacy')\n"},
            "with_legacy_p0_7.zip": {"legacy/p0_7_plain_draft_smoke.py": b"print('legacy')\n"},
            "with_legacy_dir.zip": {"legacy/note.md": b"# legacy\n"},
            "with_test_py.zip": {"tests/test_evil.py": b"print('test')\n"},
            "with_git.zip": {".git/config": b"[core]\n"},
        }
        for filename, extra in cases.items():
            with self.subTest(extra=list(extra)):
                bad_zip = self.tmp_dir / filename
                _rewrite_zip(self.zip_path, bad_zip, add=extra)
                with self.assertRaises(bb.BundleVerificationError):
                    bb.verify_bundle(bad_zip)

    def test_verify_rejects_bad_env_setup_encoding_or_anchor(self) -> None:
        original = None
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            original = zf.read("skills/ENV_SETUP.md")
        assert original is not None
        cases = {
            "crlf.zip": original.replace(b"\n", b"\r\n"),
            "bom.zip": b"\xef\xbb\xbf" + original,
            "no_anchor.zip": original.replace(b'id="ffmpeg"', b'id="ffmpeg-removed"'),
            "no_hint.zip": original.replace(
                "彻底重启宿主客户端/终端".encode("utf-8"),
                "无需重启".encode("utf-8"),
            ),
        }
        for filename, payload in cases.items():
            with self.subTest(case=filename):
                bad_zip = self.tmp_dir / filename
                _rewrite_zip(self.zip_path, bad_zip, replace={"skills/ENV_SETUP.md": payload})
                with self.assertRaises(bb.BundleVerificationError):
                    bb.verify_bundle(bad_zip)

    def test_verify_rejects_corrupt_zip(self) -> None:
        corrupt = self.tmp_dir / "corrupt.zip"
        corrupt.write_bytes(b"not a zip file")
        with self.assertRaises(bb.BundleVerificationError):
            bb.verify_bundle(corrupt)


if __name__ == "__main__":
    unittest.main()
