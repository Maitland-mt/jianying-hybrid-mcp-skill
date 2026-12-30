#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/env_check.py 的离线单元测试（纯 Python 标准库 unittest + tempfile）。

所有与真实机器相关的依赖（PATH、剪映安装目录、Bridge 发现文件、进程存活探测）
全部通过临时目录和注入函数隔离，不触碰真实剪映、真实安装目录或草稿内容。
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import env_check as ec  # noqa: E402

SCRIPT_PATH = REPO_ROOT / "scripts" / "env_check.py"
EXPECTED_KEYS = [
    "ffmpeg",
    "package_lock",
    "python",
    "node",
    "jianying_version",
    "bridge",
    "optional_python_deps",
]
EXPECTED_ANCHORS = {
    "skills/ENV_SETUP.md#ffmpeg",
    "skills/ENV_SETUP.md#python-deps",
    "skills/ENV_SETUP.md#package-lock",
    "skills/ENV_SETUP.md#jianying",
    "skills/ENV_SETUP.md#bridge",
}
EXPECTED_MCP_RULE = "严禁直挂宿主 MCP，仅经 scripts/mcp_adapter/ 调用"


def _configure_ini(local_appdata: Path, version: str, section: str = "jianyingpro") -> Path:
    apps = Path(local_appdata) / "JianyingPro" / "Apps"
    apps.mkdir(parents=True, exist_ok=True)
    ini = apps / "Configure.ini"
    ini.write_text(f"[{section}]\ncurrent_version={version}\n", encoding="utf-8")
    return ini


def _write_package(root: Path, deps: dict | None, installed_version: str | None = None) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pkg = {"name": "fixture", "version": "0.1.0", "private": True}
    if deps is not None:
        pkg["dependencies"] = deps
    pkg_path = root / "package.json"
    pkg_path.write_text(json.dumps(pkg, ensure_ascii=False), encoding="utf-8")
    if installed_version is not None:
        mod_dir = root / "node_modules" / "@capcut" / "jianying-mcp"
        mod_dir.mkdir(parents=True, exist_ok=True)
        (mod_dir / "package.json").write_text(
            json.dumps({"name": ec.EXPECTED_MCP_PKG, "version": installed_version}),
            encoding="utf-8",
        )
    return pkg_path


def _seven_ok_checks() -> list[ec.CheckResult]:
    return [ec.CheckResult(key, ec.TITLES[key], ec.STATUS_OK, "ok") for key in EXPECTED_KEYS]


class TestConstants(unittest.TestCase):
    def test_constants_locked(self):
        self.assertEqual(ec.BASELINE_JIANYING_VERSION, "12.1.0.15067")
        self.assertEqual(ec.MIN_JIANYING_VERSION, "11.9.1")
        self.assertEqual(ec.EXPECTED_MCP_PKG, "@capcut/jianying-mcp")
        self.assertEqual(ec.EXPECTED_MCP_VERSION, "0.8.118")
        self.assertEqual(ec.MCP_RULE, EXPECTED_MCP_RULE)

    def test_fix_guides_only_use_five_fixed_anchors(self):
        self.assertEqual(set(ec.FIX_GUIDES), set(EXPECTED_KEYS))
        self.assertEqual(set(ec.FIX_GUIDES.values()), EXPECTED_ANCHORS)
        self.assertEqual(
            ec.FIX_GUIDES,
            {
                "ffmpeg": "skills/ENV_SETUP.md#ffmpeg",
                "python": "skills/ENV_SETUP.md#python-deps",
                "optional_python_deps": "skills/ENV_SETUP.md#python-deps",
                "node": "skills/ENV_SETUP.md#package-lock",
                "package_lock": "skills/ENV_SETUP.md#package-lock",
                "jianying_version": "skills/ENV_SETUP.md#jianying",
                "bridge": "skills/ENV_SETUP.md#bridge",
            },
        )


class TestJianyingVersion(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.local = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_baseline_ok_from_configure_ini(self):
        _configure_ini(self.local, ec.BASELINE_JIANYING_VERSION)
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertIn("12.1.0.15067", res.message)
        self.assertEqual(res.data["version"], "12.1.0.15067")
        self.assertIn("Configure.ini", res.data["source"])
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_upgrade_version_triggers_tripwire_warn(self):
        _configure_ini(self.local, "12.1.0.16000")
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_WARN)
        self.assertIn("绊线", res.message)
        self.assertIn("冒烟", res.message)
        self.assertIn("12.1.0.16000", res.message)
        self.assertEqual(res.data["version"], "12.1.0.16000")
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#jianying")

    def test_old_version_below_min_error(self):
        _configure_ini(self.local, "11.8.0.13000")
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("过低", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#jianying")

    def test_version_11_9_1_is_above_min_but_warns(self):
        _configure_ini(self.local, "11.9.1.14906")
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_WARN)

    def test_missing_configure_ini_falls_back_to_apps_dir_max(self):
        apps = self.local / "JianyingPro" / "Apps"
        for name in ("10.6.0.14057", "11.6.0.14552", "12.1.0.15067", "not-a-version"):
            (apps / name).mkdir(parents=True)
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertEqual(res.data["version"], "12.1.0.15067")
        self.assertIn("Apps", res.data["source"])

    def test_apps_dir_max_picks_highest_numeric(self):
        apps = self.local / "JianyingPro" / "Apps"
        for name in ("12.0.0.15020", "12.3.0.2", "11.9.1.14906"):
            (apps / name).mkdir(parents=True)
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_WARN)
        self.assertEqual(res.data["version"], "12.3.0.2")

    def test_configure_ini_preferred_over_apps_dir(self):
        _configure_ini(self.local, ec.BASELINE_JIANYING_VERSION)
        (self.local / "JianyingPro" / "Apps" / "12.9.9.99999").mkdir(parents=True)
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertEqual(res.data["version"], ec.BASELINE_JIANYING_VERSION)

    def test_configure_ini_empty_version_falls_back(self):
        apps = self.local / "JianyingPro" / "Apps"
        apps.mkdir(parents=True)
        (apps / "Configure.ini").write_text("[jianyingpro]\ncurrent_version=\n", encoding="utf-8")
        (apps / "12.1.0.15067").mkdir()
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertIn("Apps", res.data["source"])

    def test_no_install_detected_error(self):
        res = ec.check_jianying_version(self.local)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIsNone(res.data["version"])
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#jianying")


class TestFFmpegTools(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.jianying_base = self.tmp / "JianyingPro"

    def tearDown(self):
        self._tmp.cleanup()

    def test_standalone_ffmpeg_ok(self):
        paths = {
            "ffmpeg": "C:/tools/ffmpeg/bin/ffmpeg.exe",
            "ffprobe": "C:/tools/ffmpeg/bin/ffprobe.exe",
        }
        res = ec.check_ffmpeg_tools(
            which_fn=paths.get, jianying_base=self.jianying_base
        )
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertIn("ffmpeg", res.message)
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_jianying_builtin_path_is_error(self):
        paths = {
            "ffmpeg": "C:/Users/x/AppData/Local/JianyingPro/Apps/12.0.0.15020/ffmpeg.exe",
            "ffprobe": "C:/Users/x/AppData/Local/JianyingPro/Apps/12.0.0.15020/ffprobe.exe",
        }
        res = ec.check_ffmpeg_tools(
            which_fn=paths.get, jianying_base=self.jianying_base
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("内置", res.message)
        self.assertIn("独立版", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#ffmpeg")

    def test_one_builtin_one_standalone_is_error(self):
        paths = {
            "ffmpeg": "C:/tools/ffmpeg.exe",
            "ffprobe": "C:/Users/x/AppData/Local/JianyingPro/Apps/12.0.0.15020/ffprobe.exe",
        }
        res = ec.check_ffmpeg_tools(
            which_fn=paths.get, jianying_base=self.jianying_base
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)

    def test_missing_in_path_but_builtin_hint_found(self):
        version_dir = self.jianying_base / "Apps" / "12.4.5.67890"
        version_dir.mkdir(parents=True)
        (version_dir / "ffmpeg.exe").write_bytes(b"")
        (version_dir / "ffprobe.exe").write_bytes(b"")
        res = ec.check_ffmpeg_tools(
            which_fn=lambda name: None, jianying_base=self.jianying_base
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("降级提示", res.message)
        self.assertEqual(len(res.data["builtin_hint"]), 2)
        self.assertTrue(any("12.4.5.67890" in p for p in res.data["builtin_hint"]))
        self.assertNotIn(ec.BASELINE_JIANYING_VERSION, res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#ffmpeg")

    def test_missing_everywhere_error_without_hint(self):
        res = ec.check_ffmpeg_tools(
            which_fn=lambda name: None, jianying_base=self.jianying_base
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertEqual(res.data["builtin_hint"], [])
        self.assertIn("winget", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#ffmpeg")

    def test_partial_missing_only_ffprobe(self):
        res = ec.check_ffmpeg_tools(
            which_fn=lambda name: "C:/tools/ffmpeg.exe" if name == "ffmpeg" else None,
            jianying_base=self.jianying_base,
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("ffprobe", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#ffmpeg")


class TestPackageLock(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_exact_version_with_matching_node_modules_ok(self):
        _write_package(self.root, {ec.EXPECTED_MCP_PKG: "0.8.118"}, "0.8.118")
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertIn("0.8.118", res.message)
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_caret_range_is_error(self):
        _write_package(self.root, {ec.EXPECTED_MCP_PKG: "^0.8.118"}, "0.8.118")
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("^", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_tilde_range_is_error(self):
        _write_package(self.root, {ec.EXPECTED_MCP_PKG: "~0.8.118"}, "0.8.118")
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("~", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_wrong_version_is_error(self):
        _write_package(self.root, {ec.EXPECTED_MCP_PKG: "0.8.117"}, "0.8.118")
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("0.8.117", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_missing_package_json_is_error(self):
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("package.json", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_missing_dependency_field_is_error(self):
        _write_package(self.root, None)
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn(ec.EXPECTED_MCP_PKG, res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_installed_version_mismatch_is_error(self):
        _write_package(self.root, {ec.EXPECTED_MCP_PKG: "0.8.118"}, "0.8.117")
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("0.8.117", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_node_modules_not_installed_warns(self):
        _write_package(self.root, {ec.EXPECTED_MCP_PKG: "0.8.118"}, None)
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_WARN)
        self.assertIn("npm install", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_invalid_json_is_error(self):
        (self.root / "package.json").write_text("{broken", encoding="utf-8")
        res = ec.check_package_lock(self.root)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_real_repo_package_is_exact(self):
        res = ec.check_package_lock(REPO_ROOT)
        self.assertEqual(res.data["declared"], "0.8.118")
        installed_pkg = (
            REPO_ROOT / "node_modules" / "@capcut" / "jianying-mcp" / "package.json"
        )
        if installed_pkg.is_file():
            self.assertEqual(res.status, ec.STATUS_OK)
            self.assertEqual(res.data["installed"], "0.8.118")
        else:
            # 净室/未装依赖快照下允许 WARN，但仍须保持 package.json 精确锁 0.8.118
            self.assertEqual(res.status, ec.STATUS_WARN)
            self.assertTrue(res.code)
            self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")


class TestRuntimeChecks(unittest.TestCase):
    def test_python_ok(self):
        res = ec.check_python_runtime((3, 10, 0))
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_python_newer_ok(self):
        res = ec.check_python_runtime(sys.version_info)
        self.assertEqual(res.status, ec.STATUS_OK)

    def test_python_too_old_error(self):
        res = ec.check_python_runtime((3, 9, 18))
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("3.9.18", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#python-deps")

    def test_node_ok_min_and_newer(self):
        for output in ("v18.17.0\n", "v20.11.1\n", "v26.15.1\r\n"):
            res = ec.check_node_runtime(
                which_fn=lambda name: "C:/node/node.exe",
                version_runner=lambda exe, out=output: out,
            )
            self.assertEqual(res.status, ec.STATUS_OK, output)
            self.assertEqual(res.code, "")
            self.assertEqual(res.fix_guide, "")

    def test_node_too_old_error(self):
        res = ec.check_node_runtime(
            which_fn=lambda name: "C:/node/node.exe",
            version_runner=lambda exe: "v18.16.9\n",
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("过低", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_node_missing_error(self):
        res = ec.check_node_runtime(which_fn=lambda name: None)
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_node_runner_failure_error(self):
        def boom(exe):
            raise FileNotFoundError("node")

        res = ec.check_node_runtime(
            which_fn=lambda name: "C:/node/node.exe", version_runner=boom
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")

    def test_node_unparseable_output_error(self):
        res = ec.check_node_runtime(
            which_fn=lambda name: "C:/node/node.exe",
            version_runner=lambda exe: "not a version",
        )
        self.assertEqual(res.status, ec.STATUS_ERROR)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#package-lock")


class TestBridgeStatus(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bridge_path = self.tmp / ec.BRIDGE_FILENAME

    def tearDown(self):
        self._tmp.cleanup()

    def _write_bridge(self, data) -> None:
        text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        self.bridge_path.write_text(text, encoding="utf-8")

    def test_offline_missing_file_is_info(self):
        res = ec.check_bridge_status(bridge_path=self.bridge_path)
        self.assertEqual(res.status, ec.STATUS_INFO)
        self.assertNotEqual(res.status, ec.STATUS_ERROR)
        self.assertFalse(res.data["online"])
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_offline_uses_temp_dir_path(self):
        res = ec.check_bridge_status(temp_dir=self.tmp)
        self.assertEqual(res.status, ec.STATUS_INFO)
        self.assertEqual(res.data["path"], str(self.bridge_path))
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_online_ok_and_token_redacted(self):
        token = "super-secret-token-1234567890"
        self._write_bridge(
            {
                "app": "infinite_canvas",
                "pid": 4321,
                "port": 7589,
                "token": token,
                "version": 1,
            }
        )
        res = ec.check_bridge_status(
            bridge_path=self.bridge_path, pid_probe=lambda pid: pid == 4321
        )
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertTrue(res.data["online"])
        self.assertTrue(res.data["token_present"])
        combined = res.message + res.detail + json.dumps(res.data, ensure_ascii=False)
        self.assertNotIn(token, combined)
        self.assertNotIn("token\": \"", combined)
        self.assertNotIn("token", res.data)
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_stale_pid_is_info_and_token_redacted(self):
        token = "another-secret-token-abcdef"
        self._write_bridge(
            {
                "app": "infinite_canvas",
                "pid": 999999,
                "port": 7589,
                "token": token,
                "version": 1,
            }
        )
        res = ec.check_bridge_status(
            bridge_path=self.bridge_path, pid_probe=lambda pid: False
        )
        self.assertEqual(res.status, ec.STATUS_INFO)
        self.assertFalse(res.data["online"])
        combined = res.message + res.detail + json.dumps(res.data, ensure_ascii=False)
        self.assertNotIn(token, combined)
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_probe_exception_treated_offline(self):
        self._write_bridge({"app": "infinite_canvas", "pid": 1234, "port": 1, "token": "t"})

        def boom(pid):
            raise OSError("probe failed")

        res = ec.check_bridge_status(bridge_path=self.bridge_path, pid_probe=boom)
        self.assertEqual(res.status, ec.STATUS_INFO)

    def test_malformed_json_no_token_leak(self):
        token = "leak-me-not-987654321"
        self._write_bridge(f'{{"token": "{token}", broken')
        res = ec.check_bridge_status(bridge_path=self.bridge_path)
        self.assertEqual(res.status, ec.STATUS_WARN)
        combined = res.message + res.detail + json.dumps(res.data, ensure_ascii=False)
        self.assertNotIn(token, combined)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#bridge")

    def test_invalid_pid_warns(self):
        self._write_bridge({"app": "infinite_canvas", "pid": "not-int", "port": 1})
        res = ec.check_bridge_status(bridge_path=self.bridge_path, pid_probe=lambda pid: True)
        self.assertEqual(res.status, ec.STATUS_WARN)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#bridge")


class TestOptionalPythonDeps(unittest.TestCase):
    def test_all_installed_ok(self):
        res = ec.check_optional_python_deps(find_spec_fn=lambda name: object())
        self.assertEqual(res.key, "optional_python_deps")
        self.assertEqual(res.status, ec.STATUS_OK)
        self.assertEqual(res.data["missing"], [])
        self.assertEqual(
            res.data["installed"], ["numpy", "Pillow", "faster-whisper", "opencv"]
        )
        self.assertEqual(res.code, "")
        self.assertEqual(res.fix_guide, "")

    def test_partial_missing_warn_with_pip_hint(self):
        def finder(name):
            if name in ("PIL", "cv2"):
                return None
            return object()

        res = ec.check_optional_python_deps(find_spec_fn=finder)
        self.assertEqual(res.key, "optional_python_deps")
        self.assertEqual(res.status, ec.STATUS_WARN)
        self.assertNotEqual(res.status, ec.STATUS_ERROR)
        self.assertIn("Pillow", res.message)
        self.assertIn("opencv", res.message)
        self.assertIn("motion.py", res.message)
        self.assertIn("frame.py", res.message)
        self.assertIn("pip install -r requirements.txt", res.message)
        self.assertEqual(res.data["missing"], ["Pillow", "opencv"])
        self.assertEqual(res.data["installed"], ["numpy", "faster-whisper"])
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#python-deps")

    def test_all_missing_warn_never_error(self):
        res = ec.check_optional_python_deps(find_spec_fn=lambda name: None)
        self.assertEqual(res.status, ec.STATUS_WARN)
        self.assertNotEqual(res.status, ec.STATUS_ERROR)
        self.assertEqual(
            res.data["missing"], ["numpy", "Pillow", "faster-whisper", "opencv"]
        )
        self.assertEqual(res.data["installed"], [])
        self.assertIn("pip install -r requirements.txt", res.message)
        self.assertTrue(res.code)
        self.assertEqual(res.fix_guide, "skills/ENV_SETUP.md#python-deps")

    def test_missing_optional_deps_main_json_exit_code_0(self):
        ok_checks = _seven_ok_checks()
        warn_optional = ec.check_optional_python_deps(
            find_spec_fn=lambda name: None
        )
        buf = io.StringIO()
        with mock.patch.object(
            ec, "run_checks", return_value=ok_checks[:-1] + [warn_optional]
        ):
            with contextlib.redirect_stdout(buf):
                rc = ec.main(["--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["mcp_rule"], EXPECTED_MCP_RULE)
        self.assertEqual(payload["summary"]["total"], 7)
        self.assertEqual(payload["summary"]["error"], 0)
        self.assertEqual(payload["summary"]["warn"], 1)
        opt_checks = [
            c for c in payload["checks"] if c["key"] == "optional_python_deps"
        ]
        self.assertEqual(len(opt_checks), 1)
        self.assertEqual(opt_checks[0]["status"], ec.STATUS_WARN)
        self.assertTrue(opt_checks[0]["code"])
        self.assertIn(opt_checks[0]["fix_guide"], EXPECTED_ANCHORS)


class TestRunChecksAndResultContract(unittest.TestCase):
    def test_run_checks_returns_strictly_seven_keys_in_order(self):
        patches = [
            mock.patch.object(
                ec, "check_ffmpeg_tools", return_value=ec._ok("ffmpeg", "ok")
            ),
            mock.patch.object(
                ec, "check_package_lock", return_value=ec._ok("package_lock", "ok")
            ),
            mock.patch.object(
                ec, "check_python_runtime", return_value=ec._ok("python", "ok")
            ),
            mock.patch.object(
                ec, "check_node_runtime", return_value=ec._ok("node", "ok")
            ),
            mock.patch.object(
                ec,
                "check_jianying_version",
                return_value=ec._ok("jianying_version", "ok"),
            ),
            mock.patch.object(
                ec, "check_bridge_status", return_value=ec._ok("bridge", "ok")
            ),
            mock.patch.object(
                ec,
                "check_optional_python_deps",
                return_value=ec._ok("optional_python_deps", "ok"),
            ),
        ]
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            results = ec.run_checks(REPO_ROOT)
        self.assertEqual(len(results), 7)
        self.assertEqual([r.key for r in results], EXPECTED_KEYS)
        for res in results:
            self.assertEqual(res.code, "")
            self.assertEqual(res.fix_guide, "")

    def test_warn_error_have_code_and_fix_guide_anchor_ok_info_empty(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        local = root / "local"
        _configure_ini(local, ec.BASELINE_JIANYING_VERSION)
        bridge_path = root / ec.BRIDGE_FILENAME
        bridge_path.write_text(
            json.dumps({"pid": 123, "port": 1, "token": "secret"}), encoding="utf-8"
        )
        bridge_bad = root / "bad_bridge.json"
        bridge_bad.write_text("{broken", encoding="utf-8")

        results = [
            ec.check_ffmpeg_tools(
                which_fn=lambda name: f"C:/tools/{name}.exe",
                jianying_base=local,
            ),
            ec.check_ffmpeg_tools(
                which_fn=lambda name: f"C:/JianyingPro/Apps/1.0.0.0/{name}.exe",
                jianying_base=local,
            ),
            ec.check_ffmpeg_tools(
                which_fn=lambda name: None,
                jianying_base=local,
            ),
            ec.check_package_lock(root),
            ec.check_python_runtime((3, 10, 0)),
            ec.check_python_runtime((3, 9, 0)),
            ec.check_node_runtime(
                which_fn=lambda name: "C:/node/node.exe",
                version_runner=lambda exe: "v18.17.0\n",
            ),
            ec.check_node_runtime(which_fn=lambda name: None),
            ec.check_jianying_version(local),
            ec.check_jianying_version(root / "no_install"),
            ec.check_bridge_status(bridge_path=root / "missing.json"),
            ec.check_bridge_status(
                bridge_path=bridge_path, pid_probe=lambda pid: True
            ),
            ec.check_bridge_status(
                bridge_path=bridge_path, pid_probe=lambda pid: False
            ),
            ec.check_bridge_status(bridge_path=bridge_bad),
            ec.check_optional_python_deps(find_spec_fn=lambda name: object()),
            ec.check_optional_python_deps(find_spec_fn=lambda name: None),
        ]
        for res in results:
            if res.status in (ec.STATUS_WARN, ec.STATUS_ERROR):
                self.assertTrue(res.code, f"{res.key} {res.status} missing code")
                self.assertIn(
                    res.fix_guide,
                    EXPECTED_ANCHORS,
                    f"{res.key} {res.status} bad fix_guide: {res.fix_guide}",
                )
            else:
                self.assertIn(res.status, (ec.STATUS_OK, ec.STATUS_INFO))
                self.assertEqual(res.code, "", f"{res.key} {res.status} code must be empty")
                self.assertEqual(
                    res.fix_guide,
                    "",
                    f"{res.key} {res.status} fix_guide must be empty",
                )


class TestCLI(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )

    def test_cli_help(self):
        cp = self._run_cli("--help")
        self.assertEqual(cp.returncode, 0)
        self.assertNotIn("--inspect-draft", cp.stdout)
        self.assertIn("--json", cp.stdout)
        self.assertIn("--repo-root", cp.stdout)

    def test_cli_default_error_exit_code_1_json(self):
        empty_repo = self.tmp / "empty_repo"
        empty_repo.mkdir()
        cp = self._run_cli("--json", "--repo-root", str(empty_repo))
        self.assertEqual(cp.returncode, 1)
        payload = json.loads(cp.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["exit_code"], 1)
        self.assertEqual(payload["repo_root"], str(empty_repo.resolve()))
        self.assertEqual(payload["mcp_rule"], EXPECTED_MCP_RULE)
        self.assertEqual(payload["summary"]["total"], 7)
        pkg_checks = [c for c in payload["checks"] if c["key"] == "package_lock"]
        self.assertEqual(len(pkg_checks), 1)
        self.assertEqual(pkg_checks[0]["status"], ec.STATUS_ERROR)
        self.assertGreaterEqual(payload["summary"]["error"], 1)

    def test_cli_default_human_output_on_error(self):
        empty_repo = self.tmp / "empty_repo_human"
        empty_repo.mkdir()
        cp = self._run_cli("--repo-root", str(empty_repo))
        self.assertEqual(cp.returncode, 1)
        self.assertIn(ec.MCP_RULE, cp.stdout)
        self.assertIn("体检结论：未通过", cp.stdout)
        self.assertIn("[错误]", cp.stdout)
        self.assertIn("[PKG_JSON_MISSING]", cp.stdout)
        self.assertIn("修复指引：skills/ENV_SETUP.md#package-lock", cp.stdout)
        self.assertIn("退出码 1", cp.stdout)

    def test_cli_repo_root_is_honored(self):
        good_repo = self.tmp / "good_repo"
        _write_package(good_repo, {ec.EXPECTED_MCP_PKG: "0.8.118"}, "0.8.118")
        cp = self._run_cli("--json", "--repo-root", str(good_repo))
        payload = json.loads(cp.stdout)
        pkg_checks = [c for c in payload["checks"] if c["key"] == "package_lock"]
        self.assertEqual(pkg_checks[0]["status"], ec.STATUS_OK)
        self.assertEqual(payload["repo_root"], str(good_repo.resolve()))

    def test_cli_no_error_exit_code_0_json_patched(self):
        fake_checks = _seven_ok_checks()
        fake_checks[1] = ec.CheckResult(
            "package_lock", ec.TITLES["package_lock"], ec.STATUS_WARN, "warn"
        )
        buf = io.StringIO()
        with mock.patch.object(ec, "run_checks", return_value=fake_checks):
            with contextlib.redirect_stdout(buf):
                rc = ec.main(["--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["mcp_rule"], EXPECTED_MCP_RULE)
        self.assertEqual(payload["summary"]["total"], 7)
        self.assertEqual(payload["summary"]["warn"], 1)
        self.assertEqual(payload["summary"]["error"], 0)

    def test_cli_no_error_exit_code_0_human_patched(self):
        fake_checks = _seven_ok_checks()
        buf = io.StringIO()
        with mock.patch.object(ec, "run_checks", return_value=fake_checks):
            with contextlib.redirect_stdout(buf):
                rc = ec.main([])
        self.assertEqual(rc, 0)
        self.assertIn(ec.MCP_RULE, buf.getvalue())
        self.assertIn("体检结论：通过", buf.getvalue())

    def test_cli_human_output_warn_contains_code_and_fix_guide(self):
        warn_res = ec._warn(
            "optional_python_deps",
            "本地大脑可选 Python 依赖缺失：numpy",
            "PY_DEPS_MISSING",
            {"installed": [], "missing": ["numpy"]},
        )
        fake_checks = _seven_ok_checks()
        fake_checks[-1] = warn_res
        buf = io.StringIO()
        with mock.patch.object(ec, "run_checks", return_value=fake_checks):
            with contextlib.redirect_stdout(buf):
                rc = ec.main([])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn(ec.MCP_RULE, out)
        self.assertIn("[PY_DEPS_MISSING]", out)
        self.assertIn("修复指引：skills/ENV_SETUP.md#python-deps", out)


class TestSourceHygiene(unittest.TestCase):
    def test_source_has_no_unsafe_loaders_or_jianying_launch(self):
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        lower = source.lower()
        # 只读体检：不加载剪映/旧灰色通道动态库
        self.assertNotIn("loadlibrary", lower)
        self.assertNotIn("ctypes.cdll", lower)
        self.assertNotIn("import vebun", lower)
        self.assertNotIn("vebun", lower)
        self.assertNotIn("lyra-cli", lower)
        # 绝不拉起剪映或外部进程管理器
        self.assertNotIn("jianyingpro.exe", lower)
        self.assertNotIn("os.startfile", lower)
        self.assertNotIn("os.system", lower)
        self.assertNotIn("shell=true", lower)
        self.assertNotIn("taskkill", lower)
        self.assertNotIn("start-process", lower)
        self.assertNotIn("subprocess.popen", lower)
        # 唯一 subprocess 调用仅用于只读执行 node --version
        self.assertEqual(source.count("subprocess.run("), 1)
        self.assertIn('"--version"', source)

    def test_source_removed_draft_scan_and_inspect_draft(self):
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("DraftState", source)
        self.assertNotIn("DRAFT_", source)
        self.assertNotIn("inspect_draft_state", source)
        self.assertNotIn("scan_draft_root", source)
        self.assertNotIn("check_draft_root_probe", source)
        self.assertNotIn("--inspect-draft", source)


if __name__ == "__main__":
    unittest.main()
