#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪映 MCP Skill 一键只读环境体检脚本（P1-1）。

100% Python 标准库、全程只读：0 积分、不弹窗、不拉起剪映、不解密草稿、绝不触碰 videoeditor.dll、
不修改任何文件，也不输出 Bridge token 明文。7 项纯环境校验按序：ffmpeg、package_lock、python、
node、jianying_version、bridge、optional_python_deps；草稿只读判定由 scripts/plain_draft/cli.py inspect 承接。
"""

from __future__ import annotations

import argparse
import configparser
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

for _stream in (sys.stdout, sys.stderr):  # 强制 UTF-8，避免 Windows GBK 终端打印中文崩溃
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ---------------------------------------------------------------- 常量

BASELINE_JIANYING_VERSION = "12.1.0.15067"
MIN_JIANYING_VERSION = "11.9.1"
EXPECTED_MCP_PKG = "@capcut/jianying-mcp"
EXPECTED_MCP_VERSION = "0.8.118"
MIN_PYTHON_VERSION = (3, 10)
MIN_NODE_VERSION = (18, 17, 0)
BRIDGE_FILENAME = "infinite-canvas-native-bridge.json"
STATUS_OK, STATUS_WARN, STATUS_ERROR, STATUS_INFO = "OK", "WARN", "ERROR", "INFO"
MCP_RULE = "严禁直挂宿主 MCP，仅经 scripts/mcp_adapter/ 调用"
OPTIONAL_PYTHON_DEPS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"), ("Pillow", "PIL"), ("faster-whisper", "faster_whisper"), ("opencv", "cv2"),
)
FIX_GUIDES = {
    "ffmpeg": "skills/ENV_SETUP.md#ffmpeg",
    "python": "skills/ENV_SETUP.md#python-deps", "optional_python_deps": "skills/ENV_SETUP.md#python-deps",
    "node": "skills/ENV_SETUP.md#package-lock", "package_lock": "skills/ENV_SETUP.md#package-lock",
    "jianying_version": "skills/ENV_SETUP.md#jianying", "bridge": "skills/ENV_SETUP.md#bridge",
}
TITLES = {
    "ffmpeg": "独立版 FFmpeg / ffprobe", "package_lock": "官方 MCP 版本锁（package.json）",
    "python": "Python 运行时", "node": "Node.js 运行时",
    "jianying_version": "剪映专业版版本（含版本升级绊线）", "bridge": "本地 Bridge 状态",
    "optional_python_deps": "本地大脑可选 Python 依赖",
}
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
_VERSION_RE = re.compile(r"^\d+(?:\.\d+)+$")
_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")

# ---------------------------------------------------------------- 数据结构与结果工具


@dataclass
class CheckResult:
    """单项体检结果。status 取 OK / WARN / ERROR / INFO；仅 WARN/ERROR 填 code 与 fix_guide。"""
    key: str
    title: str
    status: str
    message: str
    detail: str = ""
    code: str = ""
    fix_guide: str = ""
    data: dict[str, Any] = field(default_factory=dict)


def _res(key: str, status: str, message: str, code: str = "", detail: str = "", data: Optional[dict[str, Any]] = None) -> CheckResult:
    problem = status in (STATUS_WARN, STATUS_ERROR)
    return CheckResult(key, TITLES[key], status, message, detail, code if problem else "", FIX_GUIDES[key] if problem else "", data or {})


def _ok(key: str, message: str, data: Optional[dict[str, Any]] = None) -> CheckResult:
    return _res(key, STATUS_OK, message, data=data)


def _info(key: str, message: str, data: Optional[dict[str, Any]] = None) -> CheckResult:
    return _res(key, STATUS_INFO, message, data=data)


def _warn(key: str, message: str, code: str, data: Optional[dict[str, Any]] = None, detail: str = "") -> CheckResult:
    return _res(key, STATUS_WARN, message, code, detail, data)


def _err(key: str, message: str, code: str, data: Optional[dict[str, Any]] = None) -> CheckResult:
    return _res(key, STATUS_ERROR, message, code, "", data)


# ---------------------------------------------------------------- 版本工具


def parse_version(text: Any) -> Optional[tuple[int, ...]]:
    """把形如 12.0.0.15020 的版本字符串解析成整数元组；非法返回 None。"""
    if text is None:
        return None
    s = str(text).strip()
    return tuple(int(part) for part in s.split(".")) if _VERSION_RE.match(s) else None


def compare_versions(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """按段比较版本号，不足的段补 0；返回 -1 / 0 / 1。"""
    n = max(len(a), len(b))
    pa, pb = tuple(a) + (0,) * (n - len(a)), tuple(b) + (0,) * (n - len(b))
    return -1 if pa < pb else (1 if pa > pb else 0)


# ---------------------------------------------------------------- ① FFmpeg / ffprobe


def _default_jianying_base() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    return (Path(local) / "JianyingPro") if local else (Path.home() / "AppData" / "Local" / "JianyingPro")


def _find_builtin_ffmpeg_hint(jianying_base: Optional[Path]) -> list[str]:
    """PATH 缺失时仅只读扫描剪映 Apps 下数字版本子目录作降级提示（禁硬编码版本号）。"""
    apps = (Path(jianying_base) if jianying_base is not None else _default_jianying_base()) / "Apps"
    found: list[str] = []
    try:
        entries = sorted(apps.iterdir(), key=lambda p: p.name) if apps.is_dir() else []
    except OSError:
        entries = []
    for entry in entries:
        if entry.is_dir() and _VERSION_RE.match(entry.name):
            found.extend(str(entry / exe) for exe in ("ffmpeg.exe", "ffprobe.exe") if (entry / exe).is_file())
    return found


def check_ffmpeg_tools(which_fn: Optional[Callable[[str], Optional[str]]] = None, jianying_base: Optional[Path] = None) -> CheckResult:
    """检查独立版 ffmpeg / ffprobe 是否在 PATH 中（不执行任何二进制）。"""
    which = which_fn or shutil.which
    paths: dict[str, Optional[str]] = {}
    for tool in ("ffmpeg", "ffprobe"):
        try:
            paths[tool] = which(tool)
        except Exception:
            paths[tool] = None
    builtin = {t: p for t, p in paths.items() if p and "jianyingpro" in str(p).replace("\\", "/").lower()}
    missing = [t for t, p in paths.items() if not p]
    if builtin:
        bad = "、".join(f"{t}: {p}" for t, p in builtin.items())
        extra = f"；另外 PATH 中还缺少 {'、'.join(missing)}" if missing else ""
        msg = f"PATH 命中的是剪映内置目录（{bad}），不算独立版{extra}。请安装独立版 FFmpeg 并加入全局 PATH（例如 winget install Gyan.FFmpeg）"
        return _err("ffmpeg", msg, "FFMPEG_BUILTIN_IN_PATH", {"paths": paths, "builtin_paths": builtin, "missing": missing})
    if not missing:
        return _ok("ffmpeg", f"ffmpeg 与 ffprobe 均为独立版且在全局 PATH 中：ffmpeg={paths['ffmpeg']}；ffprobe={paths['ffprobe']}", {"paths": paths, "builtin_paths": {}, "missing": []})
    hints = _find_builtin_ffmpeg_hint(jianying_base)
    desc = "、".join(missing)
    if hints:
        msg = f"PATH 中缺少独立版 {desc}；只读发现剪映内置目录有可执行文件（仅作临时降级提示，业务代码严禁硬编码该路径）：{'; '.join(hints)}。请安装独立版 FFmpeg 并加入全局 PATH"
    else:
        msg = f"PATH 中未找到 {desc}，剪映内置目录也未发现可降级提示的可执行文件；请安装独立版 FFmpeg 并加入全局 PATH（例如 winget install Gyan.FFmpeg）"
    return _err("ffmpeg", msg, "FFMPEG_MISSING", {"paths": paths, "builtin_paths": {}, "missing": missing, "builtin_hint": hints})


# ---------------------------------------------------------------- ② package.json 版本锁


def check_package_lock(repo_root: Optional[Path] = None) -> CheckResult:
    """严格校验 package.json 精确锁定 @capcut/jianying-mcp@0.8.118 并核对 node_modules。"""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    pkg_path = root / "package.json"
    ref = {"package_json": str(pkg_path)}
    lock = f"{EXPECTED_MCP_PKG}@{EXPECTED_MCP_VERSION}"
    if not pkg_path.is_file():
        return _err("package_lock", f"未找到 package.json：{pkg_path}（应精确锁定 {lock}）", "PKG_JSON_MISSING", ref)
    try:
        pkg = json.loads(pkg_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return _err("package_lock", f"package.json 无法解析为合法 JSON：{type(exc).__name__}", "PKG_JSON_INVALID", ref)
    deps = pkg.get("dependencies") if isinstance(pkg, dict) else None
    spec = deps.get(EXPECTED_MCP_PKG) if isinstance(deps, dict) else None
    if spec is None:
        return _err("package_lock", f"package.json 未声明依赖 {EXPECTED_MCP_PKG}，应精确锁定为 \"{EXPECTED_MCP_VERSION}\"", "PKG_DEP_MISSING", ref)
    if not isinstance(spec, str):
        return _err("package_lock", f"package.json 中 {EXPECTED_MCP_PKG} 的版本字段类型不是字符串", "PKG_VERSION_INVALID", {**ref, "declared": repr(spec)})
    clean = spec.strip()
    if clean.startswith(("^", "~")):
        return _err("package_lock", f"package.json 中 {EXPECTED_MCP_PKG} 写成了 \"{spec}\"，禁止使用 ^ / ~ 浮动版本号，必须精确锁定为 \"{EXPECTED_MCP_VERSION}\"", "PKG_VERSION_FLOATING", {**ref, "declared": spec})
    if clean != EXPECTED_MCP_VERSION:
        return _err("package_lock", f"package.json 中 {EXPECTED_MCP_PKG} 版本为 \"{spec}\"，必须精确锁定为 \"{EXPECTED_MCP_VERSION}\"", "PKG_VERSION_MISMATCH", {**ref, "declared": spec})
    base_data = {**ref, "declared": clean}
    installed_pkg = root / "node_modules" / "@capcut" / "jianying-mcp" / "package.json"
    if not installed_pkg.is_file():
        return _warn("package_lock", f"package.json 已精确锁定 {lock}，但 node_modules 中尚未安装该包；请执行 npm install（或 npm ci）", "PKG_NOT_INSTALLED", {**base_data, "installed": None})
    try:
        installed_data = json.loads(installed_pkg.read_text(encoding="utf-8-sig"))
        installed = installed_data.get("version") if isinstance(installed_data, dict) else None
    except Exception as exc:
        return _err("package_lock", f"node_modules 中 {EXPECTED_MCP_PKG} 的 package.json 无法解析：{type(exc).__name__}", "PKG_INSTALLED_INVALID", {**base_data, "installed": None})
    if installed != EXPECTED_MCP_VERSION:
        return _err("package_lock", f"node_modules 实际安装版本为 {installed}，与锁定版本 {EXPECTED_MCP_VERSION} 不一致；请重新执行 npm install --save-exact {lock}", "PKG_INSTALLED_MISMATCH", {**base_data, "installed": installed})
    return _ok("package_lock", f"package.json 与 node_modules 均已精确锁定 {lock}（无 ^ / ~ 浮动版本号）", {**base_data, "installed": installed})


# ---------------------------------------------------------------- ③ Python / Node 运行时


def check_python_runtime(version_info: Any = None) -> CheckResult:
    """检查 Python 版本是否 >= 3.10。"""
    vi = version_info if version_info is not None else sys.version_info
    try:
        major, minor = int(vi[0]), int(vi[1])
        micro = int(vi[2]) if len(vi) > 2 else 0
    except Exception:
        return _err("python", "无法读取当前 Python 版本信息", "PYTHON_VERSION_UNREADABLE", {"required": ">=3.10"})
    ver_str = f"{major}.{minor}.{micro}"
    data = {"version": ver_str, "executable": sys.executable}
    if (major, minor) < MIN_PYTHON_VERSION:
        return _err("python", f"Python 版本过低：当前 {ver_str}，要求 >= 3.10", "PYTHON_TOO_OLD", data)
    return _ok("python", f"Python {ver_str} 达标（要求 >= 3.10），解释器：{sys.executable}", data)


def _run_node_version(node_path: str) -> str:
    cp = subprocess.run([node_path, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
    if cp.returncode != 0:
        raise RuntimeError(f"node --version 返回退出码 {cp.returncode}")
    return cp.stdout or cp.stderr


def check_node_runtime(which_fn: Optional[Callable[[str], Optional[str]]] = None, version_runner: Optional[Callable[[str], str]] = None) -> CheckResult:
    """检查 Node.js 版本是否 >= 18.17.0（只读执行 node --version）。"""
    which, runner = which_fn or shutil.which, version_runner or _run_node_version
    try:
        node_path = which("node")
    except Exception:
        node_path = None
    if not node_path:
        return _err("node", "PATH 中未找到 Node.js，请安装 Node.js >= 18.17.0", "NODE_MISSING", {"required": ">=18.17.0"})
    try:
        output = runner(node_path)
    except Exception as exc:
        return _err("node", f"无法执行 node --version：{type(exc).__name__}", "NODE_EXEC_FAILED", {"node_path": node_path})
    match = _NODE_VERSION_RE.search(str(output))
    if not match:
        return _err("node", f"无法从 node --version 输出解析版本号：{str(output).strip()[:80]}", "NODE_VERSION_UNPARSED", {"node_path": node_path})
    ver = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    ver_str, data = ".".join(str(x) for x in ver), {"version": ".".join(map(str, ver)), "node_path": node_path}
    if ver < MIN_NODE_VERSION:
        return _err("node", f"Node.js 版本过低：当前 v{ver_str}（{node_path}），要求 >= 18.17.0", "NODE_TOO_OLD", data)
    return _ok("node", f"Node.js v{ver_str} 达标（要求 >= 18.17.0），路径：{node_path}", data)


# ---------------------------------------------------------------- ④ 剪映版本与版本升级绊线


def _read_configure_ini_version(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    try:
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return None
    for section in parser.sections():
        if section.strip().lower() == "jianyingpro":
            value = str(parser.get(section, "current_version", fallback="")).strip()
            if parse_version(value) is not None:
                return value
    return None


def _scan_apps_versions(apps_dir: Path) -> list[tuple[tuple[int, ...], str]]:
    if not apps_dir.is_dir():
        return []
    try:
        entries = list(apps_dir.iterdir())
    except OSError:
        return []
    found = [(parse_version(e.name), e.name) for e in entries if e.is_dir() and _VERSION_RE.match(e.name)]
    return [(vt, name) for vt, name in found if vt is not None]


def check_jianying_version(local_appdata: Optional[Path] = None) -> CheckResult:
    """只读读取剪映专业版版本并执行版本升级绊线判定。"""
    base = (Path(local_appdata) / "JianyingPro") if local_appdata is not None else _default_jianying_base()
    apps_dir = base / "Apps"
    version: Optional[str] = None
    source: Optional[str] = None
    for ini in (apps_dir / "Configure.ini", base / "User Data" / "Config" / "Configure.ini"):
        v = _read_configure_ini_version(ini)
        if v:
            version, source = v, f"Configure.ini ({ini})"
            break
    if version is None:
        scanned = _scan_apps_versions(apps_dir)
        if scanned:
            version, source = max(scanned, key=lambda item: item[0])[1], f"Apps 目录兜底扫描 ({apps_dir})"
    if version is None:
        return _err("jianying_version", f"未检测到剪映专业版安装（要求 >= {MIN_JIANYING_VERSION}，实测基线 {BASELINE_JIANYING_VERSION}）；请确认本机已安装剪映专业版", "JIANYING_NOT_FOUND", {"version": None, "source": None, "apps_dir": str(apps_dir)})
    vt, min_t, base_t = (parse_version(x) for x in (version, MIN_JIANYING_VERSION, BASELINE_JIANYING_VERSION))
    assert vt is not None and min_t is not None and base_t is not None
    data = {"version": version, "source": source, "apps_dir": str(apps_dir), "baseline": BASELINE_JIANYING_VERSION, "min": MIN_JIANYING_VERSION}
    if compare_versions(vt, min_t) < 0:
        return _err("jianying_version", f"剪映专业版版本过低：当前 {version}（来源：{source}），要求 >= {MIN_JIANYING_VERSION}", "JIANYING_TOO_OLD", data)
    if compare_versions(vt, base_t) == 0:
        return _ok("jianying_version", f"剪映专业版 {version} 与实测基线 {BASELINE_JIANYING_VERSION} 一致（来源：{source}）", data)
    msg = f"版本升级绊线触发：检测到剪映专业版 {version}（来源：{source}），偏离实测基线 {BASELINE_JIANYING_VERSION}！换版可能改变官方 MCP 与草稿行为，请先跑 1 秒冒烟测试并做真素材复核，确认无误后再正式剪片"
    return _warn("jianying_version", msg, "JIANYING_VERSION_DRIFT", data, "版本升级绊线：偏离实测基线时只提示不阻断，但必须先执行 1 秒只读冒烟测试与真素材复核。")


# ---------------------------------------------------------------- ⑤ 本地 Bridge 只读状态


def _default_pid_alive(pid: int) -> bool:
    """只读进程探测：绝不终止、绝不唤醒任何进程。"""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.restype = wintypes.HANDLE
            handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def check_bridge_status(bridge_path: Optional[Path] = None, pid_probe: Optional[Callable[[int], bool]] = None, temp_dir: Optional[Path] = None) -> CheckResult:
    """只读检查本地 Bridge 发现文件，绝不拉起剪映、绝不输出 token 明文。"""
    if bridge_path is None:
        bridge_path = (Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())) / BRIDGE_FILENAME
    path, probe = Path(bridge_path), pid_probe or _default_pid_alive
    if not path.is_file():
        return _info("bridge", "Bridge 发现文件不存在（剪映未启动或未开启本地 Bridge），当前为离线状态；体检不会自动拉起剪映，离线状态不影响退出码", {"online": False, "file_exists": False, "path": str(path)})
    file_data = {"online": False, "file_exists": True, "path": str(path)}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return _warn("bridge", "Bridge 发现文件存在但内容无法解析（不回显文件内容，不会泄露 token）", "BRIDGE_PARSE_ERROR", file_data)
    if not isinstance(raw, dict):
        return _warn("bridge", "Bridge 发现文件顶层不是 JSON 对象（不回显文件内容，不会泄露 token）", "BRIDGE_PARSE_ERROR", file_data)
    pid, port, app, version, token = (raw.get(k) for k in ("pid", "port", "app", "version", "token"))
    is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)  # noqa: E731
    safe = {**file_data, "app": app if isinstance(app, (str, int, float, bool)) or app is None else None,
            "pid": pid if is_int(pid) else None, "port": port if is_int(port) else None,
            "version": version if isinstance(version, (str, int, float)) else None,
            "token_present": isinstance(token, str) and len(token) > 0}
    if not is_int(pid) or pid <= 0:
        return _warn("bridge", "Bridge 发现文件中缺少有效 pid 字段，无法判断在线状态（token 已隐藏）", "BRIDGE_INVALID_PID", safe)
    try:
        alive = bool(probe(pid))
    except Exception:
        alive = False
    if alive:
        safe["online"] = True
        return _ok("bridge", f"Bridge 在线：app={safe['app']}，pid={pid}，port={port}；鉴权 token 已脱敏隐藏（不输出明文）", safe)
    return _info("bridge", f"Bridge 发现文件仍在，但 pid={pid} 对应进程已不在运行（陈旧残留文件，剪映可能已退出）；离线状态不影响退出码", safe)


# ---------------------------------------------------------------- ⑥ 本地大脑可选 Python 依赖


def check_optional_python_deps(find_spec_fn: Optional[Callable[[str], Any]] = None) -> CheckResult:
    """只读检测本地大脑 4 项可选 Python 依赖，缺失仅 WARN 绝不返回 ERROR。"""
    finder = find_spec_fn or importlib.util.find_spec
    installed, missing = [], []
    for pkg_name, module_name in OPTIONAL_PYTHON_DEPS:
        try:
            found = finder(module_name) is not None
        except Exception:
            found = False
        (installed if found else missing).append(pkg_name)
    data = {"installed": installed, "missing": missing}
    if not missing:
        return _ok("optional_python_deps", "本地大脑可选 Python 依赖已全部安装：" + "、".join(installed), data)
    opencv_hint = (
        "（其中 opencv 用于光流分析 motion.py 与按需人脸构图 frame.py）"
        if "opencv" in missing
        else ""
    )
    return _warn(
        "optional_python_deps",
        f"本地大脑可选 Python 依赖缺失：{'、'.join(missing)}{opencv_hint}；请执行 pip install -r requirements.txt 安装。该缺失不影响明文草稿与核心体检使用",
        "PY_DEPS_MISSING",
        data,
    )


# ---------------------------------------------------------------- 汇总与 CLI


def run_checks(repo_root: Optional[Path] = None) -> list[CheckResult]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    return [check_ffmpeg_tools(), check_package_lock(root), check_python_runtime(), check_node_runtime(),
            check_jianying_version(), check_bridge_status(), check_optional_python_deps()]


def _status_label(status: str) -> str:
    return {STATUS_OK: "通过", STATUS_WARN: "注意", STATUS_ERROR: "错误", STATUS_INFO: "提示"}.get(status, status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="env_check.py", description="剪映 MCP Skill 一键只读环境体检（0 积分、不弹窗、不拉起剪映、不解密草稿）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    parser.add_argument("--repo-root", metavar="PATH", default=None, help="指定仓库根目录（默认当前脚本所在仓库）")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    checks = run_checks(repo_root)
    errors = [c for c in checks if c.status == STATUS_ERROR]
    warns = [c for c in checks if c.status == STATUS_WARN]
    exit_code = 1 if errors else 0
    if args.json:
        print(json.dumps({
            "tool": "env_check.py", "repo_root": str(repo_root), "ok": exit_code == 0, "exit_code": exit_code,
            "mcp_rule": MCP_RULE,
            "summary": {"total": len(checks), "ok": sum(1 for c in checks if c.status == STATUS_OK),
                        "warn": len(warns), "error": len(errors),
                        "info": sum(1 for c in checks if c.status == STATUS_INFO)},
            "checks": [dataclasses.asdict(check) for check in checks],
        }, ensure_ascii=False, indent=2))
        return exit_code
    print("============ 剪映 MCP Skill 一键只读环境体检 ============")
    print(f"仓库根目录：{repo_root}\nMCP 调用铁律：{MCP_RULE}")
    print("承诺：0 积分、不弹窗、不拉起剪映、不解密草稿、不修改任何文件。\n")
    for check in checks:
        print(f"[{_status_label(check.status)}] {check.title}：{check.message}")
        if check.detail:
            print(f"    {check.detail}")
        if check.status in (STATUS_WARN, STATUS_ERROR):
            if check.code:
                print(f"    [{check.code}]")
            if check.fix_guide:
                print(f"    修复指引：{check.fix_guide}")
    print("")
    if exit_code == 0:
        print(f"体检结论：通过（0 项错误，{len(warns)} 项注意，{len(checks)} 项检查），退出码 0")
    else:
        print(f"体检结论：未通过（发现 {len(errors)} 项错误，{len(warns)} 项注意），退出码 1")
        print("请按上面标为 [错误] 的提示处理后重新运行本脚本。")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
