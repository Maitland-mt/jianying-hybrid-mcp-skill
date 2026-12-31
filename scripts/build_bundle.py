# -*- coding: utf-8 -*-
"""跨机测试包打包与校验脚本（纯 Python 标准库，基于 git archive）。

设计红线：
- 仓库根目录 ``SKILL.md`` 为唯一真理源；打包时直接收录根目录 ``SKILL.md``，
  并严禁包内出现旧路径 ``skills/SKILL.md``。
- 仅白名单收录运行所需文件，明确剔除开发期文档、历史原型脚本、废弃文件
  ``README_TEST.md`` 与单测套件。
- 直接收录根目录 ``SKILL.md`` 与唯一按需急救手册 ``skills/ENV_SETUP.md``，
  并校验急救手册为 UTF-8 无 BOM、LF 换行且含必需锚点与说明。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

PROJECT_NAME = "jianying-hybrid-mcp-skill"
PROJECT_VERSION = "0.3.2"
DEFAULT_BUNDLE_FILENAME = f"{PROJECT_NAME}-v{PROJECT_VERSION}-bundle.zip"


def default_bundle_filename() -> str:
    """返回默认的跨机测试包文件名。"""
    return DEFAULT_BUNDLE_FILENAME


ALLOWED_TOP_FILES = frozenset({"SKILL.md", "package.json", "package-lock.json", "requirements.txt"})
FORBIDDEN_EXACT_NAMES = frozenset(
    {
        "AGENTS.md",
        "ARCHITECTURE.md",
        "TASKS.md",
        "LEGACY_AUDIT.md",
        "MCP_CAPABILITY_REPORT.md",
        "README_TEST.md",
        "skills/SKILL.md",
        "legacy/p0_7_plain_draft_smoke.py",
        "scripts/p0_7_plain_draft_smoke.py",
    }
)
FORBIDDEN_PREFIXES = (".git/", "node_modules/", "temp_media/", "docs/", "legacy/")
FORBIDDEN_DIR_NAMES = frozenset({".git", "node_modules", "temp_media", "legacy", "__pycache__"})
SKIP_SUFFIXES = (".pyc", ".pyo")

REQUIRED_ENV_SETUP_ANCHORS = (
    "ffmpeg",
    "python-deps",
    "package-lock",
    "jianying",
    "bridge",
)

REQUIRED_ENV_SETUP_PHRASES = (
    "仅给内部脚本调用，切勿顺手注册进宿主 MCP",
    "彻底重启宿主客户端/终端",
    "winget",
    "FFmpeg",
    "python -m pip install -r requirements.txt",
    "asr.py --warmup",
    "models/yunet.onnx",
    "--draft-root",
    "--no-verify",
    "python tests/smoke_test.py",
    "新建一个空白对话窗口",
)


class BundleError(RuntimeError):
    """打包阶段错误。"""


class BundleVerificationError(BundleError):
    """ZIP 包校验失败。"""


def _normalize_entry(path: str | os.PathLike[str]) -> str:
    text = os.fspath(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def should_include_entry(path: str | os.PathLike[str]) -> bool:
    """判断 git archive 中的相对路径是否应被打入跨机测试包（白名单）。"""
    name = _normalize_entry(path)
    if not name or name.startswith("/") or ":" in name:
        return False
    parts = [part for part in name.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        return False
    if any(part.startswith(".") for part in parts):
        return False
    if any(part in FORBIDDEN_DIR_NAMES for part in parts):
        return False
    if name.endswith(SKIP_SUFFIXES):
        return False
    if name in FORBIDDEN_EXACT_NAMES:
        return False
    if any(name.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
        return False
    if name in ALLOWED_TOP_FILES:
        return True
    if name.startswith("skills/"):
        return True
    if name == "tests/smoke_test.py":
        return True
    if name.startswith("tests/"):
        return False
    if name.startswith("scripts/"):
        return True
    return False


def is_forbidden_bundle_entry(path: str | os.PathLike[str]) -> bool:
    """判断路径是否命中明确剔除清单（用于校验 ZIP 是否混入禁用文件）。"""
    name = _normalize_entry(path)
    if name in FORBIDDEN_EXACT_NAMES:
        return True
    if any(name.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
        return True
    if name.startswith("tests/test_"):
        return True
    parts = [part for part in name.split("/") if part]
    if any(part in FORBIDDEN_DIR_NAMES for part in parts):
        return True
    if name.endswith(SKIP_SUFFIXES):
        return True
    return False


def _run_git(repo_root: Path, args: list[str], *, binary: bool = False) -> Any:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise BundleError(f"无法调用 git：{exc}") from exc
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise BundleError(f"git {' '.join(args)} 失败（退出码 {proc.returncode}）：{stderr}")
    if binary:
        return proc.stdout
    return proc.stdout.decode("utf-8", errors="replace").strip()


def _resolve_display_ref(repo_root: Path, ref: str) -> tuple[str, str]:
    short = _run_git(repo_root, ["rev-parse", "--short", ref])
    if ref == "HEAD":
        branch = _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"])
        if branch and branch != "HEAD":
            return f"{branch} @ {short}", short
        return f"HEAD @ {short}", short
    return f"{ref} @ {short}", short


def _zip_write_entry(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def build_bundle(
    out_zip: str | os.PathLike[str],
    *,
    ref: str = "HEAD",
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """基于 git archive 构建跨机测试包，返回打包摘要。"""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parent.parent
    if not root.is_dir():
        raise BundleError(f"仓库根目录不存在：{root}")

    _, short_sha = _resolve_display_ref(root, ref)
    tar_bytes = _run_git(root, ["archive", "--format=tar", ref], binary=True)

    collected: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = _normalize_entry(member.name)
                if not should_include_entry(name):
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                collected[name] = extracted.read()
    except tarfile.TarError as exc:
        raise BundleError(f"解析 git archive 产物失败：{exc}") from exc

    if "SKILL.md" not in collected:
        raise BundleError(f"git archive（{ref}）中缺少根目录 SKILL.md")
    if "skills/ENV_SETUP.md" not in collected:
        raise BundleError(f"git archive（{ref}）中缺少按需急救手册 skills/ENV_SETUP.md")
    if "skills/SKILL.md" in collected:
        raise BundleError(f"git archive（{ref}）中不应再存在旧路径 skills/SKILL.md")
    if "README_TEST.md" in collected:
        raise BundleError(f"git archive（{ref}）中不应再存在废弃文件 README_TEST.md")

    out_path = Path(out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".build_bundle_", suffix=".zip.tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(collected):
                _zip_write_entry(zf, name, collected[name])
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

    return {
        "project_name": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "out": str(out_path.resolve()),
        "ref": ref,
        "commit": short_sha,
        "file_count": len(collected),
        "size_bytes": out_path.stat().st_size,
        "files": sorted(collected),
    }


def _safe_zip_name(name: str) -> bool:
    if not name or "\\" in name or name.startswith("/") or ":" in name:
        return False
    pure = PurePosixPath(name)
    return all(part not in ("", ".", "..") for part in pure.parts)


def verify_bundle(zip_path: str | os.PathLike[str], *, run_runtime_checks: bool = False) -> dict[str, Any]:
    """在空白临时目录解压校验 ZIP 包，失败时抛出 BundleVerificationError。"""
    path = Path(zip_path)
    if not path.is_file():
        raise BundleVerificationError(f"ZIP 文件不存在：{path}")

    try:
        with zipfile.ZipFile(path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise BundleVerificationError(f"ZIP 存在损坏成员：{bad_member}")
            infos = [info for info in zf.infolist() if not info.is_dir()]
            names = [info.filename for info in infos]
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise BundleVerificationError(f"ZIP 存在重复成员：{duplicates}")
            for name in names:
                if not _safe_zip_name(name):
                    raise BundleVerificationError(f"ZIP 含非法路径成员：{name!r}")
            forbidden = sorted(name for name in names if is_forbidden_bundle_entry(name))
            if forbidden:
                raise BundleVerificationError(f"ZIP 混入剔除清单文件：{forbidden}")
            unexpected = sorted(name for name in names if not should_include_entry(name))
            if unexpected:
                raise BundleVerificationError(f"ZIP 含白名单之外的文件：{unexpected}")
            missing = sorted(
                required
                for required in (
                    "SKILL.md",
                    "skills/ENV_SETUP.md",
                    "skills/presets/short_news.md",
                    "skills/presets/scenic.md",
                    "skills/presets/default.md",
                    "scripts/brain/motion.py",
                    "scripts/mcp_adapter/cli.py",
                    "scripts/plain_draft/snap.py",
                    "tests/smoke_test.py",
                    "scripts/env_check.py",
                )
                if required not in names
            )
            if missing:
                raise BundleVerificationError(f"ZIP 缺少必需文件：{missing}")
            root_skill = zf.read("SKILL.md")
            env_setup_bytes = zf.read("skills/ENV_SETUP.md")
            with tempfile.TemporaryDirectory(prefix="capcut_bundle_verify_") as tmp_dir:
                zf.extractall(tmp_dir)
                extracted_root = Path(tmp_dir)
                extracted_skill = (extracted_root / "SKILL.md").read_bytes()
                if extracted_skill != root_skill:
                    raise BundleVerificationError("解压后的根目录 SKILL.md 与 ZIP 内字节不一致")
                if (extracted_root / "skills" / "SKILL.md").exists():
                    raise BundleVerificationError("解压后不应存在旧路径 skills/SKILL.md")
                if (extracted_root / "README_TEST.md").exists():
                    raise BundleVerificationError("解压后不应存在废弃文件 README_TEST.md")
                extracted_env_setup = (extracted_root / "skills" / "ENV_SETUP.md").read_bytes()
                if extracted_env_setup != env_setup_bytes:
                    raise BundleVerificationError("解压后的 skills/ENV_SETUP.md 与 ZIP 内字节不一致")
                for name in names:
                    if not (extracted_root / name).is_file():
                        raise BundleVerificationError(f"解压后缺少文件：{name}")
                if extracted_env_setup.startswith(b"\xef\xbb\xbf"):
                    raise BundleVerificationError("skills/ENV_SETUP.md 不允许 UTF-8 BOM")
                if b"\r\n" in extracted_env_setup or b"\r" in extracted_env_setup:
                    raise BundleVerificationError("skills/ENV_SETUP.md 必须统一 LF 换行")
                try:
                    env_setup_text = extracted_env_setup.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise BundleVerificationError(f"skills/ENV_SETUP.md 不是合法 UTF-8：{exc}") from exc
                missing_anchors = [
                    anchor
                    for anchor in REQUIRED_ENV_SETUP_ANCHORS
                    if f'id="{anchor}"' not in env_setup_text and f"id='{anchor}'" not in env_setup_text
                ]
                if missing_anchors:
                    raise BundleVerificationError(f"skills/ENV_SETUP.md 缺少必要锚点：{missing_anchors}")
                missing_phrases = [phrase for phrase in REQUIRED_ENV_SETUP_PHRASES if phrase not in env_setup_text]
                if missing_phrases:
                    raise BundleVerificationError(f"skills/ENV_SETUP.md 缺少必要说明：{missing_phrases}")

                smoke_exit: int | None = None
                env_exit: int | None = None
                if run_runtime_checks:
                    smoke_exit = _run_runtime_script(extracted_root, ["tests/smoke_test.py"], "smoke_test.py")
                    env_exit = _run_runtime_script(extracted_root, ["scripts/env_check.py", "--json"], "env_check.py --json")
    except zipfile.BadZipFile as exc:
        raise BundleVerificationError(f"ZIP 文件损坏或不是合法 ZIP：{exc}") from exc

    return {
        "ok": True,
        "zip": str(path.resolve()),
        "file_count": len(names),
        "files": sorted(names),
        "root_skill_only": True,
        "env_setup_utf8_no_bom_lf": True,
        "runtime_checks": bool(run_runtime_checks),
        "smoke_test_exit": smoke_exit,
        "env_check_exit": env_exit,
    }


def _run_runtime_script(cwd: Path, args: list[str], label: str) -> int:
    try:
        proc = subprocess.run(
            [sys.executable, *args],
            cwd=str(cwd),
            capture_output=True,
            check=False,
            timeout=180,
        )
    except subprocess.TimeoutExpired as exc:
        raise BundleVerificationError(f"解压目录运行 {label} 超时") from exc
    if proc.returncode != 0:
        stdout = proc.stdout.decode("utf-8", errors="replace")[-1200:]
        stderr = proc.stderr.decode("utf-8", errors="replace")[-1200:]
        raise BundleVerificationError(
            f"解压目录运行 {label} 失败（退出码 {proc.returncode}）\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
    return proc.returncode


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"构建并校验剪映 Skill 跨机测试包（{PROJECT_NAME} v{PROJECT_VERSION}，纯标准库 + git archive）"
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_BUNDLE_FILENAME,
        help=f"输出 ZIP 路径（默认 {DEFAULT_BUNDLE_FILENAME}）；--verify 时也作为校验目标",
    )
    parser.add_argument("--ref", default="HEAD", help="git archive 使用的提交/分支引用（默认 HEAD）")
    parser.add_argument("--repo-root", default=None, help="仓库根目录（默认脚本所在仓库根目录）")
    parser.add_argument("--verify", action="store_true", help="打包后在空白临时目录解压校验")
    parser.add_argument("--verify-runtime", action="store_true", help="校验时在解压目录运行 smoke_test 与 env_check")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = build_arg_parser().parse_args(argv)
    try:
        result: dict[str, Any] = {
            "build": build_bundle(
                args.out,
                ref=args.ref,
                repo_root=args.repo_root,
            )
        }
        if args.verify or args.verify_runtime:
            result["verify"] = verify_bundle(args.out, run_runtime_checks=args.verify_runtime)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            build_info = result["build"]
            print(f"已生成：{build_info['out']}（{build_info['file_count']} 个文件，{build_info['size_bytes']} 字节）")
            if "verify" in result:
                print(f"校验通过：{build_info['out']}")
        return 0
    except BundleError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[错误] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
