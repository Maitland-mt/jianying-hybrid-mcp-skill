#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分大脑层公共基础设施（P1-2）。

约束：
- 终端输出统一 UTF-8，避免 Windows GBK 终端打印中文崩溃；
- 独立版 ffmpeg / ffprobe 只从全局 PATH 查找，拒绝剪映内置目录，绝不硬编码剪映路径；
- JSON 统一 UTF-8 无 BOM、LF 换行读写；
- 子进程统一由参数列表调用，原生兼容 Windows 中文路径，不经过 shell。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

PathLike = Union[str, Path]


class BrainError(RuntimeError):
    """本地大脑层统一异常基类。"""


class ToolNotFoundError(BrainError):
    """未找到可用的独立版外部工具。"""


class CommandError(BrainError):
    """外部命令执行失败。"""

    def __init__(
        self,
        message: str,
        *,
        command: Optional[Sequence[str]] = None,
        returncode: Optional[int] = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.command = list(command) if command is not None else []
        self.returncode = returncode
        self.stderr = stderr


# ---------------------------------------------------------------- 终端编码


def ensure_utf8_stdio() -> None:
    """强制 stdout / stderr 使用 UTF-8 输出，避免 Windows GBK 崩溃。

    可重复调用；在不支持 reconfigure 的流（如测试用 StringIO）上静默跳过。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- 独立工具定位


def is_builtin_jianying_path(path: PathLike) -> bool:
    """判断路径是否落在剪映内置目录中（仅做拒绝判定，绝不据此拼路径）。"""
    normalized = str(path).replace("\\", "/").lower()
    return "jianyingpro" in normalized


def resolve_tool(name: str, *, path_env: Optional[str] = None) -> str:
    """只从全局 PATH 解析独立版工具，拒绝剪映内置目录。"""
    found = shutil.which(name, path=path_env) if path_env is not None else shutil.which(name)
    if not found:
        raise ToolNotFoundError(
            f"全局 PATH 中未找到独立版 {name}，请先安装独立版 FFmpeg 并加入 PATH"
            "（例如 winget install Gyan.FFmpeg）。"
        )
    if is_builtin_jianying_path(found):
        raise ToolNotFoundError(
            f"PATH 命中的 {name} 位于剪映内置目录（{found}），已拒绝使用；"
            "请安装独立版 FFmpeg 并加入全局 PATH。"
        )
    return str(Path(found))


def find_ffmpeg(*, path_env: Optional[str] = None) -> str:
    """返回全局 PATH 中的独立版 ffmpeg 绝对路径。"""
    return resolve_tool("ffmpeg", path_env=path_env)


def find_ffprobe(*, path_env: Optional[str] = None) -> str:
    """返回全局 PATH 中的独立版 ffprobe 绝对路径。"""
    return resolve_tool("ffprobe", path_env=path_env)


# ---------------------------------------------------------------- 子进程封装


def _creation_flags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def _normalize_args(args: Sequence[Any]) -> list[str]:
    return [str(a) for a in args]


def run_command(args: Sequence[Any], *, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """以 UTF-8 文本模式执行命令并捕获 stdout / stderr（不经过 shell）。"""
    return subprocess.run(
        _normalize_args(args),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=_creation_flags(),
    )


def run_binary(args: Sequence[Any], *, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """以二进制模式执行命令，用于 ffmpeg 通过内存管道输出帧图像。"""
    return subprocess.run(
        _normalize_args(args),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        creationflags=_creation_flags(),
    )


def decode_utf8(data: Union[bytes, bytearray, str, None]) -> str:
    """把子进程输出安全解码为 UTF-8 文本。"""
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    return bytes(data).decode("utf-8", errors="replace")


# ---------------------------------------------------------------- UTF-8 JSON


def read_json(path: PathLike) -> Any:
    """读取 UTF-8 JSON 文件（兼容旧文件可能带的 BOM）。"""
    with open(Path(path), "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: PathLike, data: Any, *, indent: int = 2) -> Path:
    """写出 UTF-8 无 BOM、LF 换行的 JSON 文件，保留中文可读。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    return target
