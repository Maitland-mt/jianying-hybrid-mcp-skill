#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯自研明文草稿引擎护栏①②④基础设施（100% Python 标准库）。

本模块只提供基础设施，不执行任何剪映 MCP / AI 调用：
- 护栏①：独立 ffprobe 探测、旋转角与显示宽高解析（CME 元数据探测）；
- 护栏②：草稿命名防覆盖、新建目录校验、剪映进程只读检测与安全删除；
- 护栏④：草稿明文 / 加密 / 损坏 / 缺失状态只读判定（绝不解密、绝不触碰
  videoeditor.dll）。
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

__all__ = [
    "PlainDraftError",
    "DraftGuardError",
    "MediaProbeError",
    "DRAFT_ROOT_NAME",
    "GENERATED_FILES",
    "DRAFT_PLAINTEXT",
    "DRAFT_ENCRYPTED",
    "DRAFT_CORRUPTED",
    "DRAFT_MISSING",
    "JIANYING_PROCESS_NAMES",
    "DraftState",
    "ensure_utf8_stdio",
    "new_uuid",
    "read_utf8_no_bom",
    "write_utf8_no_bom",
    "write_json",
    "find_draft_root",
    "is_builtin_jianying_path",
    "find_ffprobe",
    "extract_stream_rotation",
    "compute_display_dimensions",
    "parse_ffprobe_payload",
    "probe_media",
    "validate_draft_base_name",
    "make_unique_draft_name",
    "prepare_new_draft_dir",
    "get_running_jianying_processes",
    "assert_jianying_not_running",
    "safe_remove_draft_dir",
    "inspect_draft_state",
]


# ---------------------------------------------------------------- 异常与常量


class PlainDraftError(RuntimeError):
    """明文草稿基础设施的统一基类异常。"""


class DraftGuardError(PlainDraftError):
    """防覆盖 / 防误删 / 进程护栏触发的异常。"""


class MediaProbeError(PlainDraftError):
    """ffprobe 查找、调用或元数据解析失败的异常。"""


DRAFT_ROOT_NAME = "com.lveditor.draft"

GENERATED_FILES = (
    "draft_content.json",
    "draft_meta_info.json",
    "draft_virtual_store.json",
    "draft_agency_config.json",
    "draft_settings",
)

DRAFT_PLAINTEXT = "plaintext"
DRAFT_ENCRYPTED = "encrypted"
DRAFT_CORRUPTED = "corrupted"
DRAFT_MISSING = "missing"

JIANYING_PROCESS_NAMES = ("JianyingPro.exe", "JianyingProTray.exe")

_FORBIDDEN_NAME_CHARS = frozenset('/\\:*?"<>|')
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=_-]+$")
_JIANYING_PROCESS_MAP = {
    name.casefold(): name for name in JIANYING_PROCESS_NAMES
}


# ---------------------------------------------------------------- 基础工具


def ensure_utf8_stdio() -> None:
    """尽力把 stdout / stderr 切到 UTF-8，避免 Windows GBK 终端打印中文崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def new_uuid() -> str:
    """生成大写 UUID4 字符串（与剪映草稿 ID 风格一致）。"""
    return str(uuid.uuid4()).upper()


def read_utf8_no_bom(path: Any) -> str:
    """以 UTF-8 读取文本；文件带 UTF-8 BOM 时抛 ValueError。"""
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("文件带 UTF-8 BOM: {}".format(path))
    return raw.decode("utf-8")


def write_utf8_no_bom(path: Any, text: str) -> None:
    """以 UTF-8 无 BOM、LF 换行写入文本。"""
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def write_json(path: Any, data: Any, indent: int = 2) -> None:
    """写入 UTF-8 无 BOM、LF 换行且保留中文的 JSON 文件。"""
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    write_utf8_no_bom(path, text + "\n")


def find_draft_root(local_appdata: Optional[Any] = None) -> Path:
    """定位剪映草稿根目录；仅按约定拼接路径，不创建目录。"""
    if local_appdata is None or str(local_appdata) == "":
        env_local = os.environ.get("LOCALAPPDATA")
        base = (
            Path(env_local)
            if env_local
            else Path.home() / "AppData" / "Local"
        )
    else:
        base = Path(local_appdata)
    return base / "JianyingPro" / "User Data" / "Projects" / DRAFT_ROOT_NAME


def is_builtin_jianying_path(path: Any) -> bool:
    """判断路径是否位于剪映内置目录（路径中含 JianyingPro 目录段）。"""
    if path is None:
        return False
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        text = str(path)
    normalized = text.replace("\\", "/").strip()
    parts = [part for part in normalized.split("/") if part]
    return any(part.casefold() == "jianyingpro" for part in parts)


def _path_env_to_text(path_env: Any) -> str:
    if path_env is None:
        return os.environ.get("PATH") or os.environ.get("Path") or ""
    if isinstance(path_env, (list, tuple)):
        parts = []
        for item in path_env:
            try:
                parts.append(os.fsdecode(os.fspath(item)))
            except TypeError:
                parts.append(str(item))
        return os.pathsep.join(parts)
    if isinstance(path_env, bytes):
        return os.fsdecode(path_env)
    try:
        return os.fsdecode(os.fspath(path_env))
    except TypeError:
        return str(path_env)


def _ffprobe_candidates_in_dir(directory: Path) -> list[Path]:
    if os.name == "nt":
        pathext = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
        exts = [ext.strip() for ext in pathext.split(";") if ext.strip()]
        if not exts:
            exts = [".COM", ".EXE", ".BAT", ".CMD"]
        names = ["ffprobe" + ext for ext in exts]
        if not any(ext.casefold() == ".exe" for ext in exts):
            names.append("ffprobe.exe")
        # 兼容单测里在 Windows 上直接放无扩展名假 ffprobe 的情况
        names.append("ffprobe")
        return [directory / name for name in names]
    return [directory / "ffprobe"]


def _is_executable_file(candidate: Path) -> bool:
    try:
        if not candidate.is_file():
            return False
    except OSError:
        return False
    if os.name == "nt":
        return True
    return os.access(str(candidate), os.X_OK)


def find_ffprobe(path_env: Optional[Any] = None) -> str:
    """只从全局 PATH 查找独立版 ffprobe，绝不回退剪映内置目录。"""
    path_text = _path_env_to_text(path_env)
    if not path_text.strip():
        raise MediaProbeError(
            "全局 PATH 为空，未找到独立版 ffprobe；请安装独立版 FFmpeg 并加入 PATH"
        )

    builtin_hits: list[str] = []
    for raw_entry in path_text.split(os.pathsep):
        entry = raw_entry.strip()
        if len(entry) >= 2 and entry[0] == entry[-1] == '"':
            entry = entry[1:-1]
        if not entry:
            continue
        directory = Path(entry)
        for candidate in _ffprobe_candidates_in_dir(directory):
            if not _is_executable_file(candidate):
                continue
            candidate_text = str(candidate)
            if is_builtin_jianying_path(candidate_text):
                if candidate_text not in builtin_hits:
                    builtin_hits.append(candidate_text)
                continue
            return str(candidate.resolve())

    if builtin_hits:
        raise MediaProbeError(
            "PATH 命中的 ffprobe 位于剪映内置目录，拒绝使用：{}".format(
                builtin_hits[0]
            )
        )
    raise MediaProbeError(
        "全局 PATH 中未找到独立版 ffprobe；请安装独立版 FFmpeg 并加入 PATH"
    )


# ---------------------------------------------------------------- 护栏① ffprobe 探测


def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _coerce_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_stream_rotation(stream: Any) -> float:
    """提取视频流旋转角，兼容 side_data_list[].rotation / tags.rotate / rotation。"""
    if not isinstance(stream, dict):
        return 0.0

    side_items = stream.get("side_data_list")
    if isinstance(side_items, (list, tuple)):
        for item in side_items:
            if isinstance(item, dict) and item.get("rotation") is not None:
                value = _finite_float(item.get("rotation"))
                if value is not None:
                    return value

    tags = stream.get("tags")
    if isinstance(tags, dict) and tags.get("rotate") is not None:
        value = _finite_float(tags.get("rotate"))
        if value is not None:
            return value

    if stream.get("rotation") is not None:
        value = _finite_float(stream.get("rotation"))
        if value is not None:
            return value
    return 0.0


def compute_display_dimensions(
    width: Any, height: Any, rotation: Any
) -> tuple[int, int]:
    """旋转 ±90 / ±270 度时交换宽高，得到实际显示尺寸。"""
    raw_width = int(width)
    raw_height = int(height)
    if abs(int(round(float(rotation or 0.0)))) % 180 == 90:
        return raw_height, raw_width
    return raw_width, raw_height


def _is_attached_pic_stream(stream: dict[str, Any]) -> bool:
    disposition = stream.get("disposition")
    if not isinstance(disposition, dict):
        return False
    flag = disposition.get("attached_pic")
    if flag is None or flag is False:
        return False
    if isinstance(flag, str):
        return flag.strip().casefold() in ("1", "true", "yes")
    try:
        return int(flag) == 1
    except (TypeError, ValueError):
        return bool(flag)


def _parse_fps_rate(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = _finite_float(value)
        return number if number is not None and number > 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if "/" in text:
        num_text, den_text = text.split("/", 1)
        try:
            numerator = float(num_text.strip())
            denominator = float(den_text.strip())
        except ValueError:
            return None
        if (
            not math.isfinite(numerator)
            or not math.isfinite(denominator)
            or denominator == 0
            or numerator <= 0
        ):
            return None
        rate = numerator / denominator
        return rate if math.isfinite(rate) and rate > 0 else None
    number = _finite_float(text)
    return number if number is not None and number > 0 else None


def _extract_fps(stream: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate", "fps"):
        rate = _parse_fps_rate(stream.get(key))
        if rate is not None:
            return float(rate)
    return 0.0


def parse_ffprobe_payload(payload: Any, media_path: Any = None) -> dict[str, Any]:
    """纯函数解析 ffprobe JSON，过滤封面流并返回显示尺寸、旋转角、fps 与音轨信息。"""
    label = "<memory>" if media_path is None else str(media_path)
    if not isinstance(payload, dict):
        raise MediaProbeError("ffprobe 输出不是 JSON 对象: {}".format(label))

    streams = payload.get("streams")
    if not isinstance(streams, (list, tuple)):
        streams = []
    streams = [stream for stream in streams if isinstance(stream, dict)]

    video_stream: Optional[dict[str, Any]] = None
    for stream in streams:
        if stream.get("codec_type") != "video":
            continue
        if _is_attached_pic_stream(stream):
            continue
        video_stream = stream
        break

    if video_stream is None:
        raise MediaProbeError("素材缺少有效视频流（已过滤封面流）: {}".format(label))

    raw_width = _coerce_int(video_stream.get("width"))
    raw_height = _coerce_int(video_stream.get("height"))
    if raw_width is None or raw_height is None or raw_width <= 0 or raw_height <= 0:
        raise MediaProbeError("素材视频流缺少合法宽高: {}".format(label))

    coded_width = _coerce_int(video_stream.get("coded_width"))
    coded_height = _coerce_int(video_stream.get("coded_height"))
    if coded_width is None or coded_width <= 0:
        coded_width = raw_width
    if coded_height is None or coded_height <= 0:
        coded_height = raw_height

    rotation = extract_stream_rotation(video_stream)
    width, height = compute_display_dimensions(raw_width, raw_height, rotation)

    fmt = payload.get("format")
    if not isinstance(fmt, dict):
        fmt = {}
    duration_us: Optional[int] = None
    for raw_duration in (fmt.get("duration"), video_stream.get("duration")):
        seconds = _finite_float(raw_duration)
        if seconds is None or seconds <= 0:
            continue
        candidate_us = int(round(seconds * 1_000_000))
        if candidate_us > 0:
            duration_us = candidate_us
            break
    if duration_us is None or duration_us <= 0:
        raise MediaProbeError("素材缺少有效时长信息: {}".format(label))

    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    return {
        "duration_us": duration_us,
        "width": width,
        "height": height,
        "coded_width": coded_width,
        "coded_height": coded_height,
        "rotation": rotation,
        "fps": _extract_fps(video_stream),
        "has_audio": bool(has_audio),
        "file_size_bytes": None,
    }


def _decode_process_text(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        encodings = ["utf-8"]
        if os.name == "nt":
            encodings.append("mbcs")
        for encoding in encodings:
            try:
                return raw.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                continue
        return raw.decode("utf-8", errors="replace")
    return str(data)


def probe_media(
    media_path: Any,
    ffprobe_path: Optional[Any] = None,
    timeout: float = 60,
) -> dict[str, Any]:
    """调用独立 ffprobe 只读探测素材元数据，支持 Windows 中文路径。"""
    media = Path(media_path)
    if not media.is_file():
        raise MediaProbeError("素材文件不存在或不是普通文件: {}".format(media))
    try:
        abs_path = media.resolve()
        file_size_bytes = abs_path.stat().st_size
    except OSError as exc:
        raise MediaProbeError(
            "读取素材路径/大小失败: {} ({})".format(media, type(exc).__name__)
        ) from exc

    if ffprobe_path is None:
        ffprobe_text = find_ffprobe()
    else:
        ffprobe_text = _path_env_to_text(ffprobe_path)
        if not ffprobe_text.strip():
            raise MediaProbeError("ffprobe 路径为空，无法探测素材: {}".format(abs_path))
        if is_builtin_jianying_path(ffprobe_text):
            raise MediaProbeError(
                "ffprobe 位于剪映内置目录，拒绝使用: {}".format(ffprobe_text)
            )

    cmd = [
        ffprobe_text,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(abs_path),
    ]
    run_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": timeout,
        "shell": False,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(
            "ffprobe 探测超时（{}s）: {}".format(timeout, abs_path)
        ) from exc
    except OSError as exc:
        raise MediaProbeError(
            "无法启动 ffprobe（{}）: {} ({})".format(
                ffprobe_text, abs_path, type(exc).__name__
            )
        ) from exc

    returncode = getattr(proc, "returncode", 1)
    stderr_text = _decode_process_text(getattr(proc, "stderr", b"")).strip()
    if returncode != 0:
        raise MediaProbeError(
            "ffprobe 读取失败（退出码 {}）: {} ({})".format(
                returncode, abs_path, stderr_text[:500] or "无错误输出"
            )
        )

    stdout_text = _decode_process_text(getattr(proc, "stdout", b""))
    if not stdout_text.strip():
        raise MediaProbeError("ffprobe 未返回 JSON 输出: {}".format(abs_path))
    try:
        payload = json.loads(stdout_text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise MediaProbeError(
            "ffprobe 输出不是合法 JSON: {}".format(abs_path)
        ) from exc

    result = parse_ffprobe_payload(payload, str(abs_path))
    result["abs_path"] = str(abs_path)
    result["file_size_bytes"] = int(file_size_bytes)
    return result


# ---------------------------------------------------------------- 护栏② 防覆盖与进程护栏


def validate_draft_base_name(name: Any) -> str:
    """校验草稿基础名称：非空、不为 . / ..、不含路径分隔符与 Windows 非法字符。"""
    if not isinstance(name, str):
        raise DraftGuardError("草稿基础名称必须是字符串")
    if not name.strip():
        raise DraftGuardError("草稿基础名称不能为空")
    if name in (".", ".."):
        raise DraftGuardError("草稿基础名称不能为 . 或 ..")
    bad_chars = []
    for ch in name:
        if (
            ch in _FORBIDDEN_NAME_CHARS
            or ch == "\x00"
            or ord(ch) < 0x20
            or ord(ch) == 0x7F
        ):
            if ch not in bad_chars:
                bad_chars.append(ch)
    if bad_chars:
        printable = "".join(
            ch if ch.isprintable() else "\\x{:02x}".format(ord(ch))
            for ch in bad_chars
        )
        raise DraftGuardError(
            "草稿基础名称包含非法字符: {!r} ({})".format(name, printable)
        )
    return name


def _format_suffix_timestamp(now: Any) -> str:
    if now is None:
        dt = datetime.now()
    elif isinstance(now, datetime):
        dt = now
    elif isinstance(now, date):
        dt = datetime(now.year, now.month, now.day)
    elif isinstance(now, (int, float)) and not isinstance(now, bool):
        dt = datetime.fromtimestamp(float(now))
    elif isinstance(now, str):
        text = now.strip()
        dt = None
        for fmt in ("%Y%m%d_%H%M%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d%H%M%S"):
            try:
                dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if dt is None:
            try:
                dt = datetime.fromisoformat(text)
            except ValueError as exc:
                raise DraftGuardError(
                    "now 字符串无法解析为日期时间: {!r}".format(now)
                ) from exc
    elif hasattr(now, "strftime"):
        dt = now
    else:
        raise DraftGuardError("now 参数类型不支持: {}".format(type(now).__name__))
    return dt.strftime("%Y%m%d_%H%M%S")


def _path_entry_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def make_unique_draft_name(
    base_name: Any,
    parent_dir: Optional[Any] = None,
    now: Any = None,
) -> str:
    """生成带 _YYYYMMDD_HHMMSS 后缀的草稿名，并在 parent_dir 中避让同名冲突。"""
    base = validate_draft_base_name(base_name)
    stamp = _format_suffix_timestamp(now)
    candidate = "{}_{}".format(base, stamp)
    if parent_dir is None:
        return candidate

    parent = Path(parent_dir)

    def available(name: str) -> bool:
        return not _path_entry_exists(parent / name)

    if available(candidate):
        return candidate
    for index in range(1, 100):
        alternate = "{}_{:02d}".format(candidate, index)
        if available(alternate):
            return alternate
    while True:
        alternate = "{}_{}".format(candidate, secrets.token_hex(2))
        if available(alternate):
            return alternate


def prepare_new_draft_dir(
    output_dir: Any,
    draft_root: Optional[Any] = None,
) -> Path:
    """校验并创建全新的草稿目录；绝不覆盖已有路径。"""
    target = Path(output_dir).resolve()
    root = (
        Path(draft_root).resolve()
        if draft_root is not None
        else find_draft_root().resolve()
    )
    if target == root:
        raise DraftGuardError("拒绝直接写入草稿根目录: {}".format(target))

    if _path_entry_exists(target):
        if (
            target.is_dir()
            and not target.is_symlink()
            and (target / "Timelines").is_dir()
        ):
            raise FileExistsError(
                "拒绝覆盖已含 Timelines 子目录的旧草稿: {}".format(target)
            )
        raise FileExistsError("目标路径已存在，禁止覆盖: {}".format(target))

    target.mkdir(parents=True, exist_ok=False)
    return target


def _list_windows_processes_toolhelp() -> Optional[list[str]]:
    """通过 Win32 CreateToolhelp32Snapshot 只读枚举进程名（零子进程、零 WMI）。"""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        TH32CS_SNAPPROCESS = 0x00000002
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        MAX_PATH = 260

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * MAX_PATH),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESSENTRY32W),
        ]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESSENTRY32W),
        ]
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snapshot or snapshot == INVALID_HANDLE_VALUE:
            return None
        names: list[str] = []
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while ok:
                exe_name = entry.szExeFile.strip()
                if exe_name:
                    names.append(exe_name)
                ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)
        return names
    except Exception:
        return None


def _default_process_lister() -> list[str]:
    if os.name != "nt":
        return []
    toolhelp_names = _list_windows_processes_toolhelp()
    if toolhelp_names is not None:
        return toolhelp_names
    cmd = ["tasklist", "/FO", "CSV", "/NH"]
    run_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": 10,
        "shell": False,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except (OSError, subprocess.SubprocessError) as exc:
        raise DraftGuardError(
            "tasklist 进程探测失败，无法确认剪映是否在运行: {}".format(
                type(exc).__name__
            )
        ) from exc

    returncode = getattr(proc, "returncode", 1)
    if returncode != 0:
        stderr_text = _decode_process_text(getattr(proc, "stderr", b"")).strip()
        raise DraftGuardError(
            "tasklist 进程探测失败（退出码 {}）: {}".format(
                returncode, stderr_text[:200] or "无错误输出"
            )
        )
    stdout_text = _decode_process_text(getattr(proc, "stdout", b""))
    names: list[str] = []
    try:
        for row in csv.reader(io.StringIO(stdout_text)):
            if row and row[0].strip():
                names.append(row[0].strip())
    except csv.Error as exc:
        raise DraftGuardError("tasklist 输出解析失败: {}".format(exc)) from exc
    return names


def _normalize_process_name(value: Any) -> Optional[str]:
    if isinstance(value, (bytes, bytearray)):
        value = _decode_process_text(value)
    if not isinstance(value, str):
        return None
    text = value.strip().strip('"').strip("'").strip()
    if not text:
        return None
    text = text.replace("/", "\\").rsplit("\\", 1)[-1]
    text = text.strip().strip('"').strip("'").rstrip("\x00").strip()
    return text.casefold() if text else None


def _iter_lister_process_names(result: Any) -> Iterator[Any]:
    if result is None:
        return
    if isinstance(result, (bytes, bytearray, str)):
        text = _decode_process_text(result)
        try:
            for row in csv.reader(io.StringIO(text)):
                if row:
                    yield row[0]
        except csv.Error:
            for line in text.splitlines():
                if line.strip():
                    yield line.split(",", 1)[0]
        return
    if isinstance(result, dict):
        iterable: Any = result.keys()
    else:
        try:
            iterable = iter(result)
        except TypeError:
            yield result
            return
    for item in iterable:
        if isinstance(item, (bytes, bytearray, str)):
            text = _decode_process_text(item).strip()
            if not text:
                continue
            if text.startswith('"') or "\n" in text or "\r" in text:
                try:
                    for row in csv.reader(io.StringIO(text)):
                        if row:
                            yield row[0]
                except csv.Error:
                    yield text
            else:
                yield text
        elif isinstance(item, dict):
            lowered = {str(key).strip().casefold(): value for key, value in item.items()}
            for key in (
                "name",
                "image_name",
                "imagename",
                "image",
                "process",
                "process_name",
                "映像名称",
                "进程名",
            ):
                if key in lowered:
                    yield lowered[key]
                    break
        elif isinstance(item, (list, tuple)):
            if item:
                yield item[0]
        else:
            yield item


def get_running_jianying_processes(
    process_lister: Optional[Callable[[], Any]] = None,
) -> list[str]:
    """只读检测正在运行的剪映进程；大小写不敏感，支持注入 process_lister 单测。"""
    lister = process_lister if process_lister is not None else _default_process_lister
    try:
        raw_result = lister()
    except DraftGuardError:
        raise
    except Exception as exc:
        raise DraftGuardError(
            "检测剪映进程失败: {}: {}".format(type(exc).__name__, exc)
        ) from exc

    running: set[str] = set()
    for item in _iter_lister_process_names(raw_result):
        normalized = _normalize_process_name(item)
        if normalized in _JIANYING_PROCESS_MAP:
            running.add(normalized)
    return [
        name for name in JIANYING_PROCESS_NAMES if name.casefold() in running
    ]


def assert_jianying_not_running(
    action: str = "修改或删除草稿目录",
    process_lister: Optional[Callable[[], Any]] = None,
) -> None:
    """剪映主程序或托盘进程仍在运行时抛出 DraftGuardError，禁止继续操作。"""
    running = get_running_jianying_processes(process_lister=process_lister)
    if running:
        raise DraftGuardError(
            "检测到剪映进程正在运行（{}），禁止{}；"
            "请先保存并完全退出剪映（含托盘）后重试".format(
                "、".join(running), action
            )
        )


def safe_remove_draft_dir(
    target_dir: Any,
    draft_root: Optional[Any] = None,
    process_lister: Optional[Callable[[], Any]] = None,
) -> None:
    """在剪映未运行且通过保护校验后，安全删除单个草稿目录。"""
    assert_jianying_not_running("删除草稿目录", process_lister=process_lister)

    target = Path(target_dir)
    root = Path(draft_root) if draft_root is not None else find_draft_root()
    try:
        target_resolved = target.resolve()
        root_resolved = root.resolve()
    except OSError as exc:
        raise DraftGuardError(
            "无法解析目标草稿路径: {} ({})".format(target, type(exc).__name__)
        ) from exc

    if (
        target_resolved == root_resolved
        or target_resolved in root_resolved.parents
    ):
        raise DraftGuardError(
            "拒绝删除草稿根目录或其上级目录: {}".format(target_resolved)
        )

    if target_resolved.is_symlink():
        raise DraftGuardError(
            "目标路径是符号链接，拒绝删除: {}".format(target_resolved)
        )
    if not target_resolved.exists():
        return
    if not target_resolved.is_dir():
        raise DraftGuardError(
            "目标路径不是草稿目录，拒绝删除: {}".format(target_resolved)
        )
    if _path_entry_exists(target_resolved / "Timelines"):
        raise DraftGuardError(
            "拒绝删除仍含 Timelines 子目录的草稿: {}".format(target_resolved)
        )
    if _path_entry_exists(target_resolved / "root_meta_info.json"):
        raise DraftGuardError(
            "拒绝删除含 root_meta_info.json 的目录: {}".format(target_resolved)
        )

    try:
        shutil.rmtree(target_resolved)
    except OSError as exc:
        raise DraftGuardError(
            "删除草稿目录失败: {} ({})".format(
                target_resolved, type(exc).__name__
            )
        ) from exc
    if target_resolved.exists():
        raise DraftGuardError(
            "删除后目标路径仍然存在: {}".format(target_resolved)
        )


# ---------------------------------------------------------------- 护栏④ 草稿只读状态判定


@dataclass
class DraftState:
    """单个草稿的只读状态判定结果（绝不解密）。"""

    path: str
    state: str
    has_timelines_dir: bool
    detail: str
    size_bytes: Optional[int] = None


def inspect_draft_state(path: Any) -> DraftState:
    """纯只读判定草稿状态（plaintext / encrypted / corrupted / missing）。

    只读取文件内容与 Timelines 目录存在性，绝不解密、绝不触碰 videoeditor.dll。
    """
    p = Path(path)
    if p.is_dir():
        draft_file = p / "draft_content.json"
        has_timelines = (p / "Timelines").is_dir()
        target_desc = "草稿目录中不存在 draft_content.json"
    else:
        draft_file = p
        try:
            has_timelines = p.parent.is_dir() and (p.parent / "Timelines").is_dir()
        except OSError:
            has_timelines = False
        target_desc = "路径不存在（找不到草稿目录或 draft_content.json）"

    def result(
        state: str, detail: str, size: Optional[int] = None
    ) -> DraftState:
        return DraftState(
            path=str(p),
            state=state,
            has_timelines_dir=bool(has_timelines),
            detail=detail,
            size_bytes=size,
        )

    if not p.exists():
        return result(DRAFT_MISSING, target_desc)
    if p.is_dir():
        if not draft_file.exists():
            return result(DRAFT_MISSING, target_desc)
        if not draft_file.is_file():
            return result(DRAFT_CORRUPTED, "draft_content.json 不是普通文件")
    else:
        if not draft_file.is_file():
            return result(DRAFT_CORRUPTED, "传入路径不是普通文件")

    try:
        raw = draft_file.read_bytes()
    except OSError as exc:
        return result(DRAFT_CORRUPTED, "只读打开失败：{}".format(type(exc).__name__))

    size = len(raw)
    if size == 0:
        return result(DRAFT_CORRUPTED, "文件为空（0 字节），按损坏处理", size)

    body = raw
    if body.startswith(b"\xef\xbb\xbf"):
        body = body[3:]
    stripped = body.lstrip(b" \t\r\n")

    if stripped.startswith(b"{"):
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            return result(
                DRAFT_CORRUPTED,
                "文件头是 { 但不是合法 UTF-8，按损坏处理",
                size,
            )
        try:
            obj = json.loads(text)
        except Exception:
            return result(
                DRAFT_CORRUPTED,
                "文件头是 { 但 JSON 截断或损坏（明文特征不完整）",
                size,
            )
        if not isinstance(obj, dict):
            return result(
                DRAFT_CORRUPTED,
                "文件头是 { 但顶层不是 JSON 对象，按损坏处理",
                size,
            )
        return result(DRAFT_PLAINTEXT, "文件头为 { 且 JSON 完整可解析，判定为明文草稿", size)

    head = body[:4096]
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return result(
            DRAFT_ENCRYPTED,
            "文件头不是 { 且包含二进制字节，疑似加密草稿（只读判定，绝不解密）",
            size,
        )
    if any(
        (b < 0x20 and b not in (0x09, 0x0A, 0x0D)) or b == 0x7F
        for b in head
    ):
        return result(
            DRAFT_ENCRYPTED,
            "文件头不是 { 且包含二进制控制字符，疑似加密草稿（只读判定，绝不解密）",
            size,
        )
    compact = "".join(text.split())
    if len(compact) >= 16 and _BASE64_RE.match(compact):
        return result(
            DRAFT_ENCRYPTED,
            "文件头不是 {，内容符合 Base64 密文特征，疑似加密草稿（只读判定，绝不解密）",
            size,
        )
    return result(
        DRAFT_CORRUPTED,
        "文件头不是 {，也不是可识别的密文，按损坏文件处理",
        size,
    )
