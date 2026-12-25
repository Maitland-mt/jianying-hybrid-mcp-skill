#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把纯自研明文草稿安全登记到剪映首页草稿索引（root_meta_info.json）。

登记铁律：
- 入口先硬拦剪映主程序 / 托盘进程；
- 只登记通过 verifier 校验的完整草稿，拒绝残稿；
- 写盘前先在同目录生成带时间戳的备份并核对大小；
- 仅追加且幂等，已存在的草稿目录直接跳过；
- 临时文件 + fsync + 回读校验 + os.replace 原子替换；
- 索引缺失或结构异常时直接中止，绝不新建或猜测覆盖。
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

try:
    from . import guards, verifier
    from .guards import PlainDraftError
except ImportError:  # 兼容直接脚本/单文件导入
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    import guards  # type: ignore
    import verifier  # type: ignore
    from guards import PlainDraftError  # type: ignore

__all__ = [
    "DraftRegisterError",
    "DraftRegisterResult",
    "normalize_index_path",
    "build_store_entry",
    "register_draft_to_index",
]


# ---------------------------------------------------------------- 异常与结果


class DraftRegisterError(PlainDraftError):
    """草稿登记到剪映首页列表失败时抛出的中文异常。"""


@dataclass
class DraftRegisterResult:
    """一次草稿登记的结果摘要。"""

    draft_dir: Path
    draft_root: Path
    index_path: Path
    draft_id: str
    draft_name: str
    status: str
    backup_path: Optional[Path]
    previous_count: int
    new_count: int
    reason: str


# ---------------------------------------------------------------- 基础工具


def normalize_index_path(path: Any) -> str:
    """归一化索引中的草稿路径，用于 Windows 大小写与斜杠无关的判重。"""
    if path is None:
        return ""
    text = str(path).strip()
    if not text:
        return ""
    try:
        return os.path.normcase(os.path.normpath(text))
    except (TypeError, ValueError):
        return ""


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _safe_unlink(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _require_non_negative_int(
    value: Any,
    label: str,
    *,
    default: Optional[int] = None,
) -> int:
    if value is None:
        if default is not None:
            return default
        raise DraftRegisterError("{} 必须是非负整数（当前缺失）".format(label))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DraftRegisterError(
            "{} 必须是非负整数（当前 {!r}）".format(label, value)
        )
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise DraftRegisterError(
                "{} 必须是非负整数（当前 {!r}）".format(label, value)
            )
    number = int(value)
    if number < 0:
        raise DraftRegisterError(
            "{} 必须 >= 0（当前 {!r}）".format(label, value)
        )
    return number


def _resolve_now_datetime(now: Any) -> datetime:
    if now is None:
        return datetime.now()
    if isinstance(now, datetime):
        return now
    if isinstance(now, date):
        return datetime(now.year, now.month, now.day)
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        try:
            return datetime.fromtimestamp(float(now))
        except (OSError, OverflowError, ValueError) as exc:
            raise DraftRegisterError(
                "now 时间戳无法转换为日期时间: {!r}".format(now)
            ) from exc
    if isinstance(now, str):
        text = now.strip()
        for fmt in ("%Y%m%d_%H%M%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d%H%M%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(text)
        except ValueError as exc:
            raise DraftRegisterError(
                "now 字符串无法解析为日期时间: {!r}".format(now)
            ) from exc
    if hasattr(now, "strftime"):
        return now
    raise DraftRegisterError("now 参数类型不支持: {}".format(type(now).__name__))


def _resolve_now_us(now_dt: datetime, now: Any) -> int:
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        try:
            return int(float(now) * 1_000_000)
        except (OverflowError, ValueError) as exc:
            raise DraftRegisterError(
                "now 时间戳无法转换为微秒: {!r}".format(now)
            ) from exc
    try:
        return int(now_dt.timestamp() * 1_000_000)
    except (OSError, OverflowError, ValueError):
        return int(time.time() * 1_000_000)


# ---------------------------------------------------------------- 索引条目构造


def build_store_entry(
    draft_dir: Any,
    draft_root: Any,
    draft_meta: Any,
    *,
    now_us: Optional[int] = None,
) -> dict[str, Any]:
    """根据新草稿自带元数据构造 all_draft_store 追加条目（不复制历史值）。"""
    if not isinstance(draft_meta, dict):
        raise DraftRegisterError("草稿元数据 draft_meta 必须是 JSON 对象（dict）")
    try:
        resolved_draft = Path(draft_dir).resolve()
        resolved_root = Path(draft_root).resolve()
    except (OSError, TypeError, ValueError) as exc:
        raise DraftRegisterError(
            "无法解析草稿目录或草稿根目录：{}: {}".format(
                type(exc).__name__, exc
            )
        ) from exc

    draft_id = draft_meta.get("draft_id")
    if not isinstance(draft_id, str) or not draft_id.strip():
        raise DraftRegisterError(
            "draft_meta_info.json 的 draft_id 必须是非空字符串（当前 {!r}）".format(
                draft_id
            )
        )
    draft_id = draft_id.strip()

    draft_name = draft_meta.get("draft_name")
    if not isinstance(draft_name, str) or not draft_name.strip():
        raise DraftRegisterError(
            "draft_meta_info.json 的 draft_name 必须是非空字符串（当前 {!r}）".format(
                draft_name
            )
        )

    now_value = _require_non_negative_int(now_us, "now_us") if now_us is not None else int(
        time.time() * 1_000_000
    )
    tm_duration = _require_non_negative_int(
        draft_meta.get("tm_duration"),
        "draft_meta_info.json 的 tm_duration",
    )
    tm_draft_create = _require_non_negative_int(
        draft_meta.get("tm_draft_create"),
        "draft_meta_info.json 的 tm_draft_create",
        default=now_value,
    )
    tm_draft_modified = _require_non_negative_int(
        draft_meta.get("tm_draft_modified"),
        "draft_meta_info.json 的 tm_draft_modified",
        default=now_value,
    )
    timeline_materials_size = _require_non_negative_int(
        draft_meta.get("draft_timeline_materials_size_"),
        "draft_meta_info.json 的 draft_timeline_materials_size_",
        default=0,
    )

    cover_file = resolved_draft / "draft_cover.jpg"
    try:
        has_cover = cover_file.is_file()
    except OSError:
        has_cover = False
    draft_cover = cover_file.as_posix() if has_cover else ""

    return {
        "draft_cloud_auto_build": False,
        "draft_cloud_auto_build_time": 0,
        "draft_cloud_capcut_purchase_info": "",
        "draft_cloud_last_action_download": False,
        "draft_cloud_materials": [],
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": draft_cover,
        "draft_fold_path": resolved_draft.as_posix(),
        "draft_id": draft_id,
        "draft_is_ai_shorts": False,
        "draft_is_invisible": False,
        "draft_json_file": (resolved_draft / "draft_content.json").as_posix(),
        "draft_name": draft_name,
        "draft_new_version": "",
        "draft_root_path": resolved_root.as_posix(),
        "draft_timeline_materials_size_": timeline_materials_size,
        "draft_type": "",
        "draft_removable_storage_device": "",
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_modified": 0,
        "tm_draft_create": tm_draft_create,
        "tm_draft_modified": tm_draft_modified,
        "tm_draft_removed": 0,
        "tm_duration": tm_duration,
        "tm_extra_info": None,
    }


# ---------------------------------------------------------------- 读写与备份


def _check_media_paths_exist(draft_meta: dict[str, Any]) -> None:
    """确认 draft_meta_info.json 中的所有本地素材路径真实存在，拒绝登记离线残稿。"""
    draft_materials = draft_meta.get("draft_materials")
    if not isinstance(draft_materials, list):
        return
    missing: list[str] = []
    for group in draft_materials:
        if not isinstance(group, dict) or group.get("type") != 0:
            continue
        items = group.get("value")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_path = item.get("file_Path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                missing.append(repr(raw_path))
                continue
            try:
                ok = Path(raw_path).is_file()
            except OSError:
                ok = False
            if not ok:
                missing.append(raw_path)
    if missing:
        first_five = missing[:5]
        raise DraftRegisterError(
            "草稿引用的素材文件缺失，拒绝登记残稿（共 {} 项，列出前 {} 项）：\n{}".format(
                len(missing),
                len(first_five),
                "\n".join(
                    "{}. {}".format(index, path)
                    for index, path in enumerate(first_five, 1)
                ),
            )
        )


def _load_draft_meta(draft_path: Path) -> dict[str, Any]:
    meta_file = draft_path / "draft_meta_info.json"
    try:
        text = guards.read_utf8_no_bom(meta_file)
    except ValueError as exc:
        raise DraftRegisterError(
            "草稿元数据 draft_meta_info.json 不是 UTF-8 无 BOM 文本: {}".format(
                exc
            )
        ) from exc
    except OSError as exc:
        raise DraftRegisterError(
            "无法读取草稿元数据 draft_meta_info.json：{}: {}".format(
                type(exc).__name__, exc
            )
        ) from exc
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise DraftRegisterError(
            "草稿元数据 draft_meta_info.json 不是合法 JSON: {}".format(exc)
        ) from exc
    if not isinstance(data, dict):
        raise DraftRegisterError(
            "草稿元数据 draft_meta_info.json 顶层必须是 JSON 对象，当前为 {}".format(
                type(data).__name__
            )
        )
    return data


def _load_index(meta_index: Path) -> tuple[dict[str, Any], list[Any]]:
    try:
        exists = meta_index.exists()
        is_file = meta_index.is_file() if exists else False
    except OSError as exc:
        raise DraftRegisterError(
            "无法检查剪映首页索引文件：{}: {}".format(type(exc).__name__, exc)
        ) from exc
    if not exists:
        raise DraftRegisterError(
            "剪映首页索引文件不存在，拒绝新建或猜测结构覆盖: {}".format(meta_index)
        )
    if not is_file:
        raise DraftRegisterError(
            "剪映首页索引路径不是文件，拒绝登记: {}".format(meta_index)
        )
    try:
        text = guards.read_utf8_no_bom(meta_index)
    except ValueError as exc:
        raise DraftRegisterError(
            "剪映首页索引文件不是 UTF-8 无 BOM 文本，拒绝登记: {}: {}".format(
                meta_index, exc
            )
        ) from exc
    except OSError as exc:
        raise DraftRegisterError(
            "无法读取剪映首页索引文件 {}：{}: {}".format(
                meta_index, type(exc).__name__, exc
            )
        ) from exc
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise DraftRegisterError(
            "剪映首页索引文件不是合法 JSON，拒绝登记: {}: {}".format(
                meta_index, exc
            )
        ) from exc
    if not isinstance(data, dict):
        raise DraftRegisterError(
            "剪映首页索引文件顶层必须是 JSON 对象（dict），当前为 {}".format(
                type(data).__name__
            )
        )
    store = data.get("all_draft_store")
    if not isinstance(store, list):
        raise DraftRegisterError(
            "剪映首页索引文件缺少 list 类型 all_draft_store 字段，拒绝登记"
        )
    return data, store


def _backup_index_file(meta_index: Path, now_dt: datetime) -> Path:
    stamp = now_dt.strftime("%Y%m%d_%H%M%S")
    base_name = "{}.bak_{}".format(meta_index.name, stamp)
    parent = meta_index.parent
    backup_path = parent / base_name
    if _path_exists(backup_path):
        chosen: Optional[Path] = None
        for index in range(1, 100):
            candidate = parent / "{}_{:02d}".format(base_name, index)
            if not _path_exists(candidate):
                chosen = candidate
                break
        if chosen is None:
            raise DraftRegisterError(
                "同一秒内的备份文件名已用尽（_01.._99），拒绝覆盖已有备份: {}".format(
                    base_name
                )
            )
        backup_path = chosen

    try:
        shutil.copy2(meta_index, backup_path)
        src_size = meta_index.stat().st_size
        dst_size = backup_path.stat().st_size
    except OSError as exc:
        _safe_unlink(backup_path)
        raise DraftRegisterError(
            "备份剪映首页索引文件失败：{}: {}".format(type(exc).__name__, exc)
        ) from exc
    if src_size != dst_size:
        _safe_unlink(backup_path)
        raise DraftRegisterError(
            "备份索引文件大小不一致（源 {} 字节，备份 {} 字节），中止登记".format(
                src_size, dst_size
            )
        )
    return backup_path


def _atomic_write_index(
    meta_index: Path,
    payload: dict[str, Any],
    original_store: list[Any],
    entry: dict[str, Any],
    previous_count: int,
) -> None:
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    except (TypeError, ValueError) as exc:
        raise DraftRegisterError(
            "索引内容序列化为 JSON 失败：{}: {}".format(
                type(exc).__name__, exc
            )
        ) from exc

    tmp_path: Optional[Path] = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".{}.".format(meta_index.name),
            suffix=".tmp",
            dir=str(meta_index.parent),
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())

        try:
            check_text = guards.read_utf8_no_bom(tmp_path)
            check_data = json.loads(check_text)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise DraftRegisterError(
                "临时索引文件回读校验失败：{}: {}".format(
                    type(exc).__name__, exc
                )
            ) from exc
        if not isinstance(check_data, dict):
            raise DraftRegisterError("临时索引文件顶层必须是 JSON 对象")
        check_store = check_data.get("all_draft_store")
        if not isinstance(check_store, list):
            raise DraftRegisterError("临时索引文件缺少 list 类型 all_draft_store 字段")
        if len(check_store) != previous_count + 1:
            raise DraftRegisterError(
                "临时索引文件条目数异常（期望 {}，实际 {}）".format(
                    previous_count + 1, len(check_store)
                )
            )
        if check_store[:previous_count] != list(original_store):
            raise DraftRegisterError(
                "临时索引文件历史条目与原列表不一致，中止原子替换"
            )
        last_entry = check_store[-1]
        if not isinstance(last_entry, dict):
            raise DraftRegisterError("临时索引文件末条不是 JSON 对象")
        if last_entry.get("draft_id") != entry.get("draft_id"):
            raise DraftRegisterError("临时索引文件末条 draft_id 不匹配")
        if normalize_index_path(
            last_entry.get("draft_fold_path")
        ) != normalize_index_path(entry.get("draft_fold_path")):
            raise DraftRegisterError(
                "临时索引文件末条归一化 draft_fold_path 不匹配"
            )

        os.replace(str(tmp_path), str(meta_index))
        tmp_path = None
    except DraftRegisterError:
        raise
    except OSError as exc:
        raise DraftRegisterError(
            "原子写入剪映首页索引文件失败：{}: {}".format(
                type(exc).__name__, exc
            )
        ) from exc
    finally:
        if tmp_path is not None:
            _safe_unlink(tmp_path)


# ---------------------------------------------------------------- 登记主入口


def register_draft_to_index(
    draft_dir: Any,
    *,
    draft_root: Optional[Any] = None,
    index_path: Optional[Any] = None,
    process_lister: Optional[Any] = None,
    now: Any = None,
) -> DraftRegisterResult:
    """把校验通过的明文草稿幂等登记到剪映首页索引（仅追加，原子写盘）。"""
    # a) 入口先硬拦剪映主程序 / 托盘进程
    guards.assert_jianying_not_running(
        "登记草稿到剪映首页列表", process_lister=process_lister
    )

    # b) 校验草稿目录存在且通过完整草稿校验，拒绝登记残稿
    try:
        draft_candidate = Path(draft_dir)
    except (TypeError, ValueError) as exc:
        raise DraftRegisterError(
            "草稿目录路径无效: {!r}".format(draft_dir)
        ) from exc
    try:
        draft_exists = draft_candidate.exists()
        draft_is_dir = draft_candidate.is_dir() if draft_exists else False
    except OSError as exc:
        raise DraftRegisterError(
            "无法检查草稿目录 {}：{}: {}".format(
                draft_dir, type(exc).__name__, exc
            )
        ) from exc
    if not draft_exists:
        raise DraftRegisterError(
            "草稿目录不存在，拒绝登记: {}".format(draft_dir)
        )
    if not draft_is_dir:
        raise DraftRegisterError(
            "草稿路径不是目录，拒绝登记: {}".format(draft_dir)
        )
    draft_path = draft_candidate.resolve()

    try:
        verify_errors = verifier.verify_generated_draft(draft_path)
    except DraftRegisterError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DraftRegisterError(
            "调用草稿校验器失败，拒绝登记：{}: {}".format(
                type(exc).__name__, exc
            )
        ) from exc
    if verify_errors:
        if isinstance(verify_errors, str):
            error_list = [verify_errors]
        else:
            try:
                error_list = list(verify_errors)
            except TypeError:
                error_list = [str(verify_errors)]
        first_five = [str(item) for item in error_list[:5]]
        raise DraftRegisterError(
            "草稿校验未通过，拒绝登记残稿（共 {} 条错误，列出前 {} 条）：\n{}".format(
                len(error_list),
                len(first_five),
                "\n".join(
                    "{}. {}".format(index, message)
                    for index, message in enumerate(first_five, 1)
                ),
            )
        )

    # 确定草稿根目录与首页索引路径（不硬编码本机路径）
    try:
        if draft_root is not None:
            root_input = Path(draft_root)
        elif index_path is not None:
            root_input = Path(index_path).parent
        else:
            root_input = guards.find_draft_root()
        root_resolved = root_input.resolve()
        if index_path is not None:
            meta_index = Path(index_path).resolve()
        else:
            meta_index = (root_resolved / "root_meta_info.json").resolve()
    except (OSError, TypeError, ValueError) as exc:
        raise DraftRegisterError(
            "无法解析草稿根目录或首页索引路径：{}: {}".format(
                type(exc).__name__, exc
            )
        ) from exc

    now_dt = _resolve_now_datetime(now)
    now_value_us = _resolve_now_us(now_dt, now)
    draft_meta = _load_draft_meta(draft_path)
    _check_media_paths_exist(draft_meta)
    entry = build_store_entry(
        draft_path, root_resolved, draft_meta, now_us=now_value_us
    )

    # a) 边界防呆：索引缺失 / BOM / 非法 JSON / 结构异常直接中止
    index_data, original_store = _load_index(meta_index)
    previous_count = len(original_store)

    # d) 仅追加且幂等：归一化 draft_fold_path 判重，命中直接跳过
    target_norm = normalize_index_path(entry["draft_fold_path"])
    if target_norm:
        for existing in original_store:
            if not isinstance(existing, dict):
                continue
            existing_path = existing.get("draft_fold_path")
            if existing_path is None:
                continue
            if normalize_index_path(existing_path) == target_norm:
                return DraftRegisterResult(
                    draft_dir=draft_path,
                    draft_root=root_resolved,
                    index_path=meta_index,
                    draft_id=entry["draft_id"],
                    draft_name=entry["draft_name"],
                    status="skipped",
                    backup_path=None,
                    previous_count=previous_count,
                    new_count=previous_count,
                    reason="草稿目录已存在于剪映首页列表，跳过重复登记",
                )

    # c) 写盘前同目录时间戳备份并核对大小
    backup_path = _backup_index_file(meta_index, now_dt)

    # e) 仅追加一条 + 原子写盘 + 回读校验
    new_store = list(original_store)
    new_store.append(entry)
    new_data = dict(index_data)
    new_data["all_draft_store"] = new_store
    _atomic_write_index(
        meta_index, new_data, original_store, entry, previous_count
    )

    return DraftRegisterResult(
        draft_dir=draft_path,
        draft_root=root_resolved,
        index_path=meta_index,
        draft_id=entry["draft_id"],
        draft_name=entry["draft_name"],
        status="registered",
        backup_path=backup_path,
        previous_count=previous_count,
        new_count=previous_count + 1,
        reason="已追加登记到剪映首页草稿列表",
    )
