#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分废片体检模块（P1-2，只打标不删片）。

核心约束：
- 采样帧统一走 media.extract_frame_png 的内存管道，不落盘、不向 %TEMP% 拷贝视频；
- 仅依赖 Pillow / numpy 做灰度统计、曝光评分、相邻帧亮度稳定度与拉普拉斯模糊度；
- 动作/体育类素材按规则跳过模糊判定；
- 输出仅包含 verdict=ok/unusable/error 的标注结果，绝不移动或删除任何素材；
- Windows 中文路径全程原生 Path + 参数列表传递，不经过 shell。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
from PIL import Image

try:  # 包内导入
    from . import _common, media
except ImportError:  # 直接脚本运行
    import _common  # type: ignore
    import media  # type: ignore

PathLike = Union[str, Path]

# 默认体检规则：数值均可用 --rules 覆盖
DEFAULT_SELECT_RULES: dict[str, Any] = {
    "black_luma": 16.0,
    "black_frame_ratio": 1.0,
    "overexposed_luma": 250.0,
    "underexposed_luma": 5.0,
    "exposure_score": [
        [0.0, 1.0],
        [0.05, 0.9],
        [0.15, 0.6],
        [0.3, 0.3],
        [0.5, 0.0],
    ],
    "exposure_unusable_score": 0.01,
    "luma_diff_threshold": 0.25,
    "blur_var_threshold": 300.0,
    "blur_width": 360,
    "skip_blur_traits": ["is_action", "sports"],
    "default_samples": 5,
    "low_score_threshold": 60.0,
    "score_weights": {
        "exposure": 0.50,
        "black": 0.15,
        "stability": 0.20,
        "sharpness": 0.15,
    },
}

_MEDIA_EXTS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts", ".wmv",
    ".mpg", ".mpeg", ".3gp", ".jpg", ".jpeg", ".png", ".webp", ".bmp",
}

_BLUR_SKIP_TRAITS = ("is_action", "sports")


# ---------------------------------------------------------------- 规则工具


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_rules(rules: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    if not rules:
        return copy.deepcopy(DEFAULT_SELECT_RULES)
    return _deep_merge(DEFAULT_SELECT_RULES, rules)


def _get_exposure_curve(rules: Mapping[str, Any]) -> list[tuple[float, float]]:
    raw = rules.get("exposure_score")
    if raw is None:
        raw = rules.get("exposure_score_curve")
    if raw is None:
        raw = DEFAULT_SELECT_RULES["exposure_score"]
    points: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, Mapping):
            points.append((float(item.get("x", 0.0)), float(item.get("y", 0.0))))
        else:
            points.append((float(item[0]), float(item[1])))
    points.sort(key=lambda pair: pair[0])
    if not points:
        points = [(0.0, 1.0), (0.5, 0.0)]
    return points


def _interpolate_curve(points: Sequence[tuple[float, float]], x: float) -> float:
    if x <= points[0][0]:
        return float(points[0][1])
    if x >= points[-1][0]:
        return float(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return float(y1)
            ratio = (x - x0) / (x1 - x0)
            return float(y0 + (y1 - y0) * ratio)
    return float(points[-1][1])


def _normalize_traits(trait: Any) -> list[str]:
    if trait is None:
        return []
    if isinstance(trait, str):
        return [part.strip().lower() for part in trait.replace(";", ",").split(",") if part.strip()]
    if isinstance(trait, Iterable):
        result: list[str] = []
        for item in trait:
            result.extend(_normalize_traits(item))
        return result
    return [str(trait).strip().lower()]


def _skip_blur(rules: Mapping[str, Any], trait: Any) -> bool:
    traits = set(_normalize_traits(trait))
    configured = {str(t).strip().lower() for t in rules.get("skip_blur_traits", _BLUR_SKIP_TRAITS)}
    configured.update(_BLUR_SKIP_TRAITS)
    return bool(traits & configured)


# ---------------------------------------------------------------- 帧分析


def _to_gray_array(frame: Any) -> np.ndarray:
    """把 PNG bytes / PIL Image / numpy 数组统一转为 2D float32 灰度图（0..255）。"""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        with Image.open(__import__("io").BytesIO(bytes(frame))) as img:
            gray = img.convert("L")
            return np.asarray(gray, dtype=np.float32)
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("L"), dtype=np.float32)
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0].astype(np.float32)
    if arr.ndim == 3:
        # RGB / RGBA 按 Rec.601 亮度权重转灰度
        rgb = arr[:, :, :3].astype(np.float32)
        return rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    raise ValueError(f"不支持的帧数据形状：{getattr(arr, 'shape', None)}")


def _laplacian_variance(gray: np.ndarray, width: int = 360) -> float:
    h, w = gray.shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    if w != width:
        target_h = max(1, int(round(h * width / float(w))))
        resized = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L").resize(
            (width, target_h), Image.Resampling.LANCZOS
        )
        gray = np.asarray(resized, dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    # 3x3 拉普拉斯核 [[0,1,0],[1,-4,1],[0,1,0]]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def measure_frames(
    frames: Sequence[Any],
    rules: Optional[Mapping[str, Any]] = None,
    *,
    timestamps: Optional[Sequence[float]] = None,
) -> list[dict[str, Any]]:
    """逐帧量测亮度、过曝/欠曝像素占比、曝光分与拉普拉斯方差。"""
    active = _resolve_rules(rules)
    curve = _get_exposure_curve(active)
    black_luma = float(active["black_luma"])
    over_luma = float(active["overexposed_luma"])
    under_luma = float(active["underexposed_luma"])
    blur_width = int(active.get("blur_width", 360))

    results: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        gray = _to_gray_array(frame)
        height, width = int(gray.shape[0]), int(gray.shape[1])
        total = float(gray.size) or 1.0
        luma_mean = float(gray.mean())
        over_ratio = float(np.count_nonzero(gray >= over_luma) / total)
        under_ratio = float(np.count_nonzero(gray <= under_luma) / total)
        bad_ratio = over_ratio + under_ratio
        exposure_score = _interpolate_curve(curve, bad_ratio)
        lap_var = _laplacian_variance(gray, width=blur_width)
        item: dict[str, Any] = {
            "index": index,
            "width": width,
            "height": height,
            "luma_mean": luma_mean,
            "black": luma_mean <= black_luma,
            "overexposed_ratio": over_ratio,
            "underexposed_ratio": under_ratio,
            "exposure_bad_ratio": bad_ratio,
            "exposure_score": exposure_score,
            "lap_var": lap_var,
            "blur_var": lap_var,
        }
        if timestamps is not None and index < len(timestamps):
            item["timestamp"] = float(timestamps[index])
        results.append(item)
    return results


def score_metrics(
    metrics: Sequence[Mapping[str, Any]],
    rules: Optional[Mapping[str, Any]] = None,
    trait: Any = None,
) -> dict[str, Any]:
    """汇总逐帧量测并给出 verdict/score/flags/reasons（只标注不删片）。"""
    active = _resolve_rules(rules)
    if not metrics:
        return {
            "verdict": "error",
            "score": 0.0,
            "frame_count": 0,
            "flags": ["no_frames"],
            "reasons": ["没有可用于分析的采样帧"],
            "error": "没有可用于分析的采样帧",
        }

    count = len(metrics)
    luma_values = [float(m.get("luma_mean", 0.0)) for m in metrics]
    exposure_scores = [
        float(m.get("exposure_score", _interpolate_curve(_get_exposure_curve(active), float(m.get("exposure_bad_ratio", 0.0)))))
        for m in metrics
    ]
    over_ratios = [float(m.get("overexposed_ratio", 0.0)) for m in metrics]
    under_ratios = [float(m.get("underexposed_ratio", 0.0)) for m in metrics]
    bad_ratios = [float(m.get("exposure_bad_ratio", 0.0)) for m in metrics]
    lap_vars = [float(m.get("lap_var", m.get("blur_var", 0.0))) for m in metrics]

    black_luma = float(active["black_luma"])
    black_count = sum(1 for value in luma_values if value <= black_luma)
    black_ratio = black_count / float(count)
    black_ratio_limit = float(active.get("black_frame_ratio", 1.0))

    exposure_score = float(np.mean(exposure_scores)) if exposure_scores else 0.0
    exposure_min = float(np.min(exposure_scores)) if exposure_scores else 0.0
    exposure_unusable_score = float(active.get("exposure_unusable_score", 0.01))

    diff_threshold = float(active.get("luma_diff_threshold", 0.25))
    diffs: list[float] = []
    for prev, curr in zip(luma_values, luma_values[1:]):
        denom = max(abs(prev), abs(curr), 1e-6)
        diffs.append(abs(curr - prev) / denom)
    if diffs:
        diff_mean = float(np.mean(diffs))
        diff_max = float(np.max(diffs))
        unstable_pairs = sum(1 for d in diffs if d > diff_threshold)
        stability_score = max(0.0, 1.0 - unstable_pairs / float(len(diffs)))
    else:
        diff_mean = 0.0
        diff_max = 0.0
        unstable_pairs = 0
        stability_score = 1.0
    unstable = bool(diffs and diff_max > diff_threshold)

    blur_threshold = float(active.get("blur_var_threshold", 300.0))
    blur_skipped = _skip_blur(active, trait)
    blur_var_mean = float(np.mean(lap_vars)) if lap_vars else 0.0
    blur_var_min = float(np.min(lap_vars)) if lap_vars else 0.0
    is_blurry = (not blur_skipped) and (blur_var_mean < blur_threshold)

    flags: list[str] = []
    reasons: list[str] = []
    unusable_reasons: list[str] = []

    if black_ratio >= black_ratio_limit or float(np.mean(luma_values)) <= black_luma:
        flags.append("black")
        reason = f"画面全黑：平均亮度 {float(np.mean(luma_values)):.1f} <= 阈值 {black_luma:g}"
        reasons.append(reason)
        unusable_reasons.append(reason)

    if exposure_score <= exposure_unusable_score:
        flags.append("exposure")
        if float(np.mean(over_ratios)) >= float(np.mean(under_ratios)):
            flags.append("overexposed")
        else:
            flags.append("underexposed")
        reason = (
            f"曝光异常：曝光分 {exposure_score:.3f} <= 阈值 {exposure_unusable_score:g}"
            f"（过曝占比 {float(np.mean(over_ratios)):.1%}，欠曝占比 {float(np.mean(under_ratios)):.1%}）"
        )
        reasons.append(reason)
        unusable_reasons.append(reason)

    if is_blurry:
        flags.append("blur")
        reason = f"画面模糊：拉普拉斯方差 {blur_var_mean:.1f} < 阈值 {blur_threshold:g}"
        reasons.append(reason)
        unusable_reasons.append(reason)
    elif blur_skipped:
        reasons.append("动作/体育类素材已跳过模糊判定")

    if unstable:
        flags.append("unstable")
        reasons.append(
            f"相邻帧亮度波动偏大：最大相对差 {diff_max:.2%} > 阈值 {diff_threshold:.1%}，降分处理"
        )

    weights = active.get("score_weights") or DEFAULT_SELECT_RULES["score_weights"]
    w_exposure = float(weights.get("exposure", 0.5))
    w_black = float(weights.get("black", 0.15))
    w_stability = float(weights.get("stability", 0.2))
    w_sharpness = float(weights.get("sharpness", 0.15))
    weight_sum = w_exposure + w_black + w_stability + w_sharpness or 1.0

    black_score = max(0.0, 1.0 - black_ratio)
    if blur_skipped:
        sharpness_score = 1.0
    else:
        sharpness_score = min(1.0, max(0.0, blur_var_mean / blur_threshold)) if blur_threshold > 0 else 1.0

    raw_score = (
        w_exposure * exposure_score
        + w_black * black_score
        + w_stability * stability_score
        + w_sharpness * sharpness_score
    ) / weight_sum
    score = round(max(0.0, min(1.0, raw_score)) * 100.0, 2)

    verdict = "unusable" if unusable_reasons else "ok"
    result: dict[str, Any] = {
        "verdict": verdict,
        "score": score,
        "frame_count": count,
        "luma_mean": float(np.mean(luma_values)),
        "luma_min": float(np.min(luma_values)),
        "luma_max": float(np.max(luma_values)),
        "black_ratio": black_ratio,
        "exposure_score": exposure_score,
        "exposure_min_score": exposure_min,
        "overexposed_ratio": float(np.mean(over_ratios)),
        "underexposed_ratio": float(np.mean(under_ratios)),
        "exposure_bad_ratio": float(np.mean(bad_ratios)),
        "luma_diff_mean": diff_mean,
        "luma_diff_max": diff_max,
        "stability_score": stability_score,
        "blur_var_mean": blur_var_mean,
        "blur_var": blur_var_mean,
        "blur_var_min": blur_var_min,
        "blur_skipped": blur_skipped,
        "flags": flags,
        "reasons": reasons,
    }
    if unusable_reasons:
        result["unusable_reasons"] = unusable_reasons
    return result


# ---------------------------------------------------------------- 素材探测与抽帧


def _probe_basic(path: Path) -> dict[str, Any]:
    """轻量 ffprobe 探测时长/显示宽高；失败时返回空元数据以便后续抽帧兜底。"""
    meta: dict[str, Any] = {"duration": None, "width": None, "height": None, "has_audio": None}
    try:
        ffprobe = _common.find_ffprobe()
    except Exception:
        return meta
    try:
        proc = _common.run_command(
            [
                ffprobe,
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            timeout=30.0,
        )
        if proc.returncode != 0:
            return meta
        payload = json.loads(proc.stdout or "{}")
    except Exception:
        return meta

    fmt = payload.get("format") or {}
    streams = [s for s in payload.get("streams") or [] if isinstance(s, Mapping)]
    video_streams = [
        s for s in streams
        if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
    ]
    vstream = video_streams[0] if video_streams else None
    meta["has_audio"] = any(s.get("codec_type") == "audio" for s in streams)

    duration_raw = fmt.get("duration")
    if duration_raw in (None, "N/A") and vstream is not None:
        duration_raw = vstream.get("duration")
    try:
        duration = float(duration_raw)
        if duration > 0:
            meta["duration"] = duration
    except (TypeError, ValueError):
        pass

    if vstream is not None:
        try:
            width = int(vstream.get("width"))
            height = int(vstream.get("height"))
        except (TypeError, ValueError):
            width = height = None
        rotation = 0.0
        tags = vstream.get("tags") or {}
        for key in ("rotate", "rotation"):
            if key in tags:
                try:
                    rotation = float(tags[key])
                except (TypeError, ValueError):
                    pass
        for side in vstream.get("side_data_list") or []:
            if isinstance(side, Mapping) and side.get("rotation") is not None:
                try:
                    rotation = float(side["rotation"])
                except (TypeError, ValueError):
                    pass
        if width and height and int(round(abs(rotation))) % 180 == 90:
            width, height = height, width
        meta["width"] = width
        meta["height"] = height
    return meta


def _sample_timestamps(duration: Optional[float], count: int) -> list[float]:
    count = max(1, int(count or 1))
    if not duration or duration <= 0:
        return [0.0] if count == 1 else [0.0 for _ in range(count)]
    usable = max(0.0, duration - 0.05)
    if count == 1:
        return [min(usable, duration * 0.5)]
    stamps = [min(usable, duration * (i + 0.5) / count) for i in range(count)]
    return [round(max(0.0, ts), 3) for ts in stamps]


def analyze_file(
    media_path: PathLike,
    rules: Optional[Mapping[str, Any]] = None,
    trait: Any = None,
    samples: Optional[int] = None,
    *,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = 90.0,
) -> dict[str, Any]:
    """对单条素材抽采样帧做废片体检；任何异常收敛为 verdict=error。"""
    active = _resolve_rules(rules)
    source = Path(media_path)
    base: dict[str, Any] = {
        "path": str(source),
        "verdict": "error",
        "score": 0.0,
        "flags": [],
        "reasons": [],
        "trait": _normalize_traits(trait),
        "samples": 0,
        "sample_timestamps": [],
        "duration": None,
        "width": None,
        "height": None,
        "metrics": None,
        "error": None,
    }
    if not source.is_file():
        base["error"] = f"找不到媒体文件：{source}"
        base["reasons"] = [base["error"]]
        return base

    meta = _probe_basic(source)
    base["duration"] = meta.get("duration")
    base["width"] = meta.get("width")
    base["height"] = meta.get("height")
    if meta.get("has_audio") is not None:
        base["has_audio"] = meta.get("has_audio")

    sample_count = int(samples if samples is not None else active.get("default_samples", 5))
    sample_count = max(1, min(30, sample_count))
    timestamps = _sample_timestamps(meta.get("duration"), sample_count)
    base["sample_timestamps"] = timestamps

    frames: list[bytes] = []
    ok_timestamps: list[float] = []
    sample_errors: list[str] = []
    for ts in timestamps:
        try:
            png = media.extract_frame_png(
                source,
                ts,
                ffmpeg=ffmpeg,
                timeout=timeout,
            )
            if png:
                frames.append(png)
                ok_timestamps.append(ts)
        except Exception as exc:  # 单帧失败不立即放弃，其余采样点继续尝试
            sample_errors.append(f"{ts:.3f}s: {exc}")

    if not frames:
        detail = sample_errors[0] if sample_errors else "未抽到任何帧"
        base["error"] = f"抽帧失败：{detail}"
        base["reasons"] = [base["error"]]
        if sample_errors:
            base["sample_errors"] = sample_errors
        return base

    try:
        measurements = measure_frames(frames, active, timestamps=ok_timestamps)
        scored = score_metrics(measurements, active, trait=trait)
    except Exception as exc:
        base["error"] = f"帧分析失败：{exc}"
        base["reasons"] = [base["error"]]
        return base

    base.update(scored)
    base["samples"] = len(frames)
    base["sample_timestamps"] = ok_timestamps
    if sample_errors:
        base["sample_errors"] = sample_errors
    return base


# ---------------------------------------------------------------- 批量与输入解析


def _extract_paths_from_index(payload: Any, base_dir: Path) -> list[dict[str, Any]]:
    entries: list[Any] = []
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, Mapping):
        for key in ("items", "media", "files", "assets", "records", "results", "clips"):
            value = payload.get(key)
            if isinstance(value, list):
                entries = value
                break
        if not entries:
            # 支持 {id: {...}} 或 {path: meta} 映射
            for key, value in payload.items():
                if isinstance(value, Mapping):
                    item = dict(value)
                    item.setdefault("path", key)
                    entries.append(item)
                elif isinstance(value, str):
                    entries.append({"path": value})
                elif key in ("path", "file", "media_path") and isinstance(value, str):
                    entries.append({"path": value})
    result: list[dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, str):
            raw_path = entry
            info: dict[str, Any] = {}
        elif isinstance(entry, Mapping):
            raw_path = None
            for key in ("path", "file", "file_path", "media_path", "source", "absolute_path", "local_path"):
                value = entry.get(key)
                if isinstance(value, str) and value.strip():
                    raw_path = value.strip()
                    break
            info = dict(entry)
        else:
            continue
        if not raw_path:
            continue
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        info["path"] = str(candidate)
        info["_from_index"] = True
        result.append(info)
    return result


def _collect_targets(input_path: Path) -> list[dict[str, Any]]:
    if input_path.is_dir():
        return [
            {"path": str(p)}
            for p in sorted(input_path.rglob("*"))
            if p.is_file() and p.suffix.lower() in _MEDIA_EXTS
        ]
    if input_path.is_file() and input_path.suffix.lower() == ".json":
        payload = _common.read_json(input_path)
        return _extract_paths_from_index(payload, input_path.parent)
    return [{"path": str(input_path)}]


def analyze_batch(
    inputs: Any,
    rules: Optional[Mapping[str, Any]] = None,
    trait: Any = None,
    samples: Optional[int] = None,
) -> list[dict[str, Any]]:
    """批量体检：接受路径列表、目录、media-index.json 路径或已加载的索引对象。"""
    targets: list[dict[str, Any]] = []
    if isinstance(inputs, (str, Path)):
        targets = _collect_targets(Path(inputs))
    elif isinstance(inputs, Mapping):
        if any(k in inputs for k in ("items", "media", "files", "assets", "records", "results", "clips")):
            targets = _extract_paths_from_index(inputs, Path.cwd())
        elif "path" in inputs:
            targets = [dict(inputs)]
        else:
            targets = _extract_paths_from_index(inputs, Path.cwd())
    elif isinstance(inputs, Iterable):
        for item in inputs:
            if isinstance(item, Mapping):
                targets.append(dict(item))
            else:
                targets.append({"path": str(item)})

    records: list[dict[str, Any]] = []
    for item in targets:
        path = item.get("path")
        if not path:
            records.append({
                "path": "",
                "verdict": "error",
                "score": 0.0,
                "flags": [],
                "reasons": ["条目缺少 path 字段"],
                "error": "条目缺少 path 字段",
            })
            continue
        item_trait = trait if trait is not None else item.get("trait")
        if item_trait is None:
            item_trait = item.get("type") or item.get("tags")
        if item_trait is None:
            item_trait = item.get("categories")
        record = analyze_file(path, rules, trait=item_trait, samples=samples)
        # 保留索引中的轻量标识字段，便于回填
        for key in ("id", "name", "title", "source_id"):
            if key in item and key not in record:
                record[key] = item[key]
        records.append(record)
    return records


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="select.py",
        description="剪映 MCP 本地废片体检（只打标不删片，verdict=ok/unusable/error）",
    )
    parser.add_argument(
        "input",
        help="单条素材路径、素材目录，或 media-index.json 路径",
    )
    parser.add_argument("--rules", help="自定义规则 JSON 文件（UTF-8）", default=None)
    parser.add_argument(
        "--trait",
        help="素材类型标签（如 is_action / sports；命中时跳过模糊判定，可逗号分隔）",
        default=None,
    )
    parser.add_argument("--samples", type=int, default=None, help="采样帧数量（默认 5，最大 30）")
    parser.add_argument(
        "--only-low",
        action="store_true",
        help="只输出低分/不可用/异常条目（score < low_score_threshold 或 verdict != ok）",
    )
    parser.add_argument("--output", help="结果 JSON 输出路径（UTF-8 无 BOM、LF）", default=None)
    return parser


def _main(argv: Optional[Sequence[str]] = None) -> int:
    _common.ensure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)

    rules: dict[str, Any] = copy.deepcopy(DEFAULT_SELECT_RULES)
    if args.rules:
        try:
            custom = _common.read_json(args.rules)
            if isinstance(custom, Mapping):
                rules = _resolve_rules(custom)
        except Exception as exc:
            print(f"读取规则文件失败：{exc}", file=sys.stderr)
            return 2

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"输入不存在：{input_path}", file=sys.stderr)
        return 2

    records = analyze_batch(input_path, rules=rules, trait=args.trait, samples=args.samples)
    if args.only_low:
        low_threshold = float(rules.get("low_score_threshold", 60.0))
        records = [
            r for r in records
            if r.get("verdict") != "ok" or float(r.get("score", 0.0)) < low_threshold
        ]

    if args.output:
        out_path = _common.write_json(args.output, records)
        if args.only_low:
            print(f"已输出 {len(records)} 条低分/异常记录到：{out_path}")
        else:
            print(f"已完成体检，共 {len(records)} 条，结果写入：{out_path}")
    else:
        print(json.dumps(records, ensure_ascii=False, indent=2))

    unusable = sum(1 for r in records if r.get("verdict") == "unusable")
    errors = sum(1 for r in records if r.get("verdict") == "error")
    if args.output:
        print(f"汇总：ok={len(records) - unusable - errors}, unusable={unusable}, error={errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
