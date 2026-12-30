#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分采访响度偏差 dB 计算模块（P1-2）。

实现要点：
- 100% Python 标准库 + 独立版 ffmpeg/ffprobe（经 _common 从全局 PATH 解析）；
- 单次扫描同时启用 volumedetect 与 ebur128=peak=true，解析平均/最大音量、
  积分响度（LUFS）、响度范围（LU）与真峰值（dBFS）；
- 默认目标响度 -14.0 LUFS，精确计算 recommended_gain_db = target_lufs - integrated_lufs、
  线性 recommended_volume = 10 ** (db / 20) 与削顶告警 clipping_warning；
- 非采访/静音判定：无音轨、积分响度 < -45 LUFS、crest_factor_db >= 25.0，
  以及显式 role/--non-interview/--interview、ASR transcript 联动；
  判定非采访建议静音（recommended_volume = 0.0）；
- 输出大白话 advice_zh 与可直接 JSON 序列化的结果字典。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

try:  # 包内导入
    from . import _common
    from .media import probe as probe_media
except ImportError:  # 直接脚本运行
    import _common  # type: ignore
    from media import probe as probe_media  # type: ignore

PathLike = Union[str, Path]

DEFAULT_TARGET_LUFS = -14.0
NON_INTERVIEW_LUFS_THRESHOLD = -45.0
NON_INTERVIEW_CREST_THRESHOLD_DB = 25.0
CLIPPING_CEILING_DB = -0.1
SAFE_TRUE_PEAK_CEILING_DB = -1.0
MIN_RECOMMENDED_GAIN_DB = -60.0
MAX_RECOMMENDED_GAIN_DB = 24.0
MIN_TRANSCRIPT_SPEECH_CHARS = 2

_INTERVIEW_ROLES = {
    "interview",
    "采访",
    "口播",
    "主体",
    "a_roll",
    "aroll",
    "a-roll",
}
_NON_INTERVIEW_ROLES = {
    "non_interview",
    "noninterview",
    "non-interview",
    "broll",
    "b_roll",
    "b-roll",
    "非采访",
    "静音",
    "mute",
    "silent",
    "music",
    "bgm",
    "empty",
}

_MEAN_VOLUME_RE = re.compile(
    r"mean_volume:\s*(-?\d+(?:\.\d+)?|-?inf)\s*dB", re.IGNORECASE
)
_MAX_VOLUME_RE = re.compile(
    r"max_volume:\s*(-?\d+(?:\.\d+)?|-?inf)\s*dB", re.IGNORECASE
)
_INTEGRATED_RE = re.compile(
    r"Integrated loudness:\s*\n?\s*I:\s*(-?\d+(?:\.\d+)?|-?inf)\s*LUFS",
    re.IGNORECASE,
)
_LRA_RE = re.compile(
    r"Loudness range:\s*\n?\s*LRA:\s*(-?\d+(?:\.\d+)?|-?inf)\s*LU",
    re.IGNORECASE,
)
_TRUE_PEAK_RE = re.compile(
    r"True peak:\s*\n?\s*Peak:\s*(-?\d+(?:\.\d+)?|-?inf)\s*dBFS",
    re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


class LoudnessError(_common.BrainError):
    """响度扫描或解析失败。"""


# ---------------------------------------------------------------- 分段参数


def _validate_segment_range(
    start_sec: Optional[float],
    duration_sec: Optional[float],
) -> tuple[Optional[float], Optional[float]]:
    """校验分段测量参数，返回规范化后的 (start_sec, duration_sec)。"""
    start_value: Optional[float] = None
    duration_value: Optional[float] = None
    if start_sec is not None:
        start_value = float(start_sec)
        if not math.isfinite(start_value) or start_value < 0:
            raise ValueError("start_sec 必须是 >= 0 的有限数值")
    if duration_sec is not None:
        duration_value = float(duration_sec)
        if not math.isfinite(duration_value) or duration_value <= 0:
            raise ValueError("duration_sec 必须是 > 0 的有限数值")
    return start_value, duration_value


def _format_seconds(value: float) -> str:
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text or "0"


# ---------------------------------------------------------------- 解析辅助


def _parse_db_value(match: Optional[re.Match]) -> Optional[float]:
    if match is None:
        return None
    text = match.group(1).strip().lower()
    if "inf" in text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_loudness_scan(stderr_text: str) -> dict[str, Any]:
    """解析单次 volumedetect + ebur128=peak=true 的 stderr 文本。"""
    text = stderr_text or ""
    mean_volume = _parse_db_value(_MEAN_VOLUME_RE.search(text))
    max_volume = _parse_db_value(_MAX_VOLUME_RE.search(text))
    integrated = _parse_db_value(_INTEGRATED_RE.search(text))
    lra = _parse_db_value(_LRA_RE.search(text))
    true_peak = _parse_db_value(_TRUE_PEAK_RE.search(text))
    crest = None
    if mean_volume is not None and max_volume is not None:
        crest = round(max_volume - mean_volume, 2)
    return {
        "integrated_lufs": integrated,
        "loudness_range_lu": lra,
        "true_peak_dbfs": true_peak,
        "mean_volume_db": mean_volume,
        "max_volume_db": max_volume,
        "crest_factor_db": crest,
    }


def measure_loudness_scan(
    media_path: PathLike,
    *,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = 300.0,
    path_env: Optional[str] = None,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> dict[str, Any]:
    """调用独立版 ffmpeg 单次扫描响度与峰值统计；可指定分段范围。"""
    start_value, duration_value = _validate_segment_range(start_sec, duration_sec)
    source = Path(media_path)
    if not source.is_file():
        raise LoudnessError(f"找不到媒体文件：{source}")
    executable = ffmpeg or _common.find_ffmpeg(path_env=path_env)
    command = [
        executable,
        "-hide_banner",
        "-nostats",
        "-nostdin",
    ]
    if start_value is not None:
        command.extend(["-ss", _format_seconds(start_value)])
    command.extend(["-i", str(source)])
    if duration_value is not None:
        command.extend(["-t", _format_seconds(duration_value)])
    command.extend(
        [
            "-vn",
            "-sn",
            "-dn",
            "-af",
            "volumedetect,ebur128=peak=true",
            "-f",
            "null",
            "-",
        ]
    )
    try:
        result = _common.run_command(command, timeout=timeout)
    except (OSError, _common.BrainError) as exc:
        raise LoudnessError(f"调用 ffmpeg 响度扫描失败：{exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or "").strip()[-600:]
        raise LoudnessError(f"ffmpeg 响度扫描失败（退出码 {result.returncode}）：{detail}")
    return parse_loudness_scan(result.stderr or "")


# ---------------------------------------------------------------- 角色与转录


def normalize_role(role: Optional[str]) -> Optional[str]:
    """规范化显式 role 为 interview / non_interview；None 保持 None。"""
    if role is None:
        return None
    key = str(role).strip().lower().replace(" ", "_")
    if not key:
        return None
    if key in _INTERVIEW_ROLES:
        return "interview"
    if key in _NON_INTERVIEW_ROLES:
        return "non_interview"
    raise ValueError(
        f"无法识别的 role：{role!r}；可用：interview / non_interview（或中文 采访 / 非采访）"
    )


def summarize_transcript(transcript: Any) -> Optional[dict[str, Any]]:
    """从 ASR 转写文本/分段/JSON 中提取有效语音特征，用于采访判定联动。"""
    if transcript is None:
        return None
    parts: list[str] = []
    segment_count = 0

    def _collect(value: Any) -> None:
        nonlocal segment_count
        if value is None:
            return
        if isinstance(value, str):
            parts.append(value)
            return
        if isinstance(value, dict):
            if value.get("text") is not None:
                parts.append(str(value.get("text")))
                segment_count += 1
                return
            if value.get("segments") is not None:
                _collect(value.get("segments"))
                return
            for key in ("transcript", "result", "content"):
                if value.get(key) is not None:
                    _collect(value.get(key))
                    return
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                _collect(item)

    _collect(transcript)
    full_text = "\n".join(part for part in parts if part)
    meaningful = _PUNCT_RE.sub("", full_text)
    speech_chars = len(meaningful)
    return {
        "char_count": len(full_text),
        "speech_chars": speech_chars,
        "segment_count": segment_count,
        "has_speech": speech_chars >= MIN_TRANSCRIPT_SPEECH_CHARS,
        "preview": full_text.strip().replace("\n", " ")[:60],
    }


def _resolve_explicit_role(
    role: Optional[str],
    interview: bool,
    non_interview: bool,
) -> Optional[str]:
    if interview and non_interview:
        raise ValueError("--interview 与 --non-interview 不能同时指定")
    normalized = normalize_role(role)
    flag_role = "interview" if interview else "non_interview" if non_interview else None
    if normalized and flag_role and normalized != flag_role:
        raise ValueError(
            f"role={role!r} 与命令行采访/非采访标记冲突，请只保留一种显式指定"
        )
    return flag_role or normalized


# ---------------------------------------------------------------- 报告


def _build_advice_zh(
    *,
    non_interview: bool,
    has_audio: bool,
    reasons: Sequence[str],
    target_lufs: float,
    integrated: Optional[float],
    gain_db: float,
    volume: float,
    clipping_warning: bool,
    predicted_peak: Optional[float],
    safe_gain_db: float = 0.0,
    safe_volume: float = 0.0,
    raw_gain_db: Optional[float] = None,
) -> str:
    if non_interview:
        if not has_audio:
            return "这条素材没有音轨，按非采访/静音片段处理，建议音量设为 0（静音）。"
        if "quiet_below_-45lufs" in reasons:
            measured = f"{integrated:.1f} LUFS" if integrated is not None else "无法测出有效响度"
            return (
                f"这条素材实测有效响度约 {measured}，低于 -45 LUFS，"
                "基本没有可用人声，按非采访片段建议静音（volume=0.0）。"
            )
        if "crest_factor_ge_25db" in reasons:
            return (
                "这条素材峰值和平均音量差距过大（波峰因数 >=25 dB），疑似空镜或偶发噪声，"
                "按非采访片段建议静音（volume=0.0）。"
            )
        if "transcript_empty" in reasons:
            return "转写文本里没有有效语音内容，按非采访片段建议静音（volume=0.0）。"
        return "已按显式标记视为非采访片段，建议静音（volume=0.0），不参与响度增益。"
    if integrated is None:
        return f"目标响度 {target_lufs:+.1f} LUFS，但未能测出有效积分响度，建议人工复核。"
    text = (
        f"目标响度 {target_lufs:+.1f} LUFS，当前实测 {integrated:.1f} LUFS，"
        f"建议增益 {gain_db:+.2f} dB（线性音量约 {volume:.4f} 倍）。"
    )
    if raw_gain_db is not None and raw_gain_db >= MAX_RECOMMENDED_GAIN_DB:
        text += (
            f"注意：原始增益 {raw_gain_db:+.2f} dB 已触顶"
            f"（上限 {MAX_RECOMMENDED_GAIN_DB:+.1f} dB），已钳位为 {gain_db:+.2f} dB，"
            "建议人工检查素材是否异常或目标响度设置。"
        )
    elif raw_gain_db is not None and raw_gain_db <= MIN_RECOMMENDED_GAIN_DB:
        text += (
            f"注意：原始增益 {raw_gain_db:+.2f} dB 已触底"
            f"（下限 {MIN_RECOMMENDED_GAIN_DB:+.1f} dB），已钳位为 {gain_db:+.2f} dB，"
            "建议人工检查素材是否异常或目标响度设置。"
        )
    if clipping_warning and predicted_peak is not None:
        text += (
            f"注意：按此增益后预计真峰值达到 {predicted_peak:+.2f} dBFS，可能削顶，"
            f"建议改用安全增益 {safe_gain_db:+.2f} dB"
            f"（线性音量约 {safe_volume:.4f} 倍，预测真峰值不超过 "
            f"{SAFE_TRUE_PEAK_CEILING_DB:+.1f} dBFS），或加限幅处理。"
        )
    elif predicted_peak is not None and predicted_peak > SAFE_TRUE_PEAK_CEILING_DB:
        text += (
            f"注意：按此增益后预计真峰值达到 {predicted_peak:+.2f} dBFS，"
            f"虽未触发削顶告警，但已超出 {SAFE_TRUE_PEAK_CEILING_DB:+.1f} dBFS 安全余量上限，"
            f"建议稳妥改用安全增益 {safe_gain_db:+.2f} dB"
            f"（线性音量约 {safe_volume:.4f} 倍）。"
        )
    return text


def build_loudness_report(
    scan_metrics: Optional[dict[str, Any]],
    *,
    path: PathLike,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    role: Optional[str] = None,
    interview: bool = False,
    non_interview: bool = False,
    transcript: Any = None,
    has_audio: bool = True,
    measurement_scope: str = "full_file",
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> dict[str, Any]:
    """根据响度扫描指标生成最终 dB 增益建议与静音判定（纯函数，便于离线测试）。"""
    target = float(target_lufs)
    if not math.isfinite(target):
        raise ValueError("target_lufs 必须是有限数值")
    if measurement_scope not in ("full_file", "segment"):
        raise ValueError("measurement_scope 只能是 'full_file' 或 'segment'")
    start_value, duration_value = _validate_segment_range(start_sec, duration_sec)
    explicit = _resolve_explicit_role(role, interview, non_interview)
    metrics = scan_metrics if isinstance(scan_metrics, dict) else {}
    integrated = metrics.get("integrated_lufs")
    lra = metrics.get("loudness_range_lu")
    true_peak = metrics.get("true_peak_dbfs")
    mean_volume = metrics.get("mean_volume_db")
    max_volume = metrics.get("max_volume_db")
    crest = metrics.get("crest_factor_db")
    transcript_info = summarize_transcript(transcript)

    reasons: list[str] = []
    is_non_interview = False
    if not has_audio:
        is_non_interview = True
        reasons.append("no_audio")
    elif integrated is None or integrated < NON_INTERVIEW_LUFS_THRESHOLD:
        is_non_interview = True
        reasons.append("quiet_below_-45lufs")
    elif explicit == "non_interview":
        is_non_interview = True
        reasons.append("explicit_non_interview")
    elif explicit == "interview":
        is_non_interview = False
        reasons.append("explicit_interview")
    elif transcript_info is not None:
        if not transcript_info["has_speech"]:
            is_non_interview = True
            reasons.append("transcript_empty")
        else:
            is_non_interview = False
            reasons.append("transcript_speech")
    else:
        if crest is not None and crest >= NON_INTERVIEW_CREST_THRESHOLD_DB:
            is_non_interview = True
            reasons.append("crest_factor_ge_25db")
        else:
            is_non_interview = False
            reasons.append("audio_heuristic_interview")

    raw_gain = None
    if integrated is not None:
        raw_gain = round(target - integrated, 2)

    predicted_peak: Optional[float] = None
    clipping_warning = False
    gain_clamped = False
    tp_limited = False
    if is_non_interview:
        gain_db = 0.0
        volume = 0.0
        safe_gain_db = 0.0
        safe_volume = 0.0
    else:
        unclamped_gain = raw_gain if raw_gain is not None else 0.0
        gain_clamped = (
            unclamped_gain >= MAX_RECOMMENDED_GAIN_DB
            or unclamped_gain <= MIN_RECOMMENDED_GAIN_DB
        )
        gain_db = max(
            MIN_RECOMMENDED_GAIN_DB,
            min(MAX_RECOMMENDED_GAIN_DB, unclamped_gain),
        )
        volume = round(10.0 ** (gain_db / 20.0), 6)
        if true_peak is not None:
            predicted_peak = round(true_peak + gain_db, 2)
            clipping_warning = predicted_peak > CLIPPING_CEILING_DB
            headroom_gain = round(SAFE_TRUE_PEAK_CEILING_DB - true_peak, 2)
            safe_gain_db = max(
                MIN_RECOMMENDED_GAIN_DB,
                min(gain_db, headroom_gain),
            )
            safe_volume = round(10.0 ** (safe_gain_db / 20.0), 6)
            tp_limited = safe_gain_db < gain_db
        else:
            safe_gain_db = gain_db
            safe_volume = volume

    post_gain_lufs: Optional[float] = None
    if integrated is not None:
        post_gain_lufs = round(integrated + safe_gain_db, 2)
    true_peak_after_gain: Optional[float] = None
    if true_peak is not None:
        true_peak_after_gain = round(true_peak + safe_gain_db, 2)

    advice = _build_advice_zh(
        non_interview=is_non_interview,
        has_audio=has_audio,
        reasons=reasons,
        target_lufs=target,
        integrated=integrated,
        gain_db=gain_db,
        volume=volume,
        clipping_warning=clipping_warning,
        predicted_peak=predicted_peak,
        safe_gain_db=safe_gain_db,
        safe_volume=safe_volume,
        raw_gain_db=raw_gain,
    )
    return {
        "path": str(path),
        "target_lufs": target,
        "role_requested": explicit,
        "analyzed_role": "non_interview" if is_non_interview else "interview",
        "has_audio": bool(has_audio),
        "integrated_lufs": integrated,
        "loudness_range_lu": lra,
        "true_peak_dbfs": true_peak,
        "mean_volume_db": mean_volume,
        "max_volume_db": max_volume,
        "crest_factor_db": crest,
        "raw_gain_db": raw_gain,
        "recommended_gain_db": gain_db,
        "gain_clamped": gain_clamped,
        "recommended_volume": volume,
        "safe_gain_db": safe_gain_db,
        "safe_volume": safe_volume,
        "post_gain_lufs": post_gain_lufs,
        "true_peak_after_gain": true_peak_after_gain,
        "tp_limited": tp_limited,
        "predicted_true_peak_dbfs": predicted_peak,
        "clipping_warning": clipping_warning,
        "measurement_scope": measurement_scope,
        "start_sec": start_value,
        "duration_sec": duration_value,
        "non_interview": is_non_interview,
        "mute": is_non_interview,
        "reasons": reasons,
        "transcript": transcript_info,
        "advice_zh": advice,
    }


def analyze_loudness(
    media_path: PathLike,
    *,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    role: Optional[str] = None,
    interview: bool = False,
    non_interview: bool = False,
    transcript: Any = None,
    ffmpeg: Optional[str] = None,
    probe_info: Optional[dict[str, Any]] = None,
    timeout: Optional[float] = 300.0,
    path_env: Optional[str] = None,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> dict[str, Any]:
    """对单个素材完成探测 + 单次响度扫描 + 增益/静音建议；可指定分段范围。"""
    _resolve_explicit_role(role, interview, non_interview)  # 提前校验参数冲突
    start_value, duration_value = _validate_segment_range(start_sec, duration_sec)
    source = Path(media_path)
    if not source.is_file():
        raise LoudnessError(f"找不到媒体文件：{source}")
    info = probe_info if probe_info is not None else probe_media(source, path_env=path_env)
    has_audio = bool(info.get("has_audio"))
    if has_audio:
        metrics = measure_loudness_scan(
            source,
            ffmpeg=ffmpeg,
            timeout=timeout,
            path_env=path_env,
            start_sec=start_value,
            duration_sec=duration_value,
        )
    else:
        metrics = parse_loudness_scan("")
    scope = "segment" if (start_value is not None or duration_value is not None) else "full_file"
    return build_loudness_report(
        metrics,
        path=source,
        target_lufs=target_lufs,
        role=role,
        interview=interview,
        non_interview=non_interview,
        transcript=transcript,
        has_audio=has_audio,
        measurement_scope=scope,
        start_sec=start_value,
        duration_sec=duration_value,
    )


# ---------------------------------------------------------------- 批量方案


LUFS_SPREAD_WARNING_THRESHOLD_DB = 1.5
AMBIENT_VOLUME_DB_THRESHOLD = -12.0
_AMBIENT_ROLE_FIELDS = ("role", "segment_role", "kind", "type")
_AMBIENT_MARKERS = {
    "ambient",
    "ambient_sound",
    "environment",
    "environmental",
    "env",
    "b_roll",
    "broll",
    "b-roll",
    "non_interview",
    "noninterview",
    "non-interview",
    "backup_pool",
    "backup",
    "环境音",
    "空镜",
    "非采访",
    "备用",
    "备选",
}


def _number_value(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _plan_segment_time(seg: dict[str, Any], name: str) -> Optional[float]:
    """读取片段源时间（秒），兼容 *_sec / *_us 字段。"""
    for sec_key in (f"{name}_sec", name if name in ("start", "duration") else ""):
        if sec_key and sec_key in seg:
            value = _number_value(seg.get(sec_key))
            if value is not None:
                return value
    us_value = _number_value(seg.get(f"{name}_us"))
    if us_value is not None:
        return us_value / 1_000_000.0
    return None


def _normalize_marker(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    key = value.strip().lower().replace(" ", "_")
    return key or None


def _plan_segment_exclusion(
    seg: dict[str, Any], track: dict[str, Any]
) -> tuple[bool, Optional[str]]:
    """返回 (是否排除, 环境音排除原因)；原因非空表示应记入环境音审计列表。"""
    if track.get("visible") is False:
        return True, None
    if seg.get("visible") is False:
        return True, None
    if bool(seg.get("mute")):
        return True, "mute"
    volume_db = _number_value(seg.get("volume_db"))
    if volume_db is not None and volume_db <= AMBIENT_VOLUME_DB_THRESHOLD:
        return True, "volume_db_le_-12.0"
    for field in _AMBIENT_ROLE_FIELDS:
        key = _normalize_marker(seg.get(field))
        if not key:
            continue
        if key in _AMBIENT_MARKERS:
            return True, f"{field}:{key}"
        if field == "role":
            try:
                if normalize_role(seg.get("role")) == "non_interview":
                    return True, f"role:{key}"
            except ValueError:
                pass
    volume = _number_value(seg.get("volume"))
    if volume is not None and volume <= 0.0:
        return True, None
    return False, None


def _resolve_plan_media_path(raw_path: str, plan_dir: Path) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = plan_dir / candidate
    return candidate


def _compute_plan_spread(
    segments: Sequence[dict[str, Any]],
) -> tuple[float, bool, list[dict[str, Any]]]:
    valid_posts = [
        (index, seg["post_gain_lufs"])
        for index, seg in enumerate(segments)
        if not seg.get("non_interview") and seg.get("post_gain_lufs") is not None
    ]
    if len(valid_posts) < 2:
        return 0.0, False, []
    max_post = max(value for _, value in valid_posts)
    min_post = min(value for _, value in valid_posts)
    spread = round(max_post - min_post, 2)
    warning = spread >= LUFS_SPREAD_WARNING_THRESHOLD_DB
    tp_segments: list[dict[str, Any]] = []
    if warning:
        for index, seg in enumerate(segments):
            if seg.get("non_interview") or not seg.get("tp_limited"):
                continue
            post = seg.get("post_gain_lufs")
            if post is None:
                continue
            diff = round(max_post - post, 2)
            if diff < LUFS_SPREAD_WARNING_THRESHOLD_DB:
                continue
            tp_segments.append(
                {
                    "segment_index": index,
                    "path": seg.get("path"),
                    "start_sec": seg.get("start_sec"),
                    "duration_sec": seg.get("duration_sec"),
                    "post_gain_lufs": post,
                    "diff_from_max_db": diff,
                }
            )
    return spread, warning, tp_segments


def _build_plan_advice_zh(
    *,
    valid_count: int,
    spread: float,
    warning: bool,
    tp_segments: Sequence[dict[str, Any]],
    align_common_ceiling: bool,
) -> str:
    if valid_count == 0:
        return "未找到可测量的未静音 A-roll 片段，请检查 edit_plan.json 的 video_tracks 与静音/隐藏标记。"
    if valid_count == 1:
        return "仅有 1 段未静音 A-roll 片段，无法比较段间响度极差；可参考该段 safe_gain_db 做增益。"
    if align_common_ceiling:
        return (
            f"已按方案 B 将 {valid_count} 段 A-roll 统一向下对齐至最低可达响度，"
            f"对齐后极差 {spread:.2f} dB，safe_gain_db 保留原始分段值便于对照。"
        )
    if warning:
        count_text = f"（其中 {len(tp_segments)} 段因 -1.0 dBFS 真峰值墙受限仍明显偏轻）" if tp_segments else ""
        return (
            f"应用安全增益后各段响度极差 {spread:.2f} dB，超过 {LUFS_SPREAD_WARNING_THRESHOLD_DB:.1f} dB 告警阈值"
            f"{count_text}。建议进剪映开启「人声响度统一 / 压限」后再导出，避免段间忽大忽小；"
            "或考虑开启 --align-common-ceiling 方案 B 统一向下对齐。"
        )
    return f"应用安全增益后各段响度极差 {spread:.2f} dB，未超过 {LUFS_SPREAD_WARNING_THRESHOLD_DB:.1f} dB，段间响度基本一致。"


def analyze_plan_loudness(
    plan_path: PathLike,
    *,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    align_common_ceiling: bool = False,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = 300.0,
    path_env: Optional[str] = None,
) -> dict[str, Any]:
    """批量读取 edit_plan.json 中未静音 A-roll 片段，逐段精准测量并给出方案 A/B 建议。"""
    target = float(target_lufs)
    if not math.isfinite(target):
        raise ValueError("target_lufs 必须是有限数值")
    plan = Path(plan_path)
    if not plan.is_file():
        raise LoudnessError(f"找不到剪辑方案文件：{plan}")
    try:
        plan_doc = _common.read_json(plan)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise LoudnessError(f"读取剪辑方案失败：{exc}") from exc
    if not isinstance(plan_doc, dict):
        raise LoudnessError("剪辑方案顶层必须是 JSON 对象")
    video_tracks = plan_doc.get("video_tracks")
    if not isinstance(video_tracks, list):
        raise LoudnessError("剪辑方案缺少 video_tracks 列表")
    plan_dir = plan.resolve().parent

    segments: list[dict[str, Any]] = []
    excluded_ambient_segments: list[dict[str, Any]] = []
    original_index = 0
    for track in video_tracks:
        if not isinstance(track, dict):
            continue
        track_segments = track.get("segments")
        if not isinstance(track_segments, list):
            continue
        for seg in track_segments:
            if not isinstance(seg, dict):
                continue
            seg_index = original_index
            original_index += 1
            excluded, ambient_reason = _plan_segment_exclusion(seg, track)
            if excluded:
                if ambient_reason:
                    raw_path = seg.get("path")
                    if isinstance(raw_path, str) and raw_path.strip():
                        excluded_path: Optional[str] = str(
                            _resolve_plan_media_path(raw_path.strip(), plan_dir)
                        )
                    else:
                        excluded_path = None
                    excluded_ambient_segments.append(
                        {
                            "segment_index": seg_index,
                            "path": excluded_path,
                            "start_sec": _plan_segment_time(seg, "source_start"),
                            "duration_sec": _plan_segment_time(seg, "source_duration"),
                            "volume_db": _number_value(seg.get("volume_db")),
                            "reason": ambient_reason,
                        }
                    )
                continue
            raw_path = seg.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise LoudnessError("方案片段缺少有效的 path 字段")
            start_sec = _plan_segment_time(seg, "source_start")
            duration_sec = _plan_segment_time(seg, "source_duration")
            if start_sec is None or start_sec < 0:
                raise LoudnessError(f"方案片段缺少有效的 source_start：{raw_path}")
            if duration_sec is None or duration_sec <= 0:
                raise LoudnessError(f"方案片段缺少有效的 source_duration：{raw_path}")
            media_path = _resolve_plan_media_path(raw_path.strip(), plan_dir)
            report = analyze_loudness(
                media_path,
                target_lufs=target,
                ffmpeg=ffmpeg,
                timeout=timeout,
                path_env=path_env,
                start_sec=start_sec,
                duration_sec=duration_sec,
            )
            report["segment_index"] = len(segments)
            report["applied_gain_db"] = report["safe_gain_db"]
            segments.append(report)

    if align_common_ceiling:
        valid_posts = [
            seg["post_gain_lufs"]
            for seg in segments
            if not seg.get("non_interview") and seg.get("post_gain_lufs") is not None
        ]
        if valid_posts:
            target_common = min(valid_posts)
            for seg in segments:
                integrated = seg.get("integrated_lufs")
                if seg.get("non_interview") or integrated is None:
                    seg["applied_gain_db"] = seg.get("safe_gain_db", 0.0)
                    continue
                aligned_gain = round(target_common - integrated, 2)
                seg["applied_gain_db"] = aligned_gain
                seg["post_gain_lufs"] = round(integrated + aligned_gain, 2)
                true_peak = seg.get("true_peak_dbfs")
                if true_peak is not None:
                    seg["true_peak_after_gain"] = round(true_peak + aligned_gain, 2)

    valid_count = sum(
        1
        for seg in segments
        if not seg.get("non_interview") and seg.get("post_gain_lufs") is not None
    )
    spread, warning, tp_segments = _compute_plan_spread(segments)
    advice = _build_plan_advice_zh(
        valid_count=valid_count,
        spread=spread,
        warning=warning,
        tp_segments=tp_segments,
        align_common_ceiling=bool(align_common_ceiling),
    )
    return {
        "measurement_scope": "plan_segments",
        "plan_path": str(plan_path),
        "target_lufs": target,
        "align_common_ceiling": bool(align_common_ceiling),
        "segments": segments,
        "excluded_ambient_segments": excluded_ambient_segments,
        "excluded_ambient_count": len(excluded_ambient_segments),
        "lufs_spread_db": spread,
        "lufs_spread_warning": warning,
        "tp_limited_segments": tp_segments,
        "advice_zh": advice,
    }


# ---------------------------------------------------------------- CLI


def _load_transcript_argument(value: Optional[str]) -> Any:
    if value is None:
        return None
    candidate = Path(value)
    try:
        is_file = candidate.is_file()
    except OSError:
        is_file = False
    if not is_file:
        return value
    with open(candidate, "r", encoding="utf-8-sig") as handle:
        raw = handle.read()
    if candidate.suffix.lower() == ".json":
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="本地 0 积分采访响度偏差 dB 计算")
    parser.add_argument("media", nargs="?", default=None, help="待分析素材路径（单段/整片模式）")
    parser.add_argument(
        "--target-lufs",
        type=float,
        default=DEFAULT_TARGET_LUFS,
        help=f"目标积分响度，默认 {DEFAULT_TARGET_LUFS} LUFS",
    )
    parser.add_argument("--role", default=None, help="显式角色：interview / non_interview")
    parser.add_argument("--interview", action="store_true", help="显式标记为采访片段")
    parser.add_argument("--non-interview", action="store_true", help="显式标记为非采访/静音片段")
    parser.add_argument(
        "--transcript",
        default=None,
        help="ASR 转写文本路径（.txt/.json）或直接传入转写文本",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=None,
        help="分段测量起点（秒），ffmpeg 使用 -ss 精准截取",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="分段测量时长（秒），ffmpeg 使用 -t 精准截取",
    )
    parser.add_argument(
        "--plan",
        default=None,
        help="批量模式：读取 edit_plan.json 中未静音 A-roll 片段逐段测量",
    )
    parser.add_argument(
        "--align-common-ceiling",
        action="store_true",
        help="方案 B（默认关闭）：批量模式统一向下对齐至最低可达 post_gain_lufs",
    )
    parser.add_argument("--out", "--json-out", dest="json_out", default=None, help="JSON 结果输出路径")
    return parser


def _main(argv: Optional[Sequence[str]] = None) -> int:
    _common.ensure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.plan:
            if args.media:
                raise ValueError("--plan 批量模式不能同时指定单个 media 路径")
            if args.start_sec is not None or args.duration_sec is not None:
                raise ValueError("--plan 批量模式不能同时指定 --start-sec / --duration-sec")
            report = analyze_plan_loudness(
                args.plan,
                target_lufs=args.target_lufs,
                align_common_ceiling=args.align_common_ceiling,
            )
        else:
            if not args.media:
                parser.error("需要提供 media 路径或 --plan <edit_plan.json>")
            if args.align_common_ceiling:
                raise ValueError("--align-common-ceiling 仅用于 --plan 批量模式")
            transcript = _load_transcript_argument(args.transcript)
            report = analyze_loudness(
                args.media,
                target_lufs=args.target_lufs,
                role=args.role,
                interview=args.interview,
                non_interview=args.non_interview,
                transcript=transcript,
                start_sec=args.start_sec,
                duration_sec=args.duration_sec,
            )
        if args.json_out:
            _common.write_json(args.json_out, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (_common.BrainError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_main())
