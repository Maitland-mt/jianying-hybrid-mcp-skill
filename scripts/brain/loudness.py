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
) -> dict[str, Any]:
    """调用独立版 ffmpeg 单次扫描响度与峰值统计。"""
    source = Path(media_path)
    if not source.is_file():
        raise LoudnessError(f"找不到媒体文件：{source}")
    executable = ffmpeg or _common.find_ffmpeg(path_env=path_env)
    command = [
        executable,
        "-hide_banner",
        "-nostats",
        "-nostdin",
        "-i",
        str(source),
        "-vn",
        "-sn",
        "-dn",
        "-af",
        "volumedetect,ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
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
) -> dict[str, Any]:
    """根据响度扫描指标生成最终 dB 增益建议与静音判定（纯函数，便于离线测试）。"""
    target = float(target_lufs)
    if not math.isfinite(target):
        raise ValueError("target_lufs 必须是有限数值")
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
        else:
            safe_gain_db = gain_db
            safe_volume = volume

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
        "predicted_true_peak_dbfs": predicted_peak,
        "clipping_warning": clipping_warning,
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
) -> dict[str, Any]:
    """对单个素材完成探测 + 单次响度扫描 + 增益/静音建议。"""
    _resolve_explicit_role(role, interview, non_interview)  # 提前校验参数冲突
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
        )
    else:
        metrics = parse_loudness_scan("")
    return build_loudness_report(
        metrics,
        path=source,
        target_lufs=target_lufs,
        role=role,
        interview=interview,
        non_interview=non_interview,
        transcript=transcript,
        has_audio=has_audio,
    )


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
    parser.add_argument("media", help="待分析素材路径")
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
    parser.add_argument("--out", "--json-out", dest="json_out", default=None, help="JSON 结果输出路径")
    return parser


def _main(argv: Optional[Sequence[str]] = None) -> int:
    _common.ensure_utf8_stdio()
    args = _build_parser().parse_args(argv)
    try:
        transcript = _load_transcript_argument(args.transcript)
        report = analyze_loudness(
            args.media,
            target_lufs=args.target_lufs,
            role=args.role,
            interview=args.interview,
            non_interview=args.non_interview,
            transcript=transcript,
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
