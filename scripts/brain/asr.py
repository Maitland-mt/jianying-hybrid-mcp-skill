#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地离线语音转写模块（faster-whisper，0 积分）。

实现要点：
- 音频解码统一走独立版 ffmpeg（_common.find_ffmpeg + run_binary），内存管道输出
  16k 单声道 s16le，转 float32 numpy 数组，不落临时文件、不拷贝视频；
- 可选 opencc 繁转简，缺失时优雅降级保留原文；
- 清洗常见中文口水词（呃/嗯/啊/那个/就是说等），每段同时保留 raw_text 与 text；
- 超长段按标点切分（默认 max_dur=6.0 秒），时间按字数比例分配；
- 缓存 JSON 严格校验 range/model/language/simplified/clean_fillers/
  source_mtime/source_size，命中直接复用 segments，不重跑推理；
- faster-whisper 固定 cpu + int8，默认 HF_ENDPOINT=https://hf-mirror.com，
  支持注入 model_loader 以便离线单元测试；
- 可选静音谷底吸附（snap_silence，默认关闭）：基于本地音频 RMS 能量包络
  在词/句边界外侧微吸附静音谷底，按停顿 > 1.0s 切分并输出建议切点 cut_points；
- CLI 支持 --model/--lang/--start/--end/--no-vad/--traditional/--keep-fillers/
  --word-timestamps/--snap-silence/--json/--plain/--force/--warmup/--out/
  --out-dir/--initial-prompt。
- 支持多文件批量转写（--out-dir / transcribe_batch），自动派生 asr_<stem>.json
  并对同名冲突追加稳定短哈希后缀，绝不互相覆盖；
- 支持 initial_prompt 专有词透传并纳入缓存键隔离（为空时保持旧缓存路径兼容）；
- 静音区防幻觉：VAD 依赖缺失时自动回退无 VAD 推理，并在启用 VAD 时按 RMS
  能量门限滤除静音区凭空生成的幻觉段。
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

try:  # 包内导入
    from . import _common
except ImportError:  # 直接脚本运行
    import _common  # type: ignore

PathLike = Union[str, Path]
Segment = dict[str, Any]

DEFAULT_SR = 16000
DEFAULT_MODEL = "base"
DEFAULT_LANGUAGE = "zh"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
CACHE_VERSION = 1
DEFAULT_MAX_SEGMENT_DUR = 6.0
CACHE_DIR_ENV = "CAPCUT_ASR_CACHE_DIR"
DEFAULT_CACHE_DIRNAME = ".capcut-skill"
DEFAULT_CACHE_SUBDIR = "asr_cache"
SILENCE_RMS_ABS_FLOOR = 0.003
SILENCE_RMS_REL_RATIO = 0.06


# ---------------------------------------------------------------- 音频解码


def decode_pcm(
    path: PathLike,
    start: Optional[float] = None,
    end: Optional[float] = None,
    sr: int = DEFAULT_SR,
) -> Any:
    """用独立版 ffmpeg 把音视频解码为 16k 单声道 float32 numpy 数组。

    全程内存管道，原生兼容 Windows 中文路径，不经过 shell，不产生临时文件。
    """
    source = Path(path).expanduser()
    if not source.exists():
        raise _common.BrainError(f"音频/视频文件不存在：{source}")

    if start is not None:
        start = float(start)
        if start < 0:
            raise _common.BrainError(f"start 不能为负数：{start}")
    if end is not None:
        end = float(end)
        if end <= 0:
            raise _common.BrainError(f"end 必须大于 0：{end}")
    if start is not None and end is not None and end <= start:
        raise _common.BrainError(f"end（{end}）必须大于 start（{start}）")

    ffmpeg = _common.find_ffmpeg()
    cmd: list[str] = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
    ]
    if start is not None and start > 0:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(source)])
    if end is not None:
        duration = end - (start or 0.0)
        if duration > 0:
            cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(int(sr)),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ]
    )

    result = _common.run_binary(cmd)
    if result.returncode != 0:
        stderr_text = _common.decode_utf8(result.stderr).strip()
        raise _common.CommandError(
            f"ffmpeg 解码音频失败（返回码 {result.returncode}）：{stderr_text[:500]}",
            command=cmd,
            returncode=result.returncode,
            stderr=stderr_text,
        )

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - 环境缺依赖时给出大白话提示
        raise _common.BrainError(
            "缺少 numpy，无法转换音频数组；请先执行：pip install numpy"
        ) from exc

    pcm_bytes = result.stdout or b""
    if len(pcm_bytes) % 2:
        pcm_bytes = pcm_bytes[:-1]
    if not pcm_bytes:
        return np.zeros((0,), dtype=np.float32)
    pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    return pcm.astype(np.float32, copy=False)


# ---------------------------------------------------------------- 静音谷底吸附


def compute_rms_envelope(
    samples: Any,
    sr: int = DEFAULT_SR,
    window_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> Any:
    """计算本地音频的 RMS 能量包络（纯函数，不落盘不联网）。

    以 ``window_ms`` 毫秒为窗长、``hop_ms`` 毫秒为步进逐帧求均方根，
    返回与各帧一一对应的 float32 一维数组；第 i 帧中心时刻为
    ``(i * hop + window / 2) / sr`` 秒（样本不足一帧时返回单帧结果）。
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - 环境缺依赖时给出大白话提示
        raise _common.BrainError(
            "缺少 numpy，无法计算音频 RMS 包络；请先执行：pip install numpy"
        ) from exc

    sr_f = float(sr)
    if sr_f <= 0:
        raise _common.BrainError(f"采样率必须大于 0：{sr}")
    window_ms_f = float(window_ms)
    hop_ms_f = float(hop_ms)
    if window_ms_f <= 0 or hop_ms_f <= 0:
        raise _common.BrainError(
            f"window_ms（{window_ms}）与 hop_ms（{hop_ms}）必须大于 0"
        )

    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(data.size)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    window = max(1, int(round(sr_f * window_ms_f / 1000.0)))
    hop = max(1, int(round(sr_f * hop_ms_f / 1000.0)))
    if n <= window:
        rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
        return np.array([rms], dtype=np.float32)

    squared = np.square(data, dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(squared)))
    starts = np.arange(0, n - window + 1, hop, dtype=np.int64)
    sums = cumulative[starts + window] - cumulative[starts]
    rms = np.sqrt(np.maximum(sums, 0.0) / float(window))
    return rms.astype(np.float32)


def _rms_frame_times(n_samples: int, sr: float, window_ms: float = 20.0, hop_ms: float = 10.0) -> Any:
    """返回与 compute_rms_envelope 各帧对齐的帧中心时刻数组（秒）。"""
    import numpy as np

    window = max(1, int(round(float(sr) * window_ms / 1000.0)))
    hop = max(1, int(round(float(sr) * hop_ms / 1000.0)))
    if n_samples <= window:
        return np.array([n_samples / (2.0 * float(sr))], dtype=np.float64)
    starts = np.arange(0, n_samples - window + 1, hop, dtype=np.int64)
    return (starts.astype(np.float64) + window / 2.0) / float(sr)


def _find_rms_valley(
    target: float,
    lo: float,
    hi: float,
    envelope: Any,
    frame_times: Any,
) -> Optional[float]:
    """在 [lo, hi] 内寻找 RMS 最小谷底帧中心时刻；无可用帧返回 None。"""
    if envelope.size == 0 or frame_times.size == 0:
        return None
    lo_f = max(0.0, float(lo))
    hi_f = max(lo_f, float(hi))
    mask = (frame_times >= lo_f - 1e-9) & (frame_times <= hi_f + 1e-9)
    indices = mask.nonzero()[0]
    if indices.size == 0:
        return None
    values = envelope[indices]
    min_value = float(values.min())
    tolerance = 1e-9 + abs(min_value) * 1e-6
    candidates = indices[values <= min_value + tolerance]
    candidate_times = frame_times[candidates]
    best_pos = int((abs(candidate_times - float(target))).argmin())
    return float(candidate_times[best_pos])


def snap_segments_to_silence(
    segments: Sequence[Segment],
    samples: Any,
    sr: int = DEFAULT_SR,
    *,
    pause_threshold_sec: float = 1.0,
    pad_sec: float = 0.22,
    edge_pad_sec: float = 0.5,
    search_window_sec: float = 0.18,
) -> list[Segment]:
    """把转写分段吸附到本地音频 RMS 能量谷底并给出建议切点列表。

    规则：
    - 相邻分段停顿 ``> pause_threshold_sec`` 才切分，否则并入同一组；
    - 句间单侧保留 ``pad_sec`` 缓冲，整段首尾保留约 ``edge_pad_sec``，
      并统一钳制在音频总时长 ``[0, duration]`` 内；
    - 每个边界在外侧 ``search_window_sec`` 范围内搜索 RMS 最小谷底做
      微吸附，避免劈在吸气声/尾音半截；分段带词级时间戳时优先用词边界。

    返回建议切点列表，每项含 ``start`` / ``end`` / ``segment_indices`` /
    ``snapped_left`` / ``snapped_right``。
    """
    try:
        import numpy as np  # noqa: F401 - 确保与 compute_rms_envelope 一致
    except ImportError as exc:  # pragma: no cover
        raise _common.BrainError(
            "缺少 numpy，无法执行静音谷底吸附；请先执行：pip install numpy"
        ) from exc

    if not segments:
        return []
    try:
        n_samples = len(samples)
    except TypeError:
        n_samples = 0
    sr_f = float(sr)
    if sr_f <= 0:
        raise _common.BrainError(f"采样率必须大于 0：{sr}")
    if n_samples <= 0:
        return []
    duration = float(n_samples) / sr_f

    pause_thr = max(0.0, float(pause_threshold_sec))
    pad = max(0.0, float(pad_sec))
    edge_pad = max(0.0, float(edge_pad_sec))
    search_w = max(0.0, float(search_window_sec))

    records: list[tuple[int, float, float]] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        try:
            seg_start = float(seg["start"])
            seg_end = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(seg_start) and math.isfinite(seg_end)):
            continue
        if seg_end < seg_start:
            seg_start, seg_end = seg_end, seg_start
        left = seg_start
        right = seg_end
        words = seg.get("words")
        if isinstance(words, (list, tuple)) and words:
            word_starts: list[float] = []
            word_ends: list[float] = []
            for word in words:
                if not isinstance(word, dict):
                    continue
                try:
                    w_start = float(word.get("start_sec"))
                    w_end = float(word.get("end_sec"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(w_start) and math.isfinite(w_end):
                    word_starts.append(w_start)
                    word_ends.append(w_end)
            if word_starts:
                left = min(word_starts)
                right = max(word_ends)
                if right < left:
                    left, right = right, left
        records.append((idx, left, right))
    if not records:
        return []

    groups: list[dict[str, Any]] = []
    for idx, left, right in records:
        if groups and left - float(groups[-1]["raw_right"]) <= pause_thr + 1e-9:
            group = groups[-1]
            group["indices"].append(idx)
            group["raw_right"] = max(float(group["raw_right"]), right)
        else:
            groups.append(
                {
                    "indices": [idx],
                    "raw_left": left,
                    "raw_right": right,
                }
            )
    if not groups:
        return []

    group_count = len(groups)
    desired_starts: list[float] = []
    desired_ends: list[float] = []
    for i, group in enumerate(groups):
        raw_left = float(group["raw_left"])
        raw_right = float(group["raw_right"])
        desired_starts.append(raw_left - (edge_pad if i == 0 else pad))
        desired_ends.append(raw_right + (edge_pad if i == group_count - 1 else pad))

    # 停顿间隙极短时防止相邻切点交叉，退回间隙中点
    for i in range(group_count - 1):
        if desired_ends[i] > desired_starts[i + 1]:
            midpoint = (
                float(groups[i]["raw_right"]) + float(groups[i + 1]["raw_left"])
            ) / 2.0
            desired_ends[i] = midpoint
            desired_starts[i + 1] = midpoint

    desired_starts = [min(max(value, 0.0), duration) for value in desired_starts]
    desired_ends = [min(max(value, 0.0), duration) for value in desired_ends]

    envelope = compute_rms_envelope(samples, sr_f)
    frame_times = _rms_frame_times(n_samples, sr_f)

    cut_points: list[Segment] = []
    previous_end = 0.0
    for i, group in enumerate(groups):
        start_target = desired_starts[i]
        end_target = desired_ends[i]
        raw_left = min(max(float(group["raw_left"]), 0.0), duration)
        raw_right = min(max(float(group["raw_right"]), 0.0), duration)

        start_lo = max(0.0, start_target - search_w, previous_end)
        start_hi = max(start_lo, min(duration, start_target + search_w, raw_left))
        start_valley = _find_rms_valley(
            start_target, start_lo, start_hi, envelope, frame_times
        )
        snapped_left = start_valley is not None
        if start_valley is None:
            start_valley = start_target

        end_lo = max(0.0, end_target - search_w, raw_right)
        end_hi = min(duration, end_target + search_w)
        if i + 1 < group_count:
            end_hi = min(end_hi, desired_starts[i + 1])
        end_hi = max(end_lo, end_hi)
        end_valley = _find_rms_valley(
            end_target, end_lo, end_hi, envelope, frame_times
        )
        snapped_right = end_valley is not None
        if end_valley is None:
            end_valley = end_target

        start_time = min(max(float(start_valley), 0.0), duration)
        end_time = min(max(float(end_valley), 0.0), duration)
        if end_time < start_time:
            end_time = start_time

        cut_points.append(
            {
                "start": round(start_time, 3),
                "end": round(end_time, 3),
                "segment_indices": list(group["indices"]),
                "snapped_left": snapped_left,
                "snapped_right": snapped_right,
            }
        )
        previous_end = end_time
    return cut_points


def snap_sentence_and_word_gaps(
    segments: Sequence[Segment],
    samples: Any,
    sr: int = DEFAULT_SR,
    *,
    min_gap_sec: float = 0.22,
    pad_sec: float = 0.12,
    search_window_sec: float = 0.12,
) -> tuple[list[Segment], list[Segment], list[Segment]]:
    """句级 RMS 谷底吸附 + 句内/跨句短停顿词隙检出 + 轻量句级摘要。

    返回 ``(enriched_segments, all_word_gaps, sentence_summary)``：
    - ``enriched_segments`` 为每条 segment 的浅拷贝，新增
      ``snapped_start_sec`` / ``snapped_end_sec`` / ``word_gaps``，并原样保留
      完整 ``words`` 数组（不修改调用方传入的字典）；
    - ``all_word_gaps`` 汇总句内与跨句短停顿词隙，``is_inter_segment`` 区分；
    - ``sentence_summary`` 为不含完整 ``words`` 数组的轻量摘要视图。
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise _common.BrainError(
            "缺少 numpy，无法执行句级静音谷底吸附；请先执行：pip install numpy"
        ) from exc

    sr_f = float(sr)
    if sr_f <= 0:
        raise _common.BrainError(f"采样率必须大于 0：{sr}")
    try:
        n_samples = len(samples)
    except TypeError:
        n_samples = 0
    duration = float(n_samples) / sr_f if n_samples > 0 else 0.0

    if n_samples > 0:
        envelope = compute_rms_envelope(samples, sr_f)
        frame_times = _rms_frame_times(n_samples, sr_f)
    else:
        envelope = np.zeros((0,), dtype=np.float32)
        frame_times = np.zeros((0,), dtype=np.float64)

    min_gap = max(0.0, float(min_gap_sec))
    pad = max(0.0, float(pad_sec))
    search_w = max(0.0, float(search_window_sec))

    parsed: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        try:
            seg_start = float(seg["start"])
            seg_end = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(seg_start) and math.isfinite(seg_end)):
            continue
        raw_words = seg.get("words")
        words_list = list(raw_words) if isinstance(raw_words, (list, tuple)) else []
        valid_words: list[tuple[int, dict[str, Any], float, float]] = []
        for wi, word in enumerate(words_list):
            if not isinstance(word, dict):
                continue
            try:
                ws = float(word.get("start_sec"))
                we = float(word.get("end_sec"))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(ws) and math.isfinite(we)):
                continue
            valid_words.append((wi, word, ws, we))
        if valid_words:
            raw_left = min(item[2] for item in valid_words)
            raw_right = max(item[3] for item in valid_words)
        else:
            raw_left, raw_right = seg_start, seg_end
        if raw_right < raw_left:
            raw_left, raw_right = raw_right, raw_left
        parsed.append(
            {
                "index": idx,
                "seg": seg,
                "words_list": words_list,
                "valid_words": valid_words,
                "raw_left": raw_left,
                "raw_right": raw_right,
            }
        )

    def _gap_valley(gap_start: float, gap_end: float) -> float:
        midpoint = (gap_start + gap_end) / 2.0
        valley = _find_rms_valley(
            midpoint, gap_start, gap_end, envelope, frame_times
        )
        if valley is None:
            valley = midpoint
        return min(max(float(valley), gap_start), gap_end)

    enriched: list[Segment] = []
    all_gaps: list[Segment] = []
    summary: list[Segment] = []

    for pos, rec in enumerate(parsed):
        idx = int(rec["index"])
        seg = rec["seg"]
        valid_words = rec["valid_words"]
        raw_left = float(rec["raw_left"])
        raw_right = float(rec["raw_right"])
        prev_right = float(parsed[pos - 1]["raw_right"]) if pos > 0 else None
        next_left = (
            float(parsed[pos + 1]["raw_left"]) if pos + 1 < len(parsed) else None
        )

        if duration <= 0:
            snapped_start = raw_left
            snapped_end = raw_right
        else:
            if prev_right is not None and prev_right >= raw_left:
                snapped_start = raw_left
            else:
                left_floor = max(0.0, prev_right) if prev_right is not None else 0.0
                target_start = max(left_floor, raw_left - pad)
                start_lo = max(0.0, left_floor, target_start - search_w)
                start_hi = min(duration, raw_left)
                if start_hi < start_lo:
                    start_hi = start_lo
                valley = _find_rms_valley(
                    target_start, start_lo, start_hi, envelope, frame_times
                )
                if valley is None:
                    valley = target_start
                snapped_start = min(max(float(valley), left_floor), raw_left)
                snapped_start = min(max(snapped_start, 0.0), duration)

            if next_left is not None and next_left <= raw_right:
                snapped_end = raw_right
            else:
                next_bound = next_left if next_left is not None else duration
                target_end = min(next_bound, raw_right + pad)
                end_lo = max(0.0, raw_right)
                end_hi = min(duration, next_bound, target_end + search_w)
                if end_hi < end_lo:
                    end_hi = end_lo
                valley = _find_rms_valley(
                    target_end, end_lo, end_hi, envelope, frame_times
                )
                if valley is None:
                    valley = target_end
                upper = min(duration, next_bound)
                if upper < raw_right:
                    upper = raw_right
                snapped_end = min(max(float(valley), raw_right), upper)

            if snapped_end < snapped_start:
                snapped_end = snapped_start

        snapped_start_r = round(float(snapped_start), 3)
        snapped_end_r = round(float(snapped_end), 3)

        local_gaps: list[Segment] = []
        for k in range(len(valid_words) - 1):
            wi, word, _ws, we = valid_words[k]
            _next_wi, next_word, next_ws, _next_we = valid_words[k + 1]
            gap_start = we
            gap_end = next_ws
            gap_sec = gap_end - gap_start
            if gap_sec < min_gap - 1e-9:
                continue
            valley = _gap_valley(gap_start, gap_end)
            entry = {
                "segment_index": idx,
                "after_word_index": wi,
                "prev_word": str(word.get("word", "")),
                "next_word": str(next_word.get("word", "")),
                "start_sec": round(gap_start, 3),
                "end_sec": round(gap_end, 3),
                "gap_sec": round(gap_sec, 3),
                "valley_sec": round(valley, 3),
                "is_inter_segment": False,
            }
            local_gaps.append(entry)
            all_gaps.append(dict(entry))

        item = dict(seg)
        item["snapped_start_sec"] = snapped_start_r
        item["snapped_end_sec"] = snapped_end_r
        item["word_gaps"] = local_gaps
        enriched.append(item)

        summary.append(
            {
                "index": idx,
                "start": seg.get("start", raw_left),
                "end": seg.get("end", raw_right),
                "snapped_start_sec": snapped_start_r,
                "snapped_end_sec": snapped_end_r,
                "text": str(seg.get("text", "")),
                "word_count": len(rec["words_list"]),
                "word_gap_count": len(local_gaps),
                "word_gaps": [
                    {
                        "prev_word": gap["prev_word"],
                        "next_word": gap["next_word"],
                        "gap_sec": gap["gap_sec"],
                        "valley_sec": gap["valley_sec"],
                    }
                    for gap in local_gaps
                ],
            }
        )

    for pos in range(len(parsed) - 1):
        prev = parsed[pos]
        nxt = parsed[pos + 1]
        prev_valid = prev["valid_words"]
        next_valid = nxt["valid_words"]
        if prev_valid:
            gap_start = float(prev_valid[-1][3])
            after_word_index = int(prev_valid[-1][0])
            prev_word_text = str(prev_valid[-1][1].get("word", ""))
        else:
            gap_start = float(prev["raw_right"])
            after_word_index = -1
            prev_word_text = ""
        if next_valid:
            gap_end = float(next_valid[0][2])
            next_word_text = str(next_valid[0][1].get("word", ""))
        else:
            gap_end = float(nxt["raw_left"])
            next_word_text = ""
        gap_sec = gap_end - gap_start
        if gap_sec < min_gap - 1e-9:
            continue
        valley = _gap_valley(gap_start, gap_end)
        all_gaps.append(
            {
                "segment_index": int(prev["index"]),
                "after_word_index": after_word_index,
                "prev_word": prev_word_text,
                "next_word": next_word_text,
                "start_sec": round(gap_start, 3),
                "end_sec": round(gap_end, 3),
                "gap_sec": round(gap_sec, 3),
                "valley_sec": round(valley, 3),
                "is_inter_segment": True,
            }
        )

    all_gaps.sort(key=lambda item: (item["start_sec"], item["end_sec"]))
    return enriched, all_gaps, summary


# ---------------------------------------------------------------- 繁转简


_OPENCC_UNSET = object()
_OPENCC_CONVERTER: Any = _OPENCC_UNSET


def _get_opencc() -> Any:
    """惰性加载 opencc t2s 转换器；未安装或加载失败返回 None。"""
    global _OPENCC_CONVERTER
    if _OPENCC_CONVERTER is not _OPENCC_UNSET:
        return _OPENCC_CONVERTER
    try:
        from opencc import OpenCC  # type: ignore

        _OPENCC_CONVERTER = OpenCC("t2s")
    except Exception:
        _OPENCC_CONVERTER = None
    return _OPENCC_CONVERTER


def _simplify(text: str) -> str:
    """可选 opencc 繁体转简体；缺少 opencc 时原样返回。"""
    if not text:
        return text
    converter = _get_opencc()
    if converter is None:
        return text
    try:
        return converter.convert(text)
    except Exception:
        return text


# ---------------------------------------------------------------- 口水词清洗


_PUNCT_CHARS = "，。！？、；：,.!?;:…—"
_PUNCT_CLASS = r"[，。！？、；：,.!?;:…—]"
_START_BOUNDARY = r"(?<![^\s，。！？、；：,.!?;:…—])"

# 「呃/嗯/唔」几乎只作语气停顿，可直接全局清理
_ANYWHERE_FILLER_RE = re.compile(r"[呃嗯唔]+")
# 独立语气词：前后必须都是边界（行首/空白/标点/行尾），避免误伤「好啊」「名额」
_BOUNDED_INTERJECTION_RE = re.compile(
    _START_BOUNDARY + r"[啊额哦噢唉哎]+(?=\s|" + _PUNCT_CLASS + r"|$)"
)
# 句首/标点后的口头禅
_CLAUSE_FILLER_RE = re.compile(_START_BOUNDARY + r"(?:就是说|怎么说呢|然后呢)")
# 「那个/这个」仅在后面紧跟标点或结尾时视作填充词，保留「那个人」这类实指
_DEMONSTRATIVE_FILLER_RE = re.compile(
    _START_BOUNDARY + r"(?:那个|这个)(?=\s*" + _PUNCT_CLASS + r"|$)"
)


def clean_filler_words(text: str) -> str:
    """清洗常见中文口水词并整理标点空白。"""
    if not text:
        return ""

    cleaned = str(text)
    cleaned = _ANYWHERE_FILLER_RE.sub("", cleaned)
    cleaned = _BOUNDED_INTERJECTION_RE.sub("", cleaned)
    cleaned = _CLAUSE_FILLER_RE.sub("", cleaned)
    cleaned = _DEMONSTRATIVE_FILLER_RE.sub("", cleaned)

    # 规整空白
    cleaned = re.sub(r"[ \t\u3000]+", " ", cleaned)
    cleaned = re.sub(r"\s+(" + _PUNCT_CLASS + r")", r"\1", cleaned)
    cleaned = re.sub(r"(" + _PUNCT_CLASS + r")\s+", r"\1", cleaned)

    # 合并重复标点（含删除填充词后出现的「，，」）
    cleaned = re.sub(r"[，,、]{2,}", "，", cleaned)
    cleaned = re.sub(r"[。．.]{2,}", "。", cleaned)
    cleaned = re.sub(r"[！!]{2,}", "！", cleaned)
    cleaned = re.sub(r"[？?]{2,}", "？", cleaned)
    cleaned = re.sub(r"[；;]{2,}", "；", cleaned)
    cleaned = re.sub(r"[：:]{2,}", "：", cleaned)
    cleaned = re.sub(r"[，、；：,;:]+(?=[。！？.!?])", "", cleaned)

    # 去掉句首多余分隔标点
    cleaned = re.sub(r"^[，。、；：,.;:。\s]+", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned


# ---------------------------------------------------------------- 长段切分


_SENTENCE_PIECE_RE = re.compile(r"[^，。！？；、,.!?;…]+[，。！？；、,.!?;…]*|[，。！？；、,.!?;…]+")
_SPLIT_PUNCT = "，。！？；、,.!?;…"


def _split_text_by_chars(text: str, max_chars: int) -> list[str]:
    """按字数上限切分文本，优先在窗口后半段的标点处下刀。"""
    max_chars = max(1, int(max_chars))
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = max_chars
        window = remaining[:max_chars]
        best = -1
        for ch in _SPLIT_PUNCT:
            best = max(best, window.rfind(ch))
        if best >= max_chars // 2:
            cut = best + 1
        piece = remaining[:cut].strip()
        if piece:
            pieces.append(piece)
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _join_text_pieces(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return left + " " + right
    return left + right


def _split_long(
    start: float,
    end: float,
    text: str,
    max_dur: float = DEFAULT_MAX_SEGMENT_DUR,
) -> list[Segment]:
    """按标点把超过 max_dur 的长段切短，时间按字数比例分配。"""
    start_f = float(start)
    end_f = float(end)
    content = (text or "").strip()
    duration = max(0.0, end_f - start_f)

    if not content or duration <= float(max_dur) or max_dur <= 0:
        return [
            {
                "start": round(start_f, 3),
                "end": round(end_f, 3),
                "text": content,
            }
        ]

    parts = [p.strip() for p in _SENTENCE_PIECE_RE.findall(content) if p.strip()]
    if not parts:
        parts = [content]
    total_chars = sum(len(p) for p in parts) or 1
    target_chars = max(1, int(total_chars * float(max_dur) / duration))

    chunks: list[str] = []
    for part in parts:
        if len(part) > target_chars:
            chunks.extend(_split_text_by_chars(part, target_chars))
        else:
            chunks.append(part)
    if not chunks:
        chunks = [content]

    merged: list[str] = []
    for chunk in chunks:
        if merged and len(merged[-1]) + len(chunk) <= target_chars:
            merged[-1] = _join_text_pieces(merged[-1], chunk)
        else:
            merged.append(chunk)

    if len(merged) == 1 and duration > float(max_dur):
        half = max(1, len(merged[0]) // 2)
        split_again = _split_text_by_chars(merged[0], half)
        if len(split_again) > 1:
            merged = split_again

    total = sum(len(p) for p in merged) or 1
    cursor = 0
    segments: list[Segment] = []
    last_index = len(merged) - 1
    for idx, piece in enumerate(merged):
        seg_start = start_f + duration * cursor / total
        cursor += len(piece)
        seg_end = start_f + duration * cursor / total
        if idx == last_index:
            seg_end = end_f
        if seg_end <= seg_start:
            seg_end = min(end_f, seg_start + 0.001)
        segments.append(
            {
                "start": round(seg_start, 3),
                "end": round(seg_end, 3),
                "text": piece,
            }
        )
    return segments


def filter_silence_hallucinations(
    segments: Sequence[Any],
    samples: Any,
    sr: int = DEFAULT_SR,
    *,
    abs_floor: float = SILENCE_RMS_ABS_FLOOR,
    rel_ratio: float = SILENCE_RMS_REL_RATIO,
) -> list[Any]:
    """按本地音频 RMS 能量门限滤除静音区凭空生成的幻觉分段。

    规则：
    - 复用 ``compute_rms_envelope`` 计算整段音频的高分位活跃能量
      ``clip_p95_rms``，门限为 ``max(abs_floor, clip_p95_rms * rel_ratio)``；
      若全片能量低于 ``abs_floor``（全片静音）则仅按绝对门限过滤；
    - 取每条分段相对时间 ``[start, end]`` 对应的音频切片，计算切片帧 RMS 的
      高分位值 ``seg_p90_rms``，低于门限即判定为静音区幻觉段并滤除；
    - 分段起止超出 ``samples`` 长度导致切片为空时保留该段，避免误删。
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - 环境缺依赖时给出大白话提示
        raise _common.BrainError(
            "缺少 numpy，无法过滤静音区幻觉；请先执行：pip install numpy"
        ) from exc

    items = list(segments or [])
    if not items:
        return []

    sr_f = float(sr)
    if sr_f <= 0:
        raise _common.BrainError(f"采样率必须大于 0：{sr}")

    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(data.size)
    if n <= 0:
        return items

    envelope = compute_rms_envelope(data, sr_f)
    if envelope.size == 0:
        return items

    clip_p95_rms = float(np.percentile(envelope, 95))
    floor = float(abs_floor)
    if clip_p95_rms < floor:
        threshold = floor
    else:
        threshold = max(floor, clip_p95_rms * float(rel_ratio))

    kept: list[Any] = []
    for seg in items:
        try:
            rel_start = float(_segment_field(seg, "start", 0.0) or 0.0)
            rel_end = float(_segment_field(seg, "end", 0.0) or 0.0)
        except (TypeError, ValueError):
            kept.append(seg)
            continue
        if not (math.isfinite(rel_start) and math.isfinite(rel_end)):
            kept.append(seg)
            continue
        if rel_end < rel_start:
            rel_start, rel_end = rel_end, rel_start

        i0 = max(0, int(math.floor(rel_start * sr_f)))
        i1 = min(n, int(math.ceil(rel_end * sr_f)))
        if i1 <= i0:
            kept.append(seg)
            continue

        seg_slice = data[i0:i1]
        if seg_slice.size == 0:
            kept.append(seg)
            continue
        seg_envelope = compute_rms_envelope(seg_slice, sr_f)
        if seg_envelope.size == 0:
            kept.append(seg)
            continue
        seg_p90_rms = float(np.percentile(seg_envelope, 90))
        if seg_p90_rms < threshold:
            continue
        kept.append(seg)
    return kept


# ---------------------------------------------------------------- 缓存读写


def _norm_language(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    value = str(language).strip()
    if not value or value.lower() in {"auto", "none"}:
        return None
    return value.lower()


def _norm_initial_prompt(prompt: Optional[str]) -> Optional[str]:
    if prompt is None:
        return None
    value = str(prompt).strip()
    return value or None


def _norm_time(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 3)


def _norm_source(source: PathLike) -> str:
    try:
        resolved = Path(source).expanduser().resolve()
    except OSError:
        resolved = Path(source).expanduser().absolute()
    return os.path.normcase(str(resolved))


def _cache_dir(cache_dir: Optional[PathLike] = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get(CACHE_DIR_ENV)
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / DEFAULT_CACHE_DIRNAME / DEFAULT_CACHE_SUBDIR


def cache_path_for(
    source: PathLike,
    *,
    model: str = DEFAULT_MODEL,
    language: Optional[str] = DEFAULT_LANGUAGE,
    simplified: bool = False,
    clean_fillers: bool = True,
    start: Optional[float] = None,
    end: Optional[float] = None,
    cache_dir: Optional[PathLike] = None,
    word_timestamps: bool = False,
    snap_silence: bool = False,
    initial_prompt: Optional[str] = None,
) -> Path:
    """根据源文件与全部转写参数生成稳定的缓存 JSON 路径。"""
    payload = {
        "version": CACHE_VERSION,
        "source": _norm_source(source),
        "model": str(model),
        "language": _norm_language(language),
        "simplified": bool(simplified),
        "clean_fillers": bool(clean_fillers),
        "start": _norm_time(start),
        "end": _norm_time(end),
    }
    if word_timestamps:
        payload["word_timestamps"] = True
    if snap_silence:
        payload["snap_silence"] = True
    norm_prompt = _norm_initial_prompt(initial_prompt)
    if norm_prompt is not None:
        payload["initial_prompt"] = norm_prompt
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:20]
    safe_model = re.sub(r"[^0-9A-Za-z_-]+", "_", str(model)) or "model"
    return _cache_dir(cache_dir) / f"asr_{safe_model}_{digest}.json"


def read_cache(
    cache_path: PathLike,
    source: PathLike,
    *,
    model: str = DEFAULT_MODEL,
    language: Optional[str] = DEFAULT_LANGUAGE,
    simplified: bool = False,
    clean_fillers: bool = True,
    start: Optional[float] = None,
    end: Optional[float] = None,
    word_timestamps: bool = False,
    initial_prompt: Optional[str] = None,
) -> Optional[list[Segment]]:
    """读取缓存并严格校验一致性；全部通过返回 segments，否则返回 None。"""
    path = Path(cache_path)
    if not path.is_file():
        return None
    try:
        data = _common.read_json(path)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("version") != CACHE_VERSION:
        return None

    try:
        source_path = Path(source).expanduser()
        stat = source_path.stat()
    except OSError:
        return None

    try:
        cached_source = data.get("source")
        if cached_source is not None and _norm_source(cached_source) != _norm_source(source):
            return None

        cached_mtime = data.get("source_mtime")
        if isinstance(cached_mtime, bool) or not isinstance(cached_mtime, (int, float)):
            return None
        if not math.isclose(
            float(cached_mtime), float(stat.st_mtime), rel_tol=0.0, abs_tol=1e-6
        ):
            return None

        cached_size = data.get("source_size")
        if isinstance(cached_size, bool) or not isinstance(cached_size, (int, float)):
            return None
        if int(cached_size) != int(stat.st_size):
            return None

        if data.get("model") != str(model):
            return None
        if _norm_language(data.get("language")) != _norm_language(language):
            return None
        if not isinstance(data.get("simplified"), bool) or data["simplified"] is not bool(simplified):
            return None
        if not isinstance(data.get("clean_fillers"), bool) or data["clean_fillers"] is not bool(clean_fillers):
            return None
        stored_word_ts = data.get("word_timestamps", False)
        if not isinstance(stored_word_ts, bool) or stored_word_ts is not bool(word_timestamps):
            return None

        stored_prompt = data.get("initial_prompt")
        if stored_prompt is not None and not isinstance(stored_prompt, str):
            return None
        if _norm_initial_prompt(stored_prompt) != _norm_initial_prompt(initial_prompt):
            return None

        stored_start = data.get("start")
        stored_end = data.get("end")
        stored_range = data.get("range")
        if isinstance(stored_range, dict):
            if "start" in stored_range:
                stored_start = stored_range.get("start")
            if "end" in stored_range:
                stored_end = stored_range.get("end")
        if _norm_time(stored_start) != _norm_time(start):
            return None
        if _norm_time(stored_end) != _norm_time(end):
            return None

        raw_segments = data.get("segments")
        if not isinstance(raw_segments, list):
            return None

        segments: list[Segment] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                return None
            try:
                seg_start = float(item["start"])
                seg_end = float(item["end"])
            except (KeyError, TypeError, ValueError):
                return None
            if not (math.isfinite(seg_start) and math.isfinite(seg_end)):
                return None
            if seg_end < seg_start - 1e-6:
                return None
            text = item.get("text")
            raw_text = item.get("raw_text", text)
            if not isinstance(text, str) or not isinstance(raw_text, str):
                return None
            norm_start = _norm_time(start)
            norm_end = _norm_time(end)
            if norm_start is not None and seg_start < norm_start - 0.05:
                return None
            if norm_end is not None and seg_end > norm_end + 0.05:
                return None
            segment: Segment = {
                "start": seg_start,
                "end": seg_end,
                "raw_text": raw_text,
                "text": text,
            }
            if word_timestamps:
                raw_words = item.get("words")
                if not isinstance(raw_words, list):
                    return None
                words: list[Segment] = []
                for raw_word in raw_words:
                    if not isinstance(raw_word, dict):
                        return None
                    word_text = raw_word.get("word")
                    if not isinstance(word_text, str):
                        return None
                    try:
                        word_start = float(raw_word["start_sec"])
                        word_end = float(raw_word["end_sec"])
                    except (KeyError, TypeError, ValueError):
                        return None
                    if not (math.isfinite(word_start) and math.isfinite(word_end)):
                        return None
                    if word_end < word_start - 1e-6:
                        return None
                    words.append(
                        {
                            "word": word_text,
                            "start_sec": word_start,
                            "end_sec": word_end,
                        }
                    )
                segment["words"] = words
            segments.append(segment)
        return segments
    except Exception:
        return None


def _normalize_cache_words(raw_words: Any) -> list[Segment]:
    """把词级时间戳规整为缓存可写入的 {word, start_sec, end_sec} 列表。"""
    words: list[Segment] = []
    if not isinstance(raw_words, (list, tuple)):
        return words
    for raw_word in raw_words:
        if not isinstance(raw_word, dict):
            continue
        word_text = raw_word.get("word")
        if not isinstance(word_text, str) or not word_text:
            continue
        try:
            word_start = round(float(raw_word.get("start_sec", 0.0)), 3)
            word_end = round(float(raw_word.get("end_sec", 0.0)), 3)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(word_start) and math.isfinite(word_end)):
            continue
        if word_end < word_start:
            word_end = word_start
        words.append(
            {
                "word": word_text,
                "start_sec": word_start,
                "end_sec": word_end,
            }
        )
    return words


def write_cache(
    cache_path: PathLike,
    source: PathLike,
    segments: Sequence[Segment],
    *,
    model: str = DEFAULT_MODEL,
    language: Optional[str] = DEFAULT_LANGUAGE,
    simplified: bool = False,
    clean_fillers: bool = True,
    start: Optional[float] = None,
    end: Optional[float] = None,
    extra: Optional[dict[str, Any]] = None,
    word_timestamps: bool = False,
    initial_prompt: Optional[str] = None,
) -> Path:
    """写出转写缓存 JSON（UTF-8 无 BOM、LF），包含完整校验元数据。"""
    source_path = Path(source).expanduser()
    stat = source_path.stat()
    norm_start = _norm_time(start)
    norm_end = _norm_time(end)
    normalized_segments: list[Segment] = []
    for seg in segments:
        item: Segment = {
            "start": round(float(seg["start"]), 3),
            "end": round(float(seg["end"]), 3),
            "raw_text": str(seg.get("raw_text", seg.get("text", ""))),
            "text": str(seg.get("text", "")),
        }
        if word_timestamps:
            item["words"] = _normalize_cache_words(seg.get("words"))
        normalized_segments.append(item)
    payload: dict[str, Any] = {
        "version": CACHE_VERSION,
        "source": _norm_source(source_path),
        "source_path": str(source_path.resolve()),
        "source_mtime": float(stat.st_mtime),
        "source_size": int(stat.st_size),
        "range": {"start": norm_start, "end": norm_end},
        "start": norm_start,
        "end": norm_end,
        "model": str(model),
        "language": _norm_language(language),
        "simplified": bool(simplified),
        "clean_fillers": bool(clean_fillers),
        "segments": normalized_segments,
    }
    if word_timestamps:
        payload["word_timestamps"] = True
    norm_prompt = _norm_initial_prompt(initial_prompt)
    if norm_prompt is not None:
        payload["initial_prompt"] = norm_prompt
    if extra:
        payload["extra"] = extra
    return _common.write_json(cache_path, payload)


# ---------------------------------------------------------------- 模型加载与推理


def _ensure_hf_endpoint() -> None:
    os.environ.setdefault("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)


def _default_model_loader(
    model_name: str,
    *,
    device: str = "cpu",
    compute_type: str = "int8",
) -> Any:
    _ensure_hf_endpoint()
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise _common.BrainError(
            "未安装 faster-whisper，请先执行：pip install faster-whisper"
        ) from exc
    try:
        return WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
    except Exception:
        return WhisperModel(model_name, device=device, compute_type=compute_type)


def _loader_accepts_kwargs(loader: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(loader)
    except (TypeError, ValueError):
        return True
    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "device":
            return True
    return False


def _load_model(model_loader: Optional[Callable[..., Any]], model_name: str) -> Any:
    loader = model_loader or _default_model_loader
    if _loader_accepts_kwargs(loader):
        try:
            return loader(model_name, device="cpu", compute_type="int8")
        except TypeError:
            pass
    return loader(model_name)


def _is_vad_dependency_error(exc: Exception) -> bool:
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return True
    message = str(exc).lower()
    return any(token in message for token in ("onnxruntime", "silero", "vad"))


def _build_transcribe_choices(
    language: Optional[str],
    use_vad: bool,
    word_timestamps: bool,
    norm_prompt: Optional[str],
) -> list[dict[str, Any]]:
    choices: list[dict[str, Any]] = []
    if word_timestamps:
        choices.append(
            {
                "language": language,
                "vad_filter": bool(use_vad),
                "word_timestamps": True,
            }
        )
        choices.append({"language": language, "word_timestamps": True})
    choices.append({"language": language, "vad_filter": bool(use_vad)})
    choices.append({"language": language})
    choices.append({})
    if norm_prompt is not None:
        with_prompt = [dict(item, initial_prompt=norm_prompt) for item in choices]
        return with_prompt + choices
    return choices


def _call_model_transcribe(
    model_obj: Any,
    audio: Any,
    language: Optional[str],
    use_vad: bool,
    *,
    word_timestamps: bool = False,
    initial_prompt: Optional[str] = None,
) -> Any:
    norm_prompt = _norm_initial_prompt(initial_prompt)
    attempt_vad = bool(use_vad)
    last_error: Optional[Exception] = None
    while True:
        choices = _build_transcribe_choices(
            language, attempt_vad, word_timestamps, norm_prompt
        )
        vad_fallback_needed = False
        for kwargs in choices:
            try:
                return model_obj.transcribe(audio, **kwargs)
            except TypeError as exc:
                last_error = exc
                continue
            except Exception as exc:
                if kwargs.get("vad_filter") and _is_vad_dependency_error(exc):
                    vad_fallback_needed = True
                    last_error = exc
                    break
                raise
        if vad_fallback_needed and attempt_vad:
            attempt_vad = False
            continue
        break
    raise last_error if last_error is not None else RuntimeError("模型转写调用失败")


def _unwrap_transcribe_result(result: Any) -> tuple[Any, Any]:
    if isinstance(result, (tuple, list)) and len(result) == 2:
        return result[0], result[1]
    if hasattr(result, "segments"):
        return getattr(result, "segments"), result
    return result, None


def _segment_field(segment: Any, name: str, default: Any = None) -> Any:
    if isinstance(segment, dict):
        return segment.get(name, default)
    return getattr(segment, name, default)


def _consume_segments(segments: Any) -> list[Any]:
    if segments is None:
        return []
    return list(segments)


def _extract_words(
    segment: Any,
    offset: float,
    end: Optional[float] = None,
) -> list[Segment]:
    """从原始分片提取词级时间戳，兼容 dict 与 faster-whisper Word 对象。"""
    raw_words = _segment_field(segment, "words", None)
    if raw_words is None:
        return []
    try:
        items = list(raw_words)
    except TypeError:
        return []

    words: list[Segment] = []
    for item in items:
        raw_word = _segment_field(item, "word", None)
        if raw_word is None:
            raw_word = _segment_field(item, "text", None)
        if raw_word is None:
            continue
        if not isinstance(raw_word, str):
            raw_word = str(raw_word)
        word_text = raw_word.strip()
        if not word_text:
            continue
        try:
            rel_start = float(_segment_field(item, "start", None))
            rel_end = float(_segment_field(item, "end", None))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(rel_start) and math.isfinite(rel_end)):
            continue

        word_start = offset + rel_start
        word_end = offset + rel_end
        if end is not None:
            limit = float(end)
            if word_start >= limit - 1e-6:
                continue
            word_end = min(word_end, limit)
        word_start = round(word_start, 3)
        word_end = round(word_end, 3)
        if word_end < word_start:
            word_end = word_start
        words.append(
            {
                "word": word_text,
                "start_sec": word_start,
                "end_sec": word_end,
            }
        )
    return words


def _distribute_words(
    parts: Sequence[Segment],
    words: Sequence[Segment],
) -> list[list[Segment]]:
    """按词中点时间把词归入 _split_long 切出的分片，越界夹到首/尾分片。"""
    buckets: list[list[Segment]] = [[] for _ in parts]
    if not parts:
        return buckets
    last_index = len(parts) - 1
    for word in words:
        midpoint = (float(word["start_sec"]) + float(word["end_sec"])) / 2.0
        target = last_index
        for idx, part in enumerate(parts):
            if midpoint < float(part["end"]):
                target = idx
                break
        buckets[target].append(dict(word))
    return buckets


def _warmup_model(model_obj: Any, language: Optional[str]) -> None:
    try:
        import numpy as np

        silence = np.zeros((DEFAULT_SR // 2,), dtype=np.float32)
    except Exception:
        return
    try:
        result = _call_model_transcribe(model_obj, silence, language, False)
        raw_segments, _ = _unwrap_transcribe_result(result)
        _consume_segments(raw_segments)
    except Exception:
        # 预热只用于触发模型首次加载/编译，失败不影响正式转写
        pass


def warmup_model(
    model: str = DEFAULT_MODEL,
    *,
    model_loader: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """单独预热模型（加载权重并跑 0.5 秒静音），不接触源文件与缓存。"""
    _ensure_hf_endpoint()
    model_obj = _load_model(model_loader, model)
    _warmup_model(model_obj, DEFAULT_LANGUAGE)
    return {
        "model": model,
        "device": "cpu",
        "compute_type": "int8",
        "warmup": True,
    }


def _build_result(
    source: PathLike,
    *,
    model: str,
    language: Optional[str],
    start: Optional[float],
    end: Optional[float],
    simplified: bool,
    clean_fillers: bool,
    use_vad: bool,
    cached: bool,
    segments: list[Segment],
    word_timestamps: bool = False,
    snap_silence: bool = False,
    cut_points: Optional[list[Segment]] = None,
    snapped_segments: Optional[list[Segment]] = None,
    word_gaps: Optional[list[Segment]] = None,
    sentence_summary: Optional[list[Segment]] = None,
    initial_prompt: Optional[str] = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "source": str(Path(source).expanduser()),
        "model": str(model),
        "language": _norm_language(language),
        "start": _norm_time(start),
        "end": _norm_time(end),
        "simplified": bool(simplified),
        "clean_fillers": bool(clean_fillers),
        "vad": bool(use_vad),
        "cached": bool(cached),
        "segments": segments,
    }
    norm_prompt = _norm_initial_prompt(initial_prompt)
    if norm_prompt is not None:
        result["initial_prompt"] = norm_prompt
    if word_timestamps:
        result["word_timestamps"] = True
        result["segments"] = [
            dict(seg, words=list(seg.get("words") or [])) for seg in segments
        ]
    if snap_silence:
        result["snap_silence"] = True
        result["cut_points"] = list(cut_points or [])
        if snapped_segments is not None:
            result["segments"] = snapped_segments
        result["word_gaps"] = list(word_gaps or [])
        result["sentence_summary"] = list(sentence_summary or [])
    if word_timestamps and snap_silence and snapped_segments is not None:
        result["segments"] = [
            dict(seg, words=list(seg.get("words") or []))
            for seg in result["segments"]
        ]
    return result


def _compute_cut_points(
    audio: Any,
    segments: Sequence[Segment],
    offset: float = 0.0,
) -> list[Segment]:
    """把绝对时间戳分段临时平移回音频相对时间后做谷底吸附，再平移回去。"""
    try:
        n_samples = len(audio)
    except TypeError:
        n_samples = 0
    if n_samples <= 0:
        return []
    shifted: list[Segment] = []
    for seg in segments:
        item = dict(seg)
        item["start"] = float(seg["start"]) - offset
        item["end"] = float(seg["end"]) - offset
        words = seg.get("words")
        if isinstance(words, (list, tuple)) and words:
            item["words"] = [
                dict(
                    word,
                    start_sec=float(word["start_sec"]) - offset,
                    end_sec=float(word["end_sec"]) - offset,
                )
                for word in words
                if isinstance(word, dict)
            ]
        shifted.append(item)
    points = snap_segments_to_silence(shifted, audio, DEFAULT_SR)
    if offset:
        points = [
            dict(
                point,
                start=round(float(point["start"]) + offset, 3),
                end=round(float(point["end"]) + offset, 3),
            )
            for point in points
        ]
    return points


def _shift_gap_times(gap: Segment, offset: float) -> Segment:
    item = dict(gap)
    for key in ("start_sec", "end_sec", "valley_sec"):
        if key in item:
            item[key] = round(float(item[key]) + offset, 3)
    return item


def _compute_sentence_snap(
    audio: Any,
    segments: Sequence[Segment],
    offset: float = 0.0,
) -> tuple[Optional[list[Segment]], list[Segment], list[Segment]]:
    """把绝对时间戳分段平移回音频相对时间做句级/词隙吸附，再把时间加回 offset。"""
    try:
        n_samples = len(audio)
    except TypeError:
        n_samples = 0
    if n_samples <= 0 or not segments:
        return None, [], []

    originals: list[Segment] = []
    shifted: list[Segment] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        item = dict(seg)
        item["start"] = float(seg["start"]) - offset
        item["end"] = float(seg["end"]) - offset
        words = seg.get("words")
        if isinstance(words, (list, tuple)) and words:
            item["words"] = [
                dict(
                    word,
                    start_sec=float(word["start_sec"]) - offset,
                    end_sec=float(word["end_sec"]) - offset,
                )
                for word in words
                if isinstance(word, dict)
            ]
        originals.append(seg)
        shifted.append(item)
    if not shifted:
        return None, [], []

    enriched_rel, gaps_rel, summary_rel = snap_sentence_and_word_gaps(
        shifted, audio, DEFAULT_SR
    )

    enriched_abs: list[Segment] = []
    for orig, rel in zip(originals, enriched_rel):
        item = dict(orig)
        item["snapped_start_sec"] = round(
            float(rel["snapped_start_sec"]) + offset, 3
        )
        item["snapped_end_sec"] = round(float(rel["snapped_end_sec"]) + offset, 3)
        item["word_gaps"] = [
            _shift_gap_times(gap, offset) for gap in rel.get("word_gaps", [])
        ]
        enriched_abs.append(item)

    summary_abs: list[Segment] = []
    for entry in summary_rel:
        item = dict(entry)
        item["start"] = round(float(entry["start"]) + offset, 3)
        item["end"] = round(float(entry["end"]) + offset, 3)
        item["snapped_start_sec"] = round(
            float(entry["snapped_start_sec"]) + offset, 3
        )
        item["snapped_end_sec"] = round(
            float(entry["snapped_end_sec"]) + offset, 3
        )
        item["word_gaps"] = [
            {
                "prev_word": gap["prev_word"],
                "next_word": gap["next_word"],
                "gap_sec": gap["gap_sec"],
                "valley_sec": round(float(gap["valley_sec"]) + offset, 3),
            }
            for gap in entry.get("word_gaps", [])
        ]
        summary_abs.append(item)

    gaps_abs = [_shift_gap_times(gap, offset) for gap in gaps_rel]
    return enriched_abs, gaps_abs, summary_abs


def transcribe(
    source: PathLike,
    *,
    model: str = DEFAULT_MODEL,
    language: Optional[str] = DEFAULT_LANGUAGE,
    start: Optional[float] = None,
    end: Optional[float] = None,
    use_vad: bool = True,
    simplified: bool = True,
    clean_fillers: bool = True,
    force: bool = False,
    warmup: bool = False,
    cache_dir: Optional[PathLike] = None,
    model_loader: Optional[Callable[..., Any]] = None,
    word_timestamps: bool = False,
    snap_silence: bool = False,
    initial_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """本地离线转写主入口：缓存命中直接复用，未命中才解码 + 推理并回写缓存。"""
    _ensure_hf_endpoint()

    source_path = Path(source).expanduser()
    if not source_path.exists():
        raise _common.BrainError(f"音频/视频文件不存在：{source_path}")

    if start is not None:
        start = float(start)
        if start < 0:
            raise _common.BrainError(f"start 不能为负数：{start}")
    if end is not None:
        end = float(end)
        if end <= 0:
            raise _common.BrainError(f"end 必须大于 0：{end}")
    if start is not None and end is not None and end <= start:
        raise _common.BrainError(f"end（{end}）必须大于 start（{start}）")

    lang = _norm_language(language)
    sim = bool(simplified)
    clean = bool(clean_fillers)
    use_vad = bool(use_vad)
    word_ts = bool(word_timestamps)
    snap = bool(snap_silence)
    norm_prompt = _norm_initial_prompt(initial_prompt)

    cache_file = cache_path_for(
        source_path,
        model=model,
        language=lang,
        simplified=sim,
        clean_fillers=clean,
        start=start,
        end=end,
        cache_dir=cache_dir,
        word_timestamps=word_ts,
        snap_silence=snap,
        initial_prompt=norm_prompt,
    )

    if not force:
        cached_segments = read_cache(
            cache_file,
            source_path,
            model=model,
            language=lang,
            simplified=sim,
            clean_fillers=clean,
            start=start,
            end=end,
            word_timestamps=word_ts,
            initial_prompt=norm_prompt,
        )
        if cached_segments is not None:
            cached_cut_points: Optional[list[Segment]] = None
            cached_snapped: Optional[list[Segment]] = None
            cached_word_gaps: list[Segment] = []
            cached_sentence_summary: list[Segment] = []
            if snap:
                cached_audio = decode_pcm(
                    source_path, start=start, end=end, sr=DEFAULT_SR
                )
                cached_offset = start if start is not None else 0.0
                cached_cut_points = _compute_cut_points(
                    cached_audio,
                    cached_segments,
                    offset=cached_offset,
                )
                (
                    cached_snapped,
                    cached_word_gaps,
                    cached_sentence_summary,
                ) = _compute_sentence_snap(
                    cached_audio,
                    cached_segments,
                    offset=cached_offset,
                )
            return _build_result(
                source_path,
                model=model,
                language=lang,
                start=start,
                end=end,
                simplified=sim,
                clean_fillers=clean,
                use_vad=use_vad,
                cached=True,
                segments=cached_segments,
                word_timestamps=word_ts,
                snap_silence=snap,
                cut_points=cached_cut_points,
                snapped_segments=cached_snapped,
                word_gaps=cached_word_gaps,
                sentence_summary=cached_sentence_summary,
                initial_prompt=norm_prompt,
            )

    audio = decode_pcm(source_path, start=start, end=end, sr=DEFAULT_SR)
    try:
        audio_len = int(len(audio))
    except TypeError:
        audio_len = 0
    if audio_len <= 0:
        raise _common.BrainError(f"未从文件中解码到有效音频：{source_path}")

    model_obj = _load_model(model_loader, model)
    if warmup:
        _warmup_model(model_obj, lang)

    result = _call_model_transcribe(
        model_obj,
        audio,
        lang,
        use_vad,
        word_timestamps=word_ts,
        initial_prompt=norm_prompt,
    )
    raw_segments, _info = _unwrap_transcribe_result(result)
    raw_segments = _consume_segments(raw_segments)
    if use_vad:
        raw_segments = filter_silence_hallucinations(
            raw_segments, audio, DEFAULT_SR
        )

    offset = start if start is not None else 0.0
    processed: list[Segment] = []
    for seg in raw_segments:
        raw_text = str(_segment_field(seg, "text", "") or "").strip()
        if not raw_text:
            continue
        try:
            rel_start = float(_segment_field(seg, "start", 0.0) or 0.0)
            rel_end = float(_segment_field(seg, "end", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        seg_start = offset + rel_start
        seg_end = offset + rel_end
        if end is not None:
            if seg_start >= end - 1e-6:
                continue
            seg_end = min(seg_end, end)
        if seg_end <= seg_start:
            seg_end = seg_start + 0.001

        text = _simplify(raw_text) if sim else raw_text
        if clean:
            text = clean_filler_words(text)

        words = _extract_words(seg, offset, end) if word_ts else []
        parts = _split_long(seg_start, seg_end, text, DEFAULT_MAX_SEGMENT_DUR)
        if word_ts:
            word_buckets = _distribute_words(parts, words)
            for part, part_words in zip(parts, word_buckets):
                processed.append(
                    {
                        "start": part["start"],
                        "end": part["end"],
                        "raw_text": raw_text,
                        "text": part["text"],
                        "words": part_words,
                    }
                )
        else:
            for part in parts:
                processed.append(
                    {
                        "start": part["start"],
                        "end": part["end"],
                        "raw_text": raw_text,
                        "text": part["text"],
                    }
                )

    cut_points: Optional[list[Segment]] = None
    snapped_segments: Optional[list[Segment]] = None
    word_gaps: list[Segment] = []
    sentence_summary: list[Segment] = []
    if snap:
        cut_points = _compute_cut_points(audio, processed, offset=offset)
        snapped_segments, word_gaps, sentence_summary = _compute_sentence_snap(
            audio, processed, offset=offset
        )

    try:
        write_cache(
            cache_file,
            source_path,
            processed,
            model=model,
            language=lang,
            simplified=sim,
            clean_fillers=clean,
            start=start,
            end=end,
            extra={"vad": use_vad, "audio_duration": round(audio_len / float(DEFAULT_SR), 3)},
            word_timestamps=word_ts,
            initial_prompt=norm_prompt,
        )
    except OSError:
        # 缓存目录只读或受限时优雅降级，不丢弃已完成转写结果
        pass

    return _build_result(
        source_path,
        model=model,
        language=lang,
        start=start,
        end=end,
        simplified=sim,
        clean_fillers=clean,
        use_vad=use_vad,
        cached=False,
        segments=processed,
        word_timestamps=word_ts,
        snap_silence=snap,
        cut_points=cut_points,
        snapped_segments=snapped_segments,
        word_gaps=word_gaps,
        sentence_summary=sentence_summary,
        initial_prompt=norm_prompt,
    )


# ---------------------------------------------------------------- 批量转写


def _sanitize_out_stem(stem: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(stem))
    cleaned = cleaned.strip().strip(".")
    return cleaned or "audio"


def _derive_batch_out_names(sources: Sequence[PathLike]) -> list[str]:
    """为批量源文件派生 asr_<stem>.json，同名冲突追加稳定短哈希后缀。"""
    bases: list[str] = []
    for src in sources:
        stem = _sanitize_out_stem(Path(src).stem)
        bases.append(f"asr_{stem}")
    counts: dict[str, int] = {}
    for base in bases:
        counts[base] = counts.get(base, 0) + 1

    used: set[str] = set()
    names: list[str] = []
    for src, base in zip(sources, bases):
        if counts[base] > 1:
            digest = hashlib.sha1(_norm_source(src).encode("utf-8")).hexdigest()[:6]
            candidate = f"{base}_{digest}.json"
        else:
            candidate = f"{base}.json"
        if candidate in used:
            index = 2
            while True:
                alt = f"{candidate[:-5]}_{index}.json"
                if alt not in used:
                    candidate = alt
                    break
                index += 1
        used.add(candidate)
        names.append(candidate)
    return names


def transcribe_batch(
    sources: Sequence[PathLike],
    out_dir: PathLike,
    **transcribe_kwargs: Any,
) -> dict[str, Any]:
    """批量转写多个源文件，逐个写入 asr_<stem>.json，单条失败不中断其余文件。"""
    target_dir = Path(out_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    source_list = [Path(src).expanduser() for src in sources]
    out_names = _derive_batch_out_names(source_list)

    items: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    for src, name in zip(source_list, out_names):
        out_path = target_dir / name
        entry: dict[str, Any] = {
            "source": str(src),
            "out_path": str(out_path),
            "cached": False,
            "segment_count": 0,
            "error": None,
        }
        try:
            result = transcribe(src, **transcribe_kwargs)
            _common.write_json(out_path, result)
            entry["cached"] = bool(result.get("cached", False))
            entry["segment_count"] = len(result.get("segments") or [])
            succeeded += 1
        except Exception as exc:
            entry["error"] = str(exc)
            failed += 1
        items.append(entry)

    return {
        "out_dir": str(target_dir),
        "total": len(source_list),
        "succeeded": succeeded,
        "failed": failed,
        "items": items,
    }


# ---------------------------------------------------------------- CLI


def _format_time(seconds: float) -> str:
    value = max(0.0, float(seconds))
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    secs = value % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="本地离线语音转写（faster-whisper，cpu/int8，0 积分）",
    )
    parser.add_argument(
        "sources",
        nargs="*",
        help="音频或视频文件路径（支持多文件批量，--warmup 时可省略）",
    )
    parser.add_argument(
        "--model",
        choices=("tiny", "base", "small"),
        default=DEFAULT_MODEL,
        help="whisper 模型（默认 base）",
    )
    parser.add_argument(
        "--lang",
        default=DEFAULT_LANGUAGE,
        help="语言代码（默认 zh；传 auto 自动识别）",
    )
    parser.add_argument("--start", type=float, default=None, help="起始秒")
    parser.add_argument("--end", type=float, default=None, help="结束秒")
    parser.add_argument("--no-vad", action="store_true", help="关闭 VAD 过滤")
    parser.add_argument(
        "--traditional",
        action="store_true",
        help="保留繁体，不做繁转简",
    )
    parser.add_argument(
        "--keep-fillers",
        action="store_true",
        help="保留口水词（默认清洗）",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="导出词级时间戳（默认关闭）",
    )
    parser.add_argument(
        "--snap-silence",
        action="store_true",
        help="静音谷底吸附并输出建议切点 cut_points（建议配合 --word-timestamps，默认关闭）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--plain", action="store_true", help="只输出纯文本")
    parser.add_argument("--force", action="store_true", help="强制忽略缓存重新推理")
    parser.add_argument("--warmup", action="store_true", help="预热模型（不传 source 则只预热）")
    parser.add_argument("--cache-dir", default=None, help="自定义缓存目录")
    parser.add_argument(
        "--out",
        default=None,
        help="将转写结果写入指定 JSON 文件路径（UTF-8 无 BOM，自动创建父目录）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="批量输出目录：按源文件名自动派生 asr_<stem>.json（同名自动加防冲突后缀）",
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help="专有词/术语提示（如人名、品牌名），透传给模型并纳入缓存键隔离",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _common.ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        sources = list(args.sources or [])
        if args.warmup and not sources:
            warmup_model(args.model)
            print(f"模型 {args.model} 预热完成（faster-whisper, cpu/int8）。")
            return 0

        if not sources:
            parser.error("请提供音频/视频文件路径（或使用 --warmup 仅预热模型）")

        if args.out and args.out_dir:
            parser.error("--out 与 --out-dir 互斥，请只保留其中一个")

        batch_mode = bool(args.out_dir) or len(sources) > 1
        if len(sources) > 1:
            if args.out:
                parser.error(
                    "多文件批量转写不支持 --out，请改用 --out-dir 指定输出目录"
                )
            if not args.out_dir and not args.json:
                parser.error(
                    "多文件批量转写请使用 --out-dir 指定输出目录（例如 --out-dir out_asr）"
                )

        transcribe_kwargs = dict(
            model=args.model,
            language=args.lang,
            start=args.start,
            end=args.end,
            use_vad=not args.no_vad,
            simplified=not args.traditional,
            clean_fillers=not args.keep_fillers,
            force=args.force,
            warmup=args.warmup,
            cache_dir=args.cache_dir,
            word_timestamps=args.word_timestamps,
            snap_silence=args.snap_silence,
            initial_prompt=args.initial_prompt,
        )

        if batch_mode:
            out_dir = args.out_dir or "."
            summary = transcribe_batch(sources, out_dir, **transcribe_kwargs)
            if args.json:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                print(
                    f"批量转写完成：共 {summary['total']} 个，"
                    f"成功 {summary['succeeded']} 个，失败 {summary['failed']} 个，"
                    f"输出目录：{summary['out_dir']}"
                )
                for item in summary["items"]:
                    if item["error"]:
                        print(f"  [失败] {item['source']}：{item['error']}")
                    else:
                        cached_tag = "（缓存）" if item["cached"] else ""
                        print(
                            f"  [成功] {item['source']} -> {item['out_path']}"
                            f"{cached_tag}"
                        )
            return 0 if summary["failed"] == 0 else 1

        result = transcribe(sources[0], **transcribe_kwargs)
    except _common.BrainError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # 兜底：给用户一句人话，不甩原始堆栈
        print(f"错误：转写失败（{exc}）", file=sys.stderr)
        return 1

    if args.out:
        try:
            _common.write_json(args.out, result)
        except OSError as exc:
            print(f"错误：写入结果文件失败（{exc}）", file=sys.stderr)
            return 1
    elif args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.plain:
        print("\n".join(seg["text"] for seg in result["segments"] if seg["text"]))
    else:
        for seg in result["segments"]:
            stamp = f"[{_format_time(seg['start'])} --> {_format_time(seg['end'])}]"
            print(f"{stamp} {seg['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
