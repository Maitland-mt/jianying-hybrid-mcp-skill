#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 0 积分媒体探测与抽帧拼图模块（P1-2，100% 独立版 ffprobe/ffmpeg）。

核心约束：
- 零第三方剪辑/拆帧封装库依赖，探测走独立版 ffprobe，抽帧走独立版 ffmpeg 内存管道；
- 素材建档强制落地护栏 ①：全量流探测、过滤 attached_pic 封面流、
  rotation=90/270 时交换 coded_width/coded_height 作为显示宽高、解析 fps 与真实 has_audio；
- 接触表（sheet）与帧条（strip）通过 ffmpeg stdout 管道把单帧 PNG 读入内存，
  再用 Pillow 拼图并写入中文时间码；严禁把整条视频复制进 %TEMP%；
- Windows 中文路径通过参数列表直接传递给 ffmpeg/ffprobe，全程 UTF-8。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

try:  # 包内导入
    from . import _common
except ImportError:  # 直接脚本运行
    import _common  # type: ignore

from pathlib import Path as _Path

PathLike = Union[str, Path]

# 拼图默认视觉参数
DEFAULT_BG = (24, 24, 24)
DEFAULT_HEADER_BG = (38, 38, 38)
DEFAULT_LABEL_BG = (16, 16, 16)
DEFAULT_TEXT_COLOR = (242, 242, 242)
DEFAULT_PADDING = 8
DEFAULT_HEADER_HEIGHT = 36
DEFAULT_LABEL_HEIGHT = 26

# 文件名中不参与判断的字符
_ROTATION_KEYS = ("rotate", "rotation")


class MediaError(_common.BrainError):
    """媒体探测或抽帧拼图失败。"""


# ---------------------------------------------------------------- 纯解析函数


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        result = float(text)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _to_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value)) if math.isfinite(value) else None
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        return int(round(float(text)))
    except ValueError:
        return None


def _is_attached_pic(stream: dict[str, Any]) -> bool:
    """判定视频流是否为 mp3/m4a 内嵌封面（attached_pic），需排除出正片。"""
    disposition = stream.get("disposition")
    if isinstance(disposition, dict):
        flag = disposition.get("attached_pic", 0)
        if isinstance(flag, str):
            if flag.strip().lower() in ("1", "true", "yes"):
                return True
        else:
            try:
                if int(flag) == 1:
                    return True
            except (TypeError, ValueError):
                if bool(flag):
                    return True
    tags = stream.get("tags")
    if isinstance(tags, dict):
        txt = str(tags.get("attached_pic", "")).strip().lower()
        if txt in ("1", "true", "yes"):
            return True
    return False


def _extract_rotation(stream: Optional[dict[str, Any]]) -> float:
    """从 side_data_list[].rotation 或 tags.rotate 读取原始旋转角（度）。"""
    if not isinstance(stream, dict):
        return 0.0
    side_data_list = stream.get("side_data_list")
    if isinstance(side_data_list, list):
        for item in side_data_list:
            if isinstance(item, dict) and item.get("rotation") is not None:
                value = _to_float(item.get("rotation"))
                if value is not None:
                    return value
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for key in _ROTATION_KEYS:
            if key in tags and tags.get(key) is not None:
                value = _to_float(tags.get(key))
                if value is not None:
                    return value
    return 0.0


def _normalize_rotation(value: float) -> int:
    """把旋转角归一化到 0..359 整数度（例如 -90 -> 270）。"""
    return int(round(value)) % 360


def parse_frame_rate(value: Any) -> Optional[float]:
    """解析 ffprobe 帧率字段（如 30000/1001 或 25/1）；非法返回 None。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in ("0/0", "N/A"):
        return None
    if "/" in text:
        numerator, _, denominator = text.partition("/")
        num = _to_float(numerator)
        den = _to_float(denominator)
        if num is None or den is None or den == 0:
            return None
        fps = num / den
    else:
        fps = _to_float(text)
        if fps is None:
            return None
    if fps <= 0 or not math.isfinite(fps):
        return None
    return round(fps, 3)


def _stream_summary(stream: dict[str, Any]) -> dict[str, Any]:
    """输出单条流的精简摘要，供全量流探测留档。"""
    summary: dict[str, Any] = {
        "index": _to_int(stream.get("index")),
        "codec_type": stream.get("codec_type"),
        "codec_name": stream.get("codec_name"),
        "codec_long_name": stream.get("codec_long_name"),
        "duration": _to_float(stream.get("duration")),
        "bit_rate": _to_int(stream.get("bit_rate")),
    }
    if stream.get("codec_type") == "video":
        rotation = _extract_rotation(stream)
        rotated = _normalize_rotation(rotation)
        coded_width = _to_int(stream.get("width"))
        coded_height = _to_int(stream.get("height"))
        swap = abs(rotated) % 180 == 90
        summary.update(
            {
                "width": coded_height if swap else coded_width,
                "height": coded_width if swap else coded_height,
                "coded_width": coded_width,
                "coded_height": coded_height,
                "rotation": rotated,
                "fps": parse_frame_rate(stream.get("avg_frame_rate"))
                or parse_frame_rate(stream.get("r_frame_rate")),
                "pix_fmt": stream.get("pix_fmt"),
                "attached_pic": _is_attached_pic(stream),
                "nb_frames": _to_int(stream.get("nb_frames")),
            }
        )
    elif stream.get("codec_type") == "audio":
        summary.update(
            {
                "sample_rate": _to_int(stream.get("sample_rate")),
                "channels": _to_int(stream.get("channels")),
                "channel_layout": stream.get("channel_layout"),
            }
        )
    return summary


def parse_probe_json(payload: dict[str, Any], path: Optional[PathLike] = None) -> dict[str, Any]:
    """把 ffprobe JSON 解析为标准化素材建档字典（护栏 ① 核心）。"""
    if not isinstance(payload, dict):
        raise MediaError("ffprobe 输出不是 JSON 对象")
    streams = payload.get("streams")
    if not isinstance(streams, list):
        streams = []
    fmt = payload.get("format")
    if not isinstance(fmt, dict):
        fmt = {}

    all_video = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"]
    video_streams = [s for s in all_video if not _is_attached_pic(s)]
    audio_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
    primary_video = video_streams[0] if video_streams else None
    primary_audio = audio_streams[0] if audio_streams else None

    coded_width = _to_int(primary_video.get("width")) if primary_video else None
    coded_height = _to_int(primary_video.get("height")) if primary_video else None
    rotation = _normalize_rotation(_extract_rotation(primary_video)) if primary_video else 0
    swapped = bool(primary_video) and abs(rotation) % 180 == 90
    if swapped:
        width, height = coded_height, coded_width
    else:
        width, height = coded_width, coded_height

    fps: Optional[float] = None
    if primary_video:
        fps = parse_frame_rate(primary_video.get("avg_frame_rate"))
        if fps is None:
            fps = parse_frame_rate(primary_video.get("r_frame_rate"))

    duration = _to_float(fmt.get("duration"))
    if duration is None and primary_video:
        duration = _to_float(primary_video.get("duration"))
    if duration is None and primary_audio:
        duration = _to_float(primary_audio.get("duration"))

    size_bytes = _to_int(fmt.get("size"))
    if size_bytes is None and path is not None:
        try:
            candidate = _Path(path)
            if candidate.is_file():
                size_bytes = candidate.stat().st_size
        except OSError:
            size_bytes = None

    return {
        "path": str(path) if path is not None else "",
        "format_name": fmt.get("format_name"),
        "format_long_name": fmt.get("format_long_name"),
        "duration": duration,
        "size_bytes": size_bytes,
        "bit_rate": _to_int(fmt.get("bit_rate")),
        "nb_streams": len(streams),
        "has_video": primary_video is not None,
        "has_audio": bool(audio_streams),
        "attached_pic_count": len(all_video) - len(video_streams),
        "coded_width": coded_width,
        "coded_height": coded_height,
        "width": width,
        "height": height,
        "rotation": rotation,
        "rotation_swapped": swapped,
        "fps": fps,
        "video_codec": primary_video.get("codec_name") if primary_video else None,
        "pix_fmt": primary_video.get("pix_fmt") if primary_video else None,
        "video_stream_index": _to_int(primary_video.get("index")) if primary_video else None,
        "audio_codec": primary_audio.get("codec_name") if primary_audio else None,
        "sample_rate": _to_int(primary_audio.get("sample_rate")) if primary_audio else None,
        "channels": _to_int(primary_audio.get("channels")) if primary_audio else None,
        "channel_layout": primary_audio.get("channel_layout") if primary_audio else None,
        "audio_stream_index": _to_int(primary_audio.get("index")) if primary_audio else None,
        "video_streams": [_stream_summary(s) for s in video_streams],
        "audio_streams": [_stream_summary(s) for s in audio_streams],
        "attached_pic_streams": [_stream_summary(s) for s in all_video if _is_attached_pic(s)],
    }


# ---------------------------------------------------------------- 探测


def probe(
    media_path: PathLike,
    *,
    ffprobe: Optional[str] = None,
    timeout: Optional[float] = 60.0,
    path_env: Optional[str] = None,
) -> dict[str, Any]:
    """调用独立版 ffprobe 对素材建档，返回标准化字典。"""
    source = Path(media_path)
    if not source.is_file():
        raise MediaError(f"找不到媒体文件：{source}")
    executable = ffprobe or _common.find_ffprobe(path_env=path_env)
    command = [
        executable,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(source),
    ]
    try:
        result = _common.run_command(command, timeout=timeout)
    except (OSError, _common.BrainError) as exc:
        raise MediaError(f"调用 ffprobe 失败：{exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or "").strip()[:500]
        raise MediaError(f"ffprobe 探测失败（退出码 {result.returncode}）：{detail}")
    try:
        payload = json.loads(result.stdout or "")
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe 输出无法解析为 JSON：{exc}") from exc
    return parse_probe_json(payload, path=source)


# ---------------------------------------------------------------- 抽帧（内存管道）


def extract_frame_png(
    media_path: PathLike,
    timestamp: float = 0.0,
    *,
    ffmpeg: Optional[str] = None,
    timeout: Optional[float] = 90.0,
    path_env: Optional[str] = None,
) -> bytes:
    """用独立版 ffmpeg 从素材指定时间点抽单帧 PNG 到内存（不落盘、不拷整片）。"""
    source = Path(media_path)
    if not source.is_file():
        raise MediaError(f"找不到媒体文件：{source}")
    executable = ffmpeg or _common.find_ffmpeg(path_env=path_env)
    seek_time = max(0.0, float(timestamp))
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{seek_time:.3f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    try:
        result = _common.run_binary(command, timeout=timeout)
    except (OSError, _common.BrainError) as exc:
        raise MediaError(f"调用 ffmpeg 抽帧失败：{exc}") from exc
    if result.returncode != 0 or not result.stdout:
        detail = _common.decode_utf8(result.stderr).strip()[:500]
        raise MediaError(
            f"ffmpeg 抽帧失败（时间点 {seek_time:.3f}s，退出码 {result.returncode}）：{detail}"
        )
    return bytes(result.stdout)


# ---------------------------------------------------------------- Pillow 拼图基础


def _import_pil():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:  # pragma: no cover - 环境缺 Pillow 时给出中文提示
        raise MediaError("缺少 Pillow，请先安装 Pillow 后再生成接触表/帧条") from exc
    return Image, ImageDraw, ImageFont


def find_cjk_font() -> Optional[str]:
    """查找可渲染中文的系统字体文件；找不到返回 None（退回默认字体）。"""
    candidates: list[Path] = []
    windir = os.environ.get("WINDIR") or r"C:\Windows"
    fonts_dir = Path(windir) / "Fonts"
    for name in (
        "msyh.ttc",
        "msyhbd.ttc",
        "msyh.ttf",
        "simhei.ttf",
        "simsun.ttc",
        "Deng.ttf",
        "NotoSansCJKsc-Regular.otf",
    ):
        candidates.append(fonts_dir / name)
    candidates.extend(
        [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Medium.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    )
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def _load_font(ImageFont, size: int, font_path: Optional[str] = None):
    candidate = font_path or find_cjk_font()
    if candidate:
        try:
            return ImageFont.truetype(str(candidate), size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 旧版 Pillow 不支持 size 参数
        return ImageFont.load_default()


def format_timecode(seconds: float) -> str:
    """把秒数格式化为 HH:MM:SS.mmm。"""
    total_ms = int(round(max(0.0, float(seconds)) * 1000.0))
    hours, remain = divmod(total_ms, 3_600_000)
    minutes, remain = divmod(remain, 60_000)
    secs, millis = divmod(remain, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def sample_timestamps(duration: Optional[float], count: int) -> list[float]:
    """在时长内均匀取 count 个不贴边的抽帧时间点（单位秒）。"""
    if count <= 0:
        raise ValueError("count 必须为正整数")
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return [0.0]
    return [round(duration * (index + 0.5) / count, 3) for index in range(count)]


def _normalize_timestamps(
    media_path: PathLike,
    info: dict[str, Any],
    timestamps: Optional[Sequence[float]],
    count: int,
) -> list[float]:
    if timestamps is None:
        return sample_timestamps(info.get("duration"), count)
    result: list[float] = []
    for item in timestamps:
        value = _to_float(item)
        if value is None:
            raise MediaError(f"非法时间点：{item!r}")
        duration = _to_float(info.get("duration"))
        if duration is not None and duration > 0:
            value = min(max(0.0, value), max(0.0, duration - 0.001))
        else:
            value = max(0.0, value)
        result.append(round(value, 3))
    if not result:
        raise MediaError("timestamps 不能为空")
    return result


def _image_format(output_path: Path) -> str:
    suffix = output_path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "JPEG"
    if suffix == ".webp":
        return "WEBP"
    if suffix in (".bmp",):
        return "BMP"
    return "PNG"


def _build_grid(
    media_path: PathLike,
    output_path: PathLike,
    *,
    count: int,
    columns: int,
    tile_width: int,
    timestamps: Optional[Sequence[float]],
    title: Optional[str],
    font_path: Optional[str],
    ffmpeg: Optional[str],
    probe_info: Optional[dict[str, Any]],
    path_env: Optional[str],
    timeout: Optional[float],
) -> str:
    if count <= 0:
        raise MediaError("count 必须为正整数")
    if columns <= 0:
        raise MediaError("columns 必须为正整数")
    if tile_width <= 0:
        raise MediaError("tile_width 必须为正整数")
    source = Path(media_path)
    if not source.is_file():
        raise MediaError(f"找不到媒体文件：{source}")
    info = probe_info if probe_info is not None else probe(source, path_env=path_env)
    times = _normalize_timestamps(source, info, timestamps, count)

    png_frames: list[bytes] = []
    for timestamp in times:
        png_frames.append(
            extract_frame_png(
                source,
                timestamp,
                ffmpeg=ffmpeg,
                timeout=timeout,
                path_env=path_env,
            )
        )

    Image, ImageDraw, ImageFont = _import_pil()
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    tiles = []
    for png_bytes in png_frames:
        with Image.open(io.BytesIO(png_bytes)) as raw_frame:
            raw_frame.load()
            frame = raw_frame.convert("RGB")
        src_w, src_h = frame.size
        if src_w <= 0 or src_h <= 0:
            raise MediaError("抽出的帧尺寸异常")
        new_w = int(tile_width)
        new_h = max(1, int(round(src_h * (new_w / float(src_w)))))
        tiles.append(frame.resize((new_w, new_h), resample))

    tile_heights = [tile.size[1] for tile in tiles]
    max_tile_h = max(tile_heights)
    effective_cols = min(columns, len(tiles))
    rows = int(math.ceil(len(tiles) / float(effective_cols)))
    label_height = DEFAULT_LABEL_HEIGHT
    padding = DEFAULT_PADDING
    header_text = (title if title is not None else f"{source.name} · 接触表").strip()
    header_height = DEFAULT_HEADER_HEIGHT if header_text else 0

    cell_w = int(tile_width)
    cell_h = max_tile_h + label_height
    grid_w = effective_cols * cell_w + (effective_cols + 1) * padding
    grid_h = header_height + rows * cell_h + (rows + 1) * padding
    canvas = Image.new("RGB", (grid_w, grid_h), DEFAULT_BG)
    draw = ImageDraw.Draw(canvas)

    if header_text:
        header_font = _load_font(ImageFont, 18, font_path)
        draw.rectangle([0, 0, grid_w, header_height], fill=DEFAULT_HEADER_BG)
        try:
            bbox = draw.textbbox((0, 0), header_text, font=header_font)
            text_h = bbox[3] - bbox[1]
        except Exception:
            text_h = 18
        draw.text(
            (padding, max(2, (header_height - text_h) // 2 - 2)),
            header_text,
            font=header_font,
            fill=DEFAULT_TEXT_COLOR,
        )

    label_font_size = max(11, min(16, int(tile_width // 22)))
    label_font = _load_font(ImageFont, label_font_size, font_path)
    for index, tile in enumerate(tiles):
        row = index // effective_cols
        col = index % effective_cols
        cell_x = padding + col * (cell_w + padding)
        cell_y = header_height + padding + row * (cell_h + padding)
        tile_w, tile_h = tile.size
        offset_x = cell_x + max(0, (cell_w - tile_w) // 2)
        offset_y = cell_y + max(0, (max_tile_h - tile_h) // 2)
        canvas.paste(tile, (offset_x, offset_y))
        label_y = cell_y + max_tile_h
        draw.rectangle(
            [cell_x, label_y, cell_x + cell_w - 1, label_y + label_height - 1],
            fill=DEFAULT_LABEL_BG,
        )
        label_text = f"第{index + 1}帧 {format_timecode(times[index])}"
        try:
            lbox = draw.textbbox((0, 0), label_text, font=label_font)
            lh = lbox[3] - lbox[1]
        except Exception:
            lh = label_font_size
        draw.text(
            (cell_x + 4, label_y + max(1, (label_height - lh) // 2 - 1)),
            label_text,
            font=label_font,
            fill=DEFAULT_TEXT_COLOR,
        )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image_format = _image_format(target)
    save_kwargs: dict[str, Any] = {}
    if image_format == "JPEG":
        save_kwargs["quality"] = 92
    try:
        canvas.save(str(target), format=image_format, **save_kwargs)
    except Exception as exc:
        raise MediaError(f"保存拼图失败：{target}：{exc}") from exc
    return str(target)


def build_sheet(
    media_path: PathLike,
    output_path: PathLike,
    *,
    count: int = 9,
    columns: int = 3,
    tile_width: int = 320,
    timestamps: Optional[Sequence[float]] = None,
    title: Optional[str] = None,
    font_path: Optional[str] = None,
    ffmpeg: Optional[str] = None,
    probe_info: Optional[dict[str, Any]] = None,
    path_env: Optional[str] = None,
    timeout: Optional[float] = 90.0,
) -> str:
    """生成网格接触表（sheet）：等间隔抽帧 + 中文标题与时间码。返回输出路径。"""
    return _build_grid(
        media_path,
        output_path,
        count=count,
        columns=columns,
        tile_width=tile_width,
        timestamps=timestamps,
        title=title,
        font_path=font_path,
        ffmpeg=ffmpeg,
        probe_info=probe_info,
        path_env=path_env,
        timeout=timeout,
    )


def build_strip(
    media_path: PathLike,
    output_path: PathLike,
    *,
    count: int = 6,
    tile_width: int = 240,
    timestamps: Optional[Sequence[float]] = None,
    title: Optional[str] = None,
    font_path: Optional[str] = None,
    ffmpeg: Optional[str] = None,
    probe_info: Optional[dict[str, Any]] = None,
    path_env: Optional[str] = None,
    timeout: Optional[float] = 90.0,
) -> str:
    """生成单行横向帧条（strip）：抽帧 + 中文时间码。返回输出路径。"""
    total = len(timestamps) if timestamps is not None else count
    if total <= 0:
        raise MediaError("count 必须为正整数")
    resolved_title = f"{Path(media_path).name} · 帧条" if title is None else title
    return _build_grid(
        media_path,
        output_path,
        count=count,
        columns=total,
        tile_width=tile_width,
        timestamps=timestamps,
        title=resolved_title,
        font_path=font_path,
        ffmpeg=ffmpeg,
        probe_info=probe_info,
        path_env=path_env,
        timeout=timeout,
    )


# 兼容常用简短别名
sheet = build_sheet
strip = build_strip


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="本地 0 积分媒体探测 / 接触表 / 帧条工具")
    sub = parser.add_subparsers(dest="command", required=True)

    probe_parser = sub.add_parser("probe", help="探测单个素材并输出 JSON")
    probe_parser.add_argument("media", help="素材路径")
    probe_parser.add_argument("--out", help="可选：JSON 输出文件（UTF-8 无 BOM）")

    sheet_parser = sub.add_parser("sheet", help="生成网格接触表 PNG/JPG")
    sheet_parser.add_argument("media", help="素材路径")
    sheet_parser.add_argument("output", help="输出图片路径")
    sheet_parser.add_argument("--count", type=int, default=9)
    sheet_parser.add_argument("--columns", type=int, default=3)
    sheet_parser.add_argument("--tile-width", type=int, default=320)
    sheet_parser.add_argument("--title", default=None)

    strip_parser = sub.add_parser("strip", help="生成单行帧条 PNG/JPG")
    strip_parser.add_argument("media", help="素材路径")
    strip_parser.add_argument("output", help="输出图片路径")
    strip_parser.add_argument("--count", type=int, default=6)
    strip_parser.add_argument("--tile-width", type=int, default=240)
    strip_parser.add_argument("--title", default=None)
    return parser


def _main(argv: Optional[Sequence[str]] = None) -> int:
    _common.ensure_utf8_stdio()
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "probe":
            result = probe(args.media)
            if args.out:
                _common.write_json(args.out, result)
                print(f"已写入：{args.out}")
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "sheet":
            output = build_sheet(
                args.media,
                args.output,
                count=args.count,
                columns=args.columns,
                tile_width=args.tile_width,
                title=args.title,
            )
            print(f"接触表已生成：{output}")
            return 0
        if args.command == "strip":
            output = build_strip(
                args.media,
                args.output,
                count=args.count,
                tile_width=args.tile_width,
                title=args.title,
            )
            print(f"帧条已生成：{output}")
            return 0
    except (_common.BrainError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
