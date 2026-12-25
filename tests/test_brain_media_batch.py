#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V0.2-P2 media.py probe-dir / overview 离线单元测试。

覆盖：
1. `_contain_frame`：1009 横屏帧与竖屏 9:16 帧等比缩放不变形，并在总览槽位中居中；
2. `overview` 标签：长中文文件名截断为省略号，同时保留编号与时长；
3. 单条 `probe` / `extract_frame_png` 失败时绘制占位卡、记入 errors，不中断整批；
4. 空目录返回 count=0 / page_count=0 / pages=[]，且不生成空图；
5. 非法 per_page=0 或非法 format=gif 抛 MediaError；
6. CLI：probe-dir/overview --help 中文说明与退出码 0，probe/sheet/strip 兼容解析，
   probe-dir --output-index 与 overview --out 在临时目录跑通且 UTF-8 无 BOM。

完全离线：不调用真实 ffmpeg/ffprobe，不依赖真实视频素材。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.brain import media  # noqa: E402

MEDIA_SCRIPT = REPO_ROOT / "scripts" / "brain" / "media.py"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _png_bytes(width: int, height: int, color=(30, 120, 200)) -> bytes:
    """用内存 Pillow 生成一张 PNG 字节流（模拟 ffmpeg 抽帧输出）。"""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _probe_info(
    duration: float = 10.0,
    width: int = 1920,
    height: int = 1080,
    rotation: int = 0,
    swapped: bool = False,
    has_audio: bool = True,
) -> dict:
    """构造 build_overview / probe_dir 可消费的标准探测结果。"""
    return {
        "path": "",
        "duration": duration,
        "width": width,
        "height": height,
        "coded_width": height if swapped else width,
        "coded_height": width if swapped else height,
        "rotation": rotation,
        "rotation_swapped": swapped,
        "has_video": True,
        "has_audio": has_audio,
        "fps": 30.0,
        "video_codec": "h264",
        "audio_codec": "aac" if has_audio else None,
    }


def _color_bbox(image: Image.Image, color: tuple[int, int, int]):
    """返回图像中指定纯色像素的包围盒 (x0, y0, x1, y1)，不存在返回 None。"""
    pixels = image.load()
    xs: list[int] = []
    ys: list[int] = []
    for y in range(image.height):
        for x in range(image.width):
            if pixels[x, y] == color:
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


class ContainFrameTests(unittest.TestCase):
    """`_contain_frame` 等比缩放与总览槽位居中测试。"""

    def _resample(self):
        return getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    def test_contain_frame_landscape_1009_preserves_aspect_ratio(self):
        frame = Image.new("RGB", (1009, 568), (20, 100, 220))
        tile = media._contain_frame(frame, 160, 90, self._resample())
        width, height = tile.size
        self.assertLessEqual(width, 160)
        self.assertLessEqual(height, 90)
        self.assertTrue(width == 160 or height == 90)
        src_ratio = 1009 / 568
        out_ratio = width / height
        self.assertLess(abs(out_ratio - src_ratio) / src_ratio, 0.01)
        self.assertEqual((width, height), (160, 90))

    def test_contain_frame_portrait_9_16_preserves_aspect_ratio(self):
        frame = Image.new("RGB", (1080, 1920), (200, 60, 90))
        tile = media._contain_frame(frame, 160, 90, self._resample())
        width, height = tile.size
        self.assertEqual(height, 90)
        self.assertLess(width, 160)
        self.assertEqual((width, height), (51, 90))
        src_ratio = 1080 / 1920
        out_ratio = width / height
        self.assertLess(abs(out_ratio - src_ratio) / src_ratio, 0.02)

    def test_overview_pastes_landscape_and_portrait_centered_without_stretch(self):
        cases = (
            ((1009, 568), (20, 100, 220), (160, 90), (10, 78, 169, 167)),
            ((1080, 1920), (200, 60, 90), (51, 90), (64, 78, 114, 167)),
        )
        for frame_size, color, expected_size, expected_bbox in cases:
            with self.subTest(frame_size=frame_size):
                with tempfile.TemporaryDirectory(prefix="brain_media_contain_") as tmp:
                    root = Path(tmp)
                    src_dir = root / "素材目录"
                    src_dir.mkdir()
                    video = src_dir / "片段.mp4"
                    video.write_bytes(b"fake-video")
                    out_dir = root / "输出目录"
                    png = _png_bytes(frame_size[0], frame_size[1], color=color)

                    with mock.patch.object(
                        media, "probe", return_value=_probe_info()
                    ), mock.patch.object(
                        media, "extract_frame_png", return_value=png
                    ):
                        result = media.build_overview(
                            src_dir,
                            out_dir,
                            per_page=16,
                            columns=1,
                            frame_count=1,
                            tile_width=160,
                            image_format="png",
                            ffprobe="ffprobe",
                            ffmpeg="ffmpeg",
                        )

                    self.assertEqual(result["page_count"], 1)
                    page_path = Path(result["pages"][0]["path"])
                    self.assertTrue(page_path.is_file())
                    with Image.open(page_path) as raw_page:
                        raw_page.load()
                        page = raw_page.convert("RGB")

                    bbox = _color_bbox(page, color)
                    self.assertIsNotNone(bbox)
                    x0, y0, x1, y1 = bbox
                    self.assertEqual((x1 - x0 + 1, y1 - y0 + 1), expected_size)
                    self.assertEqual(bbox, expected_bbox)
                    # 槽位水平/垂直居中：左右留白差不超过 1 像素，上下贴齐槽位
                    slot_left, slot_right = 10, 169
                    slot_top, slot_bottom = 78, 167
                    left_gap = x0 - slot_left
                    right_gap = slot_right - x1
                    top_gap = y0 - slot_top
                    bottom_gap = slot_bottom - y1
                    self.assertLessEqual(abs(left_gap - right_gap), 1)
                    self.assertLessEqual(abs(top_gap - bottom_gap), 1)
                    # 画面宽高比与源帧一致，未被拉伸变形
                    src_ratio = frame_size[0] / frame_size[1]
                    shown_ratio = (x1 - x0 + 1) / (y1 - y0 + 1)
                    self.assertLess(abs(shown_ratio - src_ratio) / src_ratio, 0.02)


class OverviewLabelTests(unittest.TestCase):
    """总览标签中文文件名截断测试。"""

    def test_long_chinese_filename_truncates_keeping_index_and_duration(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_label_") as tmp:
            root = Path(tmp)
            src_dir = root / "中文素材目录"
            src_dir.mkdir()
            long_name = (
                "这是一个非常非常长的中文文件名用于验证总览标签截断后仍保留编号与时长_最终版_v12.mp4"
            )
            video = src_dir / long_name
            video.write_bytes(b"fake-video")
            out_dir = root / "总览输出"
            png = _png_bytes(1920, 1080, color=(40, 160, 90))

            drawn_texts: list[str] = []
            trunc_calls: list[tuple[str, float, str]] = []
            original_text = ImageDraw.ImageDraw.text

            def spy_text(self, xy, text, *args, **kwargs):
                drawn_texts.append(str(text))
                return original_text(self, xy, text, *args, **kwargs)

            original_trunc = media._truncate_text_to_width

            def spy_trunc(draw, text, font, max_width):
                result = original_trunc(draw, text, font, max_width)
                trunc_calls.append((text, max_width, result))
                return result

            with mock.patch.object(
                media, "probe", return_value=_probe_info(duration=10.0)
            ), mock.patch.object(
                media, "extract_frame_png", return_value=png
            ), mock.patch.object(
                ImageDraw.ImageDraw, "text", spy_text
            ), mock.patch.object(
                media, "_truncate_text_to_width", spy_trunc
            ):
                result = media.build_overview(
                    src_dir,
                    out_dir,
                    per_page=16,
                    columns=1,
                    frame_count=3,
                    tile_width=160,
                    image_format="png",
                    ffprobe="ffprobe",
                    ffmpeg="ffmpeg",
                )

            self.assertEqual(result["count"], 1)
            self.assertEqual(result["page_count"], 1)
            self.assertEqual(len(trunc_calls), 1)
            text, max_width, truncated = trunc_calls[0]
            self.assertEqual(text, long_name)
            self.assertGreater(max_width, 0)
            self.assertTrue(truncated.endswith("…"))
            self.assertLess(len(truncated), len(long_name))
            self.assertTrue(long_name.startswith(truncated[:-1]))

            # 编号与时长由 prefix 单独绘制，截断只作用于文件名
            prefix_texts = [
                item for item in drawn_texts if "#01" in item and "00:10.0" in item
            ]
            self.assertTrue(prefix_texts, f"未绘制编号与时长：{drawn_texts}")
            self.assertIn(truncated, drawn_texts)
            self.assertNotIn(long_name, drawn_texts)
            self.assertTrue(any("总览" in item for item in drawn_texts))


class OverviewFailureTests(unittest.TestCase):
    """单条探测/抽帧失败时占位卡与整批继续测试。"""

    def test_single_probe_or_extract_failure_draws_placeholder_and_continues(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_fail_") as tmp:
            root = Path(tmp)
            src_dir = root / "中文素材"
            src_dir.mkdir()
            files = [
                src_dir / "01_正常.mp4",
                src_dir / "02_probe失败.mp4",
                src_dir / "03_抽帧失败.mp4",
            ]
            for item in files:
                item.write_bytes(b"fake-video")
            out_dir = root / "总览输出"
            good_color = (20, 200, 80)
            png = _png_bytes(1920, 1080, color=good_color)

            def fake_probe(path, **kwargs):
                if "probe失败" in Path(path).name:
                    raise media.MediaError("模拟 probe 失败")
                return _probe_info(duration=8.0)

            def fake_extract(path, timestamp=0.0, **kwargs):
                if "抽帧失败" in Path(path).name:
                    raise media.MediaError("模拟抽帧失败")
                return png

            with mock.patch.object(
                media, "probe", side_effect=fake_probe
            ), mock.patch.object(
                media, "extract_frame_png", side_effect=fake_extract
            ):
                result = media.build_overview(
                    src_dir,
                    out_dir,
                    per_page=16,
                    columns=1,
                    frame_count=1,
                    tile_width=160,
                    image_format="png",
                    ffprobe="ffprobe",
                    ffmpeg="ffmpeg",
                )

            self.assertEqual(result["count"], 3)
            self.assertEqual(result["page_count"], 1)
            self.assertEqual(len(result["pages"]), 1)
            self.assertEqual(len(result["errors"]), 2)
            error_by_name = {
                Path(item["path"]).name: item["error"] for item in result["errors"]
            }
            self.assertEqual(set(error_by_name), {"02_probe失败.mp4", "03_抽帧失败.mp4"})
            self.assertIn("模拟 probe 失败", error_by_name["02_probe失败.mp4"])
            self.assertIn("模拟抽帧失败", error_by_name["03_抽帧失败.mp4"])

            page_items = result["pages"][0]["items"]
            self.assertEqual([item["name"] for item in page_items], [p.name for p in files])
            self.assertEqual([item["ok"] for item in page_items], [True, False, False])
            self.assertIsNone(page_items[0]["error"])
            self.assertIsNotNone(page_items[1]["error"])
            self.assertIsNotNone(page_items[2]["error"])

            page_path = Path(result["pages"][0]["path"])
            self.assertTrue(page_path.is_file())
            with Image.open(page_path) as raw_page:
                raw_page.load()
                page = raw_page.convert("RGB")

            color_counts = dict(
                (color, count)
                for count, color in page.getcolors(maxcolors=page.width * page.height)
            )
            placeholder_count = color_counts.get(media._OVERVIEW_PLACEHOLDER_BG, 0)
            good_count = color_counts.get(good_color, 0)
            self.assertGreater(placeholder_count, 10000)
            self.assertGreater(good_count, 10000)


class OverviewEdgeCaseTests(unittest.TestCase):
    """空目录与非法参数边界测试。"""

    def test_empty_directory_returns_zero_and_no_empty_image(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_empty_") as tmp:
            root = Path(tmp)
            empty_dir = root / "空素材目录"
            empty_dir.mkdir()
            out_dir = root / "总览输出"

            result = media.build_overview(
                empty_dir,
                out_dir,
                per_page=4,
                ffprobe="ffprobe",
                ffmpeg="ffmpeg",
            )

            self.assertEqual(result["count"], 0)
            self.assertEqual(result["page_count"], 0)
            self.assertEqual(result["pages"], [])
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["per_page"], 4)
            if out_dir.exists():
                self.assertEqual(list(out_dir.iterdir()), [])
            self.assertEqual(list(root.rglob("*.jpg")), [])
            self.assertEqual(list(root.rglob("*.png")), [])

            probe_result = media.probe_dir(empty_dir, ffprobe="ffprobe")
            self.assertEqual(probe_result["count"], 0)
            self.assertEqual(probe_result["error_count"], 0)
            self.assertEqual(probe_result["files"], [])
            self.assertEqual(probe_result["errors"], [])
            self.assertEqual(
                probe_result["next_step_hint"],
                "请先读取 skills/EDITING_RULES.md 及对应预设文件（skills/presets/short_news.md 或 default.md），再进入选片与写计划。",
            )
            self.assertEqual(list(probe_result.keys())[-1], "next_step_hint")
            self.assertIsInstance(probe_result["next_step_hint"], str)

    def test_invalid_per_page_zero_raises_media_error(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_badpp_") as tmp:
            root = Path(tmp)
            empty_dir = root / "空素材目录"
            empty_dir.mkdir()
            out_dir = root / "总览输出"

            with self.assertRaises(media.MediaError) as ctx:
                media.build_overview(
                    empty_dir,
                    out_dir,
                    per_page=0,
                    ffprobe="ffprobe",
                    ffmpeg="ffmpeg",
                )
            self.assertIn("per_page", str(ctx.exception))
            self.assertFalse(out_dir.exists())

            with self.assertRaises(media.MediaError):
                media.build_overview(
                    empty_dir,
                    out_dir,
                    per_page=-1,
                    ffprobe="ffprobe",
                    ffmpeg="ffmpeg",
                )
            self.assertFalse(out_dir.exists())

    def test_invalid_format_gif_raises_media_error(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_badfmt_") as tmp:
            root = Path(tmp)
            empty_dir = root / "空素材目录"
            empty_dir.mkdir()
            out_dir = root / "总览输出"

            with self.assertRaises(media.MediaError) as ctx:
                media.build_overview(
                    empty_dir,
                    out_dir,
                    image_format="gif",
                    ffprobe="ffprobe",
                    ffmpeg="ffmpeg",
                )
            self.assertIn("不支持的图片格式", str(ctx.exception))
            self.assertFalse(out_dir.exists())


class MediaCliTests(unittest.TestCase):
    """media.py CLI 帮助、兼容解析与 UTF-8 无 BOM 输出测试。"""

    def _run_cli(self, args: list[str]):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, str(MEDIA_SCRIPT), *args],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=60,
        )
        return (
            proc,
            proc.stdout.decode("utf-8", errors="replace"),
            proc.stderr.decode("utf-8", errors="replace"),
        )

    def _assert_utf8_no_bom_json(self, path: Path) -> dict:
        self.assertTrue(path.is_file(), f"缺少输出文件：{path}")
        raw = path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{path.name} 不应带 BOM")
        self.assertNotIn(b"\r\n", raw, f"{path.name} 应使用 LF 换行")
        return json.loads(raw.decode("utf-8"))

    def test_probe_dir_and_overview_help_exit_zero_with_chinese_help(self):
        expectations = {
            "probe-dir": (
                "待扫描的素材目录",
                "--output-index",
                "media_index.json",
                "是否递归扫描子目录",
            ),
            "overview": (
                "待生成总览图的素材目录",
                "每张总览图包含的素材条数",
                "--out",
                "每条素材抽取的代表帧数量",
                "总览图格式",
            ),
        }
        for command, tokens in expectations.items():
            with self.subTest(command=command):
                proc, stdout, stderr = self._run_cli([command, "--help"])
                self.assertEqual(proc.returncode, 0, msg=stderr)
                self.assertTrue(CJK_RE.search(stdout), stdout)
                for token in tokens:
                    self.assertIn(token, stdout)

    def test_existing_probe_sheet_strip_subcommands_still_parse(self):
        parser = media._build_parser()

        probe_ns = parser.parse_args(["probe", "素材.mp4", "--out", "结果.json"])
        self.assertEqual(probe_ns.command, "probe")
        self.assertEqual(probe_ns.media, "素材.mp4")
        self.assertEqual(probe_ns.out, "结果.json")

        sheet_ns = parser.parse_args(
            [
                "sheet",
                "素材.mp4",
                "接触表.png",
                "--count",
                "4",
                "--columns",
                "2",
                "--tile-width",
                "200",
                "--title",
                "中文标题",
            ]
        )
        self.assertEqual(
            (
                sheet_ns.command,
                sheet_ns.media,
                sheet_ns.output,
                sheet_ns.count,
                sheet_ns.columns,
                sheet_ns.tile_width,
                sheet_ns.title,
            ),
            ("sheet", "素材.mp4", "接触表.png", 4, 2, 200, "中文标题"),
        )

        strip_ns = parser.parse_args(
            [
                "strip",
                "素材.mp4",
                "帧条.jpg",
                "--count",
                "3",
                "--tile-width",
                "120",
                "--title",
                "帧条标题",
            ]
        )
        self.assertEqual(
            (
                strip_ns.command,
                strip_ns.media,
                strip_ns.output,
                strip_ns.count,
                strip_ns.tile_width,
                strip_ns.title,
            ),
            ("strip", "素材.mp4", "帧条.jpg", 3, 120, "帧条标题"),
        )

        for command in ("probe", "sheet", "strip"):
            with self.subTest(command=command):
                proc, stdout, stderr = self._run_cli([command, "--help"])
                self.assertEqual(proc.returncode, 0, msg=stderr)
                self.assertTrue(stdout.strip())

    def test_cli_probe_dir_and_overview_empty_dir_utf8_no_bom(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_cli_empty_") as tmp:
            root = Path(tmp)
            src_dir = root / "中文素材目录"
            src_dir.mkdir()
            index_path = root / "索引目录" / "media_index.json"
            probe_out = root / "结果目录" / "probe_dir.json"

            proc, stdout, stderr = self._run_cli(
                [
                    "probe-dir",
                    str(src_dir),
                    "--output-index",
                    str(index_path),
                    "--out",
                    str(probe_out),
                ]
            )
            self.assertEqual(proc.returncode, 0, msg=stderr)
            self.assertTrue(CJK_RE.search(stdout), stdout)
            index_data = self._assert_utf8_no_bom_json(index_path)
            probe_data = self._assert_utf8_no_bom_json(probe_out)
            self.assertEqual(index_data["count"], 0)
            self.assertEqual(index_data["files"], [])
            self.assertEqual(probe_data["count"], 0)
            self.assertEqual(probe_data["errors"], [])
            self.assertEqual(probe_data["output_index"], str(index_path.resolve()))
            self.assertEqual(
                probe_data["next_step_hint"],
                "请先读取 skills/EDITING_RULES.md 及对应预设文件（skills/presets/short_news.md 或 default.md），再进入选片与写计划。",
            )

            out_dir = root / "总览输出目录"
            overview_out = root / "结果目录" / "overview.json"
            proc, stdout, stderr = self._run_cli(
                [
                    "overview",
                    str(src_dir),
                    str(out_dir),
                    "--per-page",
                    "4",
                    "--out",
                    str(overview_out),
                ]
            )
            self.assertEqual(proc.returncode, 0, msg=stderr)
            self.assertTrue(CJK_RE.search(stdout), stdout)
            overview_data = self._assert_utf8_no_bom_json(overview_out)
            self.assertEqual(overview_data["count"], 0)
            self.assertEqual(overview_data["page_count"], 0)
            self.assertEqual(overview_data["pages"], [])
            self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))

    def test_cli_probe_dir_and_overview_populated_tmp_utf8_no_bom(self):
        with tempfile.TemporaryDirectory(prefix="brain_media_cli_pop_") as tmp:
            root = Path(tmp)
            src_dir = root / "中文素材目录"
            src_dir.mkdir()
            (src_dir / "片段甲.mp4").write_bytes(b"fake-a")
            (src_dir / "片段乙.mov").write_bytes(b"fake-b")
            index_path = root / "索引目录" / "media_index.json"
            probe_out = root / "结果目录" / "probe_dir.json"

            def fake_probe(path, **kwargs):
                source = Path(path)
                info = _probe_info(
                    duration=12.5 if source.name == "片段甲.mp4" else 20.0,
                    width=1920 if source.name == "片段甲.mp4" else 1080,
                    height=1080 if source.name == "片段甲.mp4" else 1920,
                    rotation=0 if source.name == "片段甲.mp4" else 90,
                    swapped=source.name != "片段甲.mp4",
                )
                info["path"] = str(source)
                return info

            png = _png_bytes(1080, 1920, color=(60, 80, 200))

            with mock.patch.object(
                media, "probe", side_effect=fake_probe
            ), mock.patch.object(
                media, "extract_frame_png", return_value=png
            ), mock.patch.object(
                media._common, "find_ffprobe", return_value="ffprobe"
            ), mock.patch.object(
                media._common, "find_ffmpeg", return_value="ffmpeg"
            ), contextlib.redirect_stdout(io.StringIO()) as buf:
                code = media._main(
                    [
                        "probe-dir",
                        str(src_dir),
                        "--output-index",
                        str(index_path),
                        "--out",
                        str(probe_out),
                    ]
                )

            self.assertEqual(code, 0)
            self.assertTrue(CJK_RE.search(buf.getvalue()))
            index_data = self._assert_utf8_no_bom_json(index_path)
            probe_data = self._assert_utf8_no_bom_json(probe_out)
            self.assertEqual(probe_data["count"], 2)
            self.assertEqual(probe_data["error_count"], 0)
            self.assertEqual(index_data["count"], 2)
            self.assertEqual(len(index_data["files"]), 2)
            self.assertIn("片段甲".encode("utf-8"), index_path.read_bytes())
            entries = {entry["name"]: entry for entry in index_data["files"]}
            self.assertEqual(entries["片段甲.mp4"]["width"], 1920)
            self.assertEqual(entries["片段甲.mp4"]["height"], 1080)
            self.assertEqual(entries["片段乙.mov"]["width"], 1920)
            self.assertEqual(entries["片段乙.mov"]["height"], 1080)
            self.assertEqual(entries["片段乙.mov"]["rotation"], 90)
            self.assertEqual(entries["片段乙.mov"]["display_width"], 1080)
            self.assertEqual(entries["片段乙.mov"]["display_height"], 1920)
            self.assertTrue(entries["片段乙.mov"]["rotation_swapped"])

            out_dir = root / "总览输出目录"
            overview_out = root / "结果目录" / "overview.json"
            with mock.patch.object(
                media, "probe", side_effect=fake_probe
            ), mock.patch.object(
                media, "extract_frame_png", return_value=png
            ), mock.patch.object(
                media._common, "find_ffprobe", return_value="ffprobe"
            ), mock.patch.object(
                media._common, "find_ffmpeg", return_value="ffmpeg"
            ), contextlib.redirect_stdout(io.StringIO()) as buf:
                code = media._main(
                    [
                        "overview",
                        str(src_dir),
                        str(out_dir),
                        "--per-page",
                        "1",
                        "--columns",
                        "1",
                        "--frames",
                        "1",
                        "--tile-width",
                        "160",
                        "--format",
                        "png",
                        "--out",
                        str(overview_out),
                    ]
                )

            self.assertEqual(code, 0)
            self.assertTrue(CJK_RE.search(buf.getvalue()))
            overview_data = self._assert_utf8_no_bom_json(overview_out)
            self.assertEqual(overview_data["count"], 2)
            self.assertEqual(overview_data["page_count"], 2)
            self.assertEqual(len(overview_data["pages"]), 2)
            self.assertEqual(overview_data["errors"], [])
            self.assertIn("片段甲".encode("utf-8"), overview_out.read_bytes())
            for page in overview_data["pages"]:
                self.assertTrue(Path(page["path"]).is_file())
                self.assertTrue(all(item["ok"] for item in page["items"]))


if __name__ == "__main__":
    unittest.main()
