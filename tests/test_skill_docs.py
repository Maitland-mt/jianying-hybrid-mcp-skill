# -*- coding: utf-8 -*-
"""根入口 SKILL.md 与 skills/ 配套规范及零残留回归测试（0 积分）。"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from scripts.mcp_adapter import policy

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"
SKILL_MD = REPO_ROOT / "SKILL.md"
EDITING_RULES_MD = SKILLS_DIR / "EDITING_RULES.md"
ENV_SETUP_MD = SKILLS_DIR / "ENV_SETUP.md"
PRESETS_DIR = SKILLS_DIR / "presets"
SHORT_NEWS_PRESET_MD = PRESETS_DIR / "short_news.md"
SCENIC_PRESET_MD = PRESETS_DIR / "scenic.md"
DEFAULT_PRESET_MD = PRESETS_DIR / "default.md"

# 严禁出现在新版 SKILL.md / EDITING_RULES.md 中的豆包专属概念与旧版双文件夹 handoff 残留
FORBIDDEN_TERMS = (
    "豆包",
    "doubao",
    "skillVersion",
    "jianying-create",
    "app-only",
    "set_editor_window_layout",
    "claim_invite_reward",
    "get_deeplink",
    "video_card_action",
    "interaction_card_action",
    "video_card_player",
    "resume_open_and_submit_task",
    "handoff",
    "vebun",
    "lyra-cli",
    "lyra",
    "pyJianYingDraft",
    "videoeditor.dll",
    "双文件夹",
    "ACTIVE.md",
    "RESULTS.md",
    "COORDINATION.md",
)


class TestSkillDocs(unittest.TestCase):
    def test_skill_docs_exist_and_utf8_no_bom_lf(self) -> None:
        self.assertFalse((SKILLS_DIR / "SKILL.md").exists(), "仓库内不应保留旧路径 skills/SKILL.md")
        for path in (SKILL_MD, EDITING_RULES_MD, ENV_SETUP_MD, SHORT_NEWS_PRESET_MD, SCENIC_PRESET_MD, DEFAULT_PRESET_MD):
            self.assertTrue(path.is_file(), f"缺少文档：{path}")
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"不允许 UTF-8 BOM：{path.name}")
            self.assertNotIn(b"\r\n", raw, f"必须统一 LF 换行符：{path.name}")
            text = raw.decode("utf-8")
            self.assertGreater(len(text.strip()), 200)

    def test_zero_doubao_and_legacy_handoff_remnants(self) -> None:
        for path in (SKILL_MD, EDITING_RULES_MD, SHORT_NEWS_PRESET_MD, SCENIC_PRESET_MD, DEFAULT_PRESET_MD):
            text = path.read_text(encoding="utf-8")
            lowered = text.lower().replace("handoff_map.json", "").replace("--handoff-map", "")
            for term in FORBIDDEN_TERMS:
                self.assertNotIn(
                    term.lower(),
                    lowered,
                    f"{path.name} 中检测到禁止残留词：{term!r}",
                )

    def test_required_sections_and_delivery_reminders(self) -> None:
        text = SKILL_MD.read_text(encoding="utf-8")
        required_phrases = (
            "scripts/env_check.py",
            "tests/smoke_test.py",
            "scripts/brain/media.py",
            "scripts/brain/motion.py",
            "scripts/brain/loudness.py",
            "scripts/brain/select.py",
            "scripts/brain/asr.py",
            "scripts/brain/frame.py",
            "scripts/plain_draft/cli.py",
            "scripts/mcp_adapter/cli.py",
            "scripts/mcp_adapter/",
            "skills/ENV_SETUP.md",
            "skills/EDITING_RULES.md",
            "`SKILL.md` 所在目录（安装根目录）",
            "12.1.0.15067",
            "@capcut/jianying-mcp@0.8.118",
            "路线 1",
            "路线 3",
            "模型主剪",
            "手动补加段间转场",
            "手动添加 BGM / 配乐",
            "绝不轻信任何 AI 视觉自检结果",
            "rotation=90/270",
            '"volume_db"',
            '"auto_landscape_fill"',
        )
        for phrase in required_phrases:
            self.assertIn(phrase, text, f"SKILL.md 缺少关键条款/引用：{phrase!r}")
        for wrong_field in ('"gain_db"', '"auto_fill_landscape"'):
            self.assertNotIn(wrong_field, text, f"SKILL.md 示例含拼错字段：{wrong_field}")
        self.assertNotIn("上一级目录", text, "根入口 SKILL.md 不应残留旧 cwd 表述「上一级目录」")
        self.assertNotIn("skills/SKILL.md", text, "根入口 SKILL.md 不应残留旧路径 skills/SKILL.md")
        for child_doc in (EDITING_RULES_MD, ENV_SETUP_MD):
            child_text = child_doc.read_text(encoding="utf-8")
            self.assertIn("../SKILL.md", child_text, f"{child_doc.name} 应指向 ../SKILL.md")
            self.assertNotIn("(SKILL.md)", child_text, f"{child_doc.name} 不应残留旧相对链接 (SKILL.md)")

    def test_v0_2_s1_three_layer_structure_cards_and_zero_drift(self) -> None:
        skill_lines = SKILL_MD.read_text(encoding="utf-8").splitlines()
        rules_lines = EDITING_RULES_MD.read_text(encoding="utf-8").splitlines()
        short_news_lines = SHORT_NEWS_PRESET_MD.read_text(encoding="utf-8").splitlines()
        scenic_lines = SCENIC_PRESET_MD.read_text(encoding="utf-8").splitlines()
        default_lines = DEFAULT_PRESET_MD.read_text(encoding="utf-8").splitlines()

        self.assertLessEqual(len(skill_lines), 200, "SKILL.md 应保持 ≤200 行")
        self.assertLessEqual(len(rules_lines), 65, "EDITING_RULES.md 应控在 ≤65 行")
        self.assertTrue(35 <= len(short_news_lines) <= 50, "short_news.md 应在 35–50 行")
        self.assertTrue(35 <= len(scenic_lines) <= 50, "scenic.md 应在 35–50 行")
        self.assertTrue(30 <= len(default_lines) <= 50, "default.md 应在 30–50 行")

        skill_text = "\n".join(skill_lines)
        for phrase in (
            "强停顿红线",
            "前台极简化",
            "【开工卡】",
            "【综合确认卡：一次确认口播与画面】",
            "黄色上衣阿姨（村民）",
            "STOP_IF_UNCONFIRMED",
            "export_range",
            "visible",
            "skills/presets/short_news.md",
            "skills/presets/scenic.md",
            "skills/presets/default.md",
            "活动快剪",
            "长访谈",
            "Vlog",
            "探店打卡",
            "clip_manifest.json",
            "-0.78",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少 V0.2-S1 关键内容：{phrase!r}")

        self.assertEqual(len(policy.DIRECTOR_IRONCLAD_CLAUSES), 3)

        # 7 处历史文档/代码漂移必须清零
        forbidden_drifts = (
            "-0.62",
            "顶部 10% 以外",
            "8s 上限",
            "姓名条",
            '"volume": 0.0',
            "3.16",
            "只引用原片绝对路径",
            "60fps",
        )
        for doc in (SKILL_MD, EDITING_RULES_MD, SHORT_NEWS_PRESET_MD, SCENIC_PRESET_MD, DEFAULT_PRESET_MD):
            doc_text = doc.read_text(encoding="utf-8")
            for drift in forbidden_drifts:
                self.assertNotIn(drift, doc_text, f"{doc.name} 残留漂移表述：{drift!r}")

    def test_v1_0_1_doc_contracts_and_real_mcp_symbols(self) -> None:
        from scripts import mcp_adapter

        skill_text = SKILL_MD.read_text(encoding="utf-8")
        rules_text = EDITING_RULES_MD.read_text(encoding="utf-8")
        env_text = ENV_SETUP_MD.read_text(encoding="utf-8")

        # EDITING_RULES.md 字段契约
        for phrase in (
            "recommended_gain_db",
            "safe_gain_db",
            "clipping_warning",
            "volume_db",
            "auto_landscape_fill",
        ):
            self.assertIn(phrase, rules_text, f"EDITING_RULES.md 缺少字段说明：{phrase!r}")
        for old_field in ("`gain_db`", "auto_fill_landscape"):
            self.assertNotIn(old_field, rules_text, f"EDITING_RULES.md 残留旧字段：{old_field!r}")

        # ENV_SETUP.md 依赖与模型预热契约
        for phrase in (
            "python -m pip install -r requirements.txt",
            "asr.py --warmup",
            "models/yunet.onnx",
            "--model",
            "faster-whisper",
        ):
            self.assertIn(phrase, env_text, f"ENV_SETUP.md 缺少关键说明：{phrase!r}")

        # SKILL.md v1.0.1 六项契约
        for phrase in (
            "必须整仓拷贝",
            "--draft-root",
            "禁止 Agent 自行加 `--no-verify`",
            "严禁在宿主 Agent 自己的 MCP 配置里直接注册 `@capcut/jianying-mcp`",
            "代码逻辑自检（模拟数据）",
            "media_index.json",
            "safe_gain_db",
            "clipping_warning",
            "draft_meta_info.json` 无此字段",
            "ConfirmationDecision",
            "JianyingMcpClient",
            "StdioMcpTransport",
            "run_clip_stabilization",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少 v1.0.1 关键条款：{phrase!r}")

        # 确认 SKILL.md 引擎 2 示例引用的符号均真实存在于 scripts.mcp_adapter
        for sym in (
            "ConfirmationDecision",
            "JianyingMcpClient",
            "StdioMcpTransport",
            "run_clip_stabilization",
        ):
            self.assertTrue(
                hasattr(mcp_adapter, sym),
                f"SKILL.md 引擎 2 示例引用了不存在的符号：{sym}",
            )

    def test_v0_3_2_docs_and_version_contracts(self) -> None:
        import json

        from scripts import brain, build_bundle, mcp_adapter

        skill_text = SKILL_MD.read_text(encoding="utf-8")
        skill_lines = skill_text.splitlines()
        self.assertLessEqual(len(skill_lines), 200, "SKILL.md 应保持 ≤200 行")
        for phrase in (
            "0.3.2",
            "cli.py snap",
            "--fill-backup",
            "handoff_map.json",
            "edit",
            "append-broll",
            "严禁将 `cli.py validate` 与 `cli.py build` 串成同一条复合命令",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少 v0.3.2 关键内容：{phrase!r}")
        for line in skill_lines:
            if "cli.py validate" in line and "cli.py build" in line:
                self.assertNotIn("&&", line, "SKILL.md 不应将 validate 与 build 串成复合命令")
                self.assertNotIn(";", line, "SKILL.md 不应将 validate 与 build 串成复合命令")

        env_text = ENV_SETUP_MD.read_text(encoding="utf-8")
        marker = "## 装完强制停步与换新窗口提醒"
        self.assertIn(marker, env_text, "ENV_SETUP.md 缺少装完强制停步小节")
        tail = env_text[env_text.find(marker):]
        for phrase in ("立即结束本轮回复", "停止一切工具调用", "新建一个空白对话窗口"):
            self.assertIn(phrase, tail, f"ENV_SETUP.md 末尾停步提醒缺少：{phrase!r}")

        pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
        lock = json.loads((REPO_ROOT / "package-lock.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["version"], "0.3.2")
        self.assertEqual(lock["version"], "0.3.2")
        self.assertEqual(lock["packages"][""]["version"], "0.3.2")
        self.assertEqual(pkg["dependencies"]["@capcut/jianying-mcp"], "0.8.118")
        self.assertEqual(lock["packages"][""]["dependencies"]["@capcut/jianying-mcp"], "0.8.118")
        locked = lock["packages"]["node_modules/@capcut/jianying-mcp"]
        self.assertEqual(locked["version"], "0.8.118")
        self.assertEqual(
            locked["resolved"],
            "https://registry.npmjs.org/@capcut/jianying-mcp/-/jianying-mcp-0.8.118.tgz",
        )
        self.assertEqual(
            locked["integrity"],
            "sha512-yn3fMB02avTXBMZdyNRVufIVzzy1O8fOwlAcXethlOu1F3vUODQ+vlgrP9jMGZJh+HlWUbsdmrNZJry7TlTfQg==",
        )

        frontmatter = skill_text.split("---", 2)[1]
        self.assertIn("version: 0.3.2", frontmatter)
        self.assertIn('version: "0.3.2"', frontmatter)
        self.assertEqual(build_bundle.PROJECT_VERSION, "0.3.2")
        self.assertEqual(brain.__version__, "0.3.2")
        for sym in (
            "STABILIZE_DISABLED_MESSAGE",
            "ALLOWED_IN_PLACE_EDIT_OPS",
            "TITLE_TOP_MIN_PCT",
            "TITLE_TOP_MAX_PCT",
            "DEFAULT_TITLE_TOP_PCT",
            "load_handoff_map",
            "resolve_handoff_segment",
            "compile_in_place_edit_prompt",
            "run_in_place_edit",
            "compile_broll_route_1_prompt",
        ):
            self.assertTrue(hasattr(mcp_adapter, sym), f"mcp_adapter 缺少 v0.3.1 导出符号：{sym}")

        for doc_name in ("README.md", "CHANGELOG.md"):
            doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
            self.assertIn("0.3.2", doc_text, f"{doc_name} 缺少 0.3.2 版本说明")
            for private_ref in (
                "TASKS.md",
                "AGENTS.md",
                "ARCHITECTURE.md",
                "v0_3_1_p0_stabilize_audit.md",
                "docs/",
            ):
                self.assertNotIn(private_ref, doc_text, f"{doc_name} 不应出现私有开发文件引用：{private_ref!r}")

        changelog_text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn("## [0.3.2]", changelog_text, "CHANGELOG.md 缺少置顶 [0.3.2] 小节")
        section = changelog_text.split("## [0.3.2]", 1)[1].split("\n## [", 1)[0]
        layer1 = section.split("### 主要变更与解决的问题", 1)[1].split("### 技术实现变化", 1)[0]
        for forbidden in (
            "--workers",
            "--out-dir",
            "--fill-backup",
            "motion.py",
            "handoff_map.json",
            "edit_plan.json",
            "漏斗",
            "建账",
            "灌装",
            "刀口",
        ):
            self.assertNotIn(
                forbidden,
                layer1,
                f"CHANGELOG.md [0.3.2] 第一层不应出现技术参数/内部文件名/内部黑话：{forbidden!r}",
            )

    def test_director_ironclad_clauses_match_policy_verbatim(self) -> None:
        text = SKILL_MD.read_text(encoding="utf-8")
        for clause in policy.DIRECTOR_IRONCLAD_CLAUSES:
            self.assertIn(
                clause["clause_text"],
                text,
                f"SKILL.md 缺少与 policy.py 一致的强制条款：{clause['key']}",
            )

    def test_b3_progressive_routing_anchors_and_mcp_rule(self) -> None:
        from scripts.env_check import FIX_GUIDES

        skill_text = SKILL_MD.read_text(encoding="utf-8")
        rules_text = EDITING_RULES_MD.read_text(encoding="utf-8")
        env_text = ENV_SETUP_MD.read_text(encoding="utf-8")

        # a) FIX_GUIDES 引用的每个锚点必须在 ENV_SETUP.md 中真实存在
        prefix = "skills/ENV_SETUP.md#"
        anchors = set()
        for guide in FIX_GUIDES.values():
            self.assertTrue(guide.startswith(prefix), f"FIX_GUIDES 路径格式不符：{guide!r}")
            anchors.add(guide[len(prefix):])
        self.assertTrue(anchors, "FIX_GUIDES 不应为空")
        for anchor in sorted(anchors):
            self.assertTrue(
                f'id="{anchor}"' in env_text or f"id='{anchor}'" in env_text,
                f"ENV_SETUP.md 缺少 FIX_GUIDES 引用的锚点：{anchor!r}",
            )

        # b) npm ci 后 80 字符内紧跟 MCP 注册提醒，且无旧锚点/旧文档残留
        reminder = "（仅给内部脚本调用，切勿顺手注册进宿主 MCP）"
        npm_idx = env_text.find("npm ci")
        self.assertNotEqual(npm_idx, -1, "ENV_SETUP.md 缺少 npm ci 说明")
        rem_idx = env_text.find(reminder, npm_idx)
        self.assertNotEqual(rem_idx, -1, "ENV_SETUP.md 缺少 npm ci 后的 MCP 注册提醒")
        self.assertLessEqual(rem_idx - npm_idx, 80, "MCP 注册提醒应紧跟 npm ci（80 字符内）")
        self.assertNotIn("p0_7", env_text, "ENV_SETUP.md 不应残留旧锚点 p0_7")
        self.assertNotIn("README_TEST.md", env_text, "ENV_SETUP.md 不应残留 README_TEST.md")

        # c) SKILL.md 渐进式路由核心句与顶部/引擎 2 两处 MCP 红线
        for phrase in (
            "开工前先执行",
            "python scripts/env_check.py --json",
            "直接跳过 `skills/ENV_SETUP.md`",
            "按 `fix_guide` 读取",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少渐进式路由核心句：{phrase!r}")

        mcp_rule = "严禁注册进宿主 MCP 配置，只能通过 `scripts/mcp_adapter/` 调用"
        lines = skill_text.splitlines()
        body_start = 0
        if lines and lines[0].strip() == "---":
            for idx in range(1, len(lines)):
                if lines[idx].strip() == "---":
                    body_start = idx + 1
                    break
        body_text = "\n".join(lines[body_start:])

        top_region = body_text.split("\n---", 1)[0]
        self.assertIn(mcp_rule, top_region, "SKILL.md 顶部红线区缺少 MCP 注册禁令")

        engine2_match = re.search(
            r"(?ms)^#{2,3}[^\n]*引擎\s*2[^\n]*\n.*?(?=^#{1,3}\s|^---\s*$|\Z)",
            body_text,
        )
        self.assertIsNotNone(engine2_match, "SKILL.md 缺少引擎 2 段落")
        assert engine2_match is not None
        self.assertIn(mcp_rule, engine2_match.group(0), "SKILL.md 引擎 2 段落缺少 MCP 注册禁令")

        # d) 旧测试文档引用零残留
        for path, text in ((SKILL_MD, skill_text), (EDITING_RULES_MD, rules_text)):
            self.assertNotIn("README_TEST.md", text, f"{path.name} 不应残留 README_TEST.md")

    def test_referenced_repo_paths_exist(self) -> None:
        text = SKILL_MD.read_text(encoding="utf-8")
        # 匹配正文和代码块里引用的本仓脚本与测试文件
        matches = re.findall(r"(?:scripts|tests)/[A-Za-z0-9_./-]+\.py", text)
        self.assertGreaterEqual(len(matches), 7)
        for rel in sorted(set(matches)):
            target = REPO_ROOT / rel
            self.assertTrue(target.is_file(), f"SKILL.md 引用了不存在的文件：{rel}")

    def test_v0_2_p3_rules_presets_and_guardrail_2_sync(self) -> None:
        skill_text = SKILL_MD.read_text(encoding="utf-8")
        rules_text = EDITING_RULES_MD.read_text(encoding="utf-8")
        short_news_text = SHORT_NEWS_PRESET_MD.read_text(encoding="utf-8")
        default_text = DEFAULT_PRESET_MD.read_text(encoding="utf-8")
        arch_path = REPO_ROOT / "ARCHITECTURE.md"

        # 1. 横/竖已定稿字幕默认值 & 清除“待定/待实测微调”过期措辞
        for preset_name, preset_text in (
            ("short_news.md", short_news_text),
            ("default.md", default_text),
        ):
            for required in (
                "16:9 横屏",
                "font_size: 6.0",
                "transform_y: -0.78",
                "9:16 竖屏",
                "font_size: 10.0",
                "transform_y: -0.55",
                "#FFFFFF",
                "#000000",
                "border_width: 0.08",
            ):
                self.assertIn(required, preset_text, f"{preset_name} 缺少定稿字幕参数：{required!r}")
            for stale in ("待 `V0.2-T1` 双真片实测微调", "推荐初稿值", "待定", "实测微调", "T1` 实测按需调整"):
                self.assertNotIn(stale, preset_text, f"{preset_name} 残留过期措辞：{stale!r}")

        # 2. 按形态硬分流 + 大素材池快筛 + STOP_TOOL_LOOP 收紧
        for doc_name, doc_text in (("SKILL.md", skill_text), ("EDITING_RULES.md", rules_text)):
            self.assertIn("严禁运行 `asr.py` 与 `loudness.py`", doc_text, f"{doc_name} 缺少禁跑 ASR/响度硬分流")
            self.assertIn("media.py probe-dir", doc_text, f"{doc_name} 缺少 probe-dir 指引")
            self.assertIn("media.py overview", doc_text, f"{doc_name} 缺少 overview 指引")
            self.assertIn("select.py", doc_text, f"{doc_name} 缺少 select.py 可选说明")
            self.assertIn("±1 EV", doc_text, f"{doc_name} 缺少暗片曝光带图接力提示")
            self.assertIn("≥1 EV", doc_text, f"{doc_name} 缺少跨镜亮度跳差提示")
            self.assertIn("高频抖动", doc_text, f"{doc_name} 缺少抖片带图接力提示")
            self.assertIn("cli.py register", doc_text, f"{doc_name} 缺少 cli.py register 授权指引")
            self.assertIn("严禁未经用户同意自动调用 `cli.py register`", doc_text, f"{doc_name} 缺少禁自动登记红线")

        for phrase in (
            "确认卡前严禁提前跑 `validate`",
            "STOP_IF_UNCONFIRMED",
            "严禁顺手追加响度或重渲染自检循环",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少防加戏收紧条款：{phrase!r}")
        self.assertNotIn("STOP_TOOL_LOOP", skill_text, "SKILL.md 不应残留旧回执名 STOP_TOOL_LOOP")

        # 3. 内部护栏 ② 新口径一致，无残留旧表述（ARCHITECTURE.md 仅在存在时校验，确保净室排除后单测全绿）
        new_guardrail_core = "仅在用户彻底退出剪映主程序及托盘并明确授权后，才允许通过独立子命令 `cli.py register` 经 5 道防写坏铁律安全追加登记"
        guardrail_docs = [("SKILL.md", skill_text)]
        if arch_path.is_file():
            guardrail_docs.append(("ARCHITECTURE.md", arch_path.read_text(encoding="utf-8")))
        for name, text in guardrail_docs:
            self.assertIn("`cli.py build` 严禁自动触碰 `root_meta_info.json`", text, f"{name} 缺少 build 禁触碰口径")
            self.assertIn(new_guardrail_core, text, f"{name} 缺少护栏 ② 受控登记口径")
            for old_phrase in ("严禁读写 `root_meta_info.json`", "不碰 `root_meta_info.json`"):
                self.assertNotIn(old_phrase, text, f"{name} 残留旧护栏 ② 表述：{old_phrase!r}")


    def test_v0_2_p4_lightweight_model_guards(self) -> None:
        skill_text = SKILL_MD.read_text(encoding="utf-8")
        skill_lines = skill_text.splitlines()
        self.assertLessEqual(len(skill_lines), 200, "SKILL.md 应保持 ≤200 行")

        mandatory_step_line = next((line for line in skill_lines if "必做前置步" in line), None)
        self.assertIsNotNone(mandatory_step_line, "SKILL.md 缺少「必做前置步」条款")
        assert mandatory_step_line is not None
        for phrase in (
            "与 env_check.py 同级",
            "严禁因顶层 SKILL.md 已加载而跳过",
            "skills/EDITING_RULES.md",
            "skills/presets/*.md",
            "short_news.md",
            "选片与写计划",
        ):
            self.assertIn(phrase, mandatory_step_line, f"必做前置步缺少关键内容：{phrase!r}")

        self.assertIn(
            "【综合确认卡：一次确认口播与画面】",
            skill_text,
            "应使用唯一综合确认卡一次性确认口播与画面",
        )
        for phrase in (
            "改完先再给我看一眼",
            "先只建口播草稿（独立建画面稿可能消耗积分）",
        ):
            self.assertIn(phrase, skill_text, f"综合确认卡缺少轻量化可选口令：{phrase!r}")
        self.assertNotIn("确认卡 ①", skill_text, "不应残留旧双卡文案「确认卡 ①」")
        self.assertNotIn("确认卡 ②", skill_text, "不应残留旧双卡文案「确认卡 ②」")
        self.assertNotIn("一步直接出完整稿", skill_text, "不应残留旧的一步出稿措辞")

        asr_line = next((line for line in skill_lines if "scripts/brain/asr.py" in line), None)
        self.assertIsNotNone(asr_line, "SKILL.md 缺少 asr.py 命令示例")
        assert asr_line is not None
        for phrase in ("--out", "stdout", "--out-dir", "--initial-prompt"):
            self.assertIn(phrase, asr_line, f"asr.py 命令行应包含：{phrase!r}")


    def test_v0_2_p5_final_polish_rules(self) -> None:
        skill_text = SKILL_MD.read_text(encoding="utf-8")
        skill_lines = skill_text.splitlines()
        rules_text = EDITING_RULES_MD.read_text(encoding="utf-8")

        # 1. SKILL.md 保持 ≤200 行，且 STOP_TOOL_LOOP 已彻底清零
        self.assertLessEqual(len(skill_lines), 200, "SKILL.md 应保持 ≤200 行")
        self.assertNotIn("STOP_TOOL_LOOP", skill_text, "SKILL.md 不应残留 STOP_TOOL_LOOP")

        # 2. 确认后直进 build、严禁重复要求确认
        self.assertIn("严禁重复要求确认", skill_text, "SKILL.md 缺少「严禁重复要求确认」条款")

        # 3. 大素材池 overview 阈值统一降至 >8，旧 >20 零残留
        self.assertIn(">8", skill_text, "SKILL.md 缺少 >8 快筛阈值")
        self.assertNotIn(">20", skill_text, "SKILL.md 不应残留旧 >20 阈值")

        # 4. select.py unstable 不得静默放过
        self.assertIn("unstable", skill_text, "SKILL.md 缺少 select.py unstable 接力说明")
        self.assertIn("静默放过", skill_text, "SKILL.md 缺少不自行静默放过条款")

        # 5. Windows Bash 路径提示
        self.assertIn("正斜杠", skill_text, "SKILL.md 缺少 Windows Bash 正斜杠路径提示")
        self.assertIn("UNC", skill_text, "SKILL.md 缺少反斜杠 UNC 通配符报错提示")

        # 6. EDITING_RULES.md 运镜相位与备选同画幅规范
        for phrase in (
            "区分运镜相位",
            "纯相位切点原则",
            "不限于航拍",
            "同画幅",
        ):
            self.assertIn(phrase, rules_text, f"EDITING_RULES.md 缺少关键规范：{phrase!r}")

    def test_v0_3_2_soft_layer_contracts(self) -> None:
        skill_text = SKILL_MD.read_text(encoding="utf-8")
        rules_text = EDITING_RULES_MD.read_text(encoding="utf-8")
        short_news_text = SHORT_NEWS_PRESET_MD.read_text(encoding="utf-8")

        self.assertLessEqual(len(skill_text.splitlines()), 200, "SKILL.md 必须 <= 200 行")
        self.assertLessEqual(len(rules_text.splitlines()), 65, "EDITING_RULES.md 必须 <= 65 行")
        self.assertLessEqual(len(short_news_text.splitlines()), 50, "short_news.md 必须 <= 50 行")

        # 1. 综合确认卡 + 引擎 2 结构化交付引导
        for phrase in (
            "【综合确认卡：一次确认口播与画面】",
            "正片可见时间线内",
            "正片无明显曝光异常",
            "已生成续剪定位图（`handoff_map.json`）",
            "走引擎 2 会消耗剪映积分",
            "画面防抖因平台限制需在剪映内手动开启",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少 v0.3.2 确认卡/交付条款：{phrase!r}")

        # 2. ASR 方案 1 + cli.py schema + 看图预算聚焦
        for phrase in (
            "--model small",
            "--out-dir",
            "--initial-prompt",
            "--language yue",
            "cli.py schema",
            "plan.py/snap.py",
            "严禁盲抽几十张全池单条接触表",
            "camera_device_class",
            "--workers 2",
            "--file-timeout-sec",
            "backup_pool",
        ):
            self.assertIn(phrase, skill_text, f"SKILL.md 缺少 v0.3.2 工具策略条款：{phrase!r}")

        # 3. 4 条跨题材零过拟合软层纠偏（EDITING_RULES.md & short_news.md）
        for doc_name, doc_text in (("EDITING_RULES.md", rules_text), ("short_news.md", short_news_text)):
            for phrase in (
                "主体 A → 主体 B",
                "unused_shaky",
                "实际截取秒数",
                "camera_device_class",
                "djmd",
                "地面仰拍禁标“航拍”",
                "闪脸",
                "--language yue",
            ):
                self.assertIn(phrase, doc_text, f"{doc_name} 缺少 v0.3.2 软层纠偏：{phrase!r}")


if __name__ == "__main__":
    unittest.main()
