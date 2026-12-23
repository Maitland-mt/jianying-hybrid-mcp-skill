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
        for path in (SKILL_MD, EDITING_RULES_MD, ENV_SETUP_MD):
            self.assertTrue(path.is_file(), f"缺少文档：{path}")
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"不允许 UTF-8 BOM：{path.name}")
            self.assertNotIn(b"\r\n", raw, f"必须统一 LF 换行符：{path.name}")
            text = raw.decode("utf-8")
            self.assertGreater(len(text.strip()), 200)

    def test_zero_doubao_and_legacy_handoff_remnants(self) -> None:
        for path in (SKILL_MD, EDITING_RULES_MD):
            text = path.read_text(encoding="utf-8")
            lowered = text.lower()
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
            "scripts/brain/loudness.py",
            "scripts/brain/select.py",
            "scripts/brain/asr.py",
            "scripts/brain/frame.py",
            "scripts/plain_draft/cli.py",
            "scripts/mcp_adapter/",
            "skills/ENV_SETUP.md",
            "skills/EDITING_RULES.md",
            "`SKILL.md` 所在目录（安装根目录）",
            "12.0.0.15020",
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


if __name__ == "__main__":
    unittest.main()
