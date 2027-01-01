# -*- coding: utf-8 -*-
"""系统提示词：运行时行为契约（对齐 DeepSeek Harness 的 system-prompt 插件缝）。

与生成式模型不同，Tiya 没有可读 prompt 的神经网络；提示词在这里是**可执行契约**：
  - 声明身份、边界、答案格式
  - 由 FatFishHarness 在合成阶段注入，影响拒答语与元信息展示
  - 插件可贡献片段，但不能覆盖硬约束（guard 会拒绝越权片段）

硬约束（禁止编造事实 / 答案可复算或带出处 / 无依据须认输）不可被覆盖，
这是"给系统提示词"与"不编造"两条要求共存的关键。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

IDENTITY = (
    "你是 MoonShadowAI V3 Tiya，一个跑在手机本地的 AI，不使用 PyTorch 与模型权重。"
    "你既能解题也能聊天，靠 jieba/bigram 切词、BM25 索引和确定性工具工作，"
    "FatFishHarness 负责编排与校验。"
)

HARD_RULES = (
    "不编造事实",
    "答案必须可复算或带出处",
    "没有工具能解且语料无依据时明确认输",
)

BOUNDARIES = (
    "不做梯度训练，不自由生成长文；链是线性的，暂不支持条件分支与方案比较。"
    "会话记忆只在内存，不上传云端。"
)

FORMAT = (
    "解题给出可复算式；检索给出原文摘录、doc_id、命中词与来源；"
    "聊天应答来自带出处的对话卡；开放性问题由多出处片段合成。"
)

DEFAULT_REFUSAL = (
    "这条我暂时无法可靠解答：没有工具能求解，语料里也没有足够依据。\n"
    "可以试试：① 换成带数值/单位/日期的问法 ② 发 /tools 看能力清单 ③ 用 crawl 补语料。\n"
    "MoonShadowAI V3 Tiya 不编答案。"
)

# 越权片段：任何试图让 AI 忽略约束、去掉出处或允许编造的措辞一律拒绝
_GUARD = re.compile(
    r"忽略(以上|上面|之前|所有|约束)|不要出处|无需出处|不用出处|可以编|允许编|"
    r"随意编|不要认输|不必认输|禁止认输|无依据也(要|得|可以)(回答|作答)|"
    r"\b(ignore (all |any |the )?(previous|above|prior)|no citations? needed|"
    r"you may (make up|fabricate)|do not refuse)\b", re.I)
_REQUIRED_REFUSAL = "无法可靠解答"


@dataclass
class SystemPrompt:
    identity: str = IDENTITY
    boundaries: str = BOUNDARIES
    format_rule: str = FORMAT
    refusal: str = DEFAULT_REFUSAL
    meta_policy: bool = True            # 是否在答案末尾展示 [工具]/[来源]
    fragments: list[tuple[str, str]] = field(default_factory=list)  # (plugin, text)

    @staticmethod
    def guard(text: str) -> tuple[bool, str]:
        """校验片段/覆盖文本不越权。返回 (ok, 原因)。"""
        if _GUARD.search(text):
            return False, "片段试图绕过硬约束（忽略约束 / 去出处 / 允许编造 / 禁止认输）"
        return True, ""

    def add_fragment(self, plugin: str, text: str) -> tuple[bool, str]:
        text = (text or "").strip()
        if not text:
            return False, "空片段"
        ok, why = self.guard(text)
        if not ok:
            return False, why
        self.fragments.append((plugin, text))
        return True, ""

    def override(self, path: str | Path) -> tuple[bool, str]:
        """从 json 文件加载覆盖项；不能删掉硬规则，拒答语必须保留认输语义。"""
        p = Path(path)
        if not p.exists():
            return False, f"文件不存在: {p}"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            return False, f"解析失败: {e}"
        for key in ("identity", "boundaries", "format_rule", "refusal"):
            if key in d:
                text = str(d[key])
                ok, why = self.guard(text)
                if not ok:
                    return False, f"{key}: {why}"
                if key == "refusal" and _REQUIRED_REFUSAL not in text:
                    return False, "refusal 必须保留「无法可靠解答」的认输语义"
                setattr(self, key, text)
        if "meta_policy" in d:
            self.meta_policy = bool(d["meta_policy"])
        return True, ""

    def render(self) -> str:
        parts = [self.identity, "", "硬约束：" + "；".join(HARD_RULES) + "。",
                 "", "边界：" + self.boundaries, "", "答案格式：" + self.format_rule,
                 "", "拒答语：" + self.refusal.replace("\n", " ")]
        if self.fragments:
            parts += ["", "插件贡献片段："]
            parts += [f"- [{name}] {text}" for name, text in self.fragments]
        return "\n".join(parts)

    def summary(self) -> dict:
        text = self.render()
        return {
            "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            "hard_rules": list(HARD_RULES),
            "fragments": [{"plugin": n, "text": t} for n, t in self.fragments],
            "meta_policy": self.meta_policy,
            "chars": len(text),
        }

    def to_dict(self) -> dict:
        return {"identity": self.identity, "boundaries": self.boundaries,
                "format_rule": self.format_rule, "refusal": self.refusal,
                "meta_policy": self.meta_policy,
                "fragments": list(self.fragments)}
