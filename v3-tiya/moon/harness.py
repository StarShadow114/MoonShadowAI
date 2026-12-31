# -*- coding: utf-8 -*-
"""FatFishHarness —— 拴住模型的骨架，也是"能调用工具解决问题"的那一层。

职责：路由 -> 抽参 -> 调用工具 -> 校验 -> 合成带出处答案 -> 留调用轨迹。
它不是训练框架，也不生成答案：没有工具能解就明确认输。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tools import TOOLS, TOOL_MAP, Context, ToolResult

_DETERMINISTIC = ("calc", "percent", "unit", "date")
_NO_ANSWER = (
    "这条我暂时无法可靠解答：没有工具能求解，语料里也没有足够依据。\n"
    "可以试试：① 换成带数值/单位/日期的问法 ② 发 /tools 看能力清单 ③ 用 crawl 补语料。\n"
    "MoonShadowAI V3 Tiya 不编答案。"
)


@dataclass
class HarnessResult:
    answer: str
    tools: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    verified: bool = False
    confidence: float = 0.0
    trace: list[dict] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer, "tools": self.tools, "sources": self.sources,
            "verified": self.verified, "confidence": round(self.confidence, 3),
            "trace": self.trace,
        }

    def format_trace(self) -> str:
        lines = ["[FatFishHarness 调用轨迹]"]
        for i, step in enumerate(self.trace, 1):
            lines.append(f"{i}. {step['stage']:<7} {step['tool']:<10} {step['detail']}")
        return "\n".join(lines)


class FatFishHarness:
    """工具编排器。max_calls 控制一次提问最多调用几个工具（手机端预算）。"""

    def __init__(self, max_calls: int = 4, show_meta: bool = True):
        self.max_calls = max_calls
        self.show_meta = show_meta

    # ---------------- 路由
    def route(self, query: str) -> tuple[list[str], list[tuple[str, float]]]:
        scored = [(t.name, round(t.score(query), 2)) for t in TOOLS]
        ranked = sorted(scored, key=lambda kv: kv[1], reverse=True)
        names = [n for n, s in ranked if s >= 1.0 and n != "retrieve"]
        names += [n for n, s in ranked if 0 < s < 1.0 and n != "retrieve"]
        names.append("retrieve")  # 永远最后兜底，但不抢主答案
        return names, ranked

    # ---------------- 校验
    @staticmethod
    def verify(result: ToolResult) -> bool:
        if not result.ok or not result.answer.strip() or not result.evidence:
            return False
        low = result.answer.lower()
        return "nan" not in low and "infinity" not in low

    # ---------------- 合成
    def compose(self, results: list[ToolResult]) -> tuple[str, list[str], float]:
        ok = [r for r in results if r.ok and self.verify(r)]
        if not ok:
            return _NO_ANSWER, [], 0.0
        ok.sort(key=lambda r: (r.tool in _DETERMINISTIC, r.confidence), reverse=True)
        primary = ok[0]
        # 主答案只取置信最高的那一个，其余结果只作为结构化来源保留，
        # 不往正文里塞"参考"片段，避免确定性答案被无关检索污染。
        body = primary.answer
        sources = []
        for r in ok:
            for e in r.evidence:
                if ("来源:" in e or "@" in e) and e not in sources:
                    sources.append(e)
        if self.show_meta:
            tools_tag = "/".join(dict.fromkeys(r.tool for r in ok))
            body += f"\n[工具] {tools_tag}"
            if primary.tool in _DETERMINISTIC:
                body += " · [可复算]"
            elif sources:
                body += f" · [来源] {sources[0].replace('来源: ', '').replace('查表命中: ', '')[:60]}"
        return body, sources, primary.confidence

    # ---------------- 主入口
    def solve(self, query: str, ctx: Context) -> HarnessResult:
        trace: list[dict] = []
        names, ranked = self.route(query)
        trace.append({"stage": "route", "tool": "-",
                      "detail": " ".join(f"{n}={s}" for n, s in ranked if s)})
        results: list[ToolResult] = []
        calls = 0
        for name in names:
            if calls >= self.max_calls:
                trace.append({"stage": "budget", "tool": "-", "detail": "达到 max_calls 上限"})
                break
            tool = TOOL_MAP[name]
            args = tool.extract(query)
            if args is None:
                trace.append({"stage": "skip", "tool": name, "detail": "参数无法抽取"})
                continue
            calls += 1
            result = tool.run(args, ctx)
            results.append(result)
            trace.append({"stage": "call", "tool": name,
                          "detail": f"args={str(args)[:70]} -> ok={result.ok}"})
            ok = self.verify(result)
            trace.append({"stage": "verify", "tool": name,
                          "detail": f"evidence={len(result.evidence)} · steps={len(result.steps)} · pass={ok}"})
        answer, sources, conf = self.compose(results)
        trace.append({"stage": "compose", "tool": "-",
                      "detail": f"tools={[r.tool for r in results if r.ok]} · verified={bool(sources) or conf > 0}"})
        return HarnessResult(
            answer=answer, tools=[r.tool for r in results if r.ok and self.verify(r)],
            sources=sources, verified=conf > 0, confidence=conf,
            trace=trace, results=results,
        )
