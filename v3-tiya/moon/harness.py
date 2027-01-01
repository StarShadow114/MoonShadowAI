# -*- coding: utf-8 -*-
"""FatFishHarness —— 拴住模型的骨架，也是"能调用工具解决问题"的那一层。

职责：拆步 -> 路由 -> 抽参 -> 调用工具 -> 校验 -> $prev 传递 -> 合成答案 -> 留轨迹。
它不是训练框架，也不生成答案：没有工具能解就明确认输。

单步题：多工具竞争 + 检索兜底。
多步题（"…再…"）：一步一工具，上一步的数值结果注入下一步的 $prev。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .system_prompt import SystemPrompt
from .tools import TOOLS, TOOL_MAP, Context, ToolResult, fmt_num

_DETERMINISTIC = ("calc", "percent", "unit", "date",
                  "base", "gcdlcm", "stat", "speed")
_NO_ANSWER = (
    "这条我暂时无法可靠解答：没有工具能求解，语料里也没有足够依据。\n"
    "可以试试：① 换成带数值/单位/日期的问法 ② 发 /tools 看能力清单 ③ 用 crawl 补语料。\n"
    "MoonShadowAI V3 Tiya 不编答案。"
)
# "，再除以 4" / "然后转成二进制" / "接着加 500 米"
_STEP_SPLIT = re.compile(r"[，,；;]?\s*(?:再|然后|接着|随后|最后|之后|又)\s*")


@dataclass
class HarnessResult:
    answer: str
    tools: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    verified: bool = False
    confidence: float = 0.0
    chain: bool = False
    steps: int = 1
    trace: list[dict] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer, "tools": self.tools, "sources": self.sources,
            "verified": self.verified, "confidence": round(self.confidence, 3),
            "chain": self.chain, "steps": self.steps, "trace": self.trace,
        }

    def format_trace(self) -> str:
        lines = ["[FatFishHarness 调用轨迹]"]
        for i, step in enumerate(self.trace, 1):
            lines.append(f"{i}. {step['stage']:<7} {step['tool']:<10} {step['detail']}")
        return "\n".join(lines)


class FatFishHarness:
    """工具编排器。max_calls 控制一次提问最多调用几个工具（手机端预算）。"""

    def __init__(self, max_calls: int = 6, show_meta: bool = True,
                 prompt: SystemPrompt | None = None):
        self.max_calls = max_calls
        self.prompt = prompt or SystemPrompt()
        self.show_meta = show_meta and self.prompt.meta_policy

    # ---------------- 拆步
    @staticmethod
    def split_steps(query: str) -> list[str]:
        parts = [p.strip(" ，,；;。") for p in _STEP_SPLIT.split(query)]
        return [p for p in parts if len(p) >= 2]

    # ---------------- 路由
    def route(self, query: str) -> tuple[list[str], list[tuple[str, float]]]:
        scored = [(t.name, round(t.score(query), 2)) for t in TOOLS]
        ranked = sorted(scored, key=lambda kv: kv[1], reverse=True)
        names = [n for n, s in ranked if s >= 1.0 and n != "retrieve"]
        names += [n for n, s in ranked if 0 < s < 1.0 and n != "retrieve"]
        names.append("retrieve")  # 永远最后兜底，但不抢主答案
        return names, ranked

    def _chain_candidates(self, seg: str, prev: float | None) -> list[str]:
        ranked = sorted([(t.name, round(t.score(seg), 2)) for t in TOOLS],
                        key=lambda kv: kv[1], reverse=True)
        names = [n for n, s in ranked if s > 0 and n != "retrieve"]
        if prev is not None:
            # 能消费 $prev 的工具优先：calc 接中文动词、base 接目标进制
            names = ["calc", "base"] + [n for n in names if n not in ("calc", "base")]
        else:
            # 链首若带"多少/几个"等问法，先试 fact：语料数值可以喂给后面每一步
            names = ["fact"] + [n for n in names if n != "fact"]
        return names

    # ---------------- 校验
    @staticmethod
    def verify(result: ToolResult) -> bool:
        if not result.ok or not result.answer.strip() or not result.evidence:
            return False
        low = result.answer.lower()
        return "nan" not in low and "infinity" not in low

    # ---------------- 合成
    def compose(self, results: list[ToolResult], chain: bool = False) -> tuple[str, list[str], float]:
        ok = [r for r in results if r.ok and self.verify(r)]
        if not ok:
            return self.prompt.refusal, [], 0.0
        sources: list[str] = []
        for r in ok:
            for e in r.evidence:
                if ("来源:" in e or "@" in e) and e not in sources:
                    sources.append(e)

        if chain and len(ok) >= 2:
            lines = [f"{i}. {r.answer}" for i, r in enumerate(ok, 1)]
            last = ok[-1]
            final_text = last.final or (fmt_num(last.value) if last.value is not None else None)
            if final_text is not None:
                lines.append(f"→ 最终结果 {final_text}")
            body = "\n".join(lines)
            if self.show_meta:
                body += (f"\n[工具] {'→'.join(r.tool for r in ok)}"
                         f" · [可复算] · [{len(ok)}步]")
                if sources:
                    body += f" · [来源] {sources[0].replace('来源: ', '')[:60]}"
            return body, sources, ok[-1].confidence

        ok.sort(key=lambda r: (r.tool in _DETERMINISTIC, r.confidence), reverse=True)
        primary = ok[0]
        # 主答案只取置信最高的那一个，其余结果只作为结构化来源保留，
        # 不往正文里塞"参考"片段，避免确定性答案被无关检索污染。
        body = primary.answer
        if self.show_meta:
            tools_tag = "/".join(dict.fromkeys(r.tool for r in ok))
            body += f"\n[工具] {tools_tag}"
            if primary.tool in _DETERMINISTIC:
                body += " · [可复算]"
            elif sources:
                body += f" · [来源] {sources[0].replace('来源: ', '').replace('查表命中: ', '')[:60]}"
        return body, sources, primary.confidence

    # ---------------- 工具执行（单步 / 链步共用）
    def _invoke(self, name: str, seg: str, ctx: Context, prev: float | None,
                trace: list[dict], results: list[ToolResult], tag: str = "") -> ToolResult | None:
        tool = TOOL_MAP[name]
        args = tool.extract(seg, prev)
        if args is None:
            return None
        result = tool.run(args, ctx)
        results.append(result)
        prefix = f"{tag} " if tag else ""
        trace.append({"stage": "call", "tool": name,
                      "detail": f"{prefix}args={str(args)[:70]} -> ok={result.ok}"})
        ok = self.verify(result)
        trace.append({"stage": "verify", "tool": name,
                      "detail": f"{prefix}evidence={len(result.evidence)} · steps={len(result.steps)} · pass={ok}"})
        return result

    # ---------------- 多步链
    def solve_chain(self, segments: list[str], ctx: Context,
                    initial_prev: float | None = None) -> HarnessResult:
        trace: list[dict] = [{"stage": "plan", "tool": "-",
                             "detail": f"{len(segments)} 步: " + " | ".join(segments)}]
        if initial_prev is not None:
            trace.append({"stage": "dialog", "tool": "-",
                          "detail": f"跨轮注入 $prev={fmt_num(initial_prev)}"})
        results: list[ToolResult] = []
        prev: float | None = initial_prev
        calls = 0
        for i, seg in enumerate(segments, 1):
            if calls >= self.max_calls:
                trace.append({"stage": "budget", "tool": "-", "detail": "达到 max_calls 上限"})
                break
            names = self._chain_candidates(seg, prev)
            trace.append({"stage": "route", "tool": "-",
                          "detail": f"step{i} 候选: {'/'.join(names[:4])} · $prev={fmt_num(prev) if prev is not None else 'None'}"})
            picked: ToolResult | None = None
            for name in names:
                if calls >= self.max_calls:
                    trace.append({"stage": "budget", "tool": "-", "detail": f"step{i} 用尽调用预算"})
                    break
                r = self._invoke(name, seg, ctx, prev, trace, results, tag=f"step{i}")
                if r is None:
                    trace.append({"stage": "skip", "tool": name,
                                  "detail": f"step{i} 参数无法抽取，试下一候选"})
                    continue
                calls += 1
                if r.ok and self.verify(r):
                    picked = r  # 一步只采纳一个成功结果
                    if r.value is not None:
                        prev = r.value
                        nxt = f"（交给 step{i+1}）" if i < len(segments) else "（末步）"
                        trace.append({"stage": "chain", "tool": name,
                                      "detail": f"$prev <- {fmt_num(prev)}{nxt}"})
                    break
                # 校验不过：回溯到候选列表里的下一个工具
                trace.append({"stage": "retry", "tool": name,
                              "detail": f"step{i} 失败，尝试下一个候选"})
            if picked is None:
                trace.append({"stage": "skip", "tool": "-", "detail": f"step{i} 无可用工具，链中断"})
                break
        answer, sources, conf = self.compose(results, chain=True)
        trace.append({"stage": "compose", "tool": "-",
                      "detail": f"chain={len(segments)}步 · tools={[r.tool for r in results if r.ok]} · verified={conf > 0}"})
        return HarnessResult(
            answer=answer, tools=[r.tool for r in results if r.ok and self.verify(r)],
            sources=sources, verified=conf > 0, confidence=conf,
            chain=True, steps=len(segments), trace=trace, results=results,
        )

    # ---------------- 主入口
    def solve(self, query: str, ctx: Context,
              initial_prev: float | None = None,
              dialog_hints: list[str] | None = None) -> HarnessResult:
        segments = self.split_steps(query)
        if len(segments) > 1:
            return self.solve_chain(segments, ctx, initial_prev)

        trace: list[dict] = []
        for hint in (dialog_hints or []):
            trace.append({"stage": "dialog", "tool": "-", "detail": hint})
        names, ranked = self.route(query)
        if initial_prev is not None:
            # 半句追问"再乘以 2"没有独立算式，路由分是 0；
            # 明确把能消费 $prev 的工具提到最前，让跨轮结果接得上。
            names = ["calc", "base"] + [n for n in names if n not in ("calc", "base")]
            trace.append({"stage": "dialog", "tool": "-",
                          "detail": f"跨轮注入 $prev={fmt_num(initial_prev)}"})
        trace.append({"stage": "route", "tool": "-",
                      "detail": " ".join(f"{n}={s}" for n, s in ranked if s)})
        results: list[ToolResult] = []
        calls = 0
        for name in names:
            if calls >= self.max_calls:
                trace.append({"stage": "budget", "tool": "-", "detail": "达到 max_calls 上限"})
                break
            r = self._invoke(name, query, ctx, initial_prev, trace, results)
            if r is None:
                trace.append({"stage": "skip", "tool": name, "detail": "参数无法抽取"})
                continue
            calls += 1
        answer, sources, conf = self.compose(results)
        trace.append({"stage": "compose", "tool": "-",
                      "detail": f"tools={[r.tool for r in results if r.ok]} · verified={bool(sources) or conf > 0}"})
        return HarnessResult(
            answer=answer, tools=[r.tool for r in results if r.ok and self.verify(r)],
            sources=sources, verified=conf > 0, confidence=conf,
            trace=trace, results=results,
        )
