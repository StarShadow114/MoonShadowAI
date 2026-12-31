# -*- coding: utf-8 -*-
"""FatFishBench —— 给 FatFishHarness 的回归基准与看板。

度量四件事：解题正确率、出处覆盖率、幻觉率、端侧预算（时延/内存）。
不训练、不改模型，只跑题、判分、出报告。
"""
from __future__ import annotations

import json
import statistics
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine import MoonShadowAI

DEFAULT_CASES = Path(__file__).resolve().parent.parent / "data" / "eval_cases.jsonl"


@dataclass
class Case:
    id: str
    q: str
    expect: str
    kind: str = "contains"          # contains / must_refuse / tool_sequence
    tags: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    chain_steps: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        return cls(d["id"], d["q"], d.get("expect", ""), d.get("kind", "contains"),
                   d.get("tags", []), d.get("tools", []), d.get("chain_steps"))


@dataclass
class CaseResult:
    case: Case
    passed: bool
    answer: str
    tools: list[str]
    sources: list[str]
    latency_ms: float
    reason: str = ""


def load_cases(path: str | Path = DEFAULT_CASES) -> list[Case]:
    return [Case.from_dict(json.loads(line))
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def judge(case: Case, out: dict) -> tuple[bool, str]:
    answer, tools = out["answer"], out["tools"]
    if case.kind == "must_refuse":
        ok = (case.expect in answer and not out["verified"] and not tools and not out["sources"])
        return ok, "应明确认输且不带工具/出处" if not ok else ""
    if case.expect and case.expect not in answer:
        return False, f"答案未含 {case.expect!r}"
    if not out["verified"]:
        return False, "verified=False"
    if case.kind == "dialog":
        ok = "chat" in tools and bool(out["sources"])
        return ok, "聊天应答必须带出处（chat 工具 + sources）" if not ok else ""
    if case.kind == "defer":
        ok = "chat" not in tools
        return ok, "查表/求解意图明确时聊天应让位" if not ok else ""
    if case.kind == "tool_sequence":
        if tools != case.tools:
            return False, f"工具序列 {tools} != {case.tools}"
        if case.chain_steps and (not out["chain"] or out["steps"] != case.chain_steps):
            return False, f"链结构 chain={out['chain']} steps={out['steps']}"
    return True, ""


class FatFishBench:
    def __init__(self, ai: "MoonShadowAI", cases: list[Case] | None = None):
        self.ai = ai
        self.cases = cases if cases is not None else load_cases()

    def run(self) -> dict:
        stats = self.ai.stats()
        tracemalloc.start()
        t0 = time.perf_counter()
        results: list[CaseResult] = []
        for case in self.cases:
            out = self.ai.ask(case.q)
            ok, reason = judge(case, out)
            results.append(CaseResult(case, ok, out["answer"], out["tools"],
                                      out["sources"], out["latency_ms"], reason))
        wall = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        passed = sum(r.passed for r in results)
        lat = sorted(r.latency_ms for r in results)
        tags: dict[str, list[int]] = {}
        for r in results:
            for tag in r.case.tags:
                tags.setdefault(tag, [0, 0])
                tags[tag][1] += 1
                tags[tag][0] += r.passed
        retrieval = [r for r in results if "retrieve" in r.case.tags or "lookup" in r.case.tags]
        with_source = sum(bool(r.sources) for r in retrieval)
        refuses = [r for r in results if r.case.kind == "must_refuse"]
        hallucinated = sum(1 for r in refuses if not r.passed)
        used = sorted({t for r in results for t in r.tools})
        chain = [r for r in results if "chain" in r.case.tags]
        return {
            "total": len(results), "passed": passed,
            "accuracy": round(passed / len(results), 4),
            "by_tag": {k: {"passed": v[0], "total": v[1],
                           "accuracy": round(v[0] / v[1], 3)} for k, v in sorted(tags.items())},
            "source_coverage": round(with_source / len(retrieval), 3) if retrieval else None,
            "hallucination_rate": round(hallucinated / len(refuses), 3) if refuses else None,
            "chain_accuracy": round(sum(r.passed for r in chain) / len(chain), 3) if chain else None,
            "tools_used": used, "tools_registered": self.ai.stats()["tools"],
            "latency_ms": {
                "avg": round(statistics.mean(lat), 3),
                "p50": round(lat[len(lat) // 2], 3),
                "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3),
                "max": round(lat[-1], 3),
            },
            "wall_ms": round(wall, 2),
            "peak_kb": round(peak / 1024, 1),   # 题目期间峰值（不含词典加载）
            "cold_start_ms": stats["cold_start_ms"],
            "warmup_ms": stats["warmup_ms"],
            "index_cache": stats["index_cache"],
            "jieba": stats["jieba"],
            "profile": stats["profile"],
            "effective_profile": stats["effective_profile"],
            "results": results,
        }

    @staticmethod
    def summary(report: dict) -> str:
        lat = report["latency_ms"]
        return (f"FatFishBench: {report['passed']}/{report['total']} "
                f"(正确率 {report['accuracy']:.1%}) · 幻觉率 {report['hallucination_rate']:.1%} · "
                f"出处覆盖 {report['source_coverage']:.1%} · 链式 {report['chain_accuracy']:.1%}\n"
                f"时延 avg {lat['avg']}ms / p95 {lat['p95']}ms · 冷启动 {report['cold_start_ms']}ms · "
                f"峰值内存 {report['peak_kb']}KB · 档位 {report['effective_profile']} · 索引缓存 {report['index_cache']}")

    @staticmethod
    def render(report: dict) -> str:
        lat, by_tag = report["latency_ms"], report["by_tag"]
        lines = [
            "# FatFishBench 回归看板",
            "",
            f"**{report['passed']}/{report['total']} 通过**，正确率 {report['accuracy']:.1%}。",
            "",
            "| 指标 | 值 |",
            "| --- | --- |",
            f"| 解题正确率 | {report['accuracy']:.1%} |",
            f"| 出处覆盖率 | {report['source_coverage']:.1%} |",
            f"| 幻觉率（应认输却作答） | {report['hallucination_rate']:.1%} |",
            f"| 多步链正确率 | {report['chain_accuracy']:.1%} |",
            f"| 单次时延 avg / p50 / p95 / max | {lat['avg']} / {lat['p50']} / {lat['p95']} / {lat['max']} ms |",
            f"| 冷启动（构造+索引+词典预热） | {report['cold_start_ms']} ms |",
            f"| 其中分词预热 | {report['warmup_ms']} ms |",
            f"| 全量 wall time | {report['wall_ms']} ms |",
            f"| 峰值内存（tracemalloc） | {report['peak_kb']} KB |",
            f"| 索引缓存 | {report['index_cache']} |",
            f"| 设备档位 | {report['effective_profile']}（profile={report['profile']}） |",
            f"| jieba | {report['jieba']} |",
            f"| 工具覆盖 | {len(report['tools_used'])}/{len(report['tools_registered'])}：{', '.join(report['tools_used'])} |",
            "",
            "## 分标签",
            "",
            "| 标签 | 通过 | 正确率 |",
            "| --- | --- | --- |",
        ]
        for tag, v in by_tag.items():
            lines.append(f"| {tag} | {v['passed']}/{v['total']} | {v['accuracy']:.1%} |")
        failed = [r for r in report["results"] if not r.passed]
        lines += ["", "## 失败明细", ""]
        if not failed:
            lines.append("无。")
        else:
            for r in failed:
                lines.append(f"- **{r.case.id}** `{r.case.q}` — {r.reason}；实得 `{r.answer.splitlines()[0]}`")
        return "\n".join(lines) + "\n"
