# -*- coding: utf-8 -*-
"""FatFishTrainer —— CI 上跑的"训练任务"（语料编译 / 知识蒸馏）。

注意：本项目禁止 PyTorch 与任何梯度训练。这里的"训练"指把爬虫/内置语料
**编译成结构化事实、候选事实与检索规则**，产物是一份可校验、可分发的 JSON，
是"学习"的轻量替身，不是模型权重。

产物流向：
  corpus/*.jsonl → train → compiled.json → (CI artifact / 可选回写分支)
                                      → MoonShadowAI(compiled=...) → fact 工具 → 求解器

安全约束：
  - 已验证事实必须带 source / doc_id / evidence 原文片段
  - 语料里挖出的新数值一律进 candidates，不自动提升为事实（防幻觉）
  - 候选与已验证事实冲突时只记 warning，不覆盖
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from .corpus import clean_text, load_jsonl
from .index import corpus_signature
from .tokenizer import cut, identity
from .tools import FACT_KEYS

VERSION = 1

# "42 道评测题" / "最多调用 6 次工具" / "评测题库共 42 道"
_LABEL = (r"评测题|题库|知识卡|工具|求解器|约束|阈值|置信下限|预算|词表|规则|事实|版本|"
          r"框架|调用次数")
_UNIT = r"道|条|个|次|项|种|类|倍|%|％|KB|MB|ms|秒|分钟|小时|天|年"
_NUM_FIRST = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT})?\s*({_LABEL})")
_LABEL_FIRST = re.compile(rf"({_LABEL})\s*(?:共|有|为|是|达|约|总计)?\s*(\d+(?:\.\d+)?)\s*({_UNIT})?")


class CompileReport:
    def __init__(self):
        self.facts: list[dict] = []
        self.candidates: list[dict] = []
        self.rules: list[dict] = []
        self.warnings: list[str] = []
        self.term_df: Counter = Counter()

    def summary(self) -> str:
        return (f"FatFishTrainer: 编译 {len(self.facts)} 条事实 / "
                f"{len(self.candidates)} 条候选 / {len(self.rules)} 条规则 · "
                f"词表 {len(self.term_df)} · 警告 {len(self.warnings)}")


def _evidence(text: str, needle: str, width: int = 60) -> str:
    pos = clean_text(text).find(needle)
    if pos < 0:
        return clean_text(text)[:width]
    s = max(0, pos - width // 3)
    return clean_text(text)[s:s + width]


def _verified_facts(docs: list[dict], live: dict[str, float]) -> list[dict]:
    """来源一：知识卡显式 facts 字段；来源二：运行时活事实。"""
    out: list[dict] = []
    for d in docs:
        for key, value in (d.get("facts") or {}).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                continue
            out.append({
                "key": key, "value": float(value),
                "source": d.get("source", "未知来源"),
                "doc_id": d.get("doc_id", "-"),
                "title": d.get("title", "语料"),
                "evidence": _evidence(d.get("text", ""), key),
                "origin": "corpus",
            })
    for key, value in live.items():
        out.append({
            "key": key, "value": float(value),
            "source": "FatFishHarness 运行时派生",
            "doc_id": "live-runtime", "title": "运行时指标",
            "evidence": f"{key} = {value}（由实际索引与工具表派生）",
            "origin": "runtime",
        })
    # 同名事实以运行时为准（活事实永不漂移）
    seen: dict[str, dict] = {}
    for f in out:
        seen[f["key"]] = f
    return sorted(seen.values(), key=lambda f: f["key"])


def _mine_candidates(docs: list[dict], known: dict[str, float]) -> tuple[list[dict], list[str]]:
    """从语料正文里挖数值候选：只记录、不提升，交给人工/评测确认。"""
    cands: list[dict] = []
    warnings: list[str] = []
    for d in docs:
        text = clean_text(d.get("text", ""))
        found: list[tuple[float, str, str, str]] = []
        for m in _NUM_FIRST.finditer(text):
            found.append((float(m.group(1)), m.group(2) or "", m.group(3), m.group(0)))
        for m in _LABEL_FIRST.finditer(text):
            found.append((float(m.group(2)), m.group(3) or "", m.group(1), m.group(0)))
        for value, unit, label, phrase in found:
            key = f"{label}数" if label in ("评测题", "题库", "知识卡", "工具", "规则", "事实") else label
            item = {
                "key": key, "value": value,
                "unit": unit, "phrase": phrase,
                "source": d.get("source", "未知来源"),
                "doc_id": d.get("doc_id", "-"),
                "evidence": _evidence(text, phrase),
                "origin": "mined",
            }
            if key in known and abs(known[key] - value) > 1e-9:
                warnings.append(f"{key}: 语料 {value} 与已验证值 {known[key]} 冲突，保留已验证值")
                continue
            cands.append(item)
    # 去重
    uniq: dict[tuple, dict] = {}
    for c in cands:
        uniq[(c["key"], c["value"], c["doc_id"])] = c
    return list(uniq.values()), warnings


def _compile_rules(docs: list[dict]) -> tuple[list[dict], Counter]:
    """编译检索规则：术语 → 命中文档；只保留有判别力的非单字 token。"""
    df: Counter = Counter()
    postings: dict[str, set[str]] = {}
    for d in docs:
        did = str(d.get("doc_id", "-"))
        terms = {t for t in cut(d.get("title", "") + " " + d.get("text", "")) if len(t) >= 2}
        for t in terms:
            postings.setdefault(t, set()).add(did)
            df[t] += 1
    rules = []
    for term, c in df.most_common():
        rules.append({"term": term, "df": c,
                      "docs": sorted(postings[term])[:12],
                      "kind": "term_posting",
                      "discriminative": c <= max(2, len(docs) // 2)})
    return rules, df


def compile_corpus(docs: list[dict], live: dict[str, float]) -> dict:
    """主编译入口，返回可直接 json.dumps 的产物字典。"""
    report = CompileReport()
    report.facts = _verified_facts(docs, live)
    known = {f["key"]: f["value"] for f in report.facts}
    report.candidates, report.warnings = _mine_candidates(docs, known)
    report.rules, report.term_df = _compile_rules(docs)
    payload = {
        "version": VERSION,
        "tokenizer": identity(),
        "corpus_signature": corpus_signature(docs),
        "corpus_docs": len(docs),
        "facts": report.facts,
        "candidates": report.candidates,
        "rules": report.rules,
        "vocab": len(report.term_df),
        "warnings": report.warnings,
        "summary": report.summary(),
    }
    payload["signature"] = hashlib.sha256(
        json.dumps({k: payload[k] for k in ("version", "tokenizer", "corpus_signature",
                                            "facts", "candidates", "rules")},
                   ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return payload


def verify_payload(payload: dict) -> tuple[bool, list[str]]:
    """产物完整性校验：CI 里作为硬闸门。"""
    errs: list[str] = []
    if payload.get("version") != VERSION:
        errs.append("version 不匹配")
    for key in ("facts", "candidates", "rules", "signature", "corpus_signature"):
        if key not in payload:
            errs.append(f"缺字段 {key}")
    for f in payload.get("facts", []):
        if not all(f.get(k) for k in ("key", "source", "doc_id", "evidence")):
            errs.append(f"事实缺出处: {f.get('key')}")
        if not isinstance(f.get("value"), (int, float)) or not math.isfinite(float(f.get("value", 0))):
            errs.append(f"事实值非法: {f.get('key')}")
    for c in payload.get("candidates", []):
        if not c.get("doc_id") or not c.get("evidence"):
            errs.append(f"候选缺出处: {c.get('key')}")
    # 活事实键必须登记过，防止编译出引擎认不出的野键
    for f in payload.get("facts", []):
        if f.get("origin") == "runtime" and f["key"] not in FACT_KEYS:
            errs.append(f"未登记的活事实键: {f['key']}")
    return not errs, errs


def train(out_path: str | Path, extra: Iterable[str] = (),
          live: dict[str, float] | None = None, base_docs: list[dict] | None = None) -> dict:
    """从语料编译产物并原子写出。base_docs 由引擎传入（已含内置知识卡）。"""
    docs = list(base_docs or [])
    for p in extra:
        docs.extend(load_jsonl(p))
    if live is None:
        from .engine import MoonShadowAI
        live = MoonShadowAI(index_path=None).ctx.live_facts
    payload = compile_corpus(docs, live)
    ok, errs = verify_payload(payload)
    if not ok:
        raise ValueError("编译产物校验失败: " + "; ".join(errs))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return payload


def load_compiled(path: str | Path) -> list[tuple[str, float, dict]]:
    """把编译事实转成 Context.facts() 可用的 (key, value, doc) 三元组。"""
    p = Path(path)
    if not p.exists():
        return []
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    ok, _ = verify_payload(payload)
    if not ok:
        return []
    return [(f["key"], float(f["value"]), {
        "title": f.get("title", "编译事实"), "source": f["source"],
        "doc_id": f["doc_id"], "evidence": f["evidence"],
    }) for f in payload["facts"]]
