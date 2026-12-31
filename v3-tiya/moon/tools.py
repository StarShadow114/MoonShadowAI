# -*- coding: utf-8 -*-
"""FatFishHarness 的工具集：全部为确定性求解器，结果可复算。

设计原则：模型不负责"想出答案"，只负责"选工具、抽参数、合成带出处的话"。
任何工具都不得编造内容；无法求解就返回 None 让 Harness 继续路由。
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Callable

from .corpus import clean_text
from .index import BM25Index
from .tokenizer import cut, has_jieba

# ---------------------------------------------------------------- 数据结构

@dataclass
class ToolResult:
    ok: bool
    tool: str
    answer: str = ""
    evidence: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    confidence: float = 0.0
    args: dict = field(default_factory=dict)


@dataclass
class Context:
    index: BM25Index
    docs: list[dict]


@dataclass
class ToolSpec:
    name: str
    desc: str
    score: Callable[[str], float]
    extract: Callable[[str], dict | None]
    run: Callable[[dict, Context], ToolResult]

    def call(self, query: str, ctx: Context) -> ToolResult | None:
        args = self.extract(query)
        if args is None:
            return None
        return self.run(args, ctx)


# ---------------------------------------------------------------- 公共工具函数

_FULL2HALF = str.maketrans("０１２３４５６７８９＋－＊／（）．，％＾＝", "0123456789+-*/().,%^=")


def normalize(q: str) -> str:
    return (q.translate(_FULL2HALF)
             .replace("×", "*").replace("÷", "/")
             .replace("−", "-").replace("–", "-").replace("—", "-"))


def fmt_num(v: float) -> str:
    if not math.isfinite(v):
        return "无穷/无定义"
    if abs(v - round(v)) < 1e-10:
        return str(int(round(v)))
    return f"{v:.6f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- calc

_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_EXPR_RE = re.compile(r"[0-9π.\s+\-*/()%]+")
_DATE_LIKE = re.compile(r"\d{4}\s*-\s*\d{1,2}\s*-\s*\d{1,2}")


def _safe_eval(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 10 or abs(a) > 1e9):
                raise ValueError("幂过大")
            return float(_BINOPS[type(node.op)](a, b))
        raise ValueError("表达式含不允许的节点")

    return ev(tree)


def _calc_extract(q: str) -> dict | None:
    q = normalize(q)
    best = ""
    for m in _EXPR_RE.finditer(q):
        c = m.group().strip()
        if _DATE_LIKE.search(c) or len(c) > 80:
            continue
        digits = len(re.findall(r"\d", c))
        if digits < 2 and "π" not in c:
            continue
        strong = any(ch in c for ch in "+*/()%") or (c.count("-") >= 1 and not _DATE_LIKE.fullmatch(c.strip()))
        if not strong:
            continue
        if len(c) > len(best):
            best = c
    if not best:
        return None
    try:
        _safe_eval(best.replace("π", "3.141592653589793"))
    except Exception:
        return None
    return {"expr": best}


def _calc_run(args: dict, ctx: Context) -> ToolResult:
    expr = args["expr"]
    try:
        value = _safe_eval(expr.replace("π", "3.141592653589793"))
        if not math.isfinite(value):
            raise ValueError("非有限值")
    except Exception as exc:  # noqa: BLE001
        return ToolResult(False, "calc", args=args, steps=[f"求值失败: {exc}"])
    shown = expr.replace("3.141592653589793", "π")
    return ToolResult(
        ok=True, tool="calc", answer=f"{shown} = {fmt_num(value)}",
        evidence=[f"可复算表达式: {shown} = {fmt_num(value)}"],
        steps=["抽取算式", "AST 白名单校验（仅数字与 + - * / % ** ()）", "逐节点求值"],
        confidence=0.99, args=args,
    )


# ---------------------------------------------------------------- percent

_P1 = re.compile(r"(\d+(?:\.\d+)?)\s*的\s*(\d+(?:\.\d+)?)\s*%")
_P2 = re.compile(r"(\d+(?:\.\d+)?)\s*(?:占|除以|是)\s*(\d+(?:\.\d+)?)\s*的?\s*(?:百分之几|百分之多少|几成|占比|比例|百分之)")
_P3 = re.compile(r"从\s*(\d+(?:\.\d+)?)\s*(?:涨|增长|升|增加|降|下降|减少|变|到|至|为)*\s*(?:到|至|为)?\s*(\d+(?:\.\d+)?)")
_P4 = re.compile(r"(\d+(?:\.\d+)?)\s*元?[^，。]{0,6}?打\s*(\d+(?:\.\d+)?)\s*折")


def _percent_extract(q: str) -> dict | None:
    q = normalize(q)
    m = _P1.search(q)
    if m:
        return {"mode": "of", "a": float(m.group(1)), "b": float(m.group(2))}
    m = _P4.search(q)
    if m:
        return {"mode": "discount", "a": float(m.group(1)), "b": float(m.group(2))}
    m = _P2.search(q)
    if m and float(m.group(2)) != 0:
        return {"mode": "ratio", "a": float(m.group(1)), "b": float(m.group(2))}
    m = _P3.search(q)
    if m and float(m.group(1)) != 0:
        return {"mode": "change", "a": float(m.group(1)), "b": float(m.group(2))}
    return None


def _percent_run(args: dict, ctx: Context) -> ToolResult:
    a, b, mode = args["a"], args["b"], args["mode"]
    if mode == "of":
        v = a * b / 100
        answer, formula = f"{fmt_num(a)} 的 {fmt_num(b)}% = {fmt_num(v)}", f"{a} × {b} ÷ 100"
    elif mode == "ratio":
        v = a / b * 100
        answer, formula = f"{fmt_num(a)} 占 {fmt_num(b)} 的 {fmt_num(v)}%", f"{a} ÷ {b} × 100"
    elif mode == "change":
        v = (b - a) / a * 100
        word = "增长" if v >= 0 else "下降"
        answer, formula = f"从 {fmt_num(a)} 到 {fmt_num(b)}：{word} {fmt_num(abs(v))}%", f"({b} - {a}) ÷ {a} × 100"
    else:
        v = a * b / 10
        answer, formula = f"{fmt_num(a)} 打 {fmt_num(b)} 折 = {fmt_num(v)}", f"{a} × {b} ÷ 10"
    return ToolResult(
        ok=True, tool="percent", answer=answer,
        evidence=[f"可复算公式: {formula} = {fmt_num(v)}"],
        steps=["识别百分比句式", "按固定公式求值"], confidence=0.97, args=args,
    )


# ---------------------------------------------------------------- unit

_UNITS = {
    "mm": ("length", 0.001), "毫米": ("length", 0.001),
    "cm": ("length", 0.01), "厘米": ("length", 0.01),
    "m": ("length", 1.0), "米": ("length", 1.0),
    "km": ("length", 1000.0), "公里": ("length", 1000.0), "千米": ("length", 1000.0),
    "里": ("length", 500.0), "英里": ("length", 1609.344),
    "英尺": ("length", 0.3048), "英寸": ("length", 0.0254),
    "mg": ("mass", 1e-6), "g": ("mass", 0.001), "克": ("mass", 0.001),
    "kg": ("mass", 1.0), "千克": ("mass", 1.0), "公斤": ("mass", 1.0),
    "t": ("mass", 1000.0), "吨": ("mass", 1000.0),
    "斤": ("mass", 0.5), "两": ("mass", 0.05), "磅": ("mass", 0.45359237),
    "ms": ("time", 0.001), "s": ("time", 1.0), "秒": ("time", 1.0),
    "min": ("time", 60.0), "分钟": ("time", 60.0),
    "h": ("time", 3600.0), "小时": ("time", 3600.0),
    "天": ("time", 86400.0), "日": ("time", 86400.0), "周": ("time", 604800.0),
    "b": ("data", 1.0), "字节": ("data", 1.0), "kb": ("data", 1024.0),
    "mb": ("data", 1024.0 ** 2), "gb": ("data", 1024.0 ** 3), "tb": ("data", 1024.0 ** 4),
}
_UNIT_PAT = "|".join(sorted((re.escape(k) for k in _UNITS), key=len, reverse=True))
_U2 = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT_PAT})\s*(?:等于|换算成?|转成|转换为|换成|折合|是|=>?|到|为)?\s*(?:多少\s*)?({_UNIT_PAT})", re.I)
_TEMP_PAT = r"℃|摄氏度|℉|华氏度|[CFK]|开尔文"
_T2 = re.compile(rf"(\d+(?:\.\d+)?)\s*({_TEMP_PAT})\s*(?:等于|换算成|转成|是|为|到)\s*(?:多少\s*)?({_TEMP_PAT})", re.I)


def _canon_unit(u: str) -> str:
    return u.lower() if re.fullmatch(r"[a-z]+", u, re.I) else u


def _unit_extract(q: str) -> dict | None:
    q = normalize(q)
    m = _T2.search(q)
    if m:
        return {"temp": True, "a": float(m.group(1)), "src": m.group(2), "dst": m.group(3)}
    m = _U2.search(q)
    if m:
        s, d = _canon_unit(m.group(2)), _canon_unit(m.group(3))
        if s in _UNITS and d in _UNITS and _UNITS[s][0] == _UNITS[d][0]:
            return {"temp": False, "a": float(m.group(1)), "src": s, "dst": d,
                    "src_show": m.group(2), "dst_show": m.group(3)}
    return None


def _temp_convert(v: float, s: str, d: str) -> float | None:
    def to_c(x, u):
        if u in ("℃", "摄氏度", "c"):
            return x
        if u in ("℉", "华氏度", "f"):
            return (x - 32) * 5 / 9
        if u in ("k", "开尔文"):
            return x - 273.15
        return None
    def from_c(x, u):
        if u in ("℃", "摄氏度", "c"):
            return x
        if u in ("℉", "华氏度", "f"):
            return x * 9 / 5 + 32
        if u in ("k", "开尔文"):
            return x + 273.15
        return None
    c = to_c(v, s.lower())
    return None if c is None else from_c(c, d.lower())


def _unit_run(args: dict, ctx: Context) -> ToolResult:
    a = args["a"]
    if args["temp"]:
        v = _temp_convert(a, args["src"], args["dst"])
        if v is None:
            return ToolResult(False, "unit", args=args)
        formula = f"({a} {args['src']}) → 摄氏度 → {args['dst']}"
    else:
        s, d = args["src"], args["dst"]
        fs, fd = _UNITS[s][1], _UNITS[d][1]
        v = a * fs / fd
        formula = f"{a} × {fmt_num(fs)} ÷ {fmt_num(fd)}"
    src_show, dst_show = args.get("src_show", args["src"]), args.get("dst_show", args["dst"])
    answer = f"{fmt_num(a)} {src_show} = {fmt_num(v)} {dst_show}"
    return ToolResult(
        ok=True, tool="unit", answer=answer,
        evidence=[f"换算基准: 1 {src_show} = {fmt_num(_UNITS[args['src']][1] / _UNITS[args['dst']][1]) if not args['temp'] else '经摄氏度中转'} {dst_show}",
                  f"可复算式: {formula} = {fmt_num(v)}"],
        steps=["识别源/目标单位", "查本地单位基准表", "按同量纲比例求值"],
        confidence=0.98, args=args,
    )


# ---------------------------------------------------------------- date

_WEEK = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
_ISO = r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?"
_D_WEEK = re.compile(rf"{_ISO}")
_D_RANGE = re.compile(rf"{_ISO}\s*(?:到|至|~|-|—)\s*{_ISO}\s*(?:相差|差|间隔)?\s*(?:多少|几)?\s*天")
_D_OFFSET = re.compile(r"(\d+)\s*(?:天|日)\s*(?:之)?后")
_D_LEFT = re.compile(rf"(?:距离|距|离)\s*{_ISO}\s*(?:还有|还剩)?\s*(?:多少|几)?\s*天")


def _mk_date(y, m, d) -> dt.date | None:
    try:
        return dt.date(int(y), int(m), int(d))
    except ValueError:
        return None


def _date_extract(q: str) -> dict | None:
    q = normalize(q)
    m = _D_RANGE.search(q)
    if m:
        a, b = _mk_date(*m.group(1, 2, 3)), _mk_date(*m.group(4, 5, 6))
        if a and b:
            return {"mode": "range", "a": a, "b": b}
    m = _D_LEFT.search(q)
    if m:
        d = _mk_date(*m.group(1, 2, 3))
        if d:
            return {"mode": "left", "a": dt.date.today(), "b": d}
    m = _D_OFFSET.search(q)
    if m:
        return {"mode": "offset", "n": int(m.group(1)), "a": dt.date.today()}
    m = _D_WEEK.search(q)
    if m and ("星期" in q or "周几" in q or "礼拜" in q):
        d = _mk_date(*m.group(1, 2, 3))
        if d:
            return {"mode": "weekday", "a": d}
    if re.search(r"(今天|今日|明天|明日|后天|现在|当前).{0,6}(星期|周几|礼拜|几号|日期)", q) or \
       re.search(r"(星期|周几|礼拜|几号|日期).{0,6}(今天|今日|明天|明日|后天)", q):
        delta = 2 if "后天" in q else (1 if ("明天" in q or "明日" in q) else 0)
        return {"mode": "today", "a": dt.date.today() + dt.timedelta(days=delta)}
    return None


def _date_run(args: dict, ctx: Context) -> ToolResult:
    mode, today = args["mode"], dt.date.today()
    if mode == "weekday":
        d = args["a"]
        answer = f"{d.isoformat()} 是 {_WEEK[d.weekday()]}"
        steps = ["解析日期", "date.weekday() 取星期索引"]
    elif mode == "range":
        n = abs((args["b"] - args["a"]).days)
        answer = f"{args['a'].isoformat()} 到 {args['b'].isoformat()} 相差 {n} 天"
        steps = ["解析两个日期", "date 相减取绝对值"]
    elif mode == "left":
        n = (args["b"] - args["a"]).days
        answer = (f"距离 {args['b'].isoformat()} 还有 {n} 天" if n >= 0
                  else f"{args['b'].isoformat()} 已过去 {-n} 天")
        steps = ["以系统日期为基准", "目标日期减基准日期"]
    elif mode == "offset":
        d = args["a"] + dt.timedelta(days=args["n"])
        answer = f"今天 {args['a'].isoformat()} 的 {args['n']} 天后是 {d.isoformat()}（{_WEEK[d.weekday()]}）"
        steps = ["以系统日期为基准", "timedelta 加天数"]
    else:
        d = args["a"]
        answer = f"{d.isoformat()} 是 {_WEEK[d.weekday()]}"
        steps = ["以系统日期为基准", "date.weekday() 取星期索引"]
    return ToolResult(
        ok=True, tool="date", answer=answer,
        evidence=[f"基准日（系统）: {today.isoformat()}", f"可复算: {answer}"],
        steps=steps, confidence=0.98, args=args,
    )


# ---------------------------------------------------------------- lookup

def _lookup_extract(q: str) -> dict | None:
    return {"terms": set(cut(clean_text(q)))} if re.search(r"是什么|定义|约束|清单|版本|不能用|用什么|支持|原则|如何|怎么", q) else None


def _lookup_run(args: dict, ctx: Context) -> ToolResult:
    terms = args["terms"]
    if not terms:
        return ToolResult(False, "lookup", args=args)
    best, best_hit = None, 0
    for doc in ctx.docs:
        if doc.get("kind") != "table":
            continue
        keys = set(cut(doc.get("title", "") + " " + doc["text"]))
        hit = len(terms & keys)
        if hit > best_hit:
            best, best_hit = doc, hit
    if not best or best_hit == 0:
        return ToolResult(False, "lookup", args=args)
    return ToolResult(
        ok=True, tool="lookup", answer=best["text"],
        evidence=[f"查表命中: {best.get('title', '')} @ {best.get('source', '内置知识卡')}"],
        steps=["本地知识卡表按切词交集打分", "取命中数最高条目"],
        confidence=min(0.95, 0.6 + 0.1 * best_hit), args={},
    )


# ---------------------------------------------------------------- retrieve

def _retrieve_extract(q: str) -> dict | None:
    return {"query": clean_text(q)} if len(clean_text(q)) >= 2 else None


def _retrieve_run(args: dict, ctx: Context, min_score: float = 1.0) -> ToolResult:
    hits = ctx.index.search(args["query"], top_k=3)
    if not hits or hits[0]["score"] < min_score:
        return ToolResult(False, "retrieve", args=args,
                          steps=["BM25 召回", "最高分低于阈值，拒绝编造"])
    best = hits[0]
    doc = best["doc"]
    text = doc["text"]
    if len(text) > 220:
        text = text[:220] + "…"
    src = f"[{doc.get('title', '语料')}] {doc.get('source', '未知来源')}"
    return ToolResult(
        ok=True, tool="retrieve", answer=text,
        evidence=[f"来源: {src}",
                  f"BM25={best['score']} · 命中词: {'/'.join(best['matched'][:6])}",
                  f"doc_id={doc.get('doc_id', '-')}"],
        steps=[f"切词: {'jieba' if has_jieba() else '字符bigram降级'}",
               "BM25 倒排召回 Top3", "抽取原文作答（不生成）"],
        confidence=min(0.92, 0.4 + best["score"] / 8), args=args,
    )


# ---------------------------------------------------------------- 路由打分

def _score_calc(q):
    return (3.0 if _calc_extract(q) else 0.0) + (0.4 if re.search(r"计算|算一下|等于多少|求|几", q) else 0.0)

def _score_percent(q):
    return (3.0 if _percent_extract(q) else 0.0) + (0.5 if "百分之" in q or "%" in q else 0.0)

def _score_unit(q):
    return (3.0 if _unit_extract(q) else 0.0) + (0.4 if re.search(r"换算|等于多少|折合|转成", q) else 0.0)

def _score_date(q):
    return (3.0 if _date_extract(q) else 0.0) + (0.5 if re.search(r"星期|周几|天后|相差|还有多少天", q) else 0.0)

def _score_lookup(q):
    return 1.2 if re.search(r"是什么|定义|约束|清单|版本|不能用|用什么|支持|原则", q) else 0.0

def _score_retrieve(q):
    return 0.6  # 永远兜底，但优先级最低


TOOLS: list[ToolSpec] = [
    ToolSpec("calc", "安全求值四则/幂/取模表达式", _score_calc, _calc_extract, _calc_run),
    ToolSpec("percent", "百分比、占比、涨跌幅、折扣", _score_percent, _percent_extract, _percent_run),
    ToolSpec("unit", "长度/质量/时间/数据量/温度换算", _score_unit, _unit_extract, _unit_run),
    ToolSpec("date", "星期、日期差、N天后、倒计时", _score_date, _date_extract, _date_run),
    ToolSpec("lookup", "本地知识卡查表", _score_lookup, _lookup_extract, _lookup_run),
    ToolSpec("retrieve", "BM25 语料检索 + 抽取式作答（带出处）", _score_retrieve, _retrieve_extract, _retrieve_run),
]
TOOL_MAP = {t.name: t for t in TOOLS}


def list_tools() -> list[str]:
    return [f"{t.name} — {t.desc}" for t in TOOLS]
