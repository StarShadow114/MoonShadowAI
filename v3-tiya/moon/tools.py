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
from .tokenizer import STOP, cut, has_jieba

# ---------------------------------------------------------------- 公共：语言检测
_EN_ASK = re.compile(
    r"\b(who|what|why|how|when|where|explain|describe|define|tell|talk|introduce|"
    r"compare|difference|do you|can you|are you|is it|does it)\b", re.I)


def detect_lang(q: str) -> str:
    """粗粒度判断问句语言，用于选语料的中文/英文应答文本。

    中文动词结构（"介绍一下 MoonShadowAI"）优先判中文，别被专名里的
    ASCII 字母带偏；纯英文疑问词开头才判英文。
    """
    cjk = sum("\u4e00" <= ch <= "\u9fff" for ch in q)
    letters = sum(ch.isascii() and ch.isalpha() for ch in q)
    nonspace = sum(not ch.isspace() for ch in q) or 1
    if cjk >= 2:
        return "zh"
    if letters / nonspace > 0.55 or _EN_ASK.search(q):
        return "en"
    return "zh"


def _kw_hit(q: str, keywords: list[str]) -> str:
    """双语关键词最长匹配；英文要求词边界，避免 'hi' 命中 'this'。"""
    best = ""
    for kw in keywords:
        k = kw.lower().strip()
        if len(k) < 2:
            continue
        if k.isascii():
            if re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", q):
                if len(k) > len(best):
                    best = k
        elif k in q and len(k) > len(best):
            best = k
    return best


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
    value: float | None = None          # 链式：可供下一步注入的数值结果
    final: str | None = None            # 非十进制结果（如 FF）的展示文本


@dataclass
class Context:
    index: BM25Index
    docs: list[dict]
    live_facts: dict[str, float] = field(default_factory=dict)
    compiled_facts: list[tuple[str, float, dict]] = field(default_factory=list)
    dialog_docs: list[dict] = field(default_factory=list)
    dialog_index: BM25Index | None = None      # 对话卡独立索引，不污染主检索下限
    provider: object | None = None             # ModelProvider（云端神经网络缝）
    history: list[tuple[str, str]] = field(default_factory=list)  # 当前会话轮次

    def facts(self) -> list[tuple[str, float, dict]]:
        """合并语料事实、运行时活事实与 CI 编译事实（后者带原始出处）。"""
        out: list[tuple[str, float, dict]] = []
        for doc in self.docs:
            for key, value in (doc.get("facts") or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out.append((key, float(value), doc))
        live_doc = {"title": "运行时指标", "source": "FatFishHarness 运行时派生",
                    "doc_id": "live-runtime"}
        out.extend((k, float(v), live_doc) for k, v in self.live_facts.items())
        out.extend(self.compiled_facts)
        return out


@dataclass
class ToolSpec:
    name: str
    desc: str
    score: Callable[[str], float]
    extract: Callable[..., dict | None]      # (q, prev=None)
    run: Callable[[dict, Context], ToolResult]

    def call(self, query: str, ctx: Context, prev: float | None = None) -> ToolResult | None:
        args = self.extract(query, prev)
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
_CHAIN_OP = re.compile(
    r"(?:^|[\s，,、])(?:再|又|然后|接着|随后|最后|之后)?\s*"
    r"(加上去|加上|加|减去|减|乘以|乘|除以|平方|乘方|取余|模)\s*"
    r"(\d+(?:\.\d+)?)\s*"
    r"(?:米|公里|千米|元|斤|公斤|个|次|倍|%|％|天|小时|分钟|秒|MB|GB|字节)?",
    re.I)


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


def _calc_extract(q: str, prev: float | None = None) -> dict | None:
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
    if best:
        try:
            _safe_eval(best.replace("π", "3.141592653589793"))
        except Exception:
            return None
        return {"expr": best}
    # 链式步：段里只有"加 500 米 / 除以 4"这类动作，数值来自上一步结果
    if prev is None:
        return None
    m = _CHAIN_OP.search(q)
    if not m:
        return None
    verb, num = m.group(1), float(m.group(2))
    ops = {"加": "+", "加上": "+", "加上去": "+", "减": "-", "减去": "-",
           "乘": "*", "乘以": "*", "除以": "/", "取余": "%", "模": "%"}
    expr = (f"({fmt_num(prev)}) ** 2" if verb in ("平方", "乘方")
            else f"({fmt_num(prev)}) {ops.get(verb, '+')} {fmt_num(num)}")
    try:
        _safe_eval(expr)
    except Exception:
        return None
    return {"expr": expr, "chained": True, "prev": prev}


def _calc_run(args: dict, ctx: Context) -> ToolResult:
    expr = args["expr"]
    try:
        value = _safe_eval(expr.replace("π", "3.141592653589793"))
        if not math.isfinite(value):
            raise ValueError("非有限值")
    except Exception as exc:  # noqa: BLE001
        return ToolResult(False, "calc", args=args, steps=[f"求值失败: {exc}"])
    shown = expr.replace("3.141592653589793", "π")
    evidence = [f"可复算表达式: {shown} = {fmt_num(value)}"]
    steps = ["抽取算式", "AST 白名单校验（仅数字与 + - * / % ** ()）", "逐节点求值"]
    if args.get("chained"):
        evidence.insert(0, f"承接上一步结果: {fmt_num(args['prev'])}")
        steps.insert(0, "注入 $prev")
    return ToolResult(
        ok=True, tool="calc", answer=f"{shown} = {fmt_num(value)}",
        evidence=evidence, steps=steps,
        confidence=0.99, args=args, value=value,
    )


# ---------------------------------------------------------------- percent

_P1 = re.compile(r"(\d+(?:\.\d+)?)\s*的\s*(\d+(?:\.\d+)?)\s*%")
_P2 = re.compile(r"(\d+(?:\.\d+)?)\s*(?:占|除以|是)\s*(\d+(?:\.\d+)?)\s*的?\s*(?:百分之几|百分之多少|几成|占比|比例|百分之)")
_P3 = re.compile(r"从\s*(\d+(?:\.\d+)?)\s*(?:涨|增长|升|增加|降|下降|减少|变|到|至|为)*\s*(?:到|至|为)?\s*(\d+(?:\.\d+)?)")
_P4 = re.compile(r"(\d+(?:\.\d+)?)\s*元?[^，。]{0,6}?打\s*(\d+(?:\.\d+)?)\s*折")


def _percent_extract(q: str, prev: float | None = None) -> dict | None:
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
        steps=["识别百分比句式", "按固定公式求值"], confidence=0.97, args=args, value=v,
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


def _unit_extract(q: str, prev: float | None = None) -> dict | None:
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
        confidence=0.98, args=args, value=v,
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


def _date_extract(q: str, prev: float | None = None) -> dict | None:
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
    chain_value: float | None = None
    if mode == "weekday":
        d = args["a"]
        answer = f"{d.isoformat()} 是 {_WEEK[d.weekday()]}"
        steps = ["解析日期", "date.weekday() 取星期索引"]
    elif mode == "range":
        n = abs((args["b"] - args["a"]).days)
        chain_value = float(n)
        answer = f"{args['a'].isoformat()} 到 {args['b'].isoformat()} 相差 {n} 天"
        steps = ["解析两个日期", "date 相减取绝对值"]
    elif mode == "left":
        n = (args["b"] - args["a"]).days
        chain_value = float(n)
        answer = (f"距离 {args['b'].isoformat()} 还有 {n} 天" if n >= 0
                  else f"{args['b'].isoformat()} 已过去 {-n} 天")
        steps = ["以系统日期为基准", "目标日期减基准日期"]
    elif mode == "offset":
        d = args["a"] + dt.timedelta(days=args["n"])
        chain_value = float(args["n"])
        answer = f"今天 {args['a'].isoformat()} 的 {args['n']} 天后是 {d.isoformat()}（{_WEEK[d.weekday()]}）"
        steps = ["以系统日期为基准", "timedelta 加天数"]
    else:
        d = args["a"]
        answer = f"{d.isoformat()} 是 {_WEEK[d.weekday()]}"
        steps = ["以系统日期为基准", "date.weekday() 取星期索引"]
    return ToolResult(
        ok=True, tool="date", answer=answer,
        evidence=[f"基准日（系统）: {today.isoformat()}", f"可复算: {answer}"],
        steps=steps, confidence=0.98, args=args, value=chain_value,
    )


# ---------------------------------------------------------------- lookup

def _lookup_extract(q: str, prev: float | None = None) -> dict | None:
    if not re.search(r"是什么|定义|约束|清单|版本|不能用|用什么|支持|原则|如何|怎么", q):
        return None
    # 单字不带判别力：bigram 降级路径下会让任意知识卡都"命中"
    return {"terms": {t for t in cut(clean_text(q)) if len(t) >= 2},
            "query": clean_text(q)}


def _lookup_run(args: dict, ctx: Context) -> ToolResult:
    terms = args["terms"]
    if not terms:
        return ToolResult(False, "lookup", args=args)
    best, best_score = None, 0.0
    q = args.get("query", "").lower()
    for doc in ctx.docs:
        if doc.get("kind") != "table":
            continue
        keys = {t for t in cut(doc.get("title", "") + " " + doc["text"]) if len(t) >= 2}
        # 关键词子串匹配不依赖切词实现，两条路径口径一致；
        # 切词交集作补充，避免专名（项目名等）把判别词压过去。
        kw_hit = sum(3 for k in doc.get("keywords", []) if k.lower() in q)
        score = kw_hit + len(terms & keys)
        if score > best_score:
            best, best_score = doc, score
    if not best or best_score == 0:
        return ToolResult(False, "lookup", args=args)
    return ToolResult(
        ok=True, tool="lookup", answer=best["text"],
        evidence=[f"查表命中: {best.get('title', '')} @ {best.get('source', '内置知识卡')}"],
        steps=["本地知识卡表按关键词+切词交集打分", "取得分最高条目"],
        confidence=min(0.95, 0.6 + 0.05 * best_score), args={},
    )


# ---------------------------------------------------------------- retrieve

def _retrieve_extract(q: str, prev: float | None = None) -> dict | None:
    return {"query": clean_text(q)} if len(clean_text(q)) >= 2 else None


def _retrieve_run(args: dict, ctx: Context) -> ToolResult:
    floor = ctx.index.confidence_floor()
    hits = ctx.index.search(args["query"], top_k=3)
    if not hits or hits[0]["score"] < floor:
        return ToolResult(False, "retrieve", args=args,
                          steps=["BM25 召回", f"最高分低于自适应下限 {floor}，拒绝编造"])
    # 纯单字命中不构成证据：bigram 降级路径下任何中文句子都能撞上单字。
    if not any(len(t) >= 2 for t in hits[0]["matched"]):
        return ToolResult(False, "retrieve", args=args,
                          steps=["BM25 召回", "命中词全为单字，视为无信息量，拒绝作答"])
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


# ---------------------------------------------------------------- base（进制）

_BASE_NAMES = {"二进制": 2, "2进制": 2, "bin": 2, "十进制": 10, "10进制": 10,
               "dec": 10, "十六进制": 16, "16进制": 16, "hex": 16,
               "八进制": 8, "8进制": 8, "oct": 8}
_BASE_LABEL = {2: "二进制", 8: "八进制", 10: "十进制", 16: "十六进制"}
_BN = "|".join(_BASE_NAMES)
_BASE_RE = re.compile(
    rf"(?:把\s*)?(0[xX][0-9a-fA-F]+|\d+)\s*({_BN})?\s*"
    rf"(?:转(?:成|换(?:成|为)?|为)|换成|变成|=>)\s*({_BN})", re.I)
_BASE_DST_RE = re.compile(rf"(?:转(?:成|换(?:成|为)?|为)|换成|变成|=>)\s*({_BN})", re.I)


def _base_name(s: str) -> int | None:
    return _BASE_NAMES.get(s.lower())


def _base_extract(q: str, prev: float | None = None) -> dict | None:
    m = _BASE_RE.search(q)
    if m:
        token, hint, dst = m.group(1), m.group(2), m.group(3)
        base = 16 if token.lower().startswith("0x") else (_base_name(hint) if hint else 10)
        try:
            value = int(token, base)
        except ValueError:
            return None
        return {"token": token, "value": value, "src_base": base, "dst_base": _base_name(dst)}
    # 链式："再转成二进制" —— 承接上一步十进制数值
    if prev is not None and abs(prev - round(prev)) < 1e-9:
        m2 = _BASE_DST_RE.search(q)
        if m2:
            return {"token": fmt_num(prev), "value": int(round(prev)), "src_base": 10,
                    "dst_base": _base_name(m2.group(1)), "chained": True}
    return None


def _base_run(args: dict, ctx: Context) -> ToolResult:
    v, b = args["value"], args["dst_base"]
    shown = {2: lambda x: bin(x)[2:], 8: lambda x: oct(x)[2:],
             16: lambda x: hex(x)[2:].upper(), 10: str}[b](v)
    answer = f"{args['token']} 转{_BASE_LABEL[b]} = {shown}"
    evidence = [f"可复算: int({args['token']}, {args['src_base']}) = {v} → {_BASE_LABEL[b]} 表示 {shown}"]
    if args.get("chained"):
        evidence.insert(0, f"承接上一步结果: {v}")
    return ToolResult(ok=True, tool="base", answer=answer, evidence=evidence,
                      steps=["识别源进制", "十进制中转", "格式化目标进制"],
                      confidence=0.99, args=args, value=float(v), final=shown)


# ---------------------------------------------------------------- gcdlcm

_G_RE = re.compile(r"(\d+)\s*(?:和|与|,|，|、)\s*(\d+)\s*(?:的)?\s*(最大公约数|最小公倍数|公约数|公倍数|gcd|lcm)", re.I)


def _gcdlcm_extract(q: str, prev: float | None = None) -> dict | None:
    m = _G_RE.search(q)
    if not m:
        return None
    kind = "lcm" if ("最小公倍数" in m.group(3) or "公倍数" in m.group(3)
                     or m.group(3).lower() == "lcm") else "gcd"
    return {"a": int(m.group(1)), "b": int(m.group(2)), "kind": kind}


def _gcdlcm_run(args: dict, ctx: Context) -> ToolResult:
    a, b = args["a"], args["b"]
    g = math.gcd(a, b)
    v = g if args["kind"] == "gcd" else (abs(a * b) // g if g else 0)
    label = "最大公约数" if args["kind"] == "gcd" else "最小公倍数"
    return ToolResult(
        ok=True, tool="gcdlcm", answer=f"{a} 和 {b} 的{label} = {v}",
        evidence=[f"可复算: gcd({a},{b})={g}" + (f" · lcm=|{a}×{b}|÷{g}={v}" if args["kind"] == "lcm" else "")],
        steps=["抽取两个整数", "math.gcd", "最小公倍数按 |a×b|÷gcd 求得"],
        confidence=0.99, args=args, value=float(v),
    )


# ---------------------------------------------------------------- stat

_STAT_WORDS = ("平均数", "平均值", "均值", "中位数", "总和", "求和", "最大值", "最小值", "方差")


def _stat_extract(q: str, prev: float | None = None) -> dict | None:
    kind = next((w for w in _STAT_WORDS if w in q), None)
    if not kind:
        return None
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", re.sub(r"\d{4}-\d{1,2}-\d{1,2}", "", q))]
    if len(nums) < 2:
        if prev is not None and len(nums) == 1:
            nums = [prev, nums[0]]
        else:
            return None
    if len(nums) > 20:
        nums = nums[:20]
    return {"nums": nums, "kind": kind}


def _stat_run(args: dict, ctx: Context) -> ToolResult:
    nums, kind = args["nums"], args["kind"]
    s = sorted(nums)
    n = len(nums)
    if kind in ("总和", "求和"):
        v = sum(nums)
    elif kind == "最大值":
        v = s[-1]
    elif kind == "最小值":
        v = s[0]
    elif kind == "中位数":
        v = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    elif kind == "方差":
        mean = sum(nums) / n
        v = sum((x - mean) ** 2 for x in nums) / n
    else:
        v = sum(nums) / n
    data = ", ".join(fmt_num(x) for x in nums)
    return ToolResult(
        ok=True, tool="stat", answer=f"[{data}] 的{kind} = {fmt_num(v)}",
        evidence=[f"可复算: 样本 n={n} · 序列 {data} · {kind}公式 → {fmt_num(v)}"],
        steps=["抽取数列", "按统计量公式求值"],
        confidence=0.98, args=args, value=v,
    )


# ---------------------------------------------------------------- speed（路程/速度/时间）

_SP_V = re.compile(r"(?:时速|速度|车速|每小时)\s*(?:是|为|按|以)?\s*(\d+(?:\.\d+)?)", re.I)
_SP_T = re.compile(r"(\d+(?:\.\d+)?)\s*(小时|钟头|分钟|秒|h\b|min)", re.I)
_SP_D = re.compile(r"(\d+(?:\.\d+)?)\s*(公里|千米|米|km\b|m\b)(?![/a-zA-Z])", re.I)
_SP_CTX = re.compile(r"时速|速度|每小时|跑|行驶|车速|要多久|几小时|多少公里|多少米", re.I)


def _speed_extract(q: str, prev: float | None = None) -> dict | None:
    if not _SP_CTX.search(q):
        return None
    found: dict[str, tuple[float, tuple[int, int]]] = {}
    for pat, cat in ((_SP_V, "v"), (_SP_T, "t"), (_SP_D, "d")):
        m = pat.search(q)
        if m:
            found[cat] = (float(m.group(1)), m.span(1))
    # 同一个数字被两个类别复用时，优先保留更具体的 v/t
    seen: dict[tuple[int, int], str] = {}
    for cat in ("v", "t", "d"):
        if cat in found:
            span = found[cat][1]
            if span in seen:
                del found[cat]
            else:
                seen[span] = cat
    if len(found) != 2:
        return None
    known = {k: v[0] for k, v in found.items()}
    missing = ({"v", "t", "d"} - set(known)).pop()
    tm = _SP_T.search(q)
    t_factor = (1 / 60 if tm and tm.group(2) in ("分钟", "min") else
                1 / 3600 if tm and tm.group(2) == "秒" else 1.0)
    return {"known": known, "missing": missing, "t_factor": t_factor}


def _speed_run(args: dict, ctx: Context) -> ToolResult:
    k, miss, f = args["known"], args["missing"], args["t_factor"]
    if miss == "d":
        result_value = k.get("v", 0) * k.get("t", 0) * f
        answer = f"时速 {fmt_num(k['v'])} km/h × {fmt_num(k['t'])} 单位时间 = {fmt_num(result_value)} 公里"
        formula = (f"s = v × t = {fmt_num(k['v'])} × {fmt_num(k['t'])}"
                   + (f" × {fmt_num(f)}" if f != 1 else ""))
    elif miss == "v":
        t = k.get("t", 0) * f
        if t == 0:
            return ToolResult(False, "speed", args=args)
        result_value = k.get("d", 0) / t
        answer = f"{fmt_num(k['d'])} 公里 ÷ {fmt_num(t)} 小时 = 时速 {fmt_num(result_value)} km/h"
        formula = f"v = s ÷ t = {fmt_num(k['d'])} ÷ {fmt_num(t)}"
    else:
        v = k.get("v", 0)
        if v == 0:
            return ToolResult(False, "speed", args=args)
        result_value = k.get("d", 0) / v
        answer = f"{fmt_num(k['d'])} 公里 ÷ 时速 {fmt_num(v)} km/h = {fmt_num(result_value)} 小时"
        formula = f"t = s ÷ v = {fmt_num(k['d'])} ÷ {fmt_num(v)}"
    return ToolResult(ok=True, tool="speed", answer=answer,
                      evidence=[f"可复算: {formula}"],
                      steps=["识别已知两项", "按 s=v×t 求未知量"],
                      confidence=0.95, args=args, value=result_value)


# ---------------------------------------------------------------- fact（语料事实 → 求解器）

_FACT_WORDS = ("多少", "几个", "几道", "几条", "数量", "数值", "总计", "共")
# 事实名集中登记：engine 的活事实与语料 facts 都从这里派生，避免两处漂移
FACT_KEYS = (
    "已注册工具数", "内置知识卡数", "对话卡数", "插件数", "检索置信下限", "工具调用预算", "词表规模",
    "主版本号", "求解器禁用框架数",
)


def _fact_extract(q: str, prev: float | None = None) -> dict | None:
    # 命中事实名（链首片段靠这条）、或带事实问法词，才允许调用；
    # 其余问句不抢路由，交给求解器/检索。
    if any(k in q for k in FACT_KEYS) or any(w in q for w in _FACT_WORDS):
        return {"query": q.lower()}
    return None


def _fact_run(args: dict, ctx: Context) -> ToolResult:
    q = args["query"]
    best: tuple[str, float, dict, int] | None = None
    for key, value, doc in ctx.facts():
        score = 0
        if key.lower() in q:
            score = 100 + len(key)          # 事实名完整出现，最强信号
        else:
            # 关键词/标题的子串命中兜底，要求至少 2 字
            for kw in doc.get("keywords", []):
                if len(kw) >= 2 and kw.lower() in q:
                    score = max(score, 20 + len(kw))
            title = str(doc.get("title", "")).lower()
            if len(title) >= 2 and title in q:
                score = max(score, 30 + len(title))
        if score and (best is None or score > best[3]):
            best = (key, value, doc, score)
    if best is None:
        return ToolResult(False, "fact", args=args, steps=["扫描语料事实与活事实", "无明确命中"])
    key, value, doc, _ = best
    answer = f"{key} = {fmt_num(value)}"
    evidence = [
        f"来源: [{doc.get('title', '语料')}] {doc.get('source', '未知来源')}",
        f"事实字段: {key} = {fmt_num(value)} · doc_id={doc.get('doc_id', '-')}",
    ]
    return ToolResult(
        ok=True, tool="fact", answer=answer, evidence=evidence,
        steps=["扫描语料 facts 与运行时活事实", "按事实名/关键词最长命中打分", "抽出结构化数值"],
        confidence=0.94, args=args, value=value,
    )


# ---------------------------------------------------------------- chat（可溯源对话）

_CHAT_PAT = re.compile(
    r"你好|您好|嗨|哈喽|在吗|早上好|晚上好|你是谁|叫什么|介绍一下|你能干什么|"
    r"会什么|有什么能力|会聊天|陪我聊|聊会儿|说说话|闲聊|谢谢|多谢|感谢|辛苦|"
    r"再见|拜拜|回头聊|晚安|好累|心情不好|难过|好烦|压力|不开心|加油|鼓励|"
    r"聊点什么|随便聊|说点什么|讲两句|讲个笑话|说个段子|逗我|会不会瞎编|"
    r"幻觉|靠谱吗|还记得|上一轮|你记得|怎么实现|怎么做到的|原理|架构|离线|隐私|"
    r"断网|手机能跑|档位|学习|训练|做不到|局限|缺点|边界|FatFish|Harness|"
    r"怎么追问|hi\b|hello|thanks|bye|"
    r"who are you|what are you|your name|introduce yourself|what can you do|"
    r"can you chat|tell me a joke|do you remember|do you learn|how do you work|"
    r"what is fatfishharness|limitations|see you|good night|i'm tired", re.I)
_CHAT_ACTION = re.compile(
    r"(?:加|减|乘|除以|转成|换算|平方|取余|模)\s*(?:\d+(?:\.\d+)?|二进制|十六进制)|"
    r"再算一次|再来一遍|重算|重来|继续算")


# 查表/求解意图明确时，聊天让位给 lookup/retrieve/fact（知识卡定义更权威）
_CHAT_DEFER = re.compile(
    r"工具清单|是什么|定义|约束|清单|版本|不能用|用什么|支持|原则|已注册|"
    r"多少|几道|几条|等于|转成|换算|相差|计算|求解|求|数值|数量|占比|速度|星期")


def _chat_extract(q: str, prev: float | None = None) -> dict | None:
    if not _CHAT_PAT.search(q) or _CHAT_ACTION.search(q) or _CHAT_DEFER.search(q):
        return None
    return {"query": clean_text(q), "lang": detect_lang(q)}


def _chat_run(args: dict, ctx: Context) -> ToolResult:
    q = args["query"].lower()
    # 关键词最长匹配：对话卡自带明确的意图短语，比 BM25 更适合短句寒暄，
    # 且不依赖切词实现，high / low 两档口径天然一致。
    best: tuple[dict, str, float] | None = None
    for doc in ctx.dialog_docs:
        hit = _kw_hit(q, doc.get("keywords", []))
        if not hit:
            continue
        score = 3.0 * len(hit) + (2.0 if doc.get("title", "").lower() in q else 0.0)
        if best is None or score > best[2]:
            best = (doc, hit, score)
    if best is None or best[2] < 6.0:      # 至少 2 字关键词，单字不算证据
        return ToolResult(False, "chat", args=args,
                          steps=["对话卡关键词匹配", "无明确意图命中，不硬聊"])
    doc, hit, score = best
    # 独立 BM25 分数只作补充证据，不参与主判据
    bm = ""
    if ctx.dialog_index is not None:
        for h in ctx.dialog_index.search(args["query"], top_k=5):
            if h["doc"].get("doc_id") == doc.get("doc_id"):
                bm = f" · BM25={h['score']}"
                break
    body = doc.get("text_en") if args.get("lang") == "en" and doc.get("text_en") else doc["text"]
    return ToolResult(
        ok=True, tool="chat", answer=body,
        evidence=[
            f"来源: [{doc.get('title', '对话卡')}] {doc.get('source', '未知来源')}",
            f"对话意图命中: {hit} · intent={doc.get('intent', '-')} · "
            f"doc_id={doc.get('doc_id', '-')}{bm}",
        ],
        steps=["对话卡关键词最长匹配", "要求非单字命中",
               "抽取原文应答（措辞来自语料，不生成事实）"],
        confidence=min(0.94, 0.72 + score / 30), args=args,
    )


# ---------------------------------------------------------------- openqa（开放性问题）

# 英文术语 → 语料关键词的桥：语料卡以中文为主，英文开放性问句靠这张表对齐。
# 命中别名也算证据，会写进 evidence；表本身静态、可审计、可随语料扩充。
_TERM_ALIASES: dict[str, list[str]] = {
    "index": ["索引持久化", "BM25", "索引"],
    "bm25": ["BM25", "置信下限"],
    "inverted index": ["BM25", "索引持久化"],
    "bm25 index": ["BM25", "索引持久化"],
    "tokenizer": ["jieba", "档位"],
    "tokenization": ["jieba", "档位"],
    "jieba": ["jieba", "档位"],
    "bigram": ["置信下限", "档位"],
    "dictionary": ["档位", "词表"],
    "cold start": ["冷启动", "档位"],
    "confidence": ["置信下限"],
    "corpus": ["语料清洗规则", "语料"],
    "harness": ["FatFishHarness"],
    "plugin": ["插件"],
    "system prompt": ["系统提示词"],
    "architecture": ["架构", "FatFishHarness"],
    "offline": ["离线", "隐私"],
    "privacy": ["离线", "隐私"],
    "training": ["语料编译", "训练"],
    "fact": ["活事实", "检索与求解真正混合"],
    "profile": ["档位", "冷启动"],
}


# 开放性问句：不指向某个确定性工具，也不只是寒暄，要"讲清楚/解释/介绍"
_OPEN_INTENT = re.compile(
    r"介绍|解释|讲讲|谈谈|聊聊|说说|什么是|为何|为什么|原理|由来|区别|"
    r"怎么看|如何看待|是怎么|怎么工作|怎么回事|详细|展开|概述|总结|"
    r"\b(explain|describe|define|introduce|tell me about|talk about|"
    r"what is|what are|why|how does|how do|overview|summarize|difference|"
    r"compare|walk me through)\b", re.I)
# 明确可解/可查表的问句交给别的工具，开放问答不抢
_QA_DEFER = re.compile(
    r"工具清单|已注册|是多少|多少道|多少条|相差多少|等于多少|转成|换算成|"
    r"再乘以|再除以|再平方|\d+\s*[+\-*/]\s*\d+")


def _openqa_extract(q: str, prev: float | None = None) -> dict | None:
    if prev is not None or not _OPEN_INTENT.search(q) or _QA_DEFER.search(q):
        return None
    return {"query": clean_text(q), "lang": detect_lang(q)}


def _bm_lookup(index: BM25Index | None, q: str, doc_id: str) -> float:
    if index is None:
        return 0.0
    for h in index.search(q, top_k=8):
        if h["doc"].get("doc_id") == doc_id:
            return h["score"]
    return 0.0


def _openqa_run(args: dict, ctx: Context) -> ToolResult:
    q = args["query"].lower()
    lang = args.get("lang", "zh")
    # 英文别名命中 → 目标关键词，让中文语料卡也能被英文开放性问句召回
    alias_expansion: list[str] = []
    for term, kws in _TERM_ALIASES.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", q):
            alias_expansion.extend(kws)
    scored: list[tuple[float, dict, str, float]] = []
    for doc in list(ctx.docs) + list(ctx.dialog_docs):
        did = str(doc.get("doc_id", "-"))
        keys = list(doc.get("keywords", [])) + [doc.get("title", "")]
        hit = _kw_hit(q, keys)
        alias_hit = next((k for k in alias_expansion
                          if k.lower() in [x.lower() for x in keys]), "")
        bm = max(_bm_lookup(ctx.index, args["query"], did),
                 _bm_lookup(ctx.dialog_index, args["query"], did))
        # 英文问句用别名/英文关键词加权（中文语料卡对英文问句 BM25 天然偏弱）
        score = 3.0 * len(hit) + 2.0 * len(alias_hit) + 0.6 * bm
        if not hit and alias_hit:
            hit = alias_hit
        if not hit and bm < (ctx.index.confidence_floor() if ctx.index else 3.0):
            continue
        if not hit and not any(len(t) >= 2 for t in (doc.get("keywords") or [])):
            continue
        scored.append((score, doc, hit, bm))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked = [x for x in scored if x[0] >= 6.0][:3]
    if not picked:
        return ToolResult(False, "openqa", args=args,
                          steps=["双语关键词 + BM25 混合召回", "无可靠依据，拒绝编造"])

    chunks, evidence = [], []
    for score, doc, hit, bm in picked:
        text = (doc.get("text_en") if lang == "en" and doc.get("text_en")
                else doc.get("text", ""))
        if not text:
            continue
        chunks.append(text)
        evidence.append(
            f"来源: [{doc.get('title', '语料')}] {doc.get('source', '未知来源')} · "
            f"doc_id={doc.get('doc_id', '-')} · 命中={hit or '-'} · BM25={round(bm, 2)}")
    if not chunks:
        return ToolResult(False, "openqa", args=args)
    answer = "\n\n".join(dict.fromkeys(chunks))
    return ToolResult(
        ok=True, tool="openqa", answer=answer, evidence=evidence,
        steps=["中英双语关键词最长匹配", "主索引 + 对话索引 BM25 混合打分",
               "多出处片段合成（原文，不生成事实）"],
        confidence=min(0.93, 0.65 + picked[0][0] / 40), args=args,
    )


# ---------------------------------------------------------------- llm（生成式 + 出处守卫）

_LLM_MIN_COVERAGE = 0.22


def _llm_extract(q: str, prev: float | None = None) -> dict | None:
    if prev is not None or not _OPEN_INTENT.search(q) or _QA_DEFER.search(q):
        return None
    return {"query": clean_text(q), "lang": detect_lang(q)}


def _llm_run(args: dict, ctx: Context) -> ToolResult:
    p = ctx.provider
    if p is None or not p.available():
        return ToolResult(False, "llm", args=args,
                          steps=["模型 provider 未配置/熔断", "降级到无权重路径"])
    # 第一道闸门：没有可溯源依据就不生成（不让 0.5B 小模型自由编事实）
    grounded = _openqa_run(args, ctx)
    if not grounded.ok:
        return ToolResult(False, "llm", args=args,
                          steps=["检索证据", "无可靠依据，拒绝生成"])
    text, diag = p.chat(args["query"], ctx.history, grounding=grounded.answer)
    if not text:
        return ToolResult(False, "llm", args=args,
                          steps=["调用创空间 Qwen2.5-0.5B GGUF", f"失败: {diag.get('reason')}",
                                 "降级到无权重路径"])
    # 第二道闸门：生成内容必须与证据片段有内容词重合，否则视为脱离依据
    gen = {t for t in cut(text) if len(t) >= 2 and t not in STOP}
    ev = {t for t in cut(grounded.answer) if len(t) >= 2 and t not in STOP}
    coverage = len(gen & ev) / (len(gen) or 1)
    if gen and coverage < _LLM_MIN_COVERAGE:
        return ToolResult(False, "llm", args=args,
                          steps=["调用创空间 Qwen2.5-0.5B GGUF",
                                 f"依据覆盖率 {coverage:.2f} < {_LLM_MIN_COVERAGE}，拒绝生成结果"])
    evidence = list(grounded.evidence) + [
        f"模型: {diag.get('model')} · {diag.get('latency_ms')}ms · "
        f"依据覆盖率 {coverage:.2f} · system_prompt=注入",
    ]
    return ToolResult(
        ok=True, tool="llm", answer=text, evidence=evidence,
        steps=["BM25/关键词召回证据", "无依据不生成", "真系统提示词 + 证据上下文注入",
               "调用创空间小模型生成", "覆盖率守卫 + 附出处"],
        confidence=min(0.92, 0.7 + coverage / 4), args=args,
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

def _score_base(q):
    return (3.0 if _base_extract(q) else 0.0) + (0.4 if re.search(r"进制|hex|bin|oct", q, re.I) else 0.0)

def _score_gcdlcm(q):
    return 3.0 if _gcdlcm_extract(q) else 0.0

def _score_stat(q):
    return (3.0 if _stat_extract(q) else 0.0) + (0.3 if any(w in q for w in _STAT_WORDS) else 0.0)

def _score_speed(q):
    return 3.0 if _speed_extract(q) else 0.0

def _score_llm(q):
    return 2.2 if _llm_extract(q) else 0.0

def _score_openqa(q):
    return 2.4 if _openqa_extract(q) else 0.0

def _score_chat(q):
    return 3.0 if _chat_extract(q) else 0.0

def _score_fact(q):
    return 3.0 if _fact_extract(q) else 0.0

def _score_lookup(q):
    return 1.2 if re.search(r"是什么|定义|约束|清单|版本|不能用|用什么|支持|原则", q) else 0.0

def _score_retrieve(q):
    return 0.6  # 永远兜底，但优先级最低


TOOLS: list[ToolSpec] = [
    ToolSpec("calc", "安全求值四则/幂/取模表达式", _score_calc, _calc_extract, _calc_run),
    ToolSpec("percent", "百分比、占比、涨跌幅、折扣", _score_percent, _percent_extract, _percent_run),
    ToolSpec("unit", "长度/质量/时间/数据量/温度换算", _score_unit, _unit_extract, _unit_run),
    ToolSpec("date", "星期、日期差、N天后、倒计时", _score_date, _date_extract, _date_run),
    ToolSpec("base", "二/八/十/十六进制互转", _score_base, _base_extract, _base_run),
    ToolSpec("gcdlcm", "最大公约数 / 最小公倍数", _score_gcdlcm, _gcdlcm_extract, _gcdlcm_run),
    ToolSpec("stat", "数列求和/均值/中位数/极值/方差", _score_stat, _stat_extract, _stat_run),
    ToolSpec("speed", "路程-速度-时间互求", _score_speed, _speed_extract, _speed_run),
    ToolSpec("llm", "创空间 Qwen2.5-0.5B GGUF 生成（真系统提示词 + 出处守卫）", _score_llm, _llm_extract, _llm_run),
    ToolSpec("openqa", "开放性问题：双语意图 + 多出处片段合成（抽取式）", _score_openqa, _openqa_extract, _openqa_run),
    ToolSpec("chat", "可溯源对话：寒暄/身份/能力/情绪/告别（抽取式应答）", _score_chat, _chat_extract, _chat_run),
    ToolSpec("fact", "抽取语料/运行时结构化数值（检索→求解的桥）", _score_fact, _fact_extract, _fact_run),
    ToolSpec("lookup", "本地知识卡查表", _score_lookup, _lookup_extract, _lookup_run),
    ToolSpec("retrieve", "BM25 语料检索 + 抽取式作答（带出处）", _score_retrieve, _retrieve_extract, _retrieve_run),
]
TOOL_MAP = {t.name: t for t in TOOLS}


def list_tools() -> list[str]:
    return [f"{t.name} — {t.desc}" for t in TOOLS]
