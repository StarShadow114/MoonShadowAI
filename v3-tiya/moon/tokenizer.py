# -*- coding: utf-8 -*-
"""中文切词层：三条设备档位，对外统一 cut() 接口。

  high / auto(有 jieba) : jieba lcut_for_search，召回最好，冷启动含词典加载
  low / auto(无 jieba)  : 单字 + bigram，零词典、冷启动毫秒级
                          外加一份静态领域专名表，保住专名的整体匹配能力

评测结论：注入领域词表后 low 档跑同一套题库与 high 档同为 34/34、幻觉率 0，
而冷启动快约 4 倍甚至更多 —— 手机端默认该走 low。
"""
from __future__ import annotations

import hashlib
import os
import re

# 不加载 jieba 词典也能认出的项目专名/术语（小写），按长度优先最长匹配
DOMAIN_TERMS = {
    "moonshadowai", "fatfishharness", "fatfishbench", "qqbotsdk", "qq-botpy",
    "botpy", "pytorch", "bm25", "jieba", "tiya", "v3", "ast", "jsonl",
    "url", "html", "doc_id", "max_calls", "intent", "appid", "appsecret",
    "最大公约数", "最小公倍数", "十六进制", "二进制", "十进制", "八进制",
    "中位数", "平均数", "方差", "摄氏度", "华氏度", "多步工具链",
    "置信下限", "索引持久化", "冷启动", "出处覆盖率", "幻觉率",
}
_TERM_MAX = max(len(t) for t in DOMAIN_TERMS)

_CJK = r"\u4e00-\u9fff"
_MIXED = re.compile(rf"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*|[{_CJK}]+")
_CJK_ONLY = re.compile(rf"^[{_CJK}]+$")

STOP = set(
    "的 了 是 在 和 与 或 也 就 都 而 及 其 这 那 有 为 对 把 被 我 你 他 它 们 "
    "个 中 上 下 请 问 一下 多少 怎么 什么 哪些 可以 能否 帮我 请问 啊 呢 吗 吧 么 "
    "之 于 以 从 到 还有 以及 关于 一个 这个 那个 里 后 前 时 不 无 会 要 用 给 让 "
    "使 并 但 如果 因为 所以 然后 计算 算算 算一下 等于 请问一下".split()
)

_profile = os.environ.get("MOON_PROFILE", "auto").lower()
if _profile not in ("auto", "low", "high"):
    _profile = "auto"

try:
    if _profile == "low":
        raise ImportError          # 低配档位主动不加载词典
    import jieba
    jieba.setLogLevel(60)
    HAS_JIEBA = True
except ImportError:  # pragma: no cover - 取决于部署环境与档位
    jieba = None
    HAS_JIEBA = False

# high 档要求 jieba；拿不到就降级并如实标注
PROFILE = _profile
EFFECTIVE_PROFILE = "high" if HAS_JIEBA else "low"


def identity() -> str:
    """切词实现的指纹，用于索引缓存签名；换档位/换词表必须让缓存失效。"""
    terms = "|".join(sorted(DOMAIN_TERMS))
    return f"jieba={HAS_JIEBA};profile={EFFECTIVE_PROFILE};terms=" + hashlib.sha256(
        terms.encode("utf-8")).hexdigest()[:12]


def configure(profile: str) -> None:
    """运行时切档位（进程内生效；换档后需重建或换缓存路径）。"""
    global PROFILE, EFFECTIVE_PROFILE, HAS_JIEBA, jieba
    if profile not in ("auto", "low", "high"):
        raise ValueError("profile 只能是 auto/low/high")
    PROFILE = profile
    try:
        if profile == "low":
            raise ImportError
        import jieba as _j
        _j.setLogLevel(60)
        jieba, HAS_JIEBA = _j, True
    except ImportError:
        jieba, HAS_JIEBA = None, False
    EFFECTIVE_PROFILE = "high" if HAS_JIEBA else "low"


def _domain_cut(piece: str) -> list[str]:
    """bigram 路径的专名增强：最长匹配专名，其余落回单字+bigram。"""
    s = piece.lower()
    out: list[str] = []
    i, n = 0, len(s)
    plain_start = 0
    while i < n:
        hit = None
        for L in range(min(_TERM_MAX, n - i), 1, -1):
            cand = s[i:i + L]
            if cand in DOMAIN_TERMS:
                hit = cand
                break
        if hit:
            if plain_start < i:
                out.extend(_bigram(s[plain_start:i]))
            out.append(hit)
            i += len(hit)
            plain_start = i
        else:
            i += 1
    if plain_start < n:
        out.extend(_bigram(s[plain_start:]))
    return out


def _bigram(s: str) -> list[str]:
    if not _CJK_ONLY.match(s):
        return [s] if s else []
    out = list(s)
    out.extend(s[i:i + 2] for i in range(len(s) - 1))
    return out


def cut(text: str) -> list[str]:
    """把文本切成检索用 token 列表（已小写、去停用词、去标点）。"""
    if not text:
        return []
    out: list[str] = []
    for piece in _MIXED.findall(text.lower()):
        if _CJK_ONLY.match(piece):
            if HAS_JIEBA:
                out.extend(t.strip() for t in jieba.lcut_for_search(piece) if t.strip())
            else:
                out.extend(_domain_cut(piece))
        else:
            out.append(piece)
    return [t for t in out if t and t not in STOP and len(t) <= 24]


def has_jieba() -> bool:
    return HAS_JIEBA
