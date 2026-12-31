# -*- coding: utf-8 -*-
"""中文切词层：优先 jieba，缺失/禁用时降级为字符 bigram。

手机端离线场景不能假设 jieba 一定装得上，所以两条路径都必须能建索引。
MOON_NO_JIEBA=1 可强制走降级路径做对照测试。
"""
from __future__ import annotations

import os
import re

_NO_JIEBA = os.environ.get("MOON_NO_JIEBA", "") == "1"
try:
    if _NO_JIEBA:
        raise ImportError
    import jieba
    jieba.setLogLevel(60)
    HAS_JIEBA = True
except ImportError:  # pragma: no cover - 取决于部署环境
    jieba = None
    HAS_JIEBA = False

_CJK = r"\u4e00-\u9fff"
_MIXED = re.compile(rf"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*|[{_CJK}]+")
_CJK_ONLY = re.compile(rf"^[{_CJK}]+$")

STOP = set(
    "的 了 是 在 和 与 或 也 就 都 而 及 其 这 那 有 为 对 把 被 我 你 他 它 们 "
    "个 中 上 下 请 问 一下 多少 怎么 什么 哪些 可以 能否 帮我 请问 啊 呢 吗 吧 么 "
    "之 于 以 从 到 还有 以及 关于 一个 这个 那个 里 后 前 时 不 无 会 要 用 给 让 "
    "使 并 但 如果 因为 所以 然后 计算 算算 算一下 等于 请问一下".split()
)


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
                out.extend(piece)
                out.extend(piece[i:i + 2] for i in range(len(piece) - 1))
        else:
            out.append(piece)
    return [t for t in out if t and t not in STOP and len(t) <= 24]


def has_jieba() -> bool:
    return HAS_JIEBA
