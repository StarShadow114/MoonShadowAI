# -*- coding: utf-8 -*-
"""MoonShadowAI V3 Tiya 对外的唯一入口：ask / ask_text / reload / stats。"""
from __future__ import annotations

import time
from typing import Iterable

from .corpus import clean_text, load_corpus
from .harness import FatFishHarness
from .index import BM25Index
from .tools import TOOLS, Context, list_tools
from .tokenizer import has_jieba


class MoonShadowAI:
    """本地推理内核，无 PyTorch、无模型权重文件、无网络依赖（爬虫除外）。"""

    def __init__(self, corpus_paths: Iterable[str] = (), show_meta: bool = True):
        self.corpus_paths = list(corpus_paths)
        self.harness = FatFishHarness(show_meta=show_meta)
        self._build()

    def _build(self) -> None:
        self.docs = load_corpus(*self.corpus_paths)
        self.index = BM25Index(self.docs)
        self.ctx = Context(self.index, self.docs)

    def reload(self, *extra_paths: str) -> int:
        self.corpus_paths.extend(extra_paths)
        self._build()
        return len(self.docs)

    def ask(self, query: str) -> dict:
        """结构化结果：answer / tools / sources / verified / trace。"""
        t0 = time.perf_counter()
        result = self.harness.solve(clean_text(query), self.ctx)
        payload = result.to_dict()
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        payload["trace_text"] = result.format_trace()
        return payload

    def ask_text(self, query: str) -> str:
        return self.ask(query)["answer"]

    @staticmethod
    def tools() -> list[str]:
        return list_tools()

    def stats(self) -> dict:
        idx = self.index.stats()
        idx.update({
            "jieba": has_jieba(),
            "tools": [t.name for t in TOOLS],
            "harness_max_calls": self.harness.max_calls,
        })
        return idx
