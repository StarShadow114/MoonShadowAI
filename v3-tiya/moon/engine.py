# -*- coding: utf-8 -*-
"""MoonShadowAI V3 Tiya 对外的唯一入口：ask / ask_text / reload / stats。"""
from __future__ import annotations

import time
from typing import Iterable

from .corpus import clean_text, load_corpus
from .harness import FatFishHarness
from .index import BM25Index
from .tools import TOOLS, Context, list_tools
from .trainer import load_compiled
from . import tokenizer as _tk
from .tokenizer import cut, has_jieba

DEFAULT_INDEX_PATH = "data/moon.idx"


class MoonShadowAI:
    """本地推理内核，无 PyTorch、无模型权重文件、无网络依赖（爬虫除外）。

    index_path: 索引缓存路径。语料签名一致时直接读回，避免手机端冷启动重建。
    传 None 可关闭缓存（纯内存模式）。
    profile: 设备档位 auto/low/high，见 moon/tokenizer.py。
    """

    def __init__(self, corpus_paths: Iterable[str] = (), show_meta: bool = True,
                 index_path: str | None = DEFAULT_INDEX_PATH,
                 profile: str | None = None,
                 compiled: str | None = None):
        self.compiled_path = compiled
        if profile and profile != _tk.PROFILE:
            _tk.configure(profile)
        self.corpus_paths = list(corpus_paths)
        self.index_path = index_path
        self.harness = FatFishHarness(show_meta=show_meta)
        self.cache_state = "off"
        self.build_ms = 0.0
        self.warmup_ms = 0.0
        t0 = time.perf_counter()
        self._build()
        self.build_ms = round((time.perf_counter() - t0) * 1000, 2)

    def _live_facts(self) -> dict[str, float]:
        """从实际索引/工具表派生的活事实，写进语料会漂移，这里永不漂移。"""
        s = self.index.stats()
        return {
            "已注册工具数": float(len(TOOLS)),
            "内置知识卡数": float(len(self.docs)),
            "检索置信下限": float(s["confidence_floor"]),
            "工具调用预算": float(self.harness.max_calls),
            "词表规模": float(s["vocab"]),
        }

    def _build(self) -> None:
        self.docs = load_corpus(*self.corpus_paths)
        # 缓存命中时不走建索引路径，jieba 词典会推迟到首次提问才加载；
        # 这里显式预热，让构造完成即处于可服务状态，冷启动成本可度量。
        tw = time.perf_counter()
        cut("预热中文分词")
        self.warmup_ms = round((time.perf_counter() - tw) * 1000, 2)
        if self.index_path:
            cached = BM25Index.load(self.index_path, self.docs)
            if cached is not None:
                self.index = cached
                self.cache_state = "hit"
            else:
                self.index = BM25Index(self.docs)
                self.index.save(self.index_path)
                self.cache_state = "rebuilt"
        else:
            self.index = BM25Index(self.docs)
            self.cache_state = "off"
        self.ctx = Context(self.index, self.docs, self._live_facts(),
                           load_compiled(self.compiled_path) if self.compiled_path else [])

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
            "profile": _tk.PROFILE,
            "effective_profile": _tk.EFFECTIVE_PROFILE,
            "tools": [t.name for t in TOOLS],
            "harness_max_calls": self.harness.max_calls,
            "index_cache": self.cache_state,
            "index_signature": self.index.signature,
            "cold_start_ms": self.build_ms,
            "warmup_ms": self.warmup_ms,
            "live_facts": self.ctx.live_facts,
            "compiled_facts": len(self.ctx.compiled_facts),
        })
        return idx
