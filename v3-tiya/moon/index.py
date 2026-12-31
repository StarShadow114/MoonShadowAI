# -*- coding: utf-8 -*-
"""纯标准库 BM25 倒排索引。无 numpy、无 PyTorch，手机端可直接加载。"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable

from .tokenizer import cut


class BM25Index:
    def __init__(self, docs: Iterable[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = [d for d in docs if d.get("text")]
        self.k1, self.b = k1, b
        self.tokens: list[list[str]] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter = Counter()
        for i, doc in enumerate(self.docs):
            # 标题重复一次做轻量加权
            toks = cut(doc.get("title", "") + " " + doc.get("title", "") + " " + doc["text"])
            self.tokens.append(toks)
            tf = Counter(toks)
            for term, freq in tf.items():
                self.postings[term].append((i, freq))
                self.df[term] += 1
        self.n = len(self.docs)
        self.avgdl = (sum(len(t) for t in self.tokens) / self.n) if self.n else 1.0
        self.idf = {
            t: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
            for t, c in self.df.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """返回 [{doc, score, matched}]，按分数降序。"""
        qterms = [t for t in cut(query) if t in self.idf]
        if not qterms or not self.n:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(qterms):
            idf = self.idf[term]
            for i, freq in self.postings[term]:
                dl = len(self.tokens[i]) or 1
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[i] += idf * (freq * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [{
            "doc": self.docs[i],
            "score": round(score, 4),
            "matched": sorted(set(qterms) & set(self.tokens[i])),
        } for i, score in ranked if score > 0]

    def stats(self) -> dict:
        return {"docs": self.n, "vocab": len(self.idf), "avg_tokens": round(self.avgdl, 1)}
