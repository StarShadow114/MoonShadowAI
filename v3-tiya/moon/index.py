# -*- coding: utf-8 -*-
"""纯标准库 BM25 倒排索引。无 numpy、无 PyTorch，手机端可直接加载。

支持磁盘持久化：语料签名一致时直接读回索引，免去冷启动重建。
格式 = zlib 压缩的 JSON，不依赖 pickle（避免加载不可信文件的安全问题）。
"""
from __future__ import annotations

import hashlib
import json
import math
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .tokenizer import cut, has_jieba

_CACHE_VERSION = 1


def corpus_signature(docs: Iterable[dict]) -> str:
    """语料内容 + 切词实现的指纹；任一变化都让缓存失效。"""
    h = hashlib.sha256()
    h.update(f"v{_CACHE_VERSION}|jieba={has_jieba()}|".encode())
    for doc in docs:
        h.update((str(doc.get("doc_id", "")) + "\0" +
                  str(doc.get("title", "")) + "\0" +
                  str(doc.get("text", "")) + "\0").encode("utf-8"))
    return h.hexdigest()[:24]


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
        self.signature = corpus_signature(self.docs)

    # ---------------- 持久化
    def save(self, path: str | Path) -> int:
        """写压缩索引，返回字节数。"""
        payload = {
            "version": _CACHE_VERSION, "signature": self.signature,
            "k1": self.k1, "b": self.b, "n": self.n, "avgdl": self.avgdl,
            "docs": self.docs, "tokens": self.tokens,
            "idf": self.idf,
            "postings": {t: [[i, f] for i, f in ps] for t, ps in self.postings.items()},
        }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        data = zlib.compress(raw, 6)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)  # 原子替换，避免写一半被读到
        return len(data)

    @classmethod
    def load(cls, path: str | Path, docs: list[dict]) -> "BM25Index | None":
        """签名匹配才返回缓存索引；否则返回 None 让调用方重建。"""
        p = Path(path)
        if not p.exists():
            return None
        try:
            payload = json.loads(zlib.decompress(p.read_bytes()).decode("utf-8"))
        except (OSError, zlib.error, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if payload.get("version") != _CACHE_VERSION:
            return None
        if payload.get("signature") != corpus_signature(docs):
            return None
        idx = cls.__new__(cls)
        try:
            idx.docs = payload["docs"]
            idx.tokens = payload["tokens"]
            idx.postings = defaultdict(list, {t: [tuple(x) for x in ps]
                                              for t, ps in payload["postings"].items()})
            idx.df = Counter({t: len(ps) for t, ps in idx.postings.items()})
            idx.idf = payload["idf"]
            idx.n, idx.avgdl = payload["n"], payload["avgdl"]
            idx.k1, idx.b = payload["k1"], payload["b"]
            idx.signature = payload["signature"]
        except (KeyError, TypeError, ValueError):
            return None
        if idx.n != len(docs) or len(idx.tokens) != idx.n:
            return None
        return idx

    # ---------------- 检索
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

    def confidence_floor(self) -> float:
        """检索置信下限：随词表规模自适应。

        bigram 降级路径的词表更大、单字命中更多，BM25 绝对分整体虚高，
        固定阈值会让无关问句混进答案。按 vocab/400 缩放后两条路径口径一致。
        """
        return round(max(3.0, 3.0 * len(self.idf) / 400), 2)

    def stats(self) -> dict:
        return {"docs": self.n, "vocab": len(self.idf), "avg_tokens": round(self.avgdl, 1),
                "confidence_floor": self.confidence_floor()}
