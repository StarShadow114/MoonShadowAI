# -*- coding: utf-8 -*-
"""语料层：去 URL 清洗 -> 分块 -> jsonl 持久化。

URL、HTML、@前缀、表情码、邮箱在入库前一律剥掉，绝不喂给索引。
爬虫是可选增强，MVP 自带内置知识卡，断网也能跑。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable

URL_RE = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"'）】\]]+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
HTML_RE = re.compile(r"<[^>]+>")
QQ_AT_RE = re.compile(r"<@!?\d+>")
QQ_PREFIX_RE = re.compile(r"^\s*@[^\s，,。:：]{1,24}\s*")
EMOJI_RE = re.compile(r"\[[^\[\]]{1,10}\]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"[ \t\u3000]+")
NL_RE = re.compile(r"\n{3,}")

DEFAULT_SEED = Path(__file__).resolve().parent.parent / "data" / "seed_corpus.jsonl"


def clean_text(raw: str) -> str:
    """统一清洗：去 URL / 邮箱 / HTML / QQ @前缀 / 表情码 / 控制字符。"""
    if not raw:
        return ""
    s = str(raw)
    for pattern in (URL_RE, EMAIL_RE, HTML_RE, QQ_AT_RE, EMOJI_RE, CTRL_RE):
        s = pattern.sub(" ", s)
    s = QQ_PREFIX_RE.sub("", s)
    s = s.replace("\r", "\n")
    s = SPACE_RE.sub(" ", s)
    s = NL_RE.sub("\n\n", s)
    return "\n".join(line.strip() for line in s.split("\n")).strip()


def chunk_text(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """按句边界切块，长句子硬切；保留 overlap 避免答案被切断。"""
    text = clean_text(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[。！？!?；;\n])", text)
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) <= size:
            buf += sent
        else:
            if buf.strip():
                chunks.append(buf.strip())
            buf = (buf[-overlap:] if overlap else "") + sent
            while len(buf) > size:
                chunks.append(buf[:size].strip())
                buf = buf[max(1, size - overlap):]
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if len(c) >= 6]


def fetch_url(url: str, timeout: float = 8.0) -> dict | None:
    """爬一个网页并抽正文。失败返回 None，绝不抛到调用方。"""
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "MoonShadowAI-V3-Tiya/0.1 (+local corpus builder)"},
        )
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or resp.encoding
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        title = clean_text(soup.title.get_text(" ", strip=True)) if soup.title else url
        body = soup.find("article") or soup.find("main") or soup.body or soup
        text = clean_text(body.get_text(" ", strip=True))
        if len(text) < 30:
            return None
        return {"title": title, "source": url, "text": text}
    except Exception as exc:  # noqa: BLE001 - 爬虫天然要吞异常
        print(f"[corpus] 抓取失败 {url}: {type(exc).__name__}")
        return None


def crawl_urls(urls: Iterable[str], out_path: str | os.PathLike, size: int = 180) -> int:
    """抓取并追加写入 jsonl，返回新增块数。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    known = {d["doc_id"] for d in load_jsonl(path)}
    with path.open("a", encoding="utf-8") as fh:
        for url in urls:
            page = fetch_url(url)
            if not page:
                continue
            digest = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
            for i, chunk in enumerate(chunk_text(page["text"], size=size)):
                doc_id = f"web-{digest}-{i}"
                if doc_id in known:
                    continue
                fh.write(json.dumps({
                    "doc_id": doc_id,
                    "kind": "passage",
                    "title": page["title"],
                    "source": page["source"],
                    "text": chunk,
                }, ensure_ascii=False) + "\n")
                known.add(doc_id)
                added += 1
    return added


def load_jsonl(path: str | os.PathLike) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    docs = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc["text"] = clean_text(doc.get("text", ""))
            if doc["text"]:
                docs.append(doc)
    return docs


def load_corpus(*paths: str | os.PathLike) -> list[dict]:
    """合并多个 jsonl，按 doc_id 去重，内置知识卡永远打底。"""
    out: list[dict] = []
    seen: set[str] = set()
    for path in (DEFAULT_SEED, *paths):
        for doc in load_jsonl(path):
            key = doc.get("doc_id") or hashlib.md5(doc["text"].encode()).hexdigest()[:12]
            if key in seen:
                continue
            seen.add(key)
            doc.setdefault("kind", "passage")
            doc.setdefault("title", "")
            doc.setdefault("source", "内置知识卡")
            out.append(doc)
    return out
