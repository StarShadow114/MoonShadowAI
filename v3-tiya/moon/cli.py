# -*- coding: utf-8 -*-
"""命令行：python -m moon.cli ask / trace / tools / stats / crawl / bench"""
from __future__ import annotations

import argparse
import json
import sys

from .corpus import crawl_urls
from .engine import MoonShadowAI

BENCH = [
    ("计算 (12+8)*3/4", "15"),
    ("3公里等于多少米", "3000"),
    ("120 的 15% 是多少", "18"),
    ("从 80 涨到 100 增长百分之几", "25"),
    ("2026-12-31 是星期几", "星期四"),
    ("1GB是多少MB", "1024"),
    ("把 255 转成十六进制", "FF"),
    ("12 和 18 的最小公倍数是多少", "36"),
    ("1GB是多少MB，再除以 4", "256"),
    ("1GB是多少MB，再除以 4，再加 100", "356"),
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="moon", description="MoonShadowAI V3 Tiya")
    p.add_argument("--corpus", default="", help="额外语料 jsonl 路径（可逗号分隔）")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="提问")
    a.add_argument("question")
    a.add_argument("--json", action="store_true")

    t = sub.add_parser("trace", help="提问并打印 FatFishHarness 调用轨迹")
    t.add_argument("question")

    sub.add_parser("tools", help="列出工具")
    sub.add_parser("stats", help="索引与运行指标")

    c = sub.add_parser("crawl", help="爬网页、去 URL、清洗分块入库")
    c.add_argument("urls", nargs="+")
    c.add_argument("--out", default="data/crawled.jsonl")

    sub.add_parser("bench", help="最小回归自测")

    args = p.parse_args(argv)
    if args.corpus:
        args.corpus = args.corpus.split(",")
    else:
        args.corpus = []

    if args.cmd == "crawl":
        n = crawl_urls(args.urls, args.out)
        print(f"[corpus] 新增 {n} 个块 -> {args.out}")
        return 0

    ai = MoonShadowAI(list(args.corpus) + ([args.out] if getattr(args, "out", None) else []))

    if args.cmd == "tools":
        print("\n".join(ai.tools()))
    elif args.cmd == "stats":
        print(json.dumps(ai.stats(), ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        out = ai.ask(args.question)
        print(json.dumps(out, ensure_ascii=False, indent=2) if args.json else out["answer"])
    elif args.cmd == "trace":
        out = ai.ask(args.question)
        print(out["answer"])
        print("\n" + out["trace_text"])
        print(f"[latency] {out['latency_ms']} ms")
    elif args.cmd == "bench":
        passed = 0
        total_ms = 0.0
        for q, expect in BENCH:
            out = ai.ask(q)
            ok = expect in out["answer"] and out["verified"]
            passed += ok
            total_ms += out["latency_ms"]
            print(f"{'PASS' if ok else 'FAIL'}  {q}  ->  {out['answer'].splitlines()[0]}  [{out['latency_ms']}ms]")
        print(f"\n回归: {passed}/{len(BENCH)} · 平均 {total_ms/len(BENCH):.1f} ms")
        return 0 if passed == len(BENCH) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
