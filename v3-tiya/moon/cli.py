# -*- coding: utf-8 -*-
"""命令行：python -m moon.cli ask / trace / tools / stats / crawl / bench / eval"""
from __future__ import annotations

import argparse
import json
import sys

from .bench import FatFishBench
from .corpus import crawl_urls
from .engine import DEFAULT_INDEX_PATH, MoonShadowAI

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
    ("已注册工具数，再乘以 3", "最终结果"),
    ("主版本号，再乘以 10", "30"),
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="moon", description="MoonShadowAI V3 Tiya")
    p.add_argument("--corpus", default="", help="额外语料 jsonl 路径（可逗号分隔）")
    p.add_argument("--index", default=DEFAULT_INDEX_PATH, help="索引缓存路径")
    p.add_argument("--no-index", action="store_true", help="关闭索引缓存（纯内存）")
    p.add_argument("--profile", choices=["auto", "low", "high"], default=None,
                   help="设备档位：low 不加载 jieba 词典（手机端推荐）")
    p.add_argument("--compiled", default=None, help="加载 FatFishTrainer 编译产物 json")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="提问")
    a.add_argument("question")
    a.add_argument("--json", action="store_true")
    a.add_argument("--session", default=None, help="带会话 id 走多轮对话路径")

    t = sub.add_parser("trace", help="提问并打印 FatFishHarness 调用轨迹")
    t.add_argument("question")

    sub.add_parser("tools", help="列出工具")
    sub.add_parser("stats", help="索引与运行指标")

    ch = sub.add_parser("chat", help="多轮对话 REPL（聊天中可随时插入解题）")
    ch.add_argument("--session", default="default", help="会话 id")

    c = sub.add_parser("crawl", help="爬网页、去 URL、清洗分块入库")
    c.add_argument("urls", nargs="+")
    c.add_argument("--out", default="data/crawled.jsonl")

    sub.add_parser("bench", help="最小回归自测")

    tr = sub.add_parser("train", help="FatFishTrainer 语料编译（CI 训练任务）")
    tr.add_argument("--out", default="data/compiled.json")
    tr.add_argument("--corpus-extra", default="", help="额外语料 jsonl，逗号分隔")

    vc = sub.add_parser("verify-compiled", help="校验编译产物完整性")
    vc.add_argument("path", nargs="?", default="data/compiled.json")

    sub.add_parser("plugins", help="dump 插件组合树（对齐 dsh --dump-config）")
    sub.add_parser("prompt", help="显示系统提示词契约与 guard 摘要")
    md = sub.add_parser("model", help="创空间小模型 provider 状态")
    md.add_argument("--health", action="store_true", help="主动探测创空间健康状态")
    wb = sub.add_parser("web", help="启动本地网页 UI（标准库 HTTP，127.0.0.1:3080）")
    wb.add_argument("--port", type=int, default=3080)
    wb.add_argument("--no-open", action="store_true")

    e = sub.add_parser("eval", help="FatFishBench 全量回归与看板")
    e.add_argument("--cases", default="", help="自定义题库 jsonl")
    e.add_argument("--out", default="", help="把 Markdown 看板写到指定路径")
    e.add_argument("--json", action="store_true", help="输出 JSON 指标")

    args = p.parse_args(argv)
    args.corpus = args.corpus.split(",") if args.corpus else []

    if args.cmd == "crawl":
        n = crawl_urls(args.urls, args.out)
        print(f"[corpus] 新增 {n} 个块 -> {args.out}")
        return 0

    if args.cmd == "verify-compiled":
        from pathlib import Path
        from .trainer import verify_payload
        p = Path(args.path)
        if not p.exists():
            print(f"[verify] 产物不存在: {p}")
            return 1
        payload = json.loads(p.read_text(encoding="utf-8"))
        ok, errs = verify_payload(payload)
        print("[verify] " + ("PASS" if ok else "FAIL") + f" · {payload.get('summary', '')}")
        for e in errs:
            print("  -", e)
        print(f"  signature={payload.get('signature')} · warnings={len(payload.get('warnings', []))}")
        return 0 if ok else 1

    if args.cmd == "train":
        from .trainer import train
        ai0 = MoonShadowAI(list(args.corpus), index_path=None, profile=args.profile)
        extras = [x for x in args.corpus_extra.split(",") if x]
        payload = train(args.out, extras, live=ai0.ctx.live_facts,
                        base_docs=ai0.docs + ai0.dialog_docs)
        print(payload["summary"])
        print(f"[train] -> {args.out} · signature={payload['signature']}")
        print(f"[train] 语料 {payload['corpus_docs']} 条 · 词表 {payload['vocab']} · "
              f"候选 {len(payload['candidates'])} · 警告 {len(payload['warnings'])}")
        for w in payload["warnings"][:5]:
            print("  !", w)
        return 0

    extra = list(args.corpus)
    ai = MoonShadowAI(extra, index_path=None if args.no_index else args.index,
                      profile=args.profile, compiled=args.compiled)

    if args.cmd == "web":
        from .webui import serve
        serve(ai, port=args.port, open_browser=not args.no_open)
        return 0
    if args.cmd == "plugins":
        print(json.dumps(ai.plugins.composition(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "prompt":
        print(ai.system_prompt.render())
        print("\n[guard]", json.dumps(ai.system_prompt.summary(), ensure_ascii=False))
        print("[插件片段处理]", ai.prompt_notes)
        return 0
    if args.cmd == "model":
        print(json.dumps({"provider": ai.model_provider.stats(),
                         "health": ai.model_provider.health(force=args.health)},
                        ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "chat":
        sid = args.session
        print("Tiya 已就绪 · 输入 exit 退出，/reset 清会话，聊天中可直接丢题给我算")
        while True:
            try:
                q = input("你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                continue
            if q.lower() in ("exit", "quit", "/exit"):
                break
            if q == "/reset":
                ai.dialog.reset(sid)
                print("Tiya> 会话已清空，从头聊。")
                continue
            out = ai.converse(q, sid)
            print("Tiya> " + out["answer"].replace("\n", "\n      "))
        return 0

    if args.cmd == "tools":
        print("\n".join(ai.tools()))
    elif args.cmd == "stats":
        print(json.dumps(ai.stats(), ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        out = ai.ask(args.question, args.session)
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
    elif args.cmd == "eval":
        from .bench import load_cases
        bench = FatFishBench(ai, load_cases(args.cases) if args.cases else None)
        report = bench.run()
        if args.json:
            print(json.dumps({k: v for k, v in report.items() if k != "results"},
                             ensure_ascii=False, indent=2))
        else:
            print(bench.summary(report))
            failed = [r for r in report["results"] if not r.passed]
            for r in failed:
                print(f"  FAIL {r.case.id}: {r.reason}")
        if args.out:
            from pathlib import Path
            Path(args.out).write_text(FatFishBench.render(report), encoding="utf-8")
            print(f"[report] -> {args.out}")
        return 0 if report["passed"] == report["total"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
