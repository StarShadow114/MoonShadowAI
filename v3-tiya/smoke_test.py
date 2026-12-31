# -*- coding: utf-8 -*-
"""一键自测：python smoke_test.py （含 jieba 缺失降级路径）"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from moon.engine import MoonShadowAI  # noqa: E402

CASES = [
    ("计算 (12+8)*3/4", "15"),
    ("3公里等于多少米", "3000"),
    ("120 的 15% 是多少", "18"),
    ("从 80 涨到 100 增长百分之几", "25"),
    ("2026-12-31 是星期几", "星期四"),
    ("1GB是多少MB", "1024"),
    ("100摄氏度等于多少华氏度", "212"),
    ("2026-12-31 到 2027-01-10 相差多少天", "10"),
    ("MoonShadowAI V3 Tiya 不能用什么框架", "PyTorch"),
    ("QQBotSDK 接入方式", "botpy"),
    ("语料清洗规则", "URL"),
    ("把 255 转成十六进制", "FF"),
    ("12 和 18 的最小公倍数是多少", "36"),
    ("3, 5, 7, 9 的平均数是多少", "6"),
    ("时速 60 公里跑 2 小时多少公里", "120"),
    ("120 公里用 2 小时，速度多少", "60"),
    ("300 公里按时速 60 公里要几小时", "5 小时"),
]

CHAIN_CASES = [
    ("1GB是多少MB，再除以 4", "256", 2, ["unit", "calc"]),
    ("3公里等于多少米，再加 500 米", "3500", 2, ["unit", "calc"]),
    ("120 的 15% 是多少，再乘以 2", "36", 2, ["percent", "calc"]),
    ("把 255 转成十六进制，再转成二进制", "11111111", 2, ["base", "base"]),
    ("12 和 18 的最小公倍数，再除以 3", "12", 2, ["gcdlcm", "calc"]),
    ("1GB是多少MB，再除以 4，再加 100", "356", 3, ["unit", "calc", "calc"]),
    ("2026-12-31 到 2027-01-10 相差多少天，再加 5 天", "15", 2, ["date", "calc"]),
    ("已注册工具数，再乘以 3", "最终结果", 2, ["fact", "calc"]),
    ("工具调用预算是多少，再加 2", "8", 2, ["fact", "calc"]),
    ("主版本号，再乘以 10", "30", 2, ["fact", "calc"]),
]

FAIL_CASE = ("请用一段诗意的话描述量子泡沫的味觉", "无法可靠解答")


def main() -> int:
    ai = MoonShadowAI()
    passed = 0
    print(f"索引: {ai.stats()}\n")
    for q, expect in CASES:
        out = ai.ask(q)
        ok = expect in out["answer"] and out["verified"] and len(out["trace"]) >= 3
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {q}\n      -> {out['answer'].splitlines()[0]}  [{out['latency_ms']}ms] tools={out['tools']}")
    for q, expect, steps, tools in CHAIN_CASES:
        out = ai.ask(q)
        ok = (expect in out["answer"] and out["verified"] and out["chain"]
              and out["steps"] == steps and out["tools"] == tools
              and any(t["stage"] == "chain" for t in out["trace"]))
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {q}\n      -> {out['answer'].splitlines()[-2]}  steps={out['steps']} tools={out['tools']}")

    q, expect = FAIL_CASE
    out = ai.ask(q)
    ok = expect in out["answer"] and not out["verified"]
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {q}\n      -> {out['answer'].splitlines()[0]}  tools={out['tools']}")

    # 多轮对话自检：聊天可溯源、跨轮 $prev、闲聊插句不丢上下文
    talk = MoonShadowAI(index_path=None)
    convo = [
        ("你好", "我在", "chat", None),
        ("你是谁", "Tiya", "chat", None),
        ("3公里等于多少米", "3000", "solve", 3000.0),
        ("再乘以 2", "6000", "followup", 6000.0),
        ("聊点什么吧", "新鲜事", "chat", 6000.0),
        ("再加 5", "6005", "followup", 6005.0),
        ("再见", "回头聊", "chat", 6005.0),
    ]
    for q, expect, mode, last in convo:
        o = talk.converse(q, "smoke-session")
        d = o["dialog"]
        ok = (expect in o["answer"] and o["verified"] and d["mode"] == mode
              and d["last_value"] == last
              and (bool(o["sources"]) if mode == "chat" else True))
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  会话「{q}」"
              f"  -> {o['answer'].splitlines()[0][:60]} | mode={d['mode']} turn={d['turn']}")
    o = talk.converse("帮我预测一下明年的彩票号码", "smoke-session")
    ok = "无法可靠解答" in o["answer"] and not o["verified"] and not o["tools"]
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  会话中仍拒绝无依据问题")

    # 训练器（语料编译）自检：产物必须完整、事实必须带出处
    from moon.trainer import compile_corpus, verify_payload
    payload = compile_corpus(ai.docs, ai.ctx.live_facts)
    ok, errs = verify_payload(payload)
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  FatFishTrainer 编译产物校验"
          f"  -> {payload['summary']} | errs={errs[:2]}")
    total = len(CASES) + len(CHAIN_CASES) + len(convo) + 3
    print(f"\n核心回归: {passed}/{total}")
    # 无 jieba 降级路径
    env = dict(os.environ, MOON_NO_JIEBA="1")
    r = subprocess.run([sys.executable, "-m", "moon.cli", "bench"], cwd=HERE,
                       env=env, capture_output=True, text=True)
    tail = "\n".join(r.stdout.strip().splitlines()[-3:])
    print(f"\n[降级模式 jieba=off] exit={r.returncode}\n{tail}")
    ok_all = passed == total and r.returncode == 0
    print("\n==> " + ("ALL GREEN" if ok_all else "SOMETHING FAILED"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
