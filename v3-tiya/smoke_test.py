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
    q, expect = FAIL_CASE
    out = ai.ask(q)
    ok = expect in out["answer"] and not out["verified"]
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {q}\n      -> {out['answer'].splitlines()[0]}  tools={out['tools']}")

    total = len(CASES) + 1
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
