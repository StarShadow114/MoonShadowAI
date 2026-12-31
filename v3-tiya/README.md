# MoonShadowAI V3 Tiya

让手机也能用上本地的好用 AI。**不接话，只解决问题。**

当前迭代 `3.0.4-tiya`：**FatFishTrainer 训练任务上 CI** —— 语料自动编译成事实/规则，产物可校验、可回写、可加载。

## 硬约束

- 禁止 PyTorch 及任何深度学习训练框架，不加载模型权重
- 允许 jieba；缺失或低配档位时降级为「单字 + bigram + 静态领域词表」
- 允许爬虫拉语料，但 URL / 邮箱 / HTML / @前缀 / 表情码 / 控制字符必须先清洗再入库
- 索引与求解器只用 Python 标准库，断网可跑
- 答案必须**可复算**或**带出处**；都不满足时明确认输，不编造
- **两条切词路径必须口径一致**：high 与 low 跑同一套题库，正确率与幻觉率都要对齐

## 架构

```
QQ 群 / CLI / Python API          <- 传输层（qq_bot.py / moon/cli.py）
        ↓
MoonShadowAI.ask()                <- 唯一入口（moon/engine.py）
        ↓
FatFishHarness                    <- 工具编排骨架（moon/harness.py）
  split → route → extract → call → verify → $prev → retry → compose → trace
        ↓                    ↓                    ↓
  11 个确定性工具          BM25 倒排索引      FatFishBench
  calc/percent/unit/date/  retrieve/lookup    42 题题库+判分器+看板
  base/gcdlcm/stat/speed/  （可持久化缓存）
  fact ★                        ↑
        └──── 结构化数值 ────────┘  运行时活事实（live_facts）
```

**`fact` 是本轮的关键**：此前"检索"和"求解"其实是两条并行支路——检索只贴原文，
求解器只吃问句里自带的数字，从没真正混合。现在语料/运行时事实被抽成结构化数值，
作为 `$prev` 注入 `calc`，实现「语料 → 数值 → 计算 → 带出处的可复算答案」，
也就是从**复述已知**走向**用已知推未知**。

## 目录

| 文件 | 作用 |
| --- | --- |
| `moon/tokenizer.py` | 三档切词：jieba / bigram+领域词表 / 档位配置 |
| `moon/corpus.py` | 去 URL 清洗、爬虫、分块、jsonl 读写 |
| `moon/index.py` | BM25 + 签名校验 + zlib 持久化 + 自适应置信下限 |
| `moon/tools.py` | 11 个确定性工具 + 路由打分 + 活事实桥接 |
| `moon/harness.py` | FatFishHarness 编排、多步链、回溯与调用轨迹 |
| `moon/bench.py` | FatFishBench 题库、判分器、指标与 Markdown 看板 |
| `moon/trainer.py` | FatFishTrainer 语料编译（CI 训练任务）与产物校验 |
| `moon/engine.py` | `ask / ask_text / reload / stats` + 活事实派生 + 预热 |
| `moon/cli.py` | ask / trace / tools / stats / crawl / bench / eval |
| `qq_bot.py` | QQBotSDK 接入（传输层，不进内核） |
| `.github/workflows/v3-tiya-eval.yml` | CI：high / low 双档自动回归 |
| `.github/workflows/v3-tiya-train.yml` | CI：FatFishTrainer 训练任务 + 产物闸门 + 可选回写 |
| `requirements-train.txt` | CI 训练任务依赖（jieba + 可选爬虫） |
| `data/compiled.json` | 编译产物基线（7 事实 / 1 候选 / 1004 规则） |
| `data/seed_corpus.jsonl` | 内置 23 条知识卡（离线可跑） |
| `data/eval_cases.jsonl` | 42 道评测题（单步/链式/事实/检索/拒绝） |
| `smoke_test.py` | 一键自测，含降级路径 |

## 快速开始

```bash
pip install -r requirements-core.txt
python3 smoke_test.py
python3 -m moon.cli --profile low eval      # 手机端推荐档位
python3 -m moon.cli eval --out 看板.md
python3 -m moon.cli --profile low train --out data/compiled.json   # 训练/编译
python3 -m moon.cli verify-compiled data/compiled.json             # 产物闸门
python3 -m moon.cli --compiled data/compiled.json ask "已注册工具数，再乘以 3"
python3 -m moon.cli trace "已注册工具数，再乘以 3"
python3 -m moon.cli tools
python3 -m moon.cli stats
```

```python
from moon import MoonShadowAI
ai = MoonShadowAI(profile="low")     # auto / low / high
out = ai.ask("120 的 15% 是多少")
# answer / tools / sources / verified / confidence
# chain / steps / trace / trace_text / latency_ms
```

`--no-index` 关闭索引缓存走纯内存模式。

## 11 个工具

| 工具 | 能力 |
| --- | --- |
| `calc` | AST 白名单安全求值；支持承接 `$prev` 的中文动词 |
| `percent` | 百分比、占比、涨跌幅、打折 |
| `unit` | 长度 / 质量 / 时间 / 数据量 / 温度换算 |
| `date` | 星期、日期差、N 天后、倒计时 |
| `base` | 二/八/十/十六进制互转 |
| `gcdlcm` | 最大公约数 / 最小公倍数 |
| `stat` | 求和 / 均值 / 中位数 / 极值 / 方差 |
| `speed` | 路程-速度-时间互求（s = v × t） |
| `fact` | 抽取语料 facts 与运行时活事实的结构化数值（检索→求解的桥） |
| `lookup` | 本地知识卡查表（关键词加权 + 切词交集） |
| `retrieve` | BM25 抽取式作答，附 doc_id、分数、命中词、来源 |

**活事实不会漂移**：`已注册工具数 / 内置知识卡数 / 检索置信下限 / 工具调用预算 / 词表规模`
由 engine 从实际索引与工具表派生，不写死在语料里。踩过的坑：知识卡里写"已注册十个工具"，
加完 `fact` 就变成十一个，静态事实立刻失真；现在只有稳定的语料事实（如主版本号）才允许写死。

**检索置信下限随词表规模自适应**（`max(3.0, 3.0 × vocab / 400)`）且要求命中词含非单字项，
否则 bigram 路径靠单字撞分会把幻觉率推到 66.7%。查表同样排除单字并做关键词加权。

## 多步工具链

```
$ 1GB是多少MB，再除以 4，再加 100
1. 1 GB = 1024 MB
2. (1024) / 4 = 256
3. (256) + 100 = 356
→ 最终结果 356
[工具] unit→calc→calc · [可复算] · [3步]

$ 已注册工具数，再乘以 3
1. 已注册工具数 = 11
2. (11) * 3 = 33
→ 最终结果 33
[工具] fact→calc · [可复算] · [2步] · [来源] [运行时指标] FatFishHarness 运行时派生
```

链式动作：`加 / 减 / 乘 / 乘以 / 除以 / 平方 / 取余` + 数值，或「再转成二进制」。
抽参失败或校验不过会回溯到下一个候选工具，轨迹里能看到 `skip` / `retry` / `chain`。

## 设备档位与冷启动（本轮实测）

| 档位 | 切词 | 命中缓存新进程冷启动 | 其中词典预热 | 题库 |
| --- | --- | --- | --- | --- |
| `high` | jieba 全量词典 | **590.5 ms** | 571.1 ms（97%） | 42/42 |
| `low` | bigram + 静态领域词表 | **26.8 ms** | 0.02 ms | 42/42 |

无缓存新进程：`high` 611 ms / `low` **6.6 ms**。两者正确率、幻觉率、出处覆盖完全一致。

**结论修正**：上轮判断"瓶颈在词典"是对的，但索引持久化只把 high 档从 843ms 降到 590ms，
剩下的 571ms 词典加载**无法靠缓存消除**——持久化只是缓解，换切词路径才是端侧解法。
领域词表让 low 档保住 `MoonShadowAI` / `FatFishHarness` / `qq-botpy` 等专名的整体匹配能力，
这是 low 档能与 high 档同分的关键，代价只是一份静态字符串集合。

缓存签名现在纳入切词档位指纹，换档位自动重建索引，不会读到错配的缓存。

## CI 训练任务（FatFishTrainer）

**先说清楚边界**：项目禁止 PyTorch 与梯度训练，所以这里的"训练"不是更新权重，
而是把语料**编译成结构化事实、候选事实与检索规则**——上一轮说的"学习的轻量替身"。
产物是一份带出处、可校验的 `compiled.json`，没有模型文件。

流水线（`.github/workflows/v3-tiya-train.yml`）：

```
push v3-tiya / 手动触发
  → 可选爬语料（失败不阻断，去 URL 清洗分块）
  → FatFishTrainer 编译（low 档，零词典加载）
  → verify-compiled 完整性闸门  ← 事实缺出处/值非法/野键，直接红灯
  → Step Summary 输出事实表与候选清单
  → 用编译产物跑 high + low 双档 42 题回归
  → 上传 artifact（compiled.json + 两份看板）
  → 可选回写分支（仅手动勾选，commit 带 [skip ci] 防循环）
```

手动触发可填 `crawl_urls`（空格分隔）把新网页并入训练语料，勾 `commit_result` 把产物写回
`v3-tiya/data/compiled.json`。默认只出 artifact、**不改仓库**，安全。

编译产物三类内容：

| 类别 | 来源 | 是否进运行时 |
| --- | --- | --- |
| 已验证事实 `facts` | 知识卡 `facts` 字段 + 运行时活事实 | ✅ 由 `fact` 工具消费 |
| 候选事实 `candidates` | 语料正文的数值断言（如"题库共 42 道"） | ❌ 只记录不提升 |
| 检索规则 `rules` | 术语 → 文档倒排，标注判别力 | 供离线检查 |

**关键设计**：语料里挖出的数字一律进候选，不自动变成事实；与已验证事实冲突时只记 warning
并保留活事实。这样 CI 每天编译再多语料也不会把幻觉注入运行时。每条事实都带
`source / doc_id / evidence` 原文片段，`verify_payload` 作为硬闸门逐条检查。

产物通过 `MoonShadowAI(..., compiled="data/compiled.json")` 或 CLI `--compiled` 加载，
`Context.facts()` 合并语料事实、活事实与编译事实，`fact` 工具照常取最高命中喂给 `$prev`。
CI 里两条档位都带着编译产物跑 42 题，确保"训练产物可用且不破坏回归"。

**CI 实测**：[run 52976307393](https://github.com/StarShadow114/MoonShadowAI/actions/runs/52976307393)
全绿 —— 编译、产物闸门、Step Summary、带产物的 high/low 双档回归、artifact 上传均成功，
`fatfish-train-1` 产物含 `compiled.json` 与两份看板。

> 定时触发说明：GitHub 的 `schedule` 只读取**默认分支**的 workflow 文件，而本文件在
> `v3-tiya` 分支，所以目前用 push + 手动触发；要开定时，把本文件合进默认分支即可。

## FatFishBench 与自动回归

42 题，判分方式 `contains` / `must_refuse` / `tool_sequence`。
指标：解题正确率、出处覆盖率、幻觉率、多步链正确率、工具覆盖、时延分位数、
冷启动、峰值内存、设备档位。

- CI：`.github/workflows/v3-tiya-eval.yml` 在 push / PR / 手动触发时跑 `high` + `low` 双档矩阵，
  任一档不过就红灯，看板作为 artifact 上传
- 群里 `/bench` 看摘要、`/facts` 看活事实、`/trace <问题>` 看单题轨迹

## 语料流水线

```bash
pip install -r requirements-extra.txt
python3 -m moon.cli crawl https://example.com/a https://example.com/b
python3 -m moon.cli --corpus data/crawled.jsonl ask "..."
```

`source` 字段里的 URL 只作出处元数据，正文里不会残留 URL。

## 接入 QQBotSDK

官方 Python SDK 包名 `qq-botpy`、导入名 `botpy`；API v2 可换 `qq-botpy-v2`。[接入指南](https://bot.q.qq.com/wiki/develop/pythonsdk/)

```bash
pip install -r requirements-extra.txt
QQBOT_APP_ID=你的AppID QQBOT_APP_SECRET=你的AppSecret python3 qq_bot.py
```

`Intents(public_messages=True)` 订阅群聊/单聊事件，`on_group_at_message_create` 接 @ 消息，
`message.reply` 被动回复；开放平台需额外勾选**群聊场景**并等审核。
群内指令：`/help`、`/tools`、`/stats`、`/facts`、`/bench`、`/trace <问题>`。

## 实测汇总

| 路径 | 回归 | 幻觉率 | 出处覆盖 | 链式 | 题目期峰值内存 |
| --- | --- | --- | --- | --- | --- |
| high (jieba) | 42/42 | 0% | 100% | 100% | ~163 KB |
| low (bigram) | 42/42 | 0% | 100% | 100% | ~162 KB |

`smoke_test.py` 29/29（含编译产物自检）；`bench` 双档 12/12；单次提问 p50 约 0.5ms、p95 约 4.6ms；工具覆盖 11/11。本地完整模拟 CI 训练流水线：编译 7 事实 / 1 候选 / 1004 规则，`verify-compiled` PASS，带产物双档均 42/42。

## 明确不做 / 下一步思考

不做生成式接话，不做 PyTorch 训练；求解器靠规则与查表，覆盖不到就认输。

下一层的瓶颈已经不是速度或幻觉，而是**推理结构**：链是线性的，不能做条件分支、
假设检验与方案比较（"如果…就…""哪个更划算"）。再往外一层是**事实的类型**——现在只有数值，
若把爬虫拉来的语料编译成结构化约束与求解规则，就能在不引入 PyTorch 的前提下扩大覆盖面，
算是"学习"的轻量替身。这两步做完，才轮到 Android 真机内存与耗电实测。
