# MoonShadowAI V3 Tiya

让手机也能用上本地的好用 AI。**不接话，只解决问题。**

当前迭代 `3.0.2-tiya`：可度量、可持久化。10 个确定性求解器 + 多步工具链 + 回归基准。

## 硬约束

- 禁止 PyTorch 及任何深度学习训练框架，不加载模型权重
- 允许 jieba；缺失时自动降级为「单字 + 字符 bigram」切分
- 允许爬虫拉语料，但 URL / 邮箱 / HTML / @前缀 / 表情码 / 控制字符必须先清洗再入库
- 索引与求解器只用 Python 标准库，断网可跑
- 答案必须**可复算**或**带出处**；都不满足时明确认输，不编造
- **两条切词路径必须口径一致**：jieba 与降级路径跑同一套题库，幻觉率都应为 0

## 架构

```
QQ 群 / CLI / Python API          <- 传输层（qq_bot.py / moon/cli.py）
        ↓
MoonShadowAI.ask()                <- 唯一入口（moon/engine.py）
        ↓
FatFishHarness                    <- 工具编排骨架（moon/harness.py）
  split → route → extract → call → verify → $prev → retry → compose → trace
        ↓                    ↓                    ↓
  10 个确定性求解器        BM25 倒排索引      FatFishBench
  calc/percent/unit/date/  retrieve/lookup    题库+判分器+看板
  base/gcdlcm/stat/speed   （可持久化缓存）
        ↓
  jieba 切词 + 语料清洗分块（moon/tokenizer.py / corpus.py / index.py）
```

**FatFishHarness 不是训练框架、也不是评测框架**，它是让 AI 能调用工具解决问题的那一层：
按「再 / 然后 / 接着」把问句拆成多步，每步打分选工具、抽参数、执行、校验，
失败时回溯到下一个候选工具，把上一步数值注入下一步的 `$prev`，合成答案并留下完整轨迹。
`max_calls=6` 是一次提问的工具调用预算，给手机端兜底。

## 目录

| 文件 | 作用 |
| --- | --- |
| `moon/tokenizer.py` | jieba 切词 + 无 jieba 降级 |
| `moon/corpus.py` | 去 URL 清洗、爬虫、分块、jsonl 读写 |
| `moon/index.py` | BM25 倒排索引 + 签名校验 + zlib 持久化 + 自适应置信下限 |
| `moon/tools.py` | 10 个确定性工具 + 路由打分 |
| `moon/harness.py` | FatFishHarness 编排、多步链、回溯与调用轨迹 |
| `moon/bench.py` | FatFishBench 题库、判分器、指标与 Markdown 看板 |
| `moon/engine.py` | `ask / ask_text / reload / stats` + 冷启动预热 |
| `moon/cli.py` | ask / trace / tools / stats / crawl / bench / eval |
| `qq_bot.py` | QQBotSDK 接入（传输层，不进内核） |
| `data/seed_corpus.jsonl` | 内置 21 条知识卡（离线可跑） |
| `data/eval_cases.jsonl` | 34 道评测题（单步/链式/检索/拒绝） |
| `smoke_test.py` | 一键自测，含 jieba 降级路径 |

## 快速开始

```bash
pip install -r requirements-core.txt       # 只需 jieba，可省
python3 smoke_test.py                      # 一键自测
python3 -m moon.cli eval                    # 全量回归 + 指标
python3 -m moon.cli eval --out 看板.md      # 生成 Markdown 看板
python3 -m moon.cli trace "1GB是多少MB，再除以 4，再加 100"
python3 -m moon.cli tools
python3 -m moon.cli stats
```

Python 里直接用：

```python
from moon import MoonShadowAI
ai = MoonShadowAI(["data/crawled.jsonl"])   # 可选外部语料；索引缓存默认开启
out = ai.ask("120 的 15% 是多少")
# out: answer / tools / sources / verified / confidence
#      chain / steps / trace / trace_text / latency_ms
```

`--no-index` 可关闭索引缓存走纯内存模式。

## 十个工具

| 工具 | 能力 |
| --- | --- |
| `calc` | AST 白名单安全求值（+ - * / % ** 括号），拒绝代码注入；支持承接 `$prev` 的中文动词 |
| `percent` | 求百分比、占比、涨跌幅、打折 |
| `unit` | 长度 / 质量 / 时间 / 数据量 / 温度换算 |
| `date` | 星期、日期差、N 天后、倒计时 |
| `base` | 二/八/十/十六进制互转，十进制中转 |
| `gcdlcm` | 最大公约数 / 最小公倍数 |
| `stat` | 数列求和 / 均值 / 中位数 / 极值 / 方差 |
| `speed` | 路程-速度-时间互求（s = v × t） |
| `lookup` | 本地知识卡查表（关键词加权 + 切词交集） |
| `retrieve` | BM25 召回 + 原文抽取式作答，附 doc_id、分数、命中词、来源 |

**检索置信下限随词表规模自适应**（`max(3.0, 3.0 × vocab / 400)`），并要求命中词里有非单字项；
低于下限或全是单字命中就拒绝作答。这一步很关键：bigram 降级路径下，任何中文句子都能靠单字撞出高分，
固定阈值会让幻觉率飙到 66.7%。查表同样排除单字 token 并用关键词子串匹配加权，保证两条路径口径一致。

## 多步工具链

问句里用「再 / 然后 / 接着 / 随后 / 最后 / 之后」连接，Harness 拆成一步一工具，
上一步的 `value` 注入下一步的 `$prev`：

```
$ 1GB是多少MB，再除以 4，再加 100
1. 1 GB = 1024 MB
2. (1024) / 4 = 256
3. (256) + 100 = 356
→ 最终结果 356
[工具] unit→calc→calc · [可复算] · [3步]
```

支持的链式动作：`加 / 减 / 乘 / 乘以 / 除以 / 平方 / 取余` + 数值，
以及「再转成二进制」这类只给目标进制、数值承接上一步的写法。
某步抽参失败或校验不过会回溯到下一个候选工具，`trace` 里能看到 `skip` / `retry` / `chain`。

## 索引持久化与冷启动

- `BM25Index.save/load`：zlib 压缩 JSON，不用 pickle；语料签名（内容 + 切词实现）一致才命中缓存
- 语料一变自动重建；原子替换写文件，避免读到半截缓存
- 引擎在**构造阶段**显式预热分词词典：缓存命中时不走建索引，若不预热，
  jieba 词典懒加载会把约 575ms 的成本偷偷推给第一次提问
- `stats()` 暴露 `index_cache` / `cold_start_ms` / `warmup_ms` / `confidence_floor`

## FatFishBench

题库 `data/eval_cases.jsonl` 共 34 题，判分方式 `contains` / `must_refuse` / `tool_sequence`。
指标：解题正确率、出处覆盖率、幻觉率（应认输却作答）、多步链正确率、工具覆盖、
单次时延 avg/p50/p95/max、冷启动、全量 wall time、峰值内存（tracemalloc）。

QQ 群里发 `/bench` 直接看摘要，`/trace <问题>` 看单题调用轨迹。

## 语料流水线

```bash
pip install -r requirements-extra.txt
python3 -m moon.cli crawl https://example.com/a https://example.com/b
# → data/crawled.jsonl（已去 URL / HTML / 表情码，按句分块 + overlap）
python3 -m moon.cli --corpus data/crawled.jsonl ask "写点什么进去就问什么"
```

`source` 字段里的 URL 只作出处元数据，**正文里不会残留 URL**。

## 接入 QQBotSDK

官方 Python SDK 包名 `qq-botpy`、导入名 `botpy`；API v2 可换 `qq-botpy-v2`（接口兼容，本文件不用改）。[官方接入指南](https://bot.q.qq.com/wiki/develop/pythonsdk/)

```bash
pip install -r requirements-extra.txt
QQBOT_APP_ID=你的AppID QQBOT_APP_SECRET=你的AppSecret python3 qq_bot.py
```

- `botpy.Intents(public_messages=True)` 订阅群聊 / 单聊公域消息事件
- `on_group_at_message_create` 接群内 @ 消息，`message.reply(content=...)` 被动回复
- 另兼容 `on_c2c_message_create`（单聊）与 `on_at_message_create`（频道）
- 鉴权用 AppID + AppSecret；开放平台需额外勾选**群聊场景**并等审核，默认只有频道权限
- 群内指令：`/help`、`/tools`、`/stats`、`/bench`、`/trace <问题>`

## 实测（当前状态）

| 路径 | 回归 | 幻觉率 | 出处覆盖 | 冷启动 | 题目期峰值内存 |
| --- | --- | --- | --- | --- | --- |
| jieba | 34/34 | 0% | 100% | ~0.8s（含词典预热 ~0.58s） | ~161 KB |
| 无 jieba（bigram 降级） | 34/34 | 0% | 100% | ~0.2s | ~161 KB |

`smoke_test.py` 25/25，jieba 关闭降级 `bench` 10/10；单次提问 p50 约 0.55ms / p95 约 6.5ms。

**真正的端侧瓶颈不在 BM25，而在 jieba 词典懒加载**：它占了冷启动的七成。
降级路径冷启动快 4 倍且题库表现一致，说明「词典裁剪 / 按设备选切词路径」比继续优化索引更划算。

## 明确不做 / 下一步

- 不做生成式接话，不做 PyTorch 训练；求解器靠规则与查表，覆盖不到的题型会认输
- 下一步建议：① 按设备内存选切词路径并裁剪 jieba 词典 ② 条件分支与多步回溯求解
  ③ 群内评测题库的自动回归 ④ Android 端打包与真实设备内存/时延实测
