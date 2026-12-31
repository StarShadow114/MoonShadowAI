# MoonShadowAI V3 Tiya

让手机也能用上本地的好用 AI。**不接话，只解决问题。**

## 硬约束

- 禁止 PyTorch 及任何深度学习训练框架，不加载模型权重
- 允许 jieba；缺失时自动降级为「单字 + 字符 bigram」切分
- 允许爬虫拉语料，但 URL / 邮箱 / HTML / @前缀 / 表情码 / 控制字符必须先清洗再入库
- 索引与求解器只用 Python 标准库，断网可跑
- 答案必须**可复算**或**带出处**；都不满足时明确认输，不编造

## 架构

```
QQ 群 / CLI / Python API          <- 传输层（qq_bot.py / moon/cli.py）
        ↓
MoonShadowAI.ask()                <- 唯一入口（moon/engine.py）
        ↓
FatFishHarness                    <- 工具编排骨架（moon/harness.py）
  route → extract → call → verify → compose → trace
        ↓                    ↓
  确定性求解器            BM25 倒排索引
  calc/percent/unit/date  retrieve/lookup
        ↓
  jieba 切词 + 语料清洗分块（moon/tokenizer.py / corpus.py / index.py）
```

**FatFishHarness 不是训练框架、也不是评测框架**，它是让 AI 能调用工具解决问题的那一层：
按意图打分排序选工具、抽参数、执行、校验结果、合成带出处答案，并留下完整调用轨迹
（`/trace` 可查看）。`max_calls=4` 是一次提问的工具调用预算，给手机端兜底。

## 目录

| 文件 | 作用 |
| --- | --- |
| `moon/tokenizer.py` | jieba 切词 + 无 jieba 降级 |
| `moon/corpus.py` | 去 URL 清洗、爬虫、分块、jsonl 读写 |
| `moon/index.py` | 纯标准库 BM25 倒排索引 |
| `moon/tools.py` | 6 个确定性工具 + 路由打分 |
| `moon/harness.py` | FatFishHarness 编排与调用轨迹 |
| `moon/engine.py` | `ask / ask_text / reload / stats` |
| `moon/cli.py` | ask / trace / tools / stats / crawl / bench |
| `qq_bot.py` | QQBotSDK 接入（传输层，不进内核） |
| `data/seed_corpus.jsonl` | 内置 16 条知识卡（离线可跑） |
| `smoke_test.py` | 一键自测，含 jieba 降级路径 |

## 快速开始

```bash
pip install -r requirements-core.txt       # 只需 jieba，可省
python3 smoke_test.py                      # 一键自测
python3 -m moon.cli ask "3公里等于多少米"
python3 -m moon.cli trace "从 80 涨到 100 增长百分之几"
python3 -m moon.cli tools
python3 -m moon.cli stats
```

Python 里直接用：

```python
from moon import MoonShadowAI
ai = MoonShadowAI(["data/crawled.jsonl"])   # 可选外部语料
out = ai.ask("120 的 15% 是多少")
# out: answer / tools / sources / verified / confidence / trace / latency_ms
```

## 六个工具

| 工具 | 能力 |
| --- | --- |
| `calc` | AST 白名单安全求值（+ - * / % ** 括号），拒绝代码注入 |
| `percent` | 求百分比、占比、涨跌幅、打折 |
| `unit` | 长度 / 质量 / 时间 / 数据量 / 温度换算 |
| `date` | 星期、日期差、N 天后、倒计时 |
| `lookup` | 本地知识卡查表 |
| `retrieve` | BM25 召回 + 原文抽取式作答，附 doc_id、分数、命中词、来源 |

确定性答案标 `[可复算]`，检索答案标 `[来源]`；无解时返回固定认输文案。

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
- 群内指令：`/help`、`/tools`、`/stats`、`/trace <问题>`

消息内容先过 `clean_text` 再进 `MoonShadowAI.ask()`，回复截断在 600 字内；
`/trace` 会把 FatFishHarness 的路由、调用、校验、合成轨迹发回测试群，方便群里直接验题。

## 实测（本仓库当前状态）

- `smoke_test.py`：12/12 通过，含「无依据不编造」用例
- `MOON_NO_JIEBA=1` 降级路径：`bench` 6/6 通过
- 单次提问平均 0.1–2 ms，16 条内置语料 / 345 词表，无模型权重、无 GPU

## 明确不做 / 下一步

- 不做生成式接话，不做 PyTorch 训练；求解器靠规则与查表，覆盖不到的题型会认输
- V3.1 建议：多步工具链（上一步结果喂下一步）、索引持久化到磁盘、更多求解器、
  群内评测题库与回归看板、Android 端打包与内存预算实测
