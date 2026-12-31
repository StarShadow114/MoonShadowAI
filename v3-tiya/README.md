# MoonShadowAI V3 Tiya

让手机也能用上本地的好用 AI。**既能解决问题，也能陪你聊天。**

当前迭代 `3.0.5-tiya`：**多轮对话层** —— 聊天与解题在同一条链上，答案仍然不编事实。

## 目标怎么变的

立项时你要求"不能只是接话，必须能解决问题"，所以前四轮全在造求解能力；
现在你说"我的目标是他能和我聊天"——这不是推翻，是**补全**：一个只会算题的东西不像助手，
一个只会聊天的东西不解决问题。两者得长在同一副骨架上。

冲突点很实在：硬约束写着"答案必须可复算或带出处，不编造"，而聊天天然像生成。
解法不是放宽约束去换一个生成模型（PyTorch 仍被禁止），而是把硬约束细化：

> **不编造事实**，但允许自然措辞；措辞来自带出处的对话卡，不现场生成。

于是聊天被做成 Harness 里的一类可溯源能力，而不是另起一套模型。

## 硬约束

- 禁止 PyTorch 及任何深度学习训练框架，不加载模型权重
- 允许 jieba；缺失或低配档位时降级为「单字 + bigram + 静态领域词表」
- 允许爬虫拉语料，但 URL / 邮箱 / HTML / @前缀 / 表情码 / 控制字符必须先清洗再入库
- 索引与求解器只用 Python 标准库，断网可跑
- 答案必须**可复算**或**带出处**；**不编造事实**，都不满足时明确认输
- 两条切词路径口径一致：high 与 low 跑同一套题库，正确率与幻觉率都要对齐
- 聊天应答必须带出处（对话卡 + doc_id），查表/求解意图明确时聊天让位

## 架构

```
QQ 群 / CLI REPL / Python API        <- 传输层（qq_bot.py / moon/cli.py）
        ↓
MoonShadowAI.converse()              <- 多轮入口（moon/dialog.py 会话状态）
  resolve: 清口头语 → 指代消解 → 追问继承 → 起始 $prev
        ↓
FatFishHarness                       <- 工具编排骨架
  split → route → extract → call → verify → $prev → retry → compose → trace
        ↓                    ↓                    ↓
  12 个确定性工具          BM25 倒排索引      FatFishBench
  calc/percent/unit/date/  retrieve/lookup    53 题题库+判分器
  base/gcdlcm/stat/speed/  （可持久化缓存）
  fact / chat ★                  ↑
        └──── 结构化数值 / 对话卡 ─┘  运行时活事实
```

**对话层与 Harness 是接力关系**：`DialogManager.resolve()` 把上一轮的数值结果交给
Harness 的 `$prev` 起点，于是「聊着聊着算一题、算完接着追问」在同一条链上完成，
不存在"聊天模式"和"解题模式"的切换。

## 目录

| 文件 | 作用 |
| --- | --- |
| `moon/dialog.py` | 会话状态、追问继承、指代消解（本轮新增） |
| `moon/tokenizer.py` | 三档切词：jieba / bigram+领域词表 / 档位配置 |
| `moon/corpus.py` | 去 URL 清洗、爬虫、分块、jsonl 读写 |
| `moon/index.py` | BM25 + 签名校验 + zlib 持久化 + 自适应置信下限 |
| `moon/tools.py` | 12 个确定性工具 + 路由打分 + 活事实/对话卡 |
| `moon/harness.py` | FatFishHarness 编排、多步链、回溯、跨轮 `$prev` |
| `moon/bench.py` | FatFishBench 题库、判分器、指标与 Markdown 看板 |
| `moon/trainer.py` | FatFishTrainer 语料编译（CI 训练任务）与产物校验 |
| `moon/engine.py` | `ask / converse / ask_text / reload / stats` |
| `moon/cli.py` | ask / chat / trace / tools / stats / crawl / bench / train / eval |
| `qq_bot.py` | QQBotSDK 接入（传输层，不进内核） |
| `.github/workflows/v3-tiya-eval.yml` | CI：high / low 双档自动回归 |
| `.github/workflows/v3-tiya-train.yml` | CI：FatFishTrainer 训练任务 + 产物闸门 |
| `data/seed_corpus.jsonl` | 内置 24 条知识卡 |
| `data/dialog_corpus.jsonl` | 18 条对话卡（寒暄/身份/能力/情绪/告别/边界…） |
| `data/eval_cases.jsonl` | 53 道评测题（单步/链式/事实/对话/检索/拒绝） |
| `data/compiled.json` | 编译产物基线（8 事实 / 2 候选 / 1448 规则） |
| `smoke_test.py` | 一键自测，含多轮对话与降级路径 |

## 快速开始

```bash
pip install -r requirements-core.txt
python3 smoke_test.py

python3 -m moon.cli --profile low chat --session demo    # 多轮 REPL，手机推荐档
python3 -m moon.cli --profile low eval                   # 53 题全量回归
python3 -m moon.cli --profile low train --out data/compiled.json
python3 -m moon.cli verify-compiled data/compiled.json
```

```python
from moon import MoonShadowAI
ai = MoonShadowAI(profile="low")
out = ai.converse("你好", "our-chat")
# answer / tools / sources / verified / confidence / chain / steps
# trace / trace_text / latency_ms / dialog{turn, mode, inherited, last_value}
```

`--no-index` 关闭索引缓存；`--compiled` 加载 CI 训练产物；`--session` 让 `ask` 也走多轮。

## 聊起来是什么样

```
你> 你好
Tiya> 我在。MoonShadowAI V3 Tiya，本地跑着，不用联网。想聊两句，或者直接丢个题给我算都行。
      [工具] chat · [来源] [打招呼] 对话卡#01
你> 3公里等于多少米
Tiya> 3 公里 = 3000 米                      [工具] unit · [可复算]
你> 再乘以 2
Tiya> (3000) * 2 = 6000                    [工具] calc · [可复算]
你> 聊点什么吧
Tiya> 我这边新鲜事就这些：……               [工具] chat · [来源] [随便聊聊] 对话卡#10
你> 再加 5
Tiya> (6000) + 5 = 6005                    [工具] calc · [可复算]
```

中间插一句闲聊，上一步的结果**不丢**；`dialog.last_value` 一直挂着，
下一句半截的「再加 5」就能接上。这就是"聊天 + 解题"融合的实际兑现。

### 对话层做了什么

| 机制 | 说明 |
| --- | --- |
| 会话状态 | 按 id 管最近 20 条历史、上轮问题/答案/数值/工具，超 256 个会话淘汰最旧 |
| 口头语清理 | 去掉「那/嗯/对了」和句尾「呢/吧」，不动「再/然后」（留给 Harness 拆步） |
| 指代消解 | 「它/这个/刚才那个」还原为上轮结果或上轮问题 |
| 追问继承 | 半句动作（「再乘以 2」）+ 上轮数值 → 注入 Harness 起始 `$prev` |
| 重复请求 | 「再算一次/重来」直接复用上轮问题 |
| 模式标注 | `chat` / `solve` / `followup`，只进 trace 与指标，不做模式切换 |

**`chat` 工具**用对话卡的 `keywords` 做最长短语匹配（而非 BM25）：短句寒暄如「你好」「再见」
切词后只剩一两个 token，BM25 容易召回失败；明确意图短语更稳，且**不依赖切词实现**，
high / low 两档口径天然一致。命中后抽取对话卡原文应答，附
`来源 / intent / doc_id / BM25 补充分`，要求非单字命中，否则不硬聊。

**让位规则**：问句含「是什么/工具清单/已注册/多少/换算」等信号时 `_chat_extract` 直接放弃，
把答案交给 lookup / retrieve / fact —— 知识卡定义比对话卡自述更权威。
题库用 `defer` 判分类型专门盯这条。

## 12 个工具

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
| `fact` | 抽取语料 facts 与运行时活事实（检索→求解的桥） |
| `chat` | 可溯源对话：寒暄/身份/能力/情绪/告别（抽取式应答） |
| `lookup` | 本地知识卡查表（关键词加权 + 切词交集） |
| `retrieve` | BM25 抽取式作答，附 doc_id、分数、命中词、来源 |

**活事实不会漂移**：`已注册工具数 / 内置知识卡数 / 对话卡数 / 检索置信下限 /
工具调用预算 / 词表规模` 由 engine 从实际索引与工具表派生。对话卡里也不写死题库数量
（上轮踩过：写了"42 道"，加完对话用例就成了 53 道）。

## 设备档位与冷启动

| 档位 | 切词 | 命中缓存新进程冷启动 | 其中词典预热 | 题库 |
| --- | --- | --- | --- | --- |
| `high` | jieba 全量词典 | ~590 ms | ~571 ms（97%） | 53/53 |
| `low` | bigram + 静态领域词表 | ~27 ms | 0.02 ms | 53/53 |

无缓存新进程：`high` ~611 ms / `low` ~6.6 ms。两者正确率、幻觉率、出处覆盖完全一致。
**瓶颈不在 BM25 而在 jieba 词典懒加载**，缓存消除不掉，换切词路径才是端侧解法。

## CI 训练任务（FatFishTrainer）

"训练"= 把语料**编译成结构化事实、候选事实与检索规则**，不涉及梯度/权重/PyTorch。
流水线（`.github/workflows/v3-tiya-train.yml`）：

```
push v3-tiya / 手动触发
→ 可选爬语料（失败不阻断）
→ FatFishTrainer 编译（low 档，语料含知识卡 + 对话卡）
→ verify-compiled 完整性闸门  ← 事实缺出处/值非法/野键就红灯
→ Step Summary 事实表与候选清单
→ 用编译产物跑 high + low 双档 53 题回归 + 多轮对话自检
→ 上传 artifact → 可选回写分支（[skip ci] 防循环）
```

语料挖出的数字一律进候选、**不自动提升为事实**；冲突只记 warning 并保留活事实。
产物通过 `MoonShadowAI(compiled=...)` 或 `--compiled` 加载，`fact` 工具照常消费。

## 接入 QQBotSDK

```bash
pip install -r requirements-extra.txt
QQBOT_APP_ID=你的AppID QQBOT_APP_SECRET=你的AppSecret python3 qq_bot.py
```

`Intents(public_messages=True)` 订阅群聊/单聊事件，`on_group_at_message_create` 接 @ 消息。
**会话 key**：群用 `group_openid`、单聊用 `author.member_openid`、频道用 `channel_id`，
所以群里连续 @ 我能顺着上轮追问。开放平台需额外勾选**群聊场景**并等审核。

群内指令：`/help`、`/tools`、`/stats`、`/facts`、`/bench`、`/history`、`/reset`、
`/trace <问题>`（轨迹里能看到 `dialog` 阶段的跨轮注入）。

## 实测汇总

| 路径 | 回归 | 幻觉率 | 出处覆盖 | 链式 | 对话标签 | 峰值内存 |
| --- | --- | --- | --- | --- | --- | --- |
| high (jieba) | 53/53 | 0% | 100% | 100% | 100% | ~172 KB |
| low (bigram) | 53/53 | 0% | 100% | 100% | 100% | ~171 KB |

`smoke_test.py` 37/37（含 7 轮连续对话与"会话中仍拒绝无依据问题"），
`bench` 双档 12/12；单次提问 p50 约 0.5ms、p95 约 2.8ms；工具覆盖 12/12。

## 下一步思考

聊天能力上线后，真正的短板从"能不能接话"变成了**接话的深度**：

1. **条件分支与方案比较**：链仍是线性的，做不了「如果…就…」「哪个更划算」。
   这需要 Harness 支持分支轨迹与回溯求解，是推理结构的升级。
2. **让对话也可学习**：现在对话卡是手写的，训练任务只把它们编译成检索规则。
   下一步可以从爬来的对话语料里自动编译成带意图标签的候选卡（仍不自动提升，
   过完整性闸门 + 回归才能进运行时），这才是"聊天能力随语料增长"。
3. **个性化而不越界**：会话记忆目前只在内存里、不落云端；要长期记忆得先解决
   "记忆也必须有出处"的问题，否则隐私与幻觉一起回来。

这三步之后才轮到 Android 真机内存、耗电与冷启动实测。
