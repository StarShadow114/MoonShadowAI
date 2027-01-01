# MoonShadowAI V3 Tiya

让手机也能用上本地的好用 AI。**既能解决问题，也能陪你聊天；开放性问题也能答。**

当前迭代 `3.1.0-tiya`：**端云混合** —— 手机端无权重内核 + 魔搭创空间的
Qwen2.5-0.5B 超小量化模型（GGUF / llama.cpp），模型是可替换插件。

## 先回答"这难道不是生成式神经网络 AI 吗"

**之前不是。** 从立项到 3.0.5，Tiya 是符号系统：jieba/bigram 切词 + BM25 倒排索引
+ 确定性工具 + 抽取式应答。没有权重文件、没有推理引擎，也没有模型去"读"提示词；
那时说的系统提示词是 FatFishHarness 的**可执行行为契约**。这源于你最初的硬约束：
禁 PyTorch、要手机本地、要能解题而不是接话。

**现在按你的新方向，神经网络来了，但放在云端。** 在魔搭创空间部署
`Qwen2.5-0.5B-Instruct q4_k_m GGUF`（约 379 MB，CPU 约 25 tok/s，加载约 374 MiB），
用 llama.cpp 推理，对外给 OpenAI 兼容 `/v1/chat/completions`。手机端仍是无权重内核，
通过 model provider 插件调用它；**断网、超时、熔断都自动回落**到 BM25/工具路径。
所以严格说：这是"端云混合的生成式 AI"，不是"纯本地神经网络 AI"。

硬约束因此细化为：

- 手机端内核不加载权重、不使用 PyTorch；神经网络推理只在创空间（llama.cpp GGUF）
- **系统提示词现在是真的模型 prompt**：服务端注入 `messages[0]`，端侧
  `moon/system_prompt.py` 是同源契约；插件可贡献片段，但越权片段被 guard 拒绝
- 生成答案**必须带出处**：无证据不生成、脱离证据的生成被覆盖率守卫拦下
- 两条切词路径口径一致；查表/求解意图明确时聊天让位

## 关于"直接套 DeepSeekHarness 的插件系统和网页 UI"

查证过：DSH (`deepseek-ai/deepseek-harness`) 确实 MIT 开源、"一切皆插件"、
`npx @deepseek-ai/dsh web` 起 Web UI，底层是 Cordis、TypeScript monorepo、要求
Node ^22.19 / >=24，默认走模型 API。[仓库](https://github.com/deepseek-ai/deepseek-harness)
· [文档](https://deepseek-harness.github.io/deepseek-harness/) · [插件指南](https://deepseekdocs.com/en/docs/user-guide/plugins)

**没有直接搬源码**——那会引入 Node/Cordis/前端构建链，破坏"手机本地、只用标准库、
断网可跑"。套过来的是**架构契约**：

| DSH | Tiya 对应 |
| --- | --- |
| 一切皆插件 / Cordis 组合树 | `moon/plugins.py` 声明式清单 + `composition()` dump |
| `dsh plugin add` / 插件面板 | `plugins/*.dsh-plugin.json` + `moon plugins` + 网页启停 |
| system-prompt 插件缝 | `moon/system_prompt.py`（真 prompt + guard） |
| model provider 插件 | `plugins/tiya-studio` → `moon/model_provider.py` |
| `dsh web` / TOOL 轨迹视图 | `moon/webui.py` 本地 3080，左会话右工具轨迹 |
| `--dump-config` | `moon plugins` 输出组合树 |

网页 UI 是纯标准库 HTTP 服务，绑定 127.0.0.1，不联网、不依赖前端框架；
形态对齐 DSH 的轨迹视图（Step / 参数 / 结果 / 校验 / 耗时）。

## 架构

```
QQ 群 / CLI REPL / 网页 UI            <- 传输层
        ↓
MoonShadowAI.converse()              <- 会话状态 + 追问继承
        ↓
FatFishHarness                       <- 编排、校验、轨迹、出处守卫
  split → route → extract → call → verify → $prev → retry → compose
        ↓                    ↓                    ↓
  14 个工具（含 llm）      BM25 双索引        FatFishBench 63 题
  calc/.../chat/openqa/    （可持久化缓存）     + 模型契约测试
  llm ★
        │
        └── model provider 插件 ──HTTPS──> 魔搭创空间
                                          Qwen2.5-0.5B GGUF (llama.cpp)
                                          真 system prompt 注入
```

`llm` 工具的生成链条（**这是"能回答开放性问题"真正的兑现**）：

```
开放性问句 → BM25/关键词召回证据 → 无证据则不生成
→ 真系统提示词 + 证据上下文注入 → 创空间 0.5B 生成
→ 依据覆盖率守卫 → 附出处 → compose 答案
```

覆盖率低于 0.22 或模型返回无关内容 → 丢弃生成结果，回落抽取式答案。
云端不可达 / 连续失败熔断 → 回落无权重路径。所以"生成式"是增强，不是幻觉的口子。

## 目录

| 文件 | 作用 |
| --- | --- |
| `moon/system_prompt.py` | 系统提示词契约、guard、插件片段、覆盖 |
| `moon/model_provider.py` | OpenAI 兼容客户端、健康检查、超时与熔断 |
| `moon/plugins.py` | 声明式插件清单、校验、组合树、启停 |
| `moon/webui.py` | 纯标准库网页 UI（3080）与本地 API |
| `studio/app.py` | 创空间 API 服务器（GGUF 下载 + llama-server + 代理鉴权） |
| `studio/Dockerfile` / `ms_deploy.json` | 创空间 Docker 部署，端口 7860 |
| `moon/dialog.py` | 会话状态、指代消解、跨轮 `$prev` |
| `moon/tools.py` | 14 个工具（含 chat / openqa / llm）与语言检测 |
| `moon/harness.py` | FatFishHarness 编排、校验、轨迹 |
| `moon/engine.py` | ask / converse / reload_plugins / stats |
| `moon/cli.py` | ask/chat/trace/tools/stats/crawl/bench/train/eval/web/plugins/prompt/model |
| `qq_bot.py` | QQBotSDK 接入（多轮会话） |
| `plugins/` | 5 个插件清单 + 扩展语料/对话卡 |
| `tests/model_contract_test.py` | mock 创空间的模型契约测试 |
| `data/eval_cases.jsonl` | 63 道评测题 |

## 快速开始

```bash
pip install -r requirements-core.txt
python3 smoke_test.py
python3 tests/model_contract_test.py         # 不需要真实创空间

python3 -m moon.cli --profile low chat
python3 -m moon.cli --profile low eval
python3 -m moon.cli plugins                  # dump 组合树
python3 -m moon.cli prompt                   # 看真系统提示词契约
python3 -m moon.cli model --health           # 探测创空间
python3 -m moon.cli web                      # 网页 UI: http://127.0.0.1:3080
```

接创空间（部署见 `studio/README.md`）：

```bash
export TIYA_MODEL_BASE_URL="https://<创空间>.ms.show/v1"
export TIYA_MODEL_TOKEN="<TIYA_API_TOKEN>"
python3 -m moon.cli --profile low ask "Who are you" --json
```

```python
from moon import MoonShadowAI
ai = MoonShadowAI(profile="low")
out = ai.converse("Explain how the index works", "our-chat")
# answer / tools / sources / verified / trace / dialog / latency_ms
```

## 创空间部署（神经网络那半边）

`ms_deploy.json`：`sdk_type=docker`、`port=7860`、
`resource_configuration=platform/2v-cpu-16g-mem`（2 核 16G 免费档）。

**推荐走 ModelScope CLI**（`pip install modelscope` 得到 `ms`）：

```bash
export MODELSCOPE_API_TOKEN="ms-..."     # 魔搭访问令牌，需 read+write
export TIYA_API_TOKEN="<自定义长随机串>"  # 端侧调用 API 用
./deploy_studio.sh                       # create → secret → git push → deploy → logs
```

脚本用 `ms create / ms secret add / ms deploy / ms logs` 完成创建与配置，
创空间文件上传走 git（`ms upload` 不支持 studio 类型）。也可手动：
魔搭 → 创建创空间 → 编程式 / 快速部署并创建，上传 `studio/`，Secret 管理加
`TIYA_API_TOKEN`。启动后自动用 modelscope SDK 下载官方 GGUF 并起
`llama-server -t 2 -c 2048`（无 PyTorch），端侧配上
`TIYA_MODEL_BASE_URL` / `TIYA_MODEL_TOKEN`。

接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（非流式）。
服务端把 `TIYA_SYSTEM_PROMPT` 作为 `messages[0]` 注入，客户端传的 system 会被替换，
避免端侧绕过行为契约。免费 CPU 档是共享资源，别当生产高并发服务。

## 插件系统

清单文件 `plugins/<name>.dsh-plugin.json`，类型：
`prompt`（提示词片段）/ `corpus`（语料）/ `dialog`（对话卡）/ `panel`（UI 面板）/
`tool`（工具开关）/ `model`（模型 provider）。只提供数据与声明，**不执行任意代码**；
越权提示词片段由 guard 拒绝，校验不过的清单直接不启用。

```bash
python3 -m moon.cli plugins | head -40
```

当前 5 个插件：双语应答片段、QQ 接入面板、扩展语料、扩展对话卡、
创空间模型 provider。网页 UI 的「插件」页可看组合树，
`/api/plugin` 可运行时启停（写回清单，`reload_plugins()` 立即生效）。

## 实测

| 路径 | 回归 | 幻觉率 | 出处覆盖 | 链式 |
| --- | --- | --- | --- | --- |
| high (jieba) | 63/63 | 0% | 100% | 100% |
| low (bigram) | 63/63 | 0% | 100% | 100% |

`smoke_test.py` 37/37；`tests/model_contract_test.py` 10/10（真 prompt 注入、
无依据不生成、脱离证据拒答、guard、断网回落）；工具 14/14；
单次提问 p50 约 0.5ms（不调模型时）；创空间调用另计网络与 0.5B 生成耗时。

## 下一步

1. 真机联调：创空间部署后量首字延迟、失败率与流量，调 `timeout` / 熔断阈值
2. 让证据片段参与模型选择（按 BM25 分数排序注入，减少 0.5B 的上下文噪声）
3. 把聊天能力也编译成候选对话卡（训练任务从语料自动出卡，仍过闸门与回归）
4. 之后才是条件分支求解、Android 真机内存/耗电实测
