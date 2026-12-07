# MoonShadowAI-v1-fast

[![tests](https://github.com/StarShadow114/MoonShadowAI-v1-fast/actions/workflows/tests.yml/badge.svg)](https://github.com/StarShadow114/MoonShadowAI-v1-fast)

仓库地址：<https://github.com/StarShadow114/MoonShadowAI-v1-fast>

> **当前分支：`v2`，版本 `v2.3.0-qq-login`。** v2 把自研 GRU 从约 10 万参数扩到
> 约 57.5 万参数，训练语料从 6.8 万字扩到约 121 万字，并加入 Textual 安装器、
> 终端界面、语料采集接口、项目自带的 Web 控制台和 OneBot 11 QQ 接入。
> `main` 分支保留 v1.2 轻量版。

**不使用 PyTorch，也不使用 TensorFlow / JAX。** 核心运行时只依赖 Python 标准库；
Web 控制台使用标准库 `http.server`，没有 FastAPI、Node 构建或 CDN 依赖。

## v2.3 做了什么

- **网页 QQ 登录向导**：QQ 页签可以打开 NapCat 扫码登录页，登录后在网页内保存 OneBot 配置并立即启动。
- **QQ 配置热加载**：OneBot 地址、token、群白名单、触发方式在网页内修改，不再需要重启控制台。
- **接入 QQ**：OneBot 11 HTTP 适配器，支持 NapCat / LLOneBot。
- 群聊 @ 或 `/` 前缀触发；私聊直接回复；支持群白名单、限流和长消息拆分。
- Web 控制台新增 **QQ 面板**：登录入口、连接状态、事件/回复计数、回调地址和错误信息。
- **移除 AstrBot**：不再 vendor AGPL 运行时，也不需要额外安装 1 GB 依赖。
- 控制台默认只监听 `127.0.0.1`；远程绑定时自动要求/生成访问 token。

## v2 模型

| 项目 | v1.2 | v2 |
|---|---|---|
| 参数量 | 103,200 | **575,232** |
| 训练语料 | 约 6.8 万字 | **约 121 万字** |
| 词表 | 512 | **1024** |
| 架构 | GRU emb32/hidden96 | **GRU emb64/hidden256** |
| 安装器 | 无 | **Textual 向导** |
| 界面 | TUI | **TUI + Web 控制台 + QQ** |
| 语料来源 | 本地文本 | **公版小说/诗词 + 可选采集** |

```text
字符 → Embedding(64) → 单层 GRU(256) → Linear(1024) → Softmax → 下一个字
```

模型推理时只维护一个 GRU 隐藏状态，不需要 KV cache；纯 Python 路径在 ARM32 上
仍然可以运行，只是新模型比 v1 慢。

## 快速开始

需要 Python 3.8+。

```bash
cd MoonShadowAI-v1-fast

# 推荐：Textual 安装器（会询问是否切换清华 PyPI 镜像）
python3 install.py

# 如果 Textual 已安装，也可以直接启动
python3 moonshadow.py install

# 查看 v2 模型
python3 moonshadow.py info

# 续写 / 指令对话 / TUI
python3 moonshadow.py generate --prompt "却说" --tokens 80
python3 moonshadow.py chat
python3 moonshadow.py tui

# 启动自带 Web 控制台
python3 moonshadow.py web
# 默认地址：http://127.0.0.1:6185

# 打开控制台的 QQ 页签：打开 NapCat 扫码登录，保存 OneBot 配置
python3 moonshadow.py web
```

安装器会：

1. 让你选择 **清华 PyPI 镜像 / 官方 PyPI / 自定义镜像**；
2. 选择模型档位（nano / v2 / v2-large）；
3. 安装 NumPy、Textual 等可选依赖；
4. 构建合并语料并写入部署配置；
5. 可选生成语料采集配置（默认不启动采集）。

安装器配置在 `configs/install.json`；采集 Token 在 `configs/ingest.env`（600 权限，
不会进入 git）。

## Web 控制台

```bash
python3 moonshadow.py web
```

打开 <http://127.0.0.1:6185>。如果端口已被占用，命令会给出提示，可以改用
`--port 6186`，或用 `--port 0` 让系统挑一个空闲端口。控制台包含：

- **对话**：指令 / 续写模式，NDJSON 流式输出，可中途停止；
- **会话参数**：temperature、top-p、top-k、最大生成长度和随机种子；
- **模型**：参数量、词表、后端、检查点大小、训练元数据；
- **语料**：已采集消息数、字符数、来源分布和接入命令；
- **QQ**：NapCat 扫码登录入口、OneBot 配置保存、连接状态和错误；
- **关于**：能力说明、本机 API 和版本信息。

### 远程访问与 Token

默认只监听本机。绑定非回环地址时必须提供 token：

```bash
# 手动指定
python3 moonshadow.py web --host 0.0.0.0 --port 6185 --token 你的token

# 不指定时会自动生成并打印
python3 moonshadow.py web --host 0.0.0.0
```

Token 可以通过 URL 的 `?token=...` 传入，也可以在控制台弹出的登录框里填写；前端
只会把它保存在本机 `localStorage`。

### 本机 API

控制台同时是一个可复用的本地聊天 API，外部 bot 适配器可以直接调用：

```bash
curl -s http://127.0.0.1:6185/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"1+1 等于几","mode":"assistant","stream":false}'
```

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查（不需要 token） |
| GET | `/api/status` | 模型、后端、引擎、检查点信息 |
| GET | `/api/corpus` | 语料采集统计 |
| GET | `/api/qq/status` | QQ 桥状态（需要控制台 token） |
| GET | `/api/qq/config` | 当前 QQ 配置，不返回 token |
| POST | `/api/qq/config` | 保存并热启动/停止 QQ 桥 |
| POST | `/api/chat` | 聊天；默认 NDJSON 流式，`stream:false` 返回普通 JSON |
| POST | `/onebot/event` | OneBot 11 事件回调；用独立 webhook secret 鉴权 |

`POST /api/chat` 支持 `mode`、`temperature`、`top_k`、`top_p`、`max_tokens`、`seed`；
返回事件类型为 `start` / `delta` / `done` / `error`。控制台没有引入 FastAPI，
也不会把 API key 写进前端。


## 接入 QQ（OneBot 11 / NapCat）

项目不捆绑 QQ 协议，也不接触 QQ 密码。QQ 扫码由 **NapCat** 完成，MoonShadow
负责在网页里引导登录、保存 OneBot 配置并回复消息：

```text
网页 QQ 页签 → 打开 NapCat 登录页 → 手机 QQ 扫码
                                      ↓
NapCat HTTP API + 事件上报 ←→ MoonShadow QQ 桥
```

### 1. 启动 NapCat

先安装并启动 NapCat / LLOneBot，用它的 WebUI 登录 QQ。默认地址是：

```text
http://127.0.0.1:6099/webui
```

访问 token 在 NapCat 启动日志里的 `webui?token=...`，或 `webui.json` 中。

### 2. 在网页里登录

打开 MoonShadow 控制台，进入 **QQ** 页签：

1. 填写 NapCat WebUI 地址和 token；
2. 点 **打开扫码登录页**，用手机 QQ 扫码登录；
3. 在 NapCat 里新建并启用 **HTTP API**（默认 3000）和 **HTTP 事件上报**；
4. 回到网页，填写 OneBot API 地址、token 和群白名单，点 **保存并连接**。

NapCat 的 HTTP 事件上报地址填：

```text
http://127.0.0.1:6185/onebot/event
```

如果设置了事件 secret，在请求头带
`Authorization: Bearer <MOONSHADOW_QQ_WEBHOOK_SECRET>`。

网页保存的配置在 `configs/qq.json`（600 权限，不入 git）；下次启动会自动加载。

### 3. 也可以使用命令行

```bash
python3 moonshadow.py web \
  --qq-api http://127.0.0.1:3000 \
  --qq-token 你的OneBotToken \
  --qq-groups 123456789,987654321
```

或者使用环境变量：

```bash
export MOONSHADOW_QQ_API_BASE=http://127.0.0.1:3000
export MOONSHADOW_QQ_ACCESS_TOKEN=你的OneBotToken
export MOONSHADOW_QQ_GROUPS=123456789
python3 moonshadow.py web
```

### 4. 使用方式

- 群聊：@ 机器人，或发送以 `/` 开头的指令；
- 私聊：直接发消息；
- `/help`：能力说明；
- `/status`：模型和 QQ 状态；
- `/story 开头文字`：显式切换 GRU 续写；
- 普通文本走本地指令层（或配置好的 OpenAI 兼容接口）。

默认群白名单为空时回复所有群；建议显式填写 `--qq-groups`。群聊默认只响应 @ 或
`/` 前缀，避免刷屏；可通过 `--qq-trigger mention|prefix|mention_or_prefix|all` 调整。
同一群/私聊默认 0.8 秒内只回复一次。

### 环境变量

| 变量 | 说明 |
|---|---|
| `MOONSHADOW_QQ_API_BASE` | OneBot HTTP API，例如 `http://127.0.0.1:3000` |
| `MOONSHADOW_NAPCAT_WEBUI` | NapCat WebUI，默认 `http://127.0.0.1:6099/webui` |
| `MOONSHADOW_QQ_CONFIG` | QQ 配置保存路径，默认 `configs/qq.json` |
| `MOONSHADOW_QQ_ACCESS_TOKEN` | OneBot API access token |
| `MOONSHADOW_QQ_GROUPS` | 群白名单，逗号分隔；空 = 所有群 |
| `MOONSHADOW_QQ_TRIGGER` | `mention` / `prefix` / `mention_or_prefix` / `all` |
| `MOONSHADOW_QQ_PREFIX` | 指令前缀，默认 `/` |
| `MOONSHADOW_QQ_WEBHOOK_SECRET` | 可选，保护 `/onebot/event` |
| `MOONSHADOW_QQ_RATE_LIMIT` | 同会话最小回复间隔，默认 `0.8` 秒 |
| `MOONSHADOW_QQ_STORY_TOKENS` | `/story` 最多生成字数，默认 `80` |

QQ 扫码登录、协议实现和账号风控由 NapCat/LLOneBot 负责；MoonShadow 不接收 QQ
密码，也不直接保存 QQ 登录令牌。请遵守 QQ 平台规则，不要用主账号做高风险自动化。
项目只处理 OneBot 11 HTTP 事件，不包含 AGPL QQ 协议代码。

## 训练 v2

v2 使用公版《西游记》全文、唐诗宋词子集和原创短篇，合计约 121 万字：

```bash
# 1. 合并语料（可选，把已同意采集的语料也带上）
python3 scripts/build_corpus.py --include-collected

# 2. 训练约 57.5 万参数模型
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 moonshadow.py train \
  --data data/v2_corpus.txt \
  --out checkpoints/moonshadow-v2.json.gz \
  --compress \
  --steps 5000 \
  --batch-size 16 \
  --seq-len 32 \
  --emb 64 \
  --hidden 256 \
  --max-vocab 1024 \
  --lr 0.002 \
  --dropout 0.1 \
  --val-ratio 0.02
```

参数更多、语料更大，训练时间也明显变长。验证损失最低的检查点会自动保存；小语料
容易过拟合，请用 `--resume` 做增量训练或调整 dropout。

### 模型档位

| 档位 | 参数 | 用途 |
|---|---:|---|
| nano | 约 0.10M | ARM32 快速推理 |
| v2 | 约 0.58M | 当前默认 |
| v2-large | 约 1.2M | 更强但训练/推理更慢 |

预设参数也写在 `moonshadow/install.py` 的 `PROFILES` 中。

## 可选语料采集

项目提供一个本地语料接收服务，默认关闭。它只接受带有 `consent=true` 的文本，并对
URL、邮箱、电话、长数字、原始平台 ID 做过滤/哈希。AstrBot 已移除；任何聊天适配器
都可以直接 POST 到该接口。

```bash
# 启动本机接收服务（token 随机生成并打印）
python3 moonshadow.py ingest --port 8765

# 外部适配器请求示例
curl -s http://127.0.0.1:8765/v1/ingest \
  -H 'Authorization: Bearer <token>' \
  -H 'Content-Type: application/json' \
  -d '{"text":"这是一条明确同意采集的文本","source":"adapter","consent":true}'
```

采集后的数据在本机 `data/collected/messages.jsonl`；训练时用：

```bash
python3 scripts/build_corpus.py --include-collected
```

**重要：** 不要采集私聊，不要在成员不知情时启用；请先获得群管理员和成员同意，
并遵守当地法律和平台规则。

## TUI

```bash
python3 moonshadow.py tui
```

- 默认指令模式：本地指令层处理时间、计算、文本变换、帮助等有限命令，不自动讲故事；
- `/mode story`：切换到本地 GRU 续写；
- `/mode assistant`：切回指令模式；
- `F2`：打开 Debug 标签页（检查点、参数量、后端、采样参数、最近事件）；
- `F1`：帮助；`Ctrl+Q`：退出。

本地 57.5 万参数模型无法替代 ChatGPT 式的开放问答；如果你需要真正的开放问答，
可以配置 OpenAI 兼容接口（见 `.env.example`）。

## 命令行

```text
python3 moonshadow.py install     Textual 安装 / 部署向导
python3 moonshadow.py web         本机 Web 控制台（对话 / 模型 / 语料 / QQ）
python3 moonshadow.py train       训练模型（支持 --resume 续训）
python3 moonshadow.py generate    显式续写
python3 moonshadow.py chat        指令对话（/mode story 切换续写）
python3 moonshadow.py tui         TUI（对话 + Debug）
python3 moonshadow.py ingest      可选语料接收服务
python3 moonshadow.py eval        验证损失 / 困惑度 / 样本
python3 moonshadow.py bench       测速
python3 moonshadow.py info        检查点信息
python3 moonshadow.py doctor      检查本机环境
```

`generate` 支持 `--temperature`、`--top-k`、`--top-p`、`--repetition-penalty`、
`--seed`、`--stream`。`train` 支持 `--dropout`、`--resume`、`--compress`。

## Python API

```python
from moonshadow.generate import generate
from moonshadow.model import NeuralLM

model = NeuralLM.load("checkpoints/moonshadow-v2.json.gz")
text = generate(
    model, model.tokenizer, prompt="却说", max_new_tokens=60,
    temperature=0.8, top_k=20, top_p=0.95, seed=7,
)
print("却说" + text)
```

## 本机实测（v2）

Android aarch64、NumPy 后端，575,232 参数：

| 后端 | 生成速度 | 单字耗时 |
|---|---:|---:|
| NumPy | 约 905 字/秒 | 约 1.1 ms |
| 纯 Python | 约 14 字/秒 | 约 70 ms |

训练 5,000 步约 967 秒。ARM32 的纯 Python 推理会明显更慢；如果只需要轻量模型，
使用 `checkpoints/moonshadow-v1-fast.json`。

## 项目结构

```text
MoonShadowAI-v1-fast/
├── install.py                 # Textual 安装器 bootstrap（含清华源询问）
├── moonshadow.py              # CLI 入口
├── moonshadow/
│   ├── backend.py             # NumPy / 纯 Python 后端
│   ├── tokenizer.py           # 字符级分词器
│   ├── model.py               # GRU 前向 / BPTT / 检查点
│   ├── trainer.py             # Adam / 训练 / 验证 / 续训
│   ├── generate.py            # 采样与生成
│   ├── assistant.py           # 本地指令层 / OpenAI 兼容后端
│   ├── ingest.py              # 可选语料接收 API
│   ├── web.py                 # 标准库 Web 控制台 / JSON API
│   ├── webui/                 # 控制台 HTML / CSS / JS（无构建步骤）
│   ├── qq.py                  # OneBot 11 HTTP QQ 适配器
│   ├── install.py             # 安装器核心逻辑
│   ├── installer_tui.py       # Textual 安装向导
│   ├── tui.py                 # Textual 对话 + Debug
│   └── cli.py
├── data/
│   ├── xiyouji_full.txt       # 公版《西游记》一百回
│   ├── poetry_subset.txt      # 公版唐诗宋词子集
│   ├── sample_moon.txt
│   └── README.md
├── scripts/
│   ├── build_corpus.py
│   └── ...
├── checkpoints/
│   ├── moonshadow-v1-fast.json
│   └── moonshadow-v2.json.gz
├── tests/
├── .github/workflows/tests.yml
└── LICENSE
```

## 实现说明

- 前向：手写 GRU 更新门/重置门/候选状态和 softmax。
- 反向：完整 BPTT，包括嵌入层梯度；dropout 只在训练时启用。
- 优化器：Adam + 梯度裁剪 + warmup/cosine 衰减。
- 续训：复用检查点字符表与模型结构，以旧验证损失为基线。
- 采样：temperature、top-k、top-p、重复惩罚。
- 安装器：Textual 表单 + 确认弹窗 + 线程化 pip/配置部署。
- Web：`ThreadingHTTPServer` + 原生 HTML/CSS/JS，NDJSON 流式返回，无前端构建。
- QQ：OneBot 11 HTTP 事件回调 + HTTP API 回复，零第三方依赖，支持触发/白名单/限流。
- 语料：本地 JSONL，采集层去重与脱敏，不持有原始平台 ID。

## 限制

- v2 仍只是约 57.5 万参数的自研小模型，**不是通义/DeepSeek 级模型**，不能可靠回答
  开放问题；本地指令模式只是一层有限命令处理。
- 字符级、1024 词表，生僻字会映射到 `<unk>`。
- 121 万字语料主要是古典白话和诗词，现代口语/知识问答能力有限。
- 训练主要在本机 CPU 上完成，速度受设备影响；小语料容易过拟合。
- 语料采集必须由使用者自行取得授权并承担合规责任。
- QQ 接入依赖外部 NapCat/LLOneBot；网页可以引导 NapCat 扫码登录，但项目本身不提供 QQ 协议实现。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖 GRU 数值梯度、dropout、top-p、检查点、续训、指令层、OpenAI 兼容接口、
语料采集鉴权/脱敏/去重、安装器规划、无头 TUI，Web 控制台的静态资源、鉴权、
流式聊天和语料 API，以及 OneBot 事件解析、群聊触发/白名单、私聊、Webhook 集成和网页 QQ 配置保存。
CI 不下载语料、不训练模型、不连接真实 QQ。

## 数据与许可

代码以 MIT 发布，见 [LICENSE](LICENSE)。语料来源与许可见
[data/README.md](data/README.md)；第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

模型名：**MoonShadowAI-v1-fast** · 分支：**v2** · 版本：**v2.3.0-qq-login**。
