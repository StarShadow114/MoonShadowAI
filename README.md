# MoonShadowAI

[![tests](https://github.com/StarShadow114/MoonShadowAI/actions/workflows/tests.yml/badge.svg)](https://github.com/StarShadow114/MoonShadowAI)

仓库地址：<https://github.com/StarShadow114/MoonShadowAI>

> **当前分支：`V2u`（v2-useful），版本 `v2.9.1-v2u`。** v2 把自研 GRU 从约 10 万参数扩到
> 约 57.5 万参数，训练语料从 6.8 万字扩到约 121 万字，并加入 Textual 安装器、
> 终端界面、语料采集接口、项目自带的 Web 控制台和 QQ 官方机器人控制台。
> `main` 分支保留 v1.2 轻量版。

**不使用 PyTorch，也不使用 TensorFlow / JAX。** 核心运行时只依赖 Python 标准库；
Web 控制台使用标准库 `http.server`，没有 FastAPI、Node 构建或 CDN 依赖。

## v2u 做了什么

- **DeepSeek 原始权重**：下载 `DeepSeek-R1-Distill-Qwen-1.5B` 的 `model.safetensors`（约 3.3 GiB），不是 GGUF。
- **本地指令引擎可切换**：通过 `config/MainConfig.json` 或 `MOONSHADOW_LLM_MODEL` 配置权重，按 ONNX → PyTorch → NumPy 顺序选择后端。
- **网页端 think 适配**：DeepSeek 的 `<think>...</think>` / `reasoning_content` 会流式显示为可折叠的“思考过程”，最终答案单独显示。
- **Harness JSON 协议**：聊天事件统一为单行 JSON 对象，最终 `done` 事件带完整 `output`；后续 Harness 前端直接消费即可。

## v2.5 做了什么

- **API 开放平台**：邮箱验证码注册、登录、API 密钥生成/撤销、余额和用量面板。
- **OpenAI 兼容 API**：`/v1/chat/completions`（含 SSE 流式）和 `/v1/models`。
- **按量计费**：新用户送 10 元测试额度，`0.00000001 元/token`（0.01 元/百万 tokens），仅 HTTP API 收费。
- **API 文档**：内置 `/docs`，包含认证、请求字段、流式、计费和错误码。
- **QQ 群问题排查**：增加 `[QQ]` 事件日志和平台配置指引。

## v2.4 做了什么

- **改用 QQ 官方机器人**：接入 `qq-botpy`，删除 NapCat/OneBot 适配器和扫码向导。
- **QQ 与 Web 控制台同端口**：QQ 控制台是 Web 控制台里的页签，机器人走 WebSocket 出站，不额外监听端口。
- **网页配置 AppID/AppSecret**：保存后热启动/停止机器人，配置写入 `configs/qq.json`（600 权限）。
- **安装器可选 NumPy**：NumPy 不再强制安装；不装时使用纯 Python 后端。
- **安装器可选 qq-botpy**：QQ 依赖作为可选项，不勾选也能运行核心功能。
- **移除 AstrBot**：不再 vendor AGPL 运行时，也不需要额外安装 1 GB 依赖。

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
cd MoonShadowAI

# 推荐：Textual 安装器（会询问是否切换清华 PyPI 镜像）
python3 install.py

# 只下载 DeepSeek ONNX 权重：安装 onnxruntime/tokenizers，写入 MainConfig，不打开 TUI
python3 install.py --download-weights

# 只下载原始 safetensors（需要自行安装 PyTorch 才能推理）
python3 install.py --download-weights --weights-format original
# 只下载文件，不装依赖；或指定目录（@ 表示项目根）
python3 install.py --download-weights --no-deps --weights-dir @models/deepseek

# 如果 Textual 已安装，也可以直接启动安装器
python3 moonshadow.py install

# 查看 v2 模型
python3 moonshadow.py info

# 续写 / 指令对话 / TUI
python3 moonshadow.py generate --prompt "却说" --tokens 80
python3 moonshadow.py chat
python3 moonshadow.py tui

# 启动自带 Web 控制台（QQ 官方机器人也在同一端口）
python3 moonshadow.py web
# 如果本地大模型加载太慢：先用轻量指令层启动
python3 moonshadow.py web --light
# 默认地址：http://127.0.0.1:6185
# QQ 控制台入口：http://127.0.0.1:6185/qq
# API 开放平台：http://127.0.0.1:6185/platform
# API 文档：http://127.0.0.1:6185/docs
```

安装器会：

1. 让你选择 **清华 PyPI 镜像 / 官方 PyPI / 自定义镜像**；
2. 选择模型档位（nano / v2 / v2-large）；
3. 可选安装 NumPy、Textual、qq-botpy；NumPy 不勾选时使用纯 Python；
4. 可选下载 DeepSeek ONNX 权重（约 2.0 GiB，默认关闭）；也可以直接用
   `python3 install.py --download-weights` 下载并写入 `config/MainConfig.json`；
5. 构建合并语料并写入部署配置；
6. 可选生成语料采集配置（默认不启动采集）。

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
- **QQ**：官方机器人控制台、AppID/AppSecret 配置、连接状态和错误；
- **API 平台**：注册/登录、API 密钥、余额、计费和用量明细；
- **API 文档**：`/docs`，可直接用 curl / OpenAI SDK 接入；
- **关于**：能力说明、本机 API 和版本信息。

对话输入框还支持控制台指令：

- `/status`：查看版本、后端、引擎、模型参数、运行时长、轮次和 QQ 状态；
- `/LastReply`（大小写不敏感，也接受 `/lastreply`）：查看上一轮 Tokens 总数、
  提示/生成拆分、输出速率 `x tok/s` 和耗时；
- `/help`：列出可用指令。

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
| GET | `/qq` | QQ 控制台同端口入口（跳转到控制台的 QQ 页签） |

`POST /api/chat` 支持 `mode`、`temperature`、`top_k`、`top_p`、`max_tokens`、`seed`。
返回是分块传输的 NDJSON：每行一个 JSON 事件，事件类型有
`start` / `reasoning` / `delta` / `done` / `error`；`done` 同时带一个完整的
`output` 对象（`text`、`reasoning`、`engine`、`mode`、`elapsed_ms`）。
`stream:false` 时返回一个普通 JSON，结构同样包含 `output`。

网页端按事件逐段渲染，不会等完整回答；`reasoning` 会实时进入可折叠的
“思考过程”。控制台没有引入 FastAPI，也不会把 API key 写进前端。

流式事件示例（每行一个 JSON）：

```json
{"schema":"moonshadow.harness/1","type":"start","turn":1,"engine":"...","mode":"assistant"}
{"schema":"moonshadow.harness/1","type":"reasoning","text":"先分析问题"}
{"schema":"moonshadow.harness/1","type":"delta","text":"答案的第一段"}
{"schema":"moonshadow.harness/1","type":"done","output":{"type":"output","text":"完整答案","reasoning":"先分析问题"}}
```

非流式请求返回的普通 JSON 也带同一个 `output` 对象，Harness 不需要解析
模型的自由文本后再拼装结构。

### 主配置 `config/MainConfig.json`

入口带一个 `config` 子命令，用来查看/编辑主配置：

```bash
python3 moonshadow.py config                 # 交互式编辑
python3 moonshadow.py config --show          # 查看当前配置
python3 moonshadow.py config --json          # 机器可读 JSON（Harness 可直接读）
python3 moonshadow.py config --set model.weights=@models/deepseek-r1-distill-qwen-1.5b
python3 moonshadow.py config --set model.backend=onnx
python3 moonshadow.py config --set model.thinking=true
```

配置文件默认是 `config/MainConfig.json`，结构示例：

```json
{
  "schema": "moonshadow.main-config/1",
  "model": {
    "weights": "@models/deepseek-r1-distill-qwen-1.5b",
    "backend": "auto",
    "thinking": false
  }
}
```

路径规则：`@` 表示项目根目录，普通相对路径也按项目根解析，绝对路径和 `~` 原样使用。
`weights` 可以写目录，也可以写单个 `.onnx` / `.safetensors` 文件；后端会自动取所在目录。
`web`、`chat`、`tui` 启动时会自动应用该配置，命令行参数和环境变量的优先级更高。

## DeepSeek 权重（v2u）

v2u 不再把 GGUF 作为目标。提供两条路线：

**推荐：ONNX Runtime（不装 PyTorch）**

```bash
# 方式一：安装器直接下载并配置（推荐）
python3 install.py --download-weights

# 方式二：只调用下载脚本
# 约 2.0 GiB；4-bit ONNX 导出；支持断点续传；默认从 hf-mirror.com 下载
python3 scripts/download_deepseek_weights.py --onnx

# 需要 onnxruntime + tokenizers + numpy，不需要 torch
python3 -m pip install onnxruntime tokenizers numpy
# 默认 MainConfig 已指向 @models/deepseek-r1-distill-qwen-1.5b
python3 moonshadow.py web

# 也可以临时用环境变量覆盖
MOONSHADOW_LLM_MODEL=models/deepseek-r1-distill-qwen-1.5b   python3 moonshadow.py web
```

这是同一套 DeepSeek 权重导出的 4-bit ONNX，**不是 GGUF，也不用 llama.cpp**。
安装器勾选“下载 DeepSeek ONNX 权重”时会自动安装 `onnxruntime` / `tokenizers`。
默认用空的 `<think>` 块直接回答，避免 1.5B 推理模型先写几百 token 的思考；
需要完整思考过程时设置 `MOONSHADOW_LLM_THINK=1`，或运行
`python3 moonshadow.py config --set model.thinking=true`。手机 CPU 上大约 0.5–2 秒/token。

纯 NumPy 读原始 safetensors 也能跑，但手机上一 token 可能要几十秒，只作为
`MOONSHADOW_LLM_BACKEND=numpy` 的最后手段。

**可选：原始 safetensors + PyTorch**

```bash
# 约 3.3 GiB；支持断点续传
python3 scripts/download_deepseek_weights.py

python3 -m pip install torch transformers safetensors
MOONSHADOW_LLM_MODEL=models/deepseek-r1-distill-qwen-1.5b \
MOONSHADOW_LLM_BACKEND=torch python3 moonshadow.py web
```

权重放在 `models/deepseek-r1-distill-qwen-1.5b/`，不会进入 git；ONNX 和原始权重可以
放在同一目录，默认优先使用 ONNX。没有配置权重或权重目录不存在时，控制台继续使用
原来的轻量本地指令层和 GRU 续写，不会因为权重缺失而崩溃。网页会把 `think` 推理
实时折叠显示；QQ 默认只发送最终答案，思考内容不发送。

### Termux / Android 上网页迟迟不回话

Termux 的 `onnxruntime` 包会提示 `Unsupported platform (android)`。官方并不支持
Android，模型可能加载极慢或卡住，这不是网页本身坏了。

- 看终端是否出现 `[模型预热] 开始加载模型…` / `[模型预热] 完成，用时 ... 秒`；
  `GET /api/status` 的 `engine.warmup_state` 也会显示 `loading` / `ready` / `failed`。
- 模型加载期间发消息，网页会先用本地指令层立即回复，并在引擎栏标注
  “DeepSeek 模型加载中”；加载完成后下一轮会切回模型。
- 想立刻稳定使用网页：`python3 moonshadow.py web --light`。
- 想真正跑 1.5B：建议在 proot Ubuntu（onnxruntime 支持 Linux）里运行，或改用
  `MOONSHADOW_API_*` 的远程 OpenAI 兼容接口。
- `MOONSHADOW_WEB_WARMUP=sync` 可以让网页在模型加载完成后再开始监听。

## API 开放平台

启动 `python3 moonshadow.py web` 后：

- 开放平台：<http://127.0.0.1:6185/platform>
- API 文档：<http://127.0.0.1:6185/docs>
- OpenAI 兼容 Base URL：`http://127.0.0.1:6185/v1`

### 注册、登录和密钥

1. 打开开放平台，填写邮箱、用户名、密码；
2. 服务端发送 6 位验证码邮件（10 分钟有效，最多尝试 5 次）；
3. 验证成功后创建账户，立即发放 **10 元测试额度**（1,000,000,000 tokens）；
4. 登录后在“API 密钥”生成密钥；密钥只显示一次，服务端只保存 SHA-256 哈希。

账户、会话、密钥哈希和用量保存在 `data/api.sqlite3`（已加入 `.gitignore`）。
密码使用 PBKDF2-HMAC-SHA256（200,000 次迭代），不保存明文。

### 邮件配置

真实发送验证码需要 SMTP。启动前设置：

```bash
export MOONSHADOW_SMTP_HOST=smtp.example.com
export MOONSHADOW_SMTP_PORT=587
export MOONSHADOW_SMTP_USER=no-reply@example.com
export MOONSHADOW_SMTP_PASSWORD=邮箱授权码
export MOONSHADOW_SMTP_FROM=no-reply@example.com
# 465 端口 SSL 时可选：
# export MOONSHADOW_SMTP_SSL=1
# 关闭 STARTTLS（一般不需要）：
# export MOONSHADOW_SMTP_STARTTLS=0
python3 moonshadow.py web
```

没有 SMTP 时也可以直接在本机测试：监听 `127.0.0.1` 且未配置 SMTP 时自动进入
开发模式，验证码打印在启动控制台的终端里，并在注册页显示。远程绑定必须配置
SMTP，或显式设置 `MOONSHADOW_SMTP_DEV_LOG=1`；**不要在公网环境开启开发模式**。

```bash
export MOONSHADOW_SMTP_DEV_LOG=1
python3 moonshadow.py web
```
SMTP 发件人支持 QQ 邮箱、Gmail 应用专用密码或任意标准 SMTP 服务。

### 计费和调用

价格：**0.00000001 元 / token**，即 **0.01 元 / 百万 tokens**。只对 HTTP API 计费；
本地 Web 控制台和 QQ 机器人免费。调用前会检查余额是否足够覆盖“输入 + max_tokens”，
成功后按 `usage.total_tokens` 扣费；余额不足返回 `402`。

```bash
curl http://127.0.0.1:6185/v1/chat/completions \
  -H "Authorization: Bearer msk_你的密钥" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moonshadow-v2",
    "messages": [{"role": "user", "content": "1+1 等于几"}],
    "stream": false
  }'
```

Python OpenAI SDK：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:6185/v1", api_key="msk_你的密钥")
result = client.chat.completions.create(
    model="moonshadow-v2",
    messages=[{"role": "user", "content": "讲个笑话"}],
)
print(result.choices[0].message.content)
```

`stream: true` 返回 SSE；支持 `assistant`（本地指令层）和 `story`（GRU 续写）两种模式。
完整字段、响应示例和错误码见 `/docs`。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/auth/register/request` | 发送注册验证码 |
| POST | `/api/auth/register/verify` | 校验验证码并创建账户 |
| POST | `/api/auth/resend` | 重发验证码 |
| POST | `/api/auth/login` | 登录并设置会话 Cookie |
| POST | `/api/auth/logout` | 退出登录 |
| GET | `/api/auth/me` | 当前用户 |
| GET | `/api/platform/overview` | 余额、消费、密钥数 |
| GET/POST | `/api/platform/keys` | 列出/生成 API 密钥 |
| DELETE | `/api/platform/keys/<id>` | 撤销密钥 |
| GET | `/api/platform/usage` | 调用明细 |
| GET | `/v1/models` | OpenAI 兼容模型列表 |
| POST | `/v1/chat/completions` | OpenAI 兼容对话（需 API Key） |


## 接入 QQ（qq-botpy / QQ 官方机器人）

项目不再使用 NapCat/OneBot。QQ 官方机器人通过 `qq-botpy` 的 WebSocket 出站连接，
和 Web 控制台共用当前端口，不额外监听 6099/3000：

```text
浏览器 → MoonShadow Web 控制台（6185，同时是 QQ 控制台）
                     ↕ WebSocket 出站
              QQ 开放平台机器人
```

### 1. 申请机器人

如果没有 AppID/AppSecret，需要先到 [QQ 开放平台](https://q.qq.com/) 创建机器人应用。
流程和 AstrBot 的 QQ 官方机器人适配一致：

1. 创建机器人应用；
2. 在开发设置中复制 **AppID** 和 **AppSecret**；
3. 在“机器人 / 功能配置”中开启群聊能力；群消息只会以 @ 机器人的事件推送；
4. 在群设置 → 群机器人里添加你的机器人（只邀请“机器人Q群管家”不会让本机器人进群）；
5. 若勾选沙箱，必须在开放平台“沙箱配置”里把测试群加进去，否则群事件不会到达；
6. 正式使用前按平台要求完成审核。

### 2. 安装依赖

```bash
python3 -m pip install qq-botpy
```

也可以使用项目安装器，在“安装项”中勾选 **QQ 官方机器人（qq-botpy）**；
不勾选也不影响控制台、模型和 TUI。

### 3. 在网页里配置

```bash
python3 moonshadow.py web
```

打开 <http://127.0.0.1:6185>，进入 **QQ** 页签，或直接访问
<http://127.0.0.1:6185/qq>：

- 填写 AppID / AppSecret；
- 需要时勾选沙箱环境；
- “思考过程”选择 **不发送（只发正文）**（默认），或 **用【思考】标记后发送**；
- 勾选“启用 QQ 机器人”；
- 点击 **保存并连接**。

配置保存到 `configs/qq.json`（600 权限，不入 git）；网页接口不返回 AppSecret。
保存后机器人立即连接，不需要重启控制台，也不会新增监听端口。

### 4. 使用方式

- 群聊：**必须 @ 机器人**；QQ 官方平台只推送群 @ 消息，普通群消息不会发给机器人；
- 私聊：直接发消息；
- `/help`：能力说明；
- `/status`：模型和机器人状态；
- `/story 开头文字`：显式切换 GRU 续写；
- 普通文本走本地指令层（或配置好的 OpenAI 兼容接口）。

QQ 的思考内容默认不发送；如果模型返回 `<think>` 或 `reasoning_content`，最终回复会
自动去掉推理部分。需要调试时在 QQ 页签把“思考过程”改成“用【思考】标记后发送”，
机器人会先发 `【思考】...【/思考】`，再发正文。

QQ 官方机器人需要在平台侧配置可用范围和权限；项目不绕过申请、审核和平台限制。

机器人每收到一条消息，运行终端会输出：

```text
[QQ] 收到 group 消息（12 字）
[QQ] 推理过程：
……模型的思考内容……
[QQ] 回答：
……实际发送的正文……
[QQ] Tokens：83（12.40 s，6.69 tok/s）
```

即使 QQ 端选择“不发送思考过程”，终端仍会打印推理过程方便排查；正式回复只按
QQ 配置发送正文或带 `【思考】` 标记的内容。

排查“连上了但不回话”：

- 终端出现 `[QQ] 已连接`：只表示 WebSocket 网关连上了；
- 出现 `[QQ] 收到 group 消息`：平台真的把群事件推送过来了；
- 没有任何“收到”日志：先确认是 @ 机器人、机器人已加入群、群聊能力已开启，以及沙箱群配置正确；
- 有“收到”但“回复失败”：把终端错误发出来，通常是平台权限或被动回复窗口问题。

### 环境变量

| 变量 | 说明 |
|---|---|
| `MOONSHADOW_QQ_APPID` | QQ 开放平台 AppID |
| `MOONSHADOW_QQ_SECRET` | QQ 开放平台 AppSecret |
| `MOONSHADOW_QQ_SANDBOX` | `1`/`true` 时使用沙箱环境 |
| `MOONSHADOW_QQ_CONFIG` | 配置保存路径，默认 `configs/qq.json` |
| `MOONSHADOW_QQ_DEBUG` | `1`/`true` 时输出 botpy 网关事件调试日志 |

命令行也可以直接传：

```bash
python3 moonshadow.py web \
  --qq-appid 你的AppID \
  --qq-secret 你的AppSecret
```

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
MoonShadowAI/
├── install.py                 # 安装器 / 权重下载入口（--download-weights）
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
│   ├── qqbot.py               # qq-botpy QQ 官方机器人适配器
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
- QQ：qq-botpy 官方机器人 WebSocket，网页配置 AppID/Secret，和控制台共用端口。
- 语料：本地 JSONL，采集层去重与脱敏，不持有原始平台 ID。

## 限制

- v2 仍只是约 57.5 万参数的自研小模型，**不是通义/DeepSeek 级模型**，不能可靠回答
  开放问题；本地指令模式只是一层有限命令处理。
- 字符级、1024 词表，生僻字会映射到 `<unk>`。
- 121 万字语料主要是古典白话和诗词，现代口语/知识问答能力有限。
- 训练主要在本机 CPU 上完成，速度受设备影响；小语料容易过拟合。
- 语料采集必须由使用者自行取得授权并承担合规责任。
- QQ 接入使用 qq-botpy 官方机器人，需要 QQ 开放平台申请、审核和可用权限；不是个人 QQ 协议登录。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖 GRU 数值梯度、dropout、top-p、检查点、续训、指令层、OpenAI 兼容接口、
语料采集鉴权/脱敏/去重、安装器规划、无头 TUI，Web 控制台的静态资源、鉴权、
流式聊天和语料 API，以及 QQ 官方机器人配置保存、消息处理和网页热启动/停止。
CI 不下载语料、不训练模型、不连接真实 QQ。

## 数据与许可

代码以 MIT 发布，见 [LICENSE](LICENSE)。语料来源与许可见
[data/README.md](data/README.md)；第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

模型仓库：**MoonShadowAI** · 分支：**V2u** · 版本：**v2.9.1-v2u**。
