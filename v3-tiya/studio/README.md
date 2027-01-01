---
domain:
- nlp
tags:
- qwen
- gguf
- llama.cpp
- api
- moonshadowai
license: Apache License 2.0
---

# Tiya Studio · 魔搭创空间 API 服务器

在魔搭创空间部署 **Qwen2.5-0.5B-Instruct q4_k_m GGUF**（约 379 MB，CPU 约 25 tok/s），
对外提供 OpenAI 兼容的 `/v1/chat/completions`。推理由 llama.cpp 承担，**不使用 PyTorch**。

## 架构位置

```
手机 / QQ 群 / 网页 UI
   └── MoonShadowAI（本地无权重内核 + FatFishHarness）
         └── model provider 插件 ──HTTPS──> 本创空间（神经网络在云端）
```

端侧仍然断网可跑：云端不可达时自动降级为 BM25 抽取式应答。
模型回答是生成式的，但 FatFishHarness 会做 grounding 校验，
答案必须带出处，否则拒答/回落。

## 部署步骤

1. 魔搭 → 创空间 → 创建创空间 → **编程式创空间 / 快速部署并创建**
2. 上传本 `studio/` 目录（含 `ms_deploy.json`）
3. `sdk_type=docker`、`port=7860`、资源 `platform/2v-cpu-16g-mem`（2 核 16G，免费档）
4. 设置 → Secret 管理 → 添加 `TIYA_API_TOKEN`（自定义长随机串，端侧用同一个）
5. 部署，等状态 Running。首次启动会用 modelscope SDK 下载官方 GGUF（q4_k_m 约 491 MB），约 1–3 分钟
6. 拿到创空间域名后，端侧配置：
   ```bash
   export TIYA_MODEL_BASE_URL="https://<你的创空间>.ms.show/v1"
   export TIYA_MODEL_TOKEN="<TIYA_API_TOKEN>"
   export TIYA_MODEL_ID="qwen2.5-0.5b-instruct-q4_k_m"
   python3 -m moon.cli --profile low chat
   ```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 模型与推理引擎状态 |
| GET | `/v1/models` | 模型列表 |
| POST | `/v1/chat/completions` | OpenAI 兼容，非流式 |

请求体示例：

```json
{"messages":[{"role":"user","content":"Who are you"}],"max_tokens":128}
```

鉴权：`Authorization: Bearer <TIYA_API_TOKEN>`。

**系统提示词在这里是真的模型 prompt**：服务端把 `TIYA_SYSTEM_PROMPT` 作为
`messages[0]` 注入，客户端传的 system 会被替换，避免端侧绕过行为契约。
端侧 `moon/system_prompt.py` 的提示词是同源契约，插件可贡献片段但受 guard 约束。

## 可调环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `TIYA_API_TOKEN` | 空 | Bearer 令牌；为空时不鉴权（仅本机调试） |
| `MODEL_REPO` / `MODEL_FILE` | 官方 GGUF 仓库 | 由 modelscope SDK 下载（默认，国内可达） |
| `MODEL_URL` | 空 | SDK 失败时的备用直链，需自行给可达地址 |
| `MODEL_PATH` | `/app/models/qwen2.5-0.5b-q4_k_m.gguf` | 缓存路径 |
| `MAX_TOKENS` | 256 | 单次生成上限（服务端强制截断） |
| `CTX_SIZE` | 2048 | 上下文窗口 |
| `TIYA_SYSTEM_PROMPT` | 内置英文契约 | 真 system prompt |

## 注意

- 创空间免费 CPU 档是共享资源，别把它当生产高并发服务；社区规则禁止用免费实例对外提供商业服务
- `llama-server` 用 `-t 2` 匹配 2 核；`-c 2048` 控制内存，0.5B q4_k_m 加载约 374 MiB
- 暂不支持 `stream`，端侧客户端默认非流式并设短超时
- 模型文件下载自公共模型库，首次启动需联网；之后走本地缓存
