# MoonShadowAI-v1-fast

[![tests](https://github.com/StarShadow114/MoonShadowAI-v1-fast/actions/workflows/tests.yml/badge.svg)](https://github.com/StarShadow114/MoonShadowAI-v1-fast/actions/workflows/tests.yml)

仓库地址：<https://github.com/StarShadow114/MoonShadowAI-v1-fast>

> **当前分支：`v2`，版本 `v2.0.0-astrbot`。** v2 把自研 GRU 从约 10 万参数扩到
> 约 57.5 万参数，训练语料从 6.8 万字扩到约 121 万字，并加入 Textual 安装器、
> AstrBot/QQ 语料采集接口。AstrBot 4.30.3（AGPL-3.0）已固定放在仓库
> `vendor/astrbot/`。`main` 分支保留 v1.2 轻量版。

**不使用 PyTorch，也不使用 TensorFlow / JAX。** 核心运行时只依赖 Python 标准库；
NumPy 用于加速，Textual 只用于终端界面与安装器。

## v2 做了什么

| 项目 | v1.2 | v2 |
|---|---|---|
| 参数量 | 103,200 | **575,232** |
| 训练语料 | 约 6.8 万字 | **约 121 万字** |
| 词表 | 512 | **1024** |
| 架构 | GRU emb32/hidden96 | **GRU emb64/hidden256** |
| 安装器 | 无 | **Textual 向导** |
| 语料来源 | 本地文本 | **公版小说/诗词 + AstrBot/QQ 可选采集** |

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

# 本机测速
python3 moonshadow.py bench --tokens 50

# 安装并启动 AstrBot 网页控制台（首次自动安装依赖）
python3 moonshadow.py astrbot --install
python3 moonshadow.py astrbot
# 默认地址：http://127.0.0.1:6185
```

安装器会：

1. 让你选择 **清华 PyPI 镜像 / 官方 PyPI / 自定义镜像**；
2. 选择模型档位（nano / v2 / v2-large）；
3. 安装 NumPy、Textual 等可选依赖；
4. 构建合并语料并写入部署配置；
5. 生成 QQ/AstrBot 采集配置（默认不启动采集）。

安装器配置在 `configs/install.json`；采集 Token 在 `configs/ingest.env`（600 权限，
不会进入 git）。

### AstrBot 网页控制台

AstrBot 4.30.3 的官方 wheel 和 AGPL 许可证已经放在仓库 `vendor/astrbot/`，不需要
另外克隆 AstrBot。入口命令会自动创建独立虚拟环境、安装依赖、初始化数据目录，
并把本项目的语料采集插件复制进去：

```bash
# 安装/修复（默认使用清华 PyPI 镜像）
python3 moonshadow.py astrbot --install

# 只安装不启动
python3 moonshadow.py astrbot --install-only

# 启动网页控制台
python3 moonshadow.py astrbot
# 打开 http://127.0.0.1:6185
```

首次安装依赖较多，需要 Python 3.12+。QQ 登录、OneBot/NapCat 接入和 AstrBot 账号
配置在网页控制台完成；本项目只提供插件和语料接收服务。

### 安装器表单

安装器会询问：

- **PyPI 源**：清华大学镜像（默认）/ 官方 PyPI / 自定义镜像；
- **模型档位**：nano / v2 / v2-large；
- **依赖项**：NumPy、Textual；
- **是否构建训练语料**；
- **是否生成 QQ/AstrBot 语料采集配置**（端口、Token、数据目录）。

点击“开始安装”后会弹出确认摘要，确认后才会执行 `pip`、语料构建和配置写入。首次
没有 Textual 时，运行 `python3 install.py` 会先用一个最小提示询问清华源，安装
Textual 后再进入完整 TUI。安装器不会自动开始 QQ 采集，也不会自动训练大模型。

## 训练 v2

v2 使用公版《西游记》全文、唐诗宋词子集和原创短篇，合计约 121 万字：

```bash
# 1. 合并语料（可选，把已同意采集的 QQ 语料也带上）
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

## AstrBot / QQ 语料闭环

v2 提供一个本地语料接收服务和 AstrBot 插件。它默认关闭，只接受群聊白名单和显式
`consent=true`，并对 URL、邮箱、电话、长数字、原始 QQ 号做过滤/哈希。

```bash
# 启动本机接收服务（token 随机生成并打印）
python3 moonshadow.py ingest --port 8765
```

插件位置：

```text
integrations/astrbot/astrbot_plugin_moonshadow_collect/
```

把该目录复制到 AstrBot 的 `data/plugins/`，在 WebUI 中填写 endpoint、token 和群
白名单。详细步骤与隐私边界见
[integrations/astrbot/README.md](integrations/astrbot/README.md)。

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
python3 moonshadow.py astrbot     安装/启动 AstrBot 网页控制台
python3 moonshadow.py train       训练模型（支持 --resume 续训）
python3 moonshadow.py generate    显式续写
python3 moonshadow.py chat        指令对话（/mode story 切换续写）
python3 moonshadow.py tui         TUI（对话 + Debug）
python3 moonshadow.py ingest      QQ/AstrBot 语料接收服务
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
├── vendor/astrbot/            # AstrBot 4.30.3 wheel + AGPL 许可证
├── moonshadow.py              # CLI 入口
├── moonshadow/
│   ├── backend.py             # NumPy / 纯 Python 后端
│   ├── tokenizer.py           # 字符级分词器
│   ├── model.py               # GRU 前向 / BPTT / 检查点
│   ├── trainer.py             # Adam / 训练 / 验证 / 续训
│   ├── generate.py            # 采样与生成
│   ├── assistant.py           # 本地指令层 / OpenAI 兼容后端
│   ├── ingest.py              # QQ/AstrBot 语料接收 API
│   ├── astrbot_runtime.py     # AstrBot 安装/网页控制台启动
│   ├── install.py             # 安装器核心逻辑
│   ├── installer_tui.py       # Textual 安装向导
│   ├── tui.py                 # Textual 对话 + Debug
│   └── cli.py
├── data/
│   ├── xiyouji_full.txt       # 公版《西游记》一百回
│   ├── poetry_subset.txt      # 公版唐诗宋词子集
│   ├── sample_moon.txt
│   └── README.md
├── integrations/astrbot/      # AstrBot QQ 采集插件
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
- 语料：本地 JSONL，采集层去重与脱敏，不持有原始平台 ID。

## 限制

- v2 仍只是约 57.5 万参数的自研小模型，**不是通义/DeepSeek 级模型**，不能可靠回答
  开放问题；本地指令模式只是一层有限命令处理。
- 字符级、1024 词表，生僻字会映射到 `<unk>`。
- 121 万字语料主要是古典白话和诗词，现代口语/知识问答能力有限。
- 训练主要在本机 CPU 上完成，速度受设备影响；小语料容易过拟合。
- QQ 语料采集必须由使用者自行取得授权并承担合规责任。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖 GRU 数值梯度、dropout、top-p、检查点、续训、指令层、OpenAI 兼容接口、
语料采集鉴权/脱敏/去重、安装器规划与无头 TUI 流程。CI 不下载语料、不训练模型。

## 数据与许可

代码以 MIT 发布，见 [LICENSE](LICENSE)。语料来源与许可见
[data/README.md](data/README.md)；第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

模型名：**MoonShadowAI-v1-fast** · 分支：**v2** · 版本：**v2.0.0-astrbot**。
