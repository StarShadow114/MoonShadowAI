# MoonShadowAI-v1-fast

[![tests](https://github.com/StarShadow114/MoonShadowAI-v1-fast/actions/workflows/tests.yml/badge.svg)](https://github.com/StarShadow114/MoonShadowAI-v1-fast/actions/workflows/tests.yml)

仓库地址：<https://github.com/StarShadow114/MoonShadowAI-v1-fast>

一个可以在低配 **ARM32** 设备上本地运行的字符级神经语言模型。  
**不使用 PyTorch，也不使用 TensorFlow / JAX。核心只需要 Python 标准库；NumPy 是可选的加速项，Textual 只在终端界面里用到。**

默认模型只有 **103,200 个参数**，检查点约 2 MB。它被设计成一个“能跑起来、能训练、能看懂”的小语言模型，而不是套壳 API，也不是聊天助手。

**v1.2 新增**：默认指令模式（不再自动讲故事）、TUI Debug 标签页、输入框显示修复、
可选 OpenAI 兼容指令后端。v1.1 已有续训 / 微调、dropout、top-p 采样和 `eval`。

```text
字符 → Embedding(32) → 单层 GRU(96) → Linear(512) → Softmax → 下一个字符
```

字符级分词对语言没有限制：中文、英文或混合文本都可以，只要准备一份 UTF-8
纯文本语料。

## 为什么是 GRU，而不是 Transformer？

| | 小型 Transformer | MoonShadowAI-v1-fast |
|---|---|---|
| 每生成一个字的计算 | 需要重算/缓存注意力 | 固定大小的一次 GRU 前向 |
| 显存 / 内存 | KV cache 随上下文增长 | 只保留一个隐藏状态 |
| 纯 Python 可行性 | 注意力矩阵 + 多层矩阵乘，较慢 | 小矩阵乘，适合纯 Python |
| ARM32 适配 | 依赖多、计算重 | 无编译依赖，可选 NumPy |

这是一个**字符级续写模型**：给一段开头，它按字符预测下一个字。它本身不是 ChatGPT 式的指令模型，没有对话记忆，也不会查资料。

因此 v1.2 把交互拆成了两种明确模式：

| 模式 | 使用什么 | 行为 |
|---|---|---|
| 指令模式（默认） | 本地指令层 / 可选外部 API | 处理明确指令；不懂的开放问题会直接说明，不乱编故事 |
| 续写模式 | 本地 10 万参数 GRU | 把你输入的文字当作开头继续写，用 `/mode story` 显式切换 |

本地指令层能处理时间、四则运算、反转/统计/大小写/重复文本、帮助等有限任务；真正的开放问答请配置
[OpenAI 兼容接口](#开放问答可选外部模型)，或换用更大的指令微调模型。

## 快速开始

需要 Python 3.8 或更高版本。

```bash
cd MoonShadowAI-v1-fast

# 查看模型信息
python3 moonshadow.py info --model checkpoints/moonshadow-v1-fast.json

# 续写
python3 moonshadow.py generate --model checkpoints/moonshadow-v1-fast.json \
  --prompt "却说" --tokens 80

# 指令对话（默认不会自动续写；输入 /help 查看能力）
python3 moonshadow.py chat --model checkpoints/moonshadow-v1-fast.json

# Textual 终端界面（先安装 textual，见下节）
python3 -m pip install textual
python3 moonshadow.py tui

# 在本机测速
python3 moonshadow.py bench --model checkpoints/moonshadow-v1-fast.json --tokens 50
```

`generate` 是显式续写命令，示例输出（`temperature=0.75`、`top-k=20`、`top-p=0.9`、`seed=7`）：

```text
却说了。”

那大圣，又道：“哥哥，你且吃了这个和尚，不要回来，又是我一个一把。”行者道：“我师父到此，且不要吃。”
```

不安装 NumPy 也能运行：

```bash
python3 moonshadow.py generate --backend pure \
  --model checkpoints/moonshadow-v1-fast.json \
  --prompt "那大圣" --tokens 50
```

也可以固定环境变量：

```bash
export MOONSHADOW_BACKEND=pure
```

NumPy 安装方式（可选，主要用于加快训练）：

```bash
python3 -m pip install numpy
```

> 在 32 位 ARM 上，NumPy 的 wheel 不一定齐全。装不上不需要折腾，加上
> `--backend pure` 即可走纯 Python 路径。

## 终端界面（Textual）

项目内置一个类似 Dsh-tui 的终端界面：**对话**与**调试**两个标签页、顶部状态、
可滚动对话记录、底部输入框和快捷键页脚。默认进入指令模式，不再自动讲故事。

```bash
python3 -m pip install textual
python3 moonshadow.py tui --model checkpoints/moonshadow-v1-fast.json
```

也可以用项目 extras 安装：

```bash
python3 -m pip install -e ".[tui]"
```

快捷键和命令：

| 操作 | 作用 |
|---|---|
| `Ctrl+Q` | 退出 |
| `Ctrl+L` | 清屏 |
| `F1` | 帮助 |
| `F2` | 切换到 Debug 标签页 |
| `Esc` | 回到输入框 |
| `/help` | 查看本机指令能力 |
| `/debug` | 切换到 Debug 标签页 |
| `/mode assistant` | 切回指令模式 |
| `/mode story` | 切换到续写模式 |
| `/clear` | 清空对话 |
| `/temp 0.9` | 设置温度（续写模式） |
| `/topk 20` | 设置 top-k |
| `/topp 0.95` | 设置 nucleus（top-p）采样 |
| `/tokens 120` | 设置每轮续写字数 |
| `/seed 7` | 设置随机种子 |
| `/stats` | 查看模型状态 |
| `/exit` | 退出 |

Debug 标签页显示检查点路径、参数量、配置、dropout、续训来源、当前模式、后端、
采样参数、终端尺寸、最近操作和事件日志。

> 输入框已修复为独立的三行 `Input`，不再被水平容器压成 0 高度。

### 开放问答（可选外部模型）

本地 10 万参数模型无法可靠回答开放问题。需要真正的对话能力时，可以配置任意
OpenAI 兼容的 chat/completions 接口：

```bash
export MOONSHADOW_API_BASE="https://api.deepseek.com/v1"
export MOONSHADOW_API_KEY="你的密钥"
export MOONSHADOW_API_MODEL="deepseek-chat"

python3 moonshadow.py tui
```

配置齐全后，指令模式会使用外部模型回答；Debug 标签页只显示“已配置”和模型名，
不会显示密钥。密钥只从环境变量读取，不写入仓库和检查点。没有配置时自动回退到
本地指令层。相关变量也适用于 `chat` 命令。

## 训练

```bash
# 用仓库自带的《西游记》前十回示例语料训练
python3 moonshadow.py train \
  --data data/xiyouji_excerpt.txt \
  --out checkpoints/my-model.json \
  --steps 1500 \
  --batch-size 32 \
  --seq-len 32 \
  --emb 32 \
  --hidden 96 \
  --max-vocab 512 \
  --dropout 0.1
```

训练结束后可以用自己的检查点生成：

```bash
python3 moonshadow.py generate \
  --model checkpoints/my-model.json \
  --prompt "月光" --tokens 100 --temperature 0.85 --top-k 20 --top-p 0.95
```

几点说明：

- 每个 `--eval-every` 步会计算验证损失；**验证损失最低的检查点会自动保存**，所以不需要担心训练后期过拟合把最佳权重覆盖掉。
- 示例语料只有 6.8 万字，模型在 1000 步左右就会开始过拟合。换成更大的语料、降低 `--hidden`，或减少训练步数都可以。
- 纯 Python 训练也能跑，但会明显慢于 NumPy。建议在电脑上训练，把 `.json` / `.json.gz` 复制到手机上推理。
- 默认使用 NumPy 后端；没有 NumPy 时自动回退，不需要改代码。
- 加 `--compress` 会把检查点保存成 `.json.gz`，更省手机存储。
- 训练默认带 `--dropout 0.1`；小语料可以调高到 `0.15` 或 `0.2`，大语料可设为 `0`。

### 继续训练与个性化微调

从已有检查点继续训练，不需要重新训练整个模型：

```bash
python3 moonshadow.py train \
  --resume checkpoints/moonshadow-v1-fast.json \
  --data my_style.txt \
  --steps 600 \
  --lr 0.0005 \
  --dropout 0.1
```

默认输出为 `checkpoints/moonshadow-v1-fast-finetuned.json`，也可以用 `--out` 指定。
续训会复用检查点里的字符表；训练日志会显示 OOV（未见字符）比例。OOV 很高时，
建议用新语料从头训练，或只用包含常见汉字的文本微调。

续训的优化器状态会重置，并先以当前检查点的验证损失作为基线。只有验证损失更低时，
新检查点才会覆盖输出文件，所以微调失败不会破坏原模型。

### 评估

```bash
python3 moonshadow.py eval \
  --model checkpoints/moonshadow-v1-fast.json \
  --data data/xiyouji_excerpt.txt \
  --samples 3 --prompt "却说"
```

输出验证损失、困惑度（perplexity）和 OOV 比例；加 `--samples` 后会额外生成样本文本，
方便比较不同检查点。

降低 ARM32 推理压力的配置示例：

```bash
python3 moonshadow.py train \
  --data data/sample_moon.txt \
  --out checkpoints/nano.json \
  --steps 800 --emb 16 --hidden 48 --max-vocab 192
```

## 命令行

```text
python3 moonshadow.py train      训练模型
python3 moonshadow.py generate   续写一段文字
python3 moonshadow.py chat       指令对话（/mode story 切换续写）
python3 moonshadow.py tui        Textual 终端界面（对话 + 调试）
python3 moonshadow.py bench      测试本机生成速度
python3 moonshadow.py eval       评估验证损失/困惑度
python3 moonshadow.py info       查看检查点信息
```

`generate` 常用参数：

- `--tokens`：生成多少个字。
- `--temperature`：越高越随机，`0` 表示贪心。
- `--top-k`：每步只在概率最高的 k 个字符里采样。
- `--top-p`：nucleus 采样阈值，`0.95` 表示保留累计概率 95% 的字符；`1.0` 关闭。
- `--repetition-penalty`：抑制最近重复用字。
- `--stream`：边生成边输出。
- `--seed`：采样随机种子。

## Python API

```python
from moonshadow.generate import generate
from moonshadow.model import NeuralLM

model = NeuralLM.load("checkpoints/moonshadow-v1-fast.json")

text = generate(
    model,
    model.tokenizer,
    prompt="却说",
    max_new_tokens=60,
    temperature=0.8,
    top_k=20,
    top_p=0.95,
    seed=7,
)
print("却说" + text)
```

单步推理时，隐藏状态会被复用，所以每个新字符的成本是固定的：

```python
hidden = None
for ch in "却说":
    logits, hidden = model.step([model.tokenizer.encode(ch)[0]], hidden)
```

## 本机实测

以下数据来自本项目的 Android aarch64 测试机，模型为 103,200 参数的默认检查点：

| 后端 | 生成速度 | 单字耗时 |
|---|---:|---:|
| 纯 Python | 约 124 字/秒 | 约 8.1 ms |
| NumPy | 约 2000 字/秒 | 约 0.5 ms |

训练时约 7–20 个序列/秒（每条 32 字，batch=32，NumPy 后端）。ARM32 设备通常会更慢，请以 `bench` 的实测结果为准。

纯 Python 路径没有线程池、BLAS 或 C 扩展，速度完全来自 Python 循环；这也是它能在各种 ARM 设备上运行的原因。

## 项目结构

```text
MoonShadowAI-v1-fast/
├── moonshadow.py              # 命令行入口
├── moonshadow/
│   ├── backend.py             # NumPy / 纯 Python 计算后端
│   ├── tokenizer.py           # 字符级分词器
│   ├── model.py               # GRU 前向、BPTT、检查点
│   ├── trainer.py             # Adam、训练循环、验证
│   ├── generate.py            # 采样与生成
│   ├── assistant.py           # 本地指令层 / 可选 OpenAI 兼容后端
│   ├── tui.py                 # Textual 界面（对话 + 调试标签页）
│   └── cli.py                 # 命令行解析
├── data/
│   ├── sample_moon.txt        # 原创中文短篇
│   ├── xiyouji_excerpt.txt    # 公版《西游记》前十回
│   └── README.md
├── checkpoints/
│   └── moonshadow-v1-fast.json
├── tests/
│   ├── test_smoke.py
│   ├── test_assistant.py
│   └── test_tui.py
├── .env.example
├── pyproject.toml
├── CHANGELOG.md
└── LICENSE
```

## 实现说明

- 前向：GRU 的更新门、重置门、候选状态，以及输出 softmax，全部手写。
- 反向：完整的 BPTT（时间反向传播），包括嵌入层梯度。
- 优化器：Adam + 全局梯度裁剪 + 线性 warmup + cosine 衰减。
- 正则化：输出层 inverted dropout（训练时启用，推理时关闭）。
- 续训：复用检查点字符表与模型结构，重置优化器，以当前验证损失为基线。
- 采样：temperature、top-k、top-p、重复惩罚。
- 验证：按训练序列长度切块，计算每字符平均负对数似然。
- 后端：同一套模型代码通过 `backend.py` 在 NumPy 数组和 Python 列表之间切换。
- 检查点：UTF-8 JSON，包含配置、字符表、权重和训练元数据；可选 gzip。

不依赖 PyTorch，也不依赖任何预训练权重。

## 限制

- 这是一个 **10 万参数级的玩具语言模型**，不是通用助手；不要用它做事实查询或生产决策。
- 字符级、512 词表，生僻字会映射到 `<unk>`。
- 本地“指令模式”只理解一小组明确指令，不是通用问答；开放问答需要配置外部模型。
- 续写模式不会理解指令，也没有多轮对话记忆。
- 长距离连贯性有限，可能重复或胡言乱语，这是模型容量和语料决定的。
- 示例检查点主要学习古典白话风格。想要现代中文，请用现代文本重新训练。
- 训练语料较小时容易过拟合；请关注验证损失，或增大语料、提高 dropout。
- 续训复用原字符表，新语料中的生僻字会成为 `<unk>`；大量新字符请从头训练。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖分词往返、两种后端的数值梯度校验、dropout 梯度校验、top-p 采样、
检查点保存/加载、gzip 检查点、续训/微调、跨后端加载和生成、本地指令层、
OpenAI 兼容接口请求格式；Textual 已安装时会额外运行无头 TUI 测试
（输入框可见性、指令响应、Debug 标签页、模式切换、快捷键）。

## 数据与许可

代码以 **MIT** 许可发布，见 [LICENSE](LICENSE)。

- `data/sample_moon.txt`：本项目原创示例文本。
- `data/xiyouji_excerpt.txt`：明代吴承恩《西游记》前十回，公有领域；转写来源 <https://github.com/gazhikaba/xiyouji_txt>。语料不自动继承代码的 MIT 许可，详见 [data/README.md](data/README.md)。

示例检查点训练于公版《西游记》一百回（725,949 字符），仓库仅附带前十回语料；
检查点本身可直接推理，不需要原始文本。更多细节见
[checkpoints/README.md](checkpoints/README.md)。

模型名：**MoonShadowAI-v1-fast**。当前版本：**1.2.0**。
