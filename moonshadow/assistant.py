"""Instruction layer for MoonShadowAI's chat surfaces.

Important honesty note:

The bundled 103k-parameter character GRU is a *continuation* model.  It cannot
understand open-ended instructions.  This module therefore provides two
explicitly different instruction engines:

1. ``LocalInstructionAssistant`` - a small deterministic assistant that handles
   a limited, useful set of local instructions (time, arithmetic, text
   transforms, help, ...).  It never pretends to understand an open question it
   cannot answer.
2. ``OpenAICompatibleAssistant`` - optional real instruction following through
   any OpenAI-compatible chat API.  It is enabled only when the user supplies
   ``MOONSHADOW_API_BASE``, ``MOONSHADOW_API_KEY`` and
   ``MOONSHADOW_API_MODEL``.

The Textual UI defaults to the local instruction engine, so it no longer emits
unrequested story continuations.  ``/mode story`` explicitly switches back to
the GRU continuation mode.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from typing import Optional

from .thinking import split_think

CAPABILITIES = """我能处理的本地指令：

  · 现在几点 / 今天几号 / 星期几
  · 计算 3*(4+2) / 1+2 等于几
  · 反转“月光下的影子”
  · 统计“这句话有多少字”
  · 大写“hello” / 小写“HELLO”
  · 重复 3 次“月光”
  · 讲个笑话
  · /help、/stats、/mode story、/clear、/exit

我是运行在本机的指令层，不是大语言模型。开放问答需要配置
MOONSHADOW_API_BASE / MOONSHADOW_API_KEY / MOONSHADOW_API_MODEL，
或换用更大的指令微调模型。"""

UNSUPPORTED = """我目前不能可靠地理解这个开放问题。

本地模型只有约 10 万参数，是字符级续写模型，不是通用助手。你可以使用
我能处理的有限指令（输入 /help 查看），或者配置 OpenAI 兼容接口后再问。

如果只是想让它接着写故事，可以输入 /mode story 切换回续写模式。"""


def _normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def _quoted_text(text: str) -> Optional[str]:
    pairs = [("“", "”"), ("「", "」"), ('"', '"'), ("'", "'"), ("‘", "’")]
    for left, right in pairs:
        start = text.find(left)
        if start >= 0:
            end = text.find(right, start + len(left))
            if end > start:
                return text[start + len(left) : end]
    return None


def _payload_after(text: str, keywords) -> Optional[str]:
    quoted = _quoted_text(text)
    if quoted is not None:
        return quoted
    lowered = text
    for keyword in keywords:
        index = lowered.find(keyword)
        if index >= 0:
            payload = lowered[index + len(keyword) :].strip(" ：:，,。.!！?？")
            if payload:
                return payload
    return None


def _safe_arithmetic(expression: str) -> Optional[str]:
    expression = expression.strip()
    if not expression or len(expression) > 120:
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None

    allowed_binary = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    allowed_unary = (ast.UAdd, ast.USub)

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, allowed_binary):
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("division by zero")
            if isinstance(node.op, ast.FloorDiv) and right == 0:
                raise ValueError("division by zero")
            if isinstance(node.op, ast.Mod) and right == 0:
                raise ValueError("division by zero")
            return {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
                ast.FloorDiv: lambda: left // right,
                ast.Mod: lambda: left % right,
                ast.Pow: lambda: left ** right,
            }[type(node.op)]()
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, allowed_unary):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("unsupported expression")

    try:
        value = evaluate(tree)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value.is_integer():
            return str(int(value))
        return ("%.10f" % value).rstrip("0").rstrip(".")
    return str(value)


def _extract_math(text: str) -> Optional[str]:
    normalized = _normalise(text)
    # Chinese operators first.
    replacements = [
        ("加上", "+"), ("加", "+"), ("减去", "-"), ("减", "-"),
        ("乘以", "*"), ("乘", "*"), ("除以", "/"), ("除", "/"),
        ("的平方", "**2"), ("等于多少", ""), ("等于几", ""), ("等于", ""),
    ]
    for source, target in replacements:
        normalized = normalized.replace(source, target)
    normalized = normalized.replace("点", ".")
    if not re.search(r"\d", normalized):
        return None
    if not any(operator in normalized for operator in "+-*/%"):
        # A bare number is not a calculation request.
        return None
    cleaned = re.sub(r"[^0-9+\-*/%().\s]", " ", normalized)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    return _safe_arithmetic(cleaned)


class LocalInstructionAssistant:
    name = "local-instructions"
    is_remote = False

    def describe(self) -> str:
        return "本地指令层（非生成式大模型）"

    def respond(self, text: str) -> str:
        prompt = text.strip()
        if not prompt:
            return "请输入一条指令，输入 /help 查看示例。"

        lowered = prompt.lower()

        if re.fullmatch(r"(你好|您好|hi|hello|嗨|哈喽)[!！。,.?？\s]*", prompt, re.I):
            return "你好。我是 MoonShadowAI 的本地指令层，能做一些确定的指令。输入 /help 看能力范围。"
        if any(word in prompt for word in ("你是谁", "你叫什么", "介绍一下你", "自我介绍")):
            return ("我是 MoonShadowAI-v1-fast 的本地指令层。底层 GRU 是字符级续写模型，"
                    "不具备开放问答能力；我能处理时间、计算、文本变换等有限指令。")
        if any(word in prompt for word in ("你会什么", "能做什么", "有什么功能")) or lowered == "help":
            return CAPABILITIES
        if any(word in prompt for word in ("谢谢", "多谢", "感谢")):
            return "不客气。"
        if any(word in prompt for word in ("再见", "拜拜")):
            return "再见。"
        if "笑话" in prompt:
            return ("程序员去买菜，老板问：“要不要袋子？”他说：“不用，我用内存装。”\n"
                    "老板愣了半天：“那……记得释放。”")

        if any(word in prompt for word in ("几点", "时间", "时刻")):
            return "现在是 " + datetime.now().strftime("%H:%M:%S") + "。"
        if any(word in prompt for word in ("日期", "今天几号", "几月几号", "星期几", "礼拜几")):
            now = datetime.now()
            weekdays = "一二三四五六日"
            return "今天是 %s，星期%s。" % (now.strftime("%Y-%m-%d"), weekdays[now.weekday()])

        if any(word in prompt for word in ("计算", "算一下", "算算", "等于几", "等于多少", "是多少")):
            result = _extract_math(prompt)
            if result is not None:
                return "结果是 %s。" % result

        if any(word in prompt for word in ("反转", "倒过来", "倒序")):
            payload = _payload_after(prompt, ("反转", "倒过来", "倒序"))
            if payload:
                return "反转后：" + payload[::-1]
            return "用法：反转“要反转的文字”"

        if any(word in prompt for word in ("统计", "多少字", "字数")):
            payload = _payload_after(prompt, ("统计", "多少字", "字数"))
            if payload is None:
                # fall back to all non-keyword text
                payload = re.sub(r"统计|多少字|字数|请|一下|[“”\"'：:，,。.!！?？]", "", prompt).strip()
            if payload:
                compact = "".join(payload.split())
                return "共 %d 个字符（不含空白 %d 个）。" % (len(payload), len(compact))
            return "用法：统计“要统计的文字”"

        if "大写" in prompt or "转成大写" in prompt:
            payload = _payload_after(prompt, ("转成大写", "大写"))
            if payload:
                return payload.upper()
            return "用法：大写“hello”"
        if "小写" in prompt or "转成小写" in prompt:
            payload = _payload_after(prompt, ("转成小写", "小写"))
            if payload:
                return payload.lower()
            return "用法：小写“HELLO”"

        if "重复" in prompt:
            match = re.search(r"重复\s*(\d+)\s*次", prompt)
            payload = _quoted_text(prompt)
            if match and payload:
                count = min(20, max(1, int(match.group(1))))
                return payload * count
            return "用法：重复 3 次“月光”"

        return UNSUPPORTED


class OpenAICompatibleAssistant:
    """Optional real instruction following through an OpenAI-compatible API."""

    name = "openai-compatible"
    is_remote = True

    def __init__(self, base_url: str, api_key: str = "", model: str = "", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.last_reasoning = ""

    def describe(self) -> str:
        return "OpenAI 兼容接口 · %s" % self.model

    def respond(self, text: str) -> str:
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 MoonShadowAI，一个简洁、诚实的助手。"
                        "直接回答用户的问题；不确定时明确说明，不要编造。"
                    ),
                },
                {"role": "user", "content": text},
            ],
            "temperature": 0.7,
            "stream": False,
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "MoonShadowAI-v1-fast",
                **({"Authorization": "Bearer " + self.api_key} if self.api_key else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError("API HTTP %s: %s" % (exc.code, detail))
        except urllib.error.URLError as exc:
            raise RuntimeError("无法连接 API：%s" % (exc.reason,))
        except TimeoutError:
            raise RuntimeError("API 请求超时。")
        try:
            message = data["choices"][0]["message"]
            content = message.get("content", "")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError("API 返回格式不符合 OpenAI chat/completions 规范。")
        reasoning = str(message.get("reasoning_content", "") or "")
        if not reasoning:
            reasoning, content = split_think(str(content or ""))
        else:
            content = split_think(str(content or ""))[1]
        self.last_reasoning = reasoning.strip()
        return str(content).strip()


def create_assistant(
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    api_model: Optional[str] = None,
):
    """Create the configured instruction engine.

    Explicit arguments override environment variables.  If any of the three API
    settings is missing, the local instruction layer is used.  The API key is
    never printed by the application.
    """
    if api_base is None:
        from .deepseek import local_model_from_env

        local_model = local_model_from_env()
        if local_model is not None:
            return local_model

    base = api_base if api_base is not None else os.environ.get("MOONSHADOW_API_BASE", "")
    key = api_key if api_key is not None else os.environ.get("MOONSHADOW_API_KEY", "")
    model = api_model if api_model is not None else os.environ.get("MOONSHADOW_API_MODEL", "")
    if base.strip() and key.strip() and model.strip():
        return OpenAICompatibleAssistant(base.strip(), key.strip(), model.strip())
    return LocalInstructionAssistant()
