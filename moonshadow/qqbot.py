"""QQ official bot adapter built on qq-botpy.

Unlike the removed OneBot/NapCat bridge, this module talks to the QQ Open
Platform through qq-botpy's outbound WebSocket. It does not open a second port:
the QQ console lives in the same web server as MoonShadow.

The botpy dependency is optional. If it is missing, the web console still starts
and shows an install hint instead of crashing.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from . import __version__, backend
from .assistant import CAPABILITIES, create_assistant
from .generate import generate
from .model import NeuralLM
from .thinking import split_think

DEFAULT_CONFIG_PATH = "configs/qq.json"
_MENTION_RE = re.compile(r"<@!?[0-9A-Za-z_-]+>")


@dataclass
class QQBotConfig:
    app_id: str = ""
    app_secret: str = ""
    sandbox: bool = False
    enabled: bool = False
    rate_limit_seconds: float = 0.8
    reply_max_chars: int = 900
    story_tokens: int = 80
    think_mode: str = "hide"

    @property
    def configured(self) -> bool:
        return bool(self.app_id.strip() and self.app_secret.strip())

    @classmethod
    def from_values(
        cls,
        app_id: str = "",
        app_secret: str = "",
        sandbox: Any = False,
        enabled: Any = None,
        rate_limit_seconds: Any = 0.8,
        reply_max_chars: Any = 900,
        story_tokens: Any = 80,
        think_mode: Any = "hide",
    ) -> "QQBotConfig":
        app_id_value = str(app_id or "").strip()
        secret_value = str(app_secret or "").strip()
        active = bool(app_id_value and secret_value) if enabled is None else bool(enabled) and bool(app_id_value and secret_value)
        try:
            rate = max(0.0, min(30.0, float(rate_limit_seconds)))
        except (TypeError, ValueError):
            rate = 0.8
        try:
            chars = max(200, min(2000, int(reply_max_chars)))
        except (TypeError, ValueError):
            chars = 900
        try:
            tokens = max(8, min(400, int(story_tokens)))
        except (TypeError, ValueError):
            tokens = 80
        mode = str(think_mode or "hide").strip().lower()
        if mode not in ("hide", "mark"):
            mode = "hide"
        return cls(
            app_id=app_id_value,
            app_secret=secret_value,
            sandbox=bool(sandbox),
            enabled=active,
            rate_limit_seconds=rate,
            reply_max_chars=chars,
            story_tokens=tokens,
            think_mode=mode,
        )

    def public_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "configured": self.configured,
            "app_id": self.app_id,
            "app_secret_set": bool(self.app_secret),
            "sandbox": self.sandbox,
            "rate_limit_seconds": self.rate_limit_seconds,
            "reply_max_chars": self.reply_max_chars,
            "story_tokens": self.story_tokens,
            "think_mode": self.think_mode,
        }

    def save(self, path: str) -> None:
        target = os.path.abspath(os.path.expanduser(path))
        directory = os.path.dirname(target)
        if directory:
            os.makedirs(directory, exist_ok=True)
        payload = {
            "enabled": self.enabled,
            "app_id": self.app_id,
            "app_secret": self.app_secret,
            "sandbox": self.sandbox,
            "rate_limit_seconds": self.rate_limit_seconds,
            "reply_max_chars": self.reply_max_chars,
            "story_tokens": self.story_tokens,
            "think_mode": self.think_mode,
        }
        fd, temporary = tempfile.mkstemp(prefix=".qq-", suffix=".json", dir=directory or ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str, fallback: Optional["QQBotConfig"] = None) -> Optional["QQBotConfig"]:
        try:
            with open(os.path.expanduser(path), "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return fallback
        if not isinstance(data, dict):
            return fallback
        return cls.from_values(
            app_id=data.get("app_id", ""),
            app_secret=data.get("app_secret", ""),
            sandbox=data.get("sandbox", False),
            enabled=data.get("enabled", True),
            rate_limit_seconds=data.get("rate_limit_seconds", 0.8),
            reply_max_chars=data.get("reply_max_chars", 900),
            story_tokens=data.get("story_tokens", 80),
            think_mode=data.get("think_mode", "hide"),
        )


def botpy_available() -> bool:
    return importlib.util.find_spec("botpy") is not None


class QQBotService:
    """Run a qq-botpy client in a background thread and expose status to the web UI."""

    def __init__(
        self,
        config: QQBotConfig,
        model: Optional[NeuralLM] = None,
        assistant: Any = None,
    ):
        self.config = config
        self.model = model
        self.assistant = assistant if assistant is not None else create_assistant()
        self.lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.client: Any = None
        self.running = False
        self.connected = False
        self.events = 0
        self.replies = 0
        self.errors = 0
        self.last_event_at = 0.0
        self.last_event_type = ""
        self.last_error = ""
        self.last_reasoning = ""
        self.last_answer = ""
        self.last_tokens = None
        self.last_elapsed_ms = 0
        self.last_tokens_per_second = None
        self._last_reply_at: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Lifecycle / status
    # ------------------------------------------------------------------

    def start(self) -> "QQBotService":
        if not self.config.enabled or not self.config.configured:
            return self
        if self.running:
            return self
        if not botpy_available():
            self._record_error("未安装 qq-botpy。请运行：python3 -m pip install qq-botpy")
            return self
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="moonshadow-qqbot")
        self._thread.start()
        return self

    def stop(self) -> None:
        client = self.client
        loop = self._loop
        if client is not None and loop is not None and loop.is_running():
            try:
                future = asyncio.run_coroutine_threadsafe(client.close(), loop)
                future.result(timeout=3)
            except Exception as exc:
                self._record_error(exc)
        self.running = False
        self.connected = False

    def _run(self) -> None:
        try:
            import botpy
        except Exception as exc:
            print("[QQ] 启动失败：%s" % exc, flush=True)
            self._record_error(exc)
            self.running = False
            return
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        service = self

        class Client(botpy.Client):
            async def on_ready(self):
                service.connected = True
                service.last_error = ""
                print("[QQ] 已连接，等待群 @ / 私聊消息", flush=True)

            async def on_at_message_create(self, message):
                await service._handle(message, "guild")

            async def on_group_at_message_create(self, message):
                await service._handle(message, "group")

            async def on_c2c_message_create(self, message):
                await service._handle(message, "c2c")

            async def on_error(self, event_method, *args, **kwargs):
                service._record_error("%s: %s" % (event_method, args[0] if args else "error"))

        try:
            intents = botpy.Intents(
                public_messages=True,
                public_guild_messages=True,
                direct_message=True,
            )
            if os.environ.get("MOONSHADOW_QQ_DEBUG", "").strip().lower() in ("1", "true", "yes", "on"):
                logging.getLogger("botpy").setLevel(logging.DEBUG)
            self.client = Client(intents=intents, is_sandbox=self.config.sandbox)
            print("[QQ] 连接中（sandbox=%s，群消息需 @ 机器人）" % self.config.sandbox, flush=True)
            if self.config.sandbox:
                print("[QQ] 沙箱模式：只有开放平台「沙箱配置 → 沙箱群」里的群才会推送群消息", flush=True)
            self.client.run(appid=self.config.app_id, secret=self.config.app_secret)
        except Exception as exc:
            self._record_error(exc)
        finally:
            self.running = False
            self.connected = False
            self.client = None
            try:
                loop.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Message handling
    # ------------------------------------------------------------------

    async def _handle(self, message: Any, kind: str) -> None:
        try:
            text = _clean_content(getattr(message, "content", "") or "")
            if not text:
                print("[QQ] 收到 %s 消息，但没有文本内容" % kind, flush=True)
                return
            print("[QQ] 收到 %s 消息（%d 字）" % (kind, len(text)), flush=True)
            key = _chat_key(message, kind)
            if self._rate_limited(key):
                return
            with self.lock:
                self.events += 1
                self.last_event_at = time.time()
                self.last_event_type = kind
            loop = asyncio.get_running_loop()
            reply = await loop.run_in_executor(None, self._reply_text, text)
            if not reply:
                return
            self._print_trace(reply)
            for index, chunk in enumerate(self._split_reply(reply), start=1):
                try:
                    await message.reply(content=chunk, msg_seq=index)
                    print("[QQ] 回复成功（%d 字）" % len(chunk), flush=True)
                    with self.lock:
                        self.replies += 1
                        self.last_error = ""
                except Exception as exc:
                    print("[QQ] 回复失败：%s" % exc, flush=True)
                    self._record_error(exc)
                    break
        except Exception as exc:
            print("[QQ] 处理消息异常：%s" % exc, flush=True)
            self._record_error(exc)

    def _reply_text(self, text: str) -> str:
        self.last_reasoning = ""
        self.last_answer = ""
        self.last_tokens = None
        self.last_elapsed_ms = 0
        self.last_tokens_per_second = None
        started = time.time()
        command = text.strip()
        if command.startswith("/"):
            command = command[1:].strip()
        lowered = command.lower()
        if lowered in ("help", "菜单", "帮助", "你能做什么"):
            return CAPABILITIES
        if lowered in ("status", "状态"):
            params = self.model.param_count if self.model is not None else 0
            return "MoonShadowAI %s\n模型参数：%d\n后端：%s\nQQ：官方机器人（qq-botpy）" % (
                __version__, params, backend.backend_name())
        if lowered in ("ping", "在吗"):
            return "pong"
        if lowered.startswith("story ") or lowered.startswith("续写 "):
            prompt = command.split(None, 1)[1].strip() if len(command.split(None, 1)) > 1 else ""
            if not prompt:
                return "用法：/story 开头文字"
            return self._story_reply(prompt)
        try:
            prompt = command
            if getattr(self.assistant, "name", "") != "local-instructions":
                prompt = (
                    "请直接给出给用户的最终回复。不要输出思考过程、分析、计划或自我评价。\n\n"
                    "用户消息：\n" + command
                )
            if hasattr(self.assistant, "last_reasoning"):
                self.assistant.last_reasoning = ""
            raw = str(self.assistant.respond(prompt)).strip()
            reasoning = str(getattr(self.assistant, "last_reasoning", "") or "").strip()
            inline_reasoning, answer = split_think(raw)
            if inline_reasoning:
                reasoning = (reasoning + "\n\n" + inline_reasoning).strip()
            self.last_reasoning = reasoning
            self.last_answer = answer.strip()
            self.last_elapsed_ms = int((time.time() - started) * 1000)
            generated = getattr(self.assistant, "last_token_count", None)
            duration = float(getattr(self.assistant, "last_generation_seconds", 0.0) or 0.0)
            try:
                self.last_tokens = int(generated) if generated is not None else None
            except (TypeError, ValueError):
                self.last_tokens = None
            if self.last_tokens is not None and duration > 0:
                self.last_tokens_per_second = self.last_tokens / duration
            return self._format_reply(raw, reasoning)
        except Exception as exc:
            self._record_error(exc)
            return ""

    def _print_trace(self, reply: str) -> None:
        """Show reasoning and final answer in the terminal for QQ diagnostics."""
        if self.last_reasoning:
            print("[QQ] 推理过程：\n%s" % self.last_reasoning, flush=True)
        answer = self.last_answer or reply
        if answer:
            print("[QQ] 回答：\n%s" % answer, flush=True)
        if self.last_tokens is not None:
            rate = self.last_tokens_per_second
            if rate is None:
                rate_text = "未知"
            else:
                rate_text = "%.2f tok/s" % rate
            print(
                "[QQ] Tokens：%d（%.2f s，%s）"
                % (self.last_tokens, self.last_elapsed_ms / 1000.0, rate_text),
                flush=True,
            )

    def _format_reply(self, raw: str, reasoning: str = "") -> str:
        """Strip inline think blocks and optionally expose reasoning with markers."""
        inline_reasoning, answer = split_think(raw)
        if inline_reasoning:
            reasoning = (reasoning + "\n\n" + inline_reasoning).strip()
        answer = answer.strip()
        if not answer:
            if reasoning and self.config.think_mode == "mark":
                return "【思考】\n%s\n【/思考】\n\n（模型只生成了思考过程，没有正文，请重试一次。）" % reasoning
            if reasoning:
                return "（模型只生成了思考过程，没有正文，请重试一次。）"
            return ""
        if self.config.think_mode == "mark" and reasoning:
            return "【思考】\n%s\n【/思考】\n\n%s" % (reasoning, answer)
        return answer

    def _story_reply(self, prompt: str) -> str:
        if self.model is None:
            return "续写功能不可用：没有加载模型。"
        try:
            continuation = generate(
                self.model,
                self.model.tokenizer,
                prompt=prompt[:1200],
                max_new_tokens=self.config.story_tokens,
                temperature=0.8,
                top_k=20,
                top_p=1.0,
                repetition_penalty=1.05,
                seed=7,
            )
        except Exception as exc:
            self._record_error(exc)
            return ""
        return (prompt + continuation).strip()

    def _rate_limited(self, key: str) -> bool:
        now = time.time()
        with self.lock:
            previous = self._last_reply_at.get(key, 0.0)
            if now - previous < self.config.rate_limit_seconds:
                return True
            self._last_reply_at[key] = now
        return False

    def _split_reply(self, text: str) -> List[str]:
        cleaned = str(text or "").strip()
        if not cleaned:
            return []
        limit = max(200, self.config.reply_max_chars)
        chunks: List[str] = []
        while cleaned and len(chunks) < 4:
            chunks.append(cleaned[:limit])
            cleaned = cleaned[limit:]
        return chunks

    def _record_error(self, exc: Any) -> None:
        with self.lock:
            self.errors += 1
            self.last_error = str(exc or "").replace("\n", " ").strip()[:240]

    def status(self) -> Dict[str, Any]:
        installed = botpy_available()
        data = self.config.public_dict()
        data.update({
            "connected": self.connected,
            "running": self.running,
            "dependencies_installed": installed,
            "dependency": "qq-botpy",
            "events": self.events,
            "replies": self.replies,
            "errors": self.errors,
            "last_event_at": self.last_event_at or None,
            "last_event_type": self.last_event_type,
            "last_error": self.last_error,
            "version": __version__,
        })
        if not installed:
            data["enabled"] = False
            data["last_error"] = self.last_error or "未安装 qq-botpy，请运行：python3 -m pip install qq-botpy"
        return data


def _clean_content(value: Any) -> str:
    text = _MENTION_RE.sub("", str(value or ""))
    return " ".join(text.split())


def _chat_key(message: Any, kind: str) -> str:
    if kind == "group":
        return "group:" + str(getattr(message, "group_openid", "") or getattr(message, "group_id", ""))
    if kind == "c2c":
        author = getattr(message, "author", None)
        return "c2c:" + str(getattr(author, "user_openid", "") or "")
    return "guild:" + str(getattr(message, "channel_id", "") or "")
