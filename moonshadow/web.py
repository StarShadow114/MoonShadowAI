"""Dependency-free web console for MoonShadowAI.

The console is intentionally small and self-contained:

* a threaded ``http.server`` with JSON APIs and a streaming chat endpoint;
* three static files (HTML/CSS/JS) served from ``moonshadow/webui``;
* no FastAPI, no Node build step, no CDN and no third-party dashboard runtime.

It is a clean-room implementation inspired by the general dashboard patterns
found in chat-bot projects: overview, chat, model details and corpus stats.
"""

from __future__ import annotations

import errno
import hmac
import json
import os
import secrets
import socket
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import __version__, backend
from .api_platform import (
    ApiError,
    ApiPlatform,
    DevEmailSender,
    MAX_BODY_TOKENS,
    SmtpEmailSender,
    default_db_path,
    estimate_messages_tokens,
    estimate_tokens,
    format_cny,
)
from .assistant import CAPABILITIES, LocalInstructionAssistant, create_assistant
from .generate import generate
from .harness import SCHEMA as HARNESS_SCHEMA, event as harness_event, output as harness_output
from .model import NeuralLM
from .qqbot import QQBotConfig, QQBotService, botpy_available

WEB_ROOT = Path(__file__).resolve().parent / "webui"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 6185
MAX_BODY = 64 * 1024
MAX_MESSAGE = 4000
MAX_OUTPUT_TOKENS = 1024
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
DEFAULT_CORPUS = os.path.join("data", "collected", "messages.jsonl")

_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/platform": ("platform.html", "text/html; charset=utf-8"),
    "/platform/": ("platform.html", "text/html; charset=utf-8"),
    "/platform.css": ("platform.css", "text/css; charset=utf-8"),
    "/platform.js": ("platform.js", "application/javascript; charset=utf-8"),
    "/docs": ("docs.html", "text/html; charset=utf-8"),
    "/docs/": ("docs.html", "text/html; charset=utf-8"),
}

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "base-uri 'none'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    ),
}


def _json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")


def _send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
) -> None:
    body = _json_bytes(payload)
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    for key, value in _SECURITY_HEADERS.items():
        handler.send_header(key, value)
    for key, value in (headers or {}).items():
        handler.send_header(key, value)
    handler.end_headers()
    try:
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError, OSError):
        # The browser can close the page while a request is in flight.
        pass


def _read_json(handler: BaseHTTPRequestHandler) -> Optional[Dict[str, Any]]:
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except (TypeError, ValueError):
        return None
    if length <= 0 or length > MAX_BODY:
        return None
    try:
        payload = json.loads(handler.rfile.read(length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _cookie_value(handler: BaseHTTPRequestHandler, name: str) -> str:
    raw = handler.headers.get("Cookie", "")
    for part in raw.split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value
    return ""


def _session_cookie(token: str) -> str:
    return "ms_session=%s; Path=/; HttpOnly; SameSite=Lax; Max-Age=%d" % (token, 7 * 24 * 3600)


def _clear_session_cookie() -> str:
    return "ms_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"


def _cors_headers() -> Dict[str, str]:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Authorization, Content-Type",
        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    }


def _openai_error(handler: BaseHTTPRequestHandler, status: int, message: str, code: str = "invalid_request_error") -> None:
    _send_json(handler, status, {
        "error": {
            "message": message,
            "type": "invalid_request_error" if status < 500 else "server_error",
            "code": code,
        }
    }, headers=_cors_headers())


def _as_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _as_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def _corpus_stats(path: str = DEFAULT_CORPUS) -> Dict[str, Any]:
    """Read the opt-in JSONL corpus without modifying it."""
    target = Path(path)
    result: Dict[str, Any] = {
        "messages": 0,
        "chars": 0,
        "sources": {},
        "last_ts": None,
        "path": str(target),
        "available": target.is_file(),
    }
    if not target.is_file():
        return result
    try:
        with target.open("r", encoding="utf-8", errors="replace") as file:
            for line in file:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(item, dict):
                    continue
                result["messages"] += 1
                result["chars"] += len(str(item.get("text", "")))
                source = str(item.get("source", "unknown"))[:32] or "unknown"
                sources = result["sources"]
                sources[source] = sources.get(source, 0) + 1
                if item.get("ts"):
                    result["last_ts"] = item.get("ts")
    except OSError:
        result["available"] = False
    return result




def _is_termux_android() -> bool:
    """Best-effort detection of Termux/Android, where onnxruntime is unsupported."""
    prefix = os.environ.get("PREFIX", "")
    return (
        "com.termux" in str(sys.executable)
        or prefix.startswith("/data/data/com.termux")
        or os.path.exists("/data/data/com.termux/files/usr")
    )

class WebConsole:
    """Application state behind the HTTP server."""

    def __init__(
        self,
        model: NeuralLM,
        model_path: str = "",
        token: str = "",
        assistant: Any = None,
        corpus_path: str = DEFAULT_CORPUS,
        qq: Optional[QQBotService] = None,
        qq_config: Optional[QQBotConfig] = None,
        qq_config_path: Optional[str] = None,
        platform: Optional[ApiPlatform] = None,
    ):
        self.model = model
        self.model_path = model_path
        self.token = token.strip()
        self.assistant = assistant if assistant is not None else create_assistant()
        self.corpus_path = corpus_path
        self.qq = qq
        self.qq_config = qq.config if qq is not None else qq_config
        self.qq_config_path = qq_config_path
        self.platform = platform
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.turns = 0
        self._warmup_thread: Optional[threading.Thread] = None
        self._warmup_state = "idle"
        self._warmup_error = ""
        self._warmup_seconds = 0.0
        self._fallback_assistant = LocalInstructionAssistant()
        self.last_turn_stats: Optional[Dict[str, Any]] = None

    def _heavy_assistant_not_ready(self) -> bool:
        """True while a loaded local model is warming up or failed to load."""
        if self._warmup_state not in ("loading", "failed"):
            return False
        if not callable(getattr(self.assistant, "_load", None)):
            return False
        if getattr(self.assistant, "_session", None) is not None:
            return False
        if getattr(self.assistant, "_model", None) is not None:
            return False
        if getattr(self.assistant, "_engine", None) is not None:
            return False
        return True

    def warmup(self, wait: bool = False, timeout: Optional[float] = None) -> bool:
        """Load a heavy local model (background by default)."""
        loader = getattr(self.assistant, "_load", None)
        if not callable(loader):
            return False
        started = time.time()
        self._warmup_state = "loading"
        self._warmup_error = ""

        def run() -> None:
            nonlocal started
            print("[模型预热] 开始加载模型…")
            try:
                loader()
                self._warmup_seconds = time.time() - started
                self._warmup_state = "ready"
                print("[模型预热] 完成，用时 %.1f 秒" % self._warmup_seconds)
            except Exception as exc:  # pragma: no cover - startup diagnostics
                self._warmup_state = "failed"
                self._warmup_error = str(exc)
                print("[模型预热] 失败：%s" % exc)

        self._warmup_thread = threading.Thread(target=run, daemon=True, name="model-warmup")
        self._warmup_thread.start()
        if wait:
            self._warmup_thread.join(timeout=timeout)
            if self._warmup_thread.is_alive():
                print("[模型预热] 仍在加载，网页先启动；聊天会等待加载完成。")
        return True

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def checkpoint_info(self) -> Dict[str, Any]:
        path = Path(self.model_path) if self.model_path else None
        size = 0
        exists = bool(path and path.is_file())
        if exists and path is not None:
            try:
                size = path.stat().st_size
            except OSError:
                exists = False
        return {
            "path": self.model_path or "(in-memory)",
            "exists": exists,
            "size_bytes": size,
        }

    def status(self) -> Dict[str, Any]:
        info = dict(self.model.model_info)
        return {
            "ok": True,
            "app": "MoonShadowAI",
            "version": __version__,
            "model": info,
            "backend": backend.backend_name(),
            "checkpoint": self.checkpoint_info(),
            "training": dict(self.model.training_meta or {}),
            "engine": {
                "name": getattr(self.assistant, "name", "local"),
                "description": self.assistant.describe(),
                "remote": bool(getattr(self.assistant, "is_remote", False)),
                "warmup_state": self._warmup_state,
                "warmup_error": self._warmup_error,
                "warmup_seconds": round(self._warmup_seconds, 1),
            },
            "capabilities": CAPABILITIES,
            "modes": [
                {"id": "assistant", "label": "指令", "hint": "有限本地指令或外部模型"},
                {"id": "story", "label": "续写", "hint": "GRU 字符续写"},
            ],
            "uptime_seconds": int(time.time() - self.started_at),
            "turns": self.turns,
            "qq": self.qq_status(),
        }

    def qq_status(self) -> Dict[str, Any]:
        if self.qq is not None:
            data = self.qq.status()
        else:
            data = {
                "enabled": False,
                "configured": False,
                "connected": False,
                "running": False,
                "app_id": "",
                "app_secret_set": False,
                "sandbox": False,
                "dependencies_installed": botpy_available(),
                "dependency": "qq-botpy",
                "events": 0,
                "replies": 0,
                "errors": 0,
                "last_event_at": None,
                "last_event_type": "",
                "last_error": "" if botpy_available() else "未安装 qq-botpy，请运行：python3 -m pip install qq-botpy",
            }
        if self.qq_config is not None:
            data.update(self.qq_config.public_dict())
            if self.qq is None:
                data["enabled"] = False
                data["connected"] = False
                data["running"] = False
        return data

    def qq_config_view(self) -> Dict[str, Any]:
        if self.qq_config is not None:
            return self.qq_config.public_dict()
        return QQBotConfig.from_values().public_dict()

    def configure_qq(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("QQ 配置格式错误。")
        current = self.qq_config
        app_id = str(payload.get("app_id", current.app_id if current else "") or "").strip()
        secret_value = payload.get("app_secret")
        if secret_value is None or str(secret_value) == "":
            app_secret = current.app_secret if current else ""
        else:
            app_secret = str(secret_value)
        sandbox = bool(payload.get("sandbox", current.sandbox if current else False))
        enabled = bool(payload.get("enabled", True))
        if enabled and not (app_id and app_secret):
            raise ValueError("启用 QQ 官方机器人前需要填写 AppID 和 AppSecret。")
        new_config = QQBotConfig.from_values(
            app_id=app_id,
            app_secret=app_secret,
            sandbox=sandbox,
            enabled=enabled,
            rate_limit_seconds=current.rate_limit_seconds if current else 0.8,
            reply_max_chars=current.reply_max_chars if current else 900,
            story_tokens=current.story_tokens if current else 80,
            think_mode=payload.get("think_mode", current.think_mode if current else "hide"),
        )
        old = self.qq
        if old is not None:
            old.stop()
        if new_config.enabled:
            self.qq = QQBotService(new_config, model=self.model, assistant=self.assistant).start()
        else:
            self.qq = None
        self.qq_config = new_config
        if self.qq_config_path:
            new_config.save(self.qq_config_path)
        return self.qq_status()

    def corpus(self) -> Dict[str, Any]:
        data = _corpus_stats(self.corpus_path)
        data["ingest_command"] = "python3 moonshadow.py ingest --port 8765"
        data["train_command"] = "python3 scripts/build_corpus.py --include-collected"
        return data

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def _validate_chat(self, payload: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
        message = str(payload.get("message", "")).strip()
        if not message:
            raise ValueError("消息不能为空。")
        if len(message) > MAX_MESSAGE:
            raise ValueError("消息太长（最多 %d 字）。" % MAX_MESSAGE)
        mode = str(payload.get("mode", "assistant")).strip().lower()
        if mode not in ("assistant", "story"):
            raise ValueError("模式必须是 assistant 或 story。")
        options = {
            "temperature": _as_float(payload.get("temperature"), 0.8, 0.0, 2.0),
            "top_k": _as_int(payload.get("top_k"), 20, 0, 200),
            "top_p": _as_float(payload.get("top_p"), 1.0, 0.05, 1.0),
            "max_tokens": _as_int(payload.get("max_tokens"), 120, 1, MAX_OUTPUT_TOKENS),
            "seed": _as_int(payload.get("seed"), 7, 0, 2147483647),
        }
        return message, mode, options

    def engine_label(self, mode: str) -> str:
        if mode == "story":
            return "GRU 字符续写"
        return self.assistant.describe()

    def chat_once(self, message: str, mode: str, options: Dict[str, Any]) -> str:
        if mode == "assistant":
            return str(self.assistant.respond(message))
        return generate(
            self.model,
            self.model.tokenizer,
            prompt=message,
            max_new_tokens=options["max_tokens"],
            temperature=options["temperature"],
            top_k=options["top_k"],
            top_p=options["top_p"],
            repetition_penalty=1.05,
            seed=options["seed"],
        )

    def _assistant_token_stats(
        self,
        elapsed_ms: int,
        assistant: Any = None,
    ) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[float], float]:
        source = assistant if assistant is not None else self.assistant
        prompt = getattr(source, "last_prompt_tokens", None)
        generated = getattr(source, "last_token_count", None)
        total = getattr(source, "last_total_tokens", None)
        duration = float(getattr(source, "last_generation_seconds", 0.0) or 0.0)
        if duration <= 0:
            duration = max(0.001, elapsed_ms / 1000.0)
        try:
            prompt = int(prompt) if prompt is not None else None
        except (TypeError, ValueError):
            prompt = None
        try:
            generated = int(generated) if generated is not None else None
        except (TypeError, ValueError):
            generated = None
        try:
            total = int(total) if total is not None else None
        except (TypeError, ValueError):
            total = None
        if total is None and generated is not None:
            total = (prompt or 0) + generated
        rate = None
        if generated is not None and duration > 0:
            rate = generated / duration
        return prompt, generated, total, rate, duration

    def _remember_turn(
        self,
        mode: str,
        engine: str,
        reply: str,
        reasoning: str,
        elapsed_ms: int,
        assistant: Any = None,
    ) -> None:
        prompt, generated, total, rate, duration = self._assistant_token_stats(elapsed_ms, assistant)
        self.last_turn_stats = {
            "mode": mode,
            "engine": engine,
            "tokens_prompt": prompt,
            "tokens_generated": generated,
            "tokens_total": total,
            "tokens_per_second": round(rate, 2) if rate is not None else None,
            "generation_seconds": round(duration, 3),
            "elapsed_ms": int(elapsed_ms),
            "chars": len(str(reply or "")),
            "reasoning_chars": len(str(reasoning or "")),
            "at": time.time(),
        }

    def _last_reply_text(self) -> str:
        stats = self.last_turn_stats
        if not stats:
            return "还没有上一轮回复。"
        lines = ["上一轮（%s）：" % ("续写" if stats["mode"] == "story" else "指令")]
        total = stats.get("tokens_total")
        generated = stats.get("tokens_generated")
        prompt = stats.get("tokens_prompt")
        if total is None:
            lines.append("Tokens 总数：未知（当前后端未返回 token 统计）")
        else:
            detail = []
            if prompt is not None:
                detail.append("提示 %d" % prompt)
            if generated is not None:
                detail.append("生成 %d" % generated)
            suffix = "（%s）" % " + ".join(detail) if detail else ""
            lines.append("Tokens 总数：%d%s" % (total, suffix))
        rate = stats.get("tokens_per_second")
        if rate is None:
            lines.append("输出速率：未知")
        else:
            lines.append("输出速率：%.2f tok/s" % rate)
        lines.append("生成耗时：%.2f s，总耗时：%.2f s" % (
            stats.get("generation_seconds", 0.0),
            stats.get("elapsed_ms", 0) / 1000.0,
        ))
        lines.append("回答：%d 字" % stats.get("chars", 0))
        return "\n".join(lines)

    def _status_text(self) -> str:
        uptime = int(time.time() - self.started_at)
        info = self.model.model_info if self.model is not None else {}
        lines = [
            "MoonShadowAI %s" % __version__,
            "后端：%s" % backend.backend_name(),
            "引擎：%s" % self.assistant.describe(),
            "模型：%s 参数" % info.get("param_count", "?"),
            "运行：%d 分 %d 秒" % (uptime // 60, uptime % 60),
            "轮次：%d" % self.turns,
        ]
        qq = self.qq_status()
        if qq.get("enabled"):
            state = "已连接" if qq.get("connected") else ("连接中" if qq.get("running") else "待连接")
            lines.append("QQ：%s（%s）" % (state, qq.get("app_id") or "—"))
        else:
            lines.append("QQ：未启用")
        if self.last_turn_stats:
            stats = self.last_turn_stats
            total = stats.get("tokens_total")
            rate = stats.get("tokens_per_second")
            parts = ["上一轮"]
            if total is not None:
                parts.append("%d tokens" % total)
            if rate is not None:
                parts.append("%.2f tok/s" % rate)
            lines.append(" / ".join(parts))
        if self._warmup_state != "idle":
            lines.append("模型预热：%s" % self._warmup_state)
        return "\n".join(lines)

    def _console_command(self, message: str) -> Optional[str]:
        command = message.strip()
        if not command.startswith("/"):
            return None
        name = command.split(None, 1)[0].lower()
        if name in ("/status", "/状态"):
            return self._status_text()
        if name in ("/lastreply", "/last_reply", "/last", "/上一轮"):
            return self._last_reply_text()
        if name in ("/help", "/?", "/帮助"):
            return "可用指令：\n/status 查看状态\n/LastReply 查看上一轮 Tokens 总数和输出速率\n/help 查看帮助"
        return "未知指令：%s\n可用指令：/status、/LastReply、/help" % name

    def _send_stream_text(
        self,
        handler: BaseHTTPRequestHandler,
        text: str,
        mode: str,
        started: float,
    ) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Accel-Buffering", "no")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        for key, value in _SECURITY_HEADERS.items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.close_connection = True

        def emit(event: Dict[str, Any]) -> None:
            try:
                data = _json_bytes(event) + b"\n"
                handler.wfile.write(("%X\r\n" % len(data)).encode("ascii") + data + b"\r\n")
                handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        engine = "控制台指令"
        elapsed_ms = int((time.time() - started) * 1000)
        emit(harness_event("start", turn=self.turns + 1, mode=mode, engine=engine))
        emit(harness_event("delta", text=text))
        emit(harness_event(
            "done",
            mode=mode,
            engine=engine,
            elapsed_ms=elapsed_ms,
            output=harness_output(
                text,
                reasoning="",
                engine=engine,
                mode=mode,
                elapsed_ms=elapsed_ms,
                tokens=None,
            ),
        ))
        try:
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def handle_chat(
        self,
        handler: BaseHTTPRequestHandler,
        payload: Dict[str, Any],
    ) -> None:
        try:
            message, mode, options = self._validate_chat(payload)
        except ValueError as exc:
            _send_json(handler, 400, {"ok": False, "error": str(exc)})
            return

        wants_stream = bool(payload.get("stream", True))
        started = time.time()
        command_reply = self._console_command(message)
        if command_reply is not None:
            elapsed_ms = int((time.time() - started) * 1000)
            if wants_stream:
                self._send_stream_text(handler, command_reply, mode, started)
            else:
                _send_json(handler, 200, {
                    "ok": True,
                    "reply": command_reply,
                    "mode": mode,
                    "engine": "控制台指令",
                    "elapsed_ms": elapsed_ms,
                    "schema": HARNESS_SCHEMA,
                    "output": harness_output(
                        command_reply,
                        reasoning="",
                        engine="控制台指令",
                        mode=mode,
                        elapsed_ms=elapsed_ms,
                        tokens=None,
                    ),
                })
            return
        if not wants_stream:
            try:
                with self.lock:
                    self.turns += 1
                    used_fallback = mode == "assistant" and self._heavy_assistant_not_ready()
                    if hasattr(self.assistant, "last_reasoning"):
                        self.assistant.last_reasoning = ""
                    if used_fallback:
                        reply = str(self._fallback_assistant.respond(message))
                        reasoning = ""
                    else:
                        reply = self.chat_once(message, mode, options)
                        reasoning = str(getattr(self.assistant, "last_reasoning", "") or "")
            except Exception as exc:  # pragma: no cover - defensive
                _send_json(handler, 500, {"ok": False, "error": str(exc)})
                return
            engine = (
                "本地指令层（DeepSeek 模型加载中）"
                if mode == "assistant" and self._heavy_assistant_not_ready()
                else self.engine_label(mode)
            )
            elapsed_ms = int((time.time() - started) * 1000)
            self._remember_turn(
                mode,
                engine,
                reply,
                reasoning,
                elapsed_ms,
                self._fallback_assistant if used_fallback else self.assistant,
            )
            payload = {
                "ok": True,
                "reply": reply,
                "mode": mode,
                "engine": engine,
                "elapsed_ms": elapsed_ms,
                "schema": HARNESS_SCHEMA,
                "output": harness_output(
                    reply,
                    reasoning=reasoning,
                    engine=engine,
                    mode=mode,
                    elapsed_ms=elapsed_ms,
                    tokens=getattr(self.assistant, "last_token_count", None),
                ),
            }
            if reasoning:
                payload["reasoning"] = reasoning
            _send_json(handler, 200, payload)
            return

        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Accel-Buffering", "no")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        for key, value in _SECURITY_HEADERS.items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.close_connection = True

        def emit(event: Dict[str, Any]) -> bool:
            try:
                data = _json_bytes(event) + b"\n"
                handler.wfile.write(("%X\r\n" % len(data)).encode("ascii") + data + b"\r\n")
                handler.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def finish_stream() -> None:
            try:
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        engine = self.engine_label(mode)
        emit(harness_event("start", turn=self.turns + 1, mode=mode, engine=engine))
        disconnected = False
        reply = ""
        reasoning = ""
        used_fallback = False
        try:
            with self.lock:
                self.turns += 1
                if mode == "assistant" and self._heavy_assistant_not_ready():
                    used_fallback = True
                    fallback = str(self._fallback_assistant.respond(message))
                    reply = fallback
                    engine = "本地指令层（DeepSeek 模型加载中）"
                    if not emit(harness_event("delta", text=fallback)):
                        disconnected = True
                elif mode == "assistant":
                    if hasattr(self.assistant, "last_reasoning"):
                        self.assistant.last_reasoning = ""
                    streamed = ""
                    streamed_reasoning = ""

                    def on_delta(chunk: str) -> None:
                        nonlocal disconnected, streamed
                        if disconnected or not chunk:
                            return
                        if emit(harness_event("delta", text=chunk)):
                            streamed += chunk
                        else:
                            disconnected = True

                    def on_reasoning(chunk: str) -> None:
                        nonlocal disconnected, streamed_reasoning
                        if disconnected or not chunk:
                            return
                        if emit(harness_event("reasoning", text=chunk)):
                            streamed_reasoning += chunk
                        else:
                            disconnected = True

                    if hasattr(self.assistant, "respond_stream"):
                        try:
                            reply = str(
                                self.assistant.respond_stream(message, on_delta, on_reasoning)
                            )
                        except TypeError:
                            reply = str(self.assistant.respond_stream(message, on_delta))
                    else:
                        reply = str(self.assistant.respond(message))
                    reasoning = str(getattr(self.assistant, "last_reasoning", "") or "")
                    if reasoning and not streamed_reasoning:
                        if not emit(harness_event("reasoning", text=reasoning)):
                            disconnected = True
                    elif (
                        reasoning
                        and reasoning.startswith(streamed_reasoning)
                        and len(reasoning) > len(streamed_reasoning)
                    ):
                        if not emit(harness_event("reasoning", text=reasoning[len(streamed_reasoning):])):
                            disconnected = True
                    if reply and reply.startswith(streamed) and len(reply) > len(streamed):
                        if not emit(harness_event("delta", text=reply[len(streamed):])):
                            disconnected = True
                else:
                    previous = [""]

                    def stream(text: str) -> None:
                        nonlocal disconnected, reply
                        if disconnected:
                            return
                        chunk = text[len(previous[0]):]
                        previous[0] = text
                        reply = text
                        if chunk and not emit(harness_event("delta", text=chunk)):
                            disconnected = True

                    generate(
                        self.model,
                        self.model.tokenizer,
                        prompt=message,
                        max_new_tokens=options["max_tokens"],
                        temperature=options["temperature"],
                        top_k=options["top_k"],
                        top_p=options["top_p"],
                        repetition_penalty=1.05,
                        seed=options["seed"],
                        stream=stream,
                    )
        except Exception as exc:
            emit(harness_event("error", error=str(exc)))
            finish_stream()
            return
        elapsed_ms = int((time.time() - started) * 1000)
        self._remember_turn(
            mode,
            engine,
            reply,
            reasoning,
            elapsed_ms,
            self._fallback_assistant if used_fallback else self.assistant,
        )
        if not disconnected:
            emit(harness_event(
                "done",
                mode=mode,
                engine=engine,
                elapsed_ms=elapsed_ms,
                output=harness_output(
                    reply,
                    reasoning=reasoning,
                    engine=engine,
                    mode=mode,
                    elapsed_ms=elapsed_ms,
                    tokens=getattr(self.assistant, "last_token_count", None),
                ),
            ))
        finish_stream()

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # API platform: auth, keys and usage
    # ------------------------------------------------------------------

    def _require_platform(self) -> ApiPlatform:
        if self.platform is None:
            raise ApiError(503, "platform_disabled", "API 平台未初始化。")
        return self.platform

    def _session_token(self, handler: BaseHTTPRequestHandler) -> str:
        header = handler.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            value = header[7:].strip()
            if value and not value.startswith("msk_"):
                return value
        return _cookie_value(handler, "ms_session")

    def current_user(self, handler: BaseHTTPRequestHandler) -> Optional[Dict[str, Any]]:
        platform = self._require_platform()
        return platform.user_for_session(self._session_token(handler))

    def auth_register_request(self, handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
        platform = self._require_platform()
        try:
            result = platform.request_registration(
                payload.get("email", ""), payload.get("username", ""), payload.get("password", "")
            )
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})
            return
        _send_json(handler, 200, {"ok": True, **result})

    def auth_register_verify(self, handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
        platform = self._require_platform()
        try:
            user, token = platform.verify_registration(payload.get("email", ""), payload.get("code", ""))
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})
            return
        _send_json(handler, 200, {"ok": True, "user": user, "session": True}, headers={"Set-Cookie": _session_cookie(token)})

    def auth_resend(self, handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
        platform = self._require_platform()
        try:
            result = platform.resend_code(payload.get("email", ""))
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})
            return
        _send_json(handler, 200, {"ok": True, **result})

    def auth_login(self, handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
        platform = self._require_platform()
        try:
            user, token = platform.login(payload.get("identifier", ""), payload.get("password", ""))
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})
            return
        _send_json(handler, 200, {"ok": True, "user": user, "session": True}, headers={"Set-Cookie": _session_cookie(token)})

    def auth_logout(self, handler: BaseHTTPRequestHandler) -> None:
        platform = self._require_platform()
        platform.delete_session(self._session_token(handler))
        _send_json(handler, 200, {"ok": True}, headers={"Set-Cookie": _clear_session_cookie()})

    def auth_me(self, handler: BaseHTTPRequestHandler) -> None:
        user = self.current_user(handler)
        if not user:
            _send_json(handler, 401, {"ok": False, "error": "未登录。", "code": "unauthorized"})
            return
        _send_json(handler, 200, {"ok": True, "user": user})

    def _require_user(self, handler: BaseHTTPRequestHandler) -> Optional[Dict[str, Any]]:
        user = self.current_user(handler)
        if not user:
            _send_json(handler, 401, {"ok": False, "error": "请先登录。", "code": "unauthorized"})
            return None
        return user

    def platform_overview(self, handler: BaseHTTPRequestHandler) -> None:
        user = self._require_user(handler)
        if user is None:
            return
        platform = self._require_platform()
        try:
            _send_json(handler, 200, {"ok": True, **platform.overview(int(user["id"]))})
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})

    def platform_keys(self, handler: BaseHTTPRequestHandler, payload: Optional[Dict[str, Any]]) -> None:
        user = self._require_user(handler)
        if user is None:
            return
        platform = self._require_platform()
        try:
            if payload is None:
                _send_json(handler, 200, {"ok": True, "keys": platform.list_keys(int(user["id"]))})
                return
            key = platform.create_key(int(user["id"]), str(payload.get("name", "")))
            _send_json(handler, 200, {"ok": True, "key": key})
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})

    def platform_revoke_key(self, handler: BaseHTTPRequestHandler, key_id: int) -> None:
        user = self._require_user(handler)
        if user is None:
            return
        platform = self._require_platform()
        if not platform.revoke_key(int(user["id"]), int(key_id)):
            _send_json(handler, 404, {"ok": False, "error": "密钥不存在。", "code": "not_found"})
            return
        _send_json(handler, 200, {"ok": True})

    def platform_usage(self, handler: BaseHTTPRequestHandler, query: Dict[str, Any]) -> None:
        user = self._require_user(handler)
        if user is None:
            return
        platform = self._require_platform()
        try:
            limit = _as_int(query.get("limit", ["50"])[0], 50, 1, 200)
            _send_json(handler, 200, {
                "ok": True,
                "usage": platform.usage(int(user["id"]), limit),
                "ledger": platform.ledger(int(user["id"]), limit),
            })
        except ApiError as exc:
            _send_json(handler, exc.status, {"ok": False, "error": exc.message, "code": exc.code})

    # ------------------------------------------------------------------
    # OpenAI-compatible API
    # ------------------------------------------------------------------

    def _api_key_user(self, handler: BaseHTTPRequestHandler) -> Optional[Dict[str, Any]]:
        platform = self.platform
        if platform is None:
            _openai_error(handler, 503, "API 平台未初始化。", "platform_disabled")
            return None
        header = handler.headers.get("Authorization", "")
        raw = header[7:].strip() if header.startswith("Bearer ") else ""
        user = platform.user_for_api_key(raw)
        if not user:
            _openai_error(handler, 401, "API 密钥无效或已撤销。", "invalid_api_key")
            return None
        return user

    def openai_models(self, handler: BaseHTTPRequestHandler) -> None:
        if self._api_key_user(handler) is None:
            return
        _send_json(handler, 200, {
            "object": "list",
            "data": [
                {"id": "moonshadow-v2", "object": "model", "created": int(self.started_at), "owned_by": "moonshadow"},
                {"id": "moonshadow-instruction", "object": "model", "created": int(self.started_at), "owned_by": "moonshadow"},
                {"id": "moonshadow-story", "object": "model", "created": int(self.started_at), "owned_by": "moonshadow"},
            ],
        }, headers=_cors_headers())

    def _openai_message(self, payload: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ApiError(400, "invalid_messages", "messages 必须是非空数组。")
        last_user = ""
        for item in messages:
            if not isinstance(item, dict):
                continue
            if str(item.get("role", "")) != "user":
                continue
            content = item.get("content", "")
            if isinstance(content, list):
                content = " ".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
            last_user = str(content or "")
        if not last_user.strip():
            raise ApiError(400, "invalid_messages", "至少需要一条 user 消息。")
        if len(last_user) > MAX_MESSAGE:
            raise ApiError(400, "message_too_long", "消息太长（最多 %d 字）。" % MAX_MESSAGE)
        model = str(payload.get("model", "moonshadow-v2") or "moonshadow-v2").strip()
        mode = str(payload.get("mode", "")).strip().lower()
        if not mode:
            if model.endswith("-story"):
                mode = "story"
            else:
                mode = "assistant"
        if mode not in ("assistant", "story"):
            raise ApiError(400, "invalid_mode", "mode 必须是 assistant 或 story。")
        options = {
            "temperature": _as_float(payload.get("temperature"), 0.8, 0.0, 2.0),
            "top_k": _as_int(payload.get("top_k"), 20, 0, 200),
            "top_p": _as_float(payload.get("top_p"), 1.0, 0.05, 1.0),
            "max_tokens": _as_int(payload.get("max_tokens"), 256, 1, MAX_OUTPUT_TOKENS),
            "seed": _as_int(payload.get("seed"), 7, 0, 2147483647),
        }
        if estimate_messages_tokens(messages) > MAX_BODY_TOKENS:
            raise ApiError(400, "prompt_too_long", "messages 太长。")
        return last_user, mode, options

    def _openai_reply(self, message: str, mode: str, options: Dict[str, Any]) -> str:
        if mode == "assistant":
            return str(self.assistant.respond(message))
        return generate(
            self.model,
            self.model.tokenizer,
            prompt=message,
            max_new_tokens=options["max_tokens"],
            temperature=options["temperature"],
            top_k=options["top_k"],
            top_p=options["top_p"],
            repetition_penalty=1.05,
            seed=options["seed"],
        )

    def openai_chat(self, handler: BaseHTTPRequestHandler, payload: Dict[str, Any]) -> None:
        user = self._api_key_user(handler)
        if user is None:
            return
        platform = self._require_platform()
        try:
            message, mode, options = self._openai_message(payload)
            prompt_tokens = estimate_messages_tokens(payload.get("messages", []))
            required = prompt_tokens + int(options["max_tokens"])
            if int(user["balance_tokens"]) < required:
                raise ApiError(402, "insufficient_balance", "余额不足：本次请求至少需要 %d tokens，当前余额 %d tokens。" % (required, int(user["balance_tokens"])))
        except ApiError as exc:
            _openai_error(handler, exc.status, exc.message, exc.code)
            return
        started = time.time()
        request_id = "req_" + secrets.token_hex(10)
        try:
            if hasattr(self.assistant, "last_reasoning"):
                self.assistant.last_reasoning = ""
            reply = self._openai_reply(message, mode, options)
            reasoning = str(getattr(self.assistant, "last_reasoning", "") or "")
        except Exception as exc:  # pragma: no cover - defensive
            _openai_error(handler, 500, "生成失败：%s" % exc, "generation_failed")
            return
        completion_tokens = estimate_tokens(reply)
        try:
            usage = platform.charge(
                int(user["id"]),
                int(user.get("key_id", 0)) or None,
                str(payload.get("model", "moonshadow-v2")),
                prompt_tokens,
                completion_tokens,
                request_id,
            )
        except ApiError as exc:
            _openai_error(handler, exc.status, exc.message, exc.code)
            return
        created = int(started)
        completion_id = "chatcmpl-" + secrets.token_hex(12)
        model_name = str(payload.get("model", "moonshadow-v2") or "moonshadow-v2")
        response_usage = {
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "cost_yuan": usage["cost_yuan"],
            "balance_yuan": usage["balance_yuan"],
        }
        response_message = {"role": "assistant", "content": reply}
        if reasoning:
            response_message["reasoning_content"] = reasoning
        if not bool(payload.get("stream", False)):
            _send_json(handler, 200, {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": response_message,
                    "finish_reason": "stop",
                }],
                "usage": response_usage,
                "request_id": request_id,
            }, headers=_cors_headers())
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        for key, value in _SECURITY_HEADERS.items():
            handler.send_header(key, value)
        for key, value in _cors_headers().items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.close_connection = True

        def event(payload_data: Dict[str, Any]) -> bool:
            try:
                handler.wfile.write(("data: " + json.dumps(payload_data, ensure_ascii=False) + "\n\n").encode("utf-8"))
                handler.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        if reasoning:
            event({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}],
            })
        for index in range(0, len(reply), 32):
            chunk = reply[index:index + 32]
            if not event({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
            }):
                break
        event({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": response_usage,
        })
        try:
            handler.wfile.write(b"data: [DONE]\n\n")
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _authorized(self, handler: BaseHTTPRequestHandler, query: Dict[str, Any]) -> bool:
        if not self.token:
            return True
        header = handler.headers.get("Authorization", "")
        expected = "Bearer " + self.token
        if hmac.compare_digest(header, expected):
            return True
        supplied = str(query.get("token", [""])[0] if isinstance(query.get("token"), list) else "")
        return bool(supplied) and hmac.compare_digest(supplied, self.token)

    def make_handler(self):
        console = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "MoonShadowConsole/" + __version__
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                # Never log query strings: they may contain an access token.
                return

            def _route(self) -> Tuple[str, Dict[str, Any]]:
                parsed = urllib.parse.urlparse(self.path)
                return parsed.path, urllib.parse.parse_qs(parsed.query)

            def _send_static(self, route: str) -> None:
                entry = _ASSETS.get(route)
                if entry is None:
                    _send_json(self, 404, {"ok": False, "error": "not_found"})
                    return
                filename, content_type = entry
                path = WEB_ROOT / filename
                try:
                    body = path.read_bytes()
                except OSError:
                    _send_json(self, 500, {"ok": False, "error": "asset_missing"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for key, value in _SECURITY_HEADERS.items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self):
                route, query = self._route()
                if route == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                if route in ("/qq", "/qq/"):
                    target = "/?view=qq"
                    supplied = query.get("token", [""])
                    if isinstance(supplied, list) and supplied and supplied[0]:
                        target += "&token=" + urllib.parse.quote(str(supplied[0]))
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if route == "/api/health":
                    _send_json(self, 200, {
                        "ok": True,
                        "app": "moonshadow-console",
                        "version": __version__,
                    })
                    return
                if route == "/api/auth/me":
                    console.auth_me(self)
                    return
                if route == "/api/platform/overview":
                    console.platform_overview(self)
                    return
                if route == "/api/platform/keys":
                    console.platform_keys(self, None)
                    return
                if route == "/api/platform/usage":
                    console.platform_usage(self, query)
                    return
                if route == "/v1/models":
                    console.openai_models(self)
                    return
                if route in ("/api/status", "/api/corpus", "/api/qq/status", "/api/qq/config"):
                    if not console._authorized(self, query):
                        _send_json(self, 401, {"ok": False, "error": "unauthorized"})
                        return
                    try:
                        if route == "/api/status":
                            payload = console.status()
                        elif route == "/api/corpus":
                            payload = console.corpus()
                        elif route == "/api/qq/config":
                            payload = console.qq_config_view()
                        else:
                            payload = console.qq_status()
                    except Exception as exc:
                        _send_json(self, 500, {"ok": False, "error": str(exc)})
                        return
                    _send_json(self, 200, payload)
                    return
                if route.startswith("/api/"):
                    _send_json(self, 404, {"ok": False, "error": "not_found"})
                    return
                self._send_static(route)

            def do_OPTIONS(self):
                route, _query = self._route()
                if route.startswith("/v1/"):
                    self.send_response(204)
                    for key, value in _cors_headers().items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                _send_json(self, 404, {"ok": False, "error": "not_found"})

            def do_DELETE(self):
                route, query = self._route()
                if route.startswith("/api/platform/keys/"):
                    pieces = route.rstrip("/").split("/")
                    try:
                        key_id = int(pieces[-1])
                    except (TypeError, ValueError):
                        _send_json(self, 400, {"ok": False, "error": "invalid_key_id"})
                        return
                    console.platform_revoke_key(self, key_id)
                    return
                _send_json(self, 404, {"ok": False, "error": "not_found"})

            def do_POST(self):
                route, query = self._route()
                if route in ("/api/auth/register/request", "/api/auth/register/verify", "/api/auth/login", "/api/auth/logout", "/api/auth/resend", "/api/platform/keys", "/v1/chat/completions"):
                    payload = _read_json(self)
                    if payload is None and route not in ("/api/auth/logout",):
                        _send_json(self, 400, {"ok": False, "error": "invalid_json"})
                        return
                    if route == "/api/auth/register/request":
                        console.auth_register_request(self, payload)
                    elif route == "/api/auth/register/verify":
                        console.auth_register_verify(self, payload)
                    elif route == "/api/auth/login":
                        console.auth_login(self, payload)
                    elif route == "/api/auth/logout":
                        console.auth_logout(self)
                    elif route == "/api/auth/resend":
                        console.auth_resend(self, payload)
                    elif route == "/api/platform/keys":
                        console.platform_keys(self, payload)
                    else:
                        console.openai_chat(self, payload)
                    return
                if route == "/api/qq/config":
                    if not console._authorized(self, query):
                        _send_json(self, 401, {"ok": False, "error": "unauthorized"})
                        return
                    payload = _read_json(self)
                    if payload is None:
                        _send_json(self, 400, {"ok": False, "error": "invalid_json"})
                        return
                    try:
                        status = console.configure_qq(payload)
                    except ValueError as exc:
                        _send_json(self, 400, {"ok": False, "error": str(exc)})
                        return
                    except Exception as exc:
                        _send_json(self, 500, {"ok": False, "error": str(exc)})
                        return
                    _send_json(self, 200, {"ok": True, "config": console.qq_config_view(), "status": status})
                    return
                if route != "/api/chat":
                    _send_json(self, 404, {"ok": False, "error": "not_found"})
                    return
                if not console._authorized(self, query):
                    _send_json(self, 401, {"ok": False, "error": "unauthorized"})
                    return
                payload = _read_json(self)
                if payload is None:
                    _send_json(self, 400, {"ok": False, "error": "invalid_json"})
                    return
                console.handle_chat(self, payload)

        return Handler


def make_server(console: WebConsole, host: str = DEFAULT_HOST, port: int = 0) -> ThreadingHTTPServer:
    """Build (but do not start) a console server. Useful for tests."""
    port = int(port)
    try:
        server = ThreadingHTTPServer((host, port), console.make_handler())
    except OSError as exc:
        winerror = getattr(exc, "winerror", None)
        if exc.errno == errno.EADDRINUSE or winerror == 10048:
            target = port if port else DEFAULT_PORT
            next_port = target + 1 if target < 65535 else target - 1
            raise RuntimeError(
                "端口 %d 已被占用。可能已经有一个 MoonShadow 控制台在运行；\n"
                "  打开已有控制台: http://%s:%d/\n"
                "  或者换一个端口: python3 moonshadow.py web --port %d"
                % (target, host, target, next_port)
            ) from exc
        if exc.errno == errno.EACCES:
            raise RuntimeError("没有权限监听 %s:%d（端口小于 1024 通常需要 root）。" % (host, port)) from exc
        if isinstance(exc, socket.gaierror):
            raise RuntimeError("无法解析监听地址 %r，请检查 --host。" % (host,)) from exc
        raise RuntimeError("无法启动 Web 控制台（%s:%d）：%s" % (host, port, exc)) from exc
    server.daemon_threads = True
    server.console = console  # type: ignore[attr-defined]
    return server


def _is_loopback(host: str) -> bool:
    return host in LOOPBACK_HOSTS


def make_token() -> str:
    return secrets.token_urlsafe(18)


def serve(
    model: NeuralLM,
    model_path: str = "",
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    token: str = "",
    open_browser: bool = False,
    qq_config: Optional[QQBotConfig] = None,
    qq_config_path: Optional[str] = None,
) -> int:
    """Run the web console until Ctrl+C."""
    if not _is_loopback(host) and not token:
        raise ValueError("绑定非本机地址时必须设置访问 token。")
    if qq_config is None and qq_config_path:
        qq_config = QQBotConfig.load(qq_config_path)
    email_sender = SmtpEmailSender.from_env()
    email_mode = getattr(email_sender, "kind", "disabled") if email_sender is not None else "disabled"
    if email_sender is None and _is_loopback(host):
        # Local convenience: still send a real code to the terminal, never to a
        # non-loopback deployment without explicit SMTP configuration.
        email_sender = DevEmailSender()
        email_mode = "dev"
    api_platform = ApiPlatform(default_db_path(), email_sender=email_sender)
    console = WebConsole(
        model=model,
        model_path=model_path,
        token=token,
        qq_config=qq_config,
        qq_config_path=qq_config_path,
        platform=api_platform,
    )
    preload = os.environ.get("MOONSHADOW_WEB_WARMUP", "background").strip().lower()
    if _is_termux_android() and "ONNX" in console.assistant.describe():
        print("提示: onnxruntime 官方不支持 Termux/Android，DeepSeek 模型可能无法加载或极慢。")
        print("      可先用 python3 moonshadow.py web --light 启动轻量网页，或改用 proot Ubuntu。")
    warmed = console.warmup(wait=preload in ("1", "true", "yes", "sync", "wait"),
                            timeout=int(os.environ.get("MOONSHADOW_WEB_WARMUP_TIMEOUT", "180")))
    server = make_server(console, host=host, port=port)
    if qq_config is not None and qq_config.enabled:
        console.qq = QQBotService(qq_config, model=model, assistant=console.assistant).start()
    actual_port = server.server_address[1]
    url_host = host
    if url_host in ("0.0.0.0", "::"):
        url_host = "127.0.0.1"
    url = "http://%s:%d/" % (url_host, actual_port)
    if token:
        url += "?token=" + urllib.parse.quote(token)
    print("")
    print("MoonShadowAI Web 控制台")
    print("  地址   : %s" % url)
    print("  模型   : %s" % (model_path or "(in-memory)"))
    print("  引擎   : %s" % console.assistant.describe())
    print("  后端   : %s" % backend.backend_name())
    if warmed:
        if preload in ("1", "true", "yes", "sync", "wait"):
            print("  预热   : 启动前加载模型（首次可能需要 1–2 分钟）")
        else:
            print("  预热   : 后台加载模型（首次使用可能需要 1–2 分钟）")
    print("  API 平台: %s" % (url.split("?")[0].rstrip("/") + "/platform"))
    print("  API 文档: %s" % (url.split("?")[0].rstrip("/") + "/docs"))
    if email_mode == "dev":
        print("  API 邮件: 未配置 SMTP，本机开发模式（验证码打印在终端）")
    elif email_mode == "disabled":
        print("  API 邮件: 未配置 SMTP，注册接口会返回 503")
    else:
        print("  API 邮件: SMTP")
    if console.qq is not None:
        print("  QQ     : 官方机器人 AppID %s" % (console.qq.config.app_id or "(未配置)"))
        print("  状态   : %s" % ("连接中" if console.qq.running else "未连接"))
    else:
        print("  QQ     : 未启用（在 Web 控制台 QQ 页签配置）")
    if token:
        print("  访问   : 已启用 token（URL 已附带；也可手动填写）")
    print("按 Ctrl+C 停止。")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.shutdown()
        server.server_close()
    return 0
