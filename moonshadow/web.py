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
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import __version__, backend
from .assistant import CAPABILITIES, create_assistant
from .generate import generate
from .model import NeuralLM
from .qq import QQBridge, QQConfig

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


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Dict[str, Any]) -> None:
    body = _json_bytes(payload)
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    for key, value in _SECURITY_HEADERS.items():
        handler.send_header(key, value)
    handler.end_headers()
    handler.wfile.write(body)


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


class WebConsole:
    """Application state behind the HTTP server."""

    def __init__(
        self,
        model: NeuralLM,
        model_path: str = "",
        token: str = "",
        assistant: Any = None,
        corpus_path: str = DEFAULT_CORPUS,
        qq: Optional[QQBridge] = None,
        qq_config: Optional[QQConfig] = None,
        qq_config_path: Optional[str] = None,
    ):
        self.model = model
        self.model_path = model_path
        self.token = token.strip()
        self.assistant = assistant if assistant is not None else create_assistant()
        self.corpus_path = corpus_path
        self.qq = qq
        self.qq_config = qq.config if qq is not None else qq_config
        self.qq_config_path = qq_config_path
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.turns = 0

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
                "connected": False,
                "api_base": "",
                "webhook_path": "/onebot/event",
                "trigger": "mention_or_prefix",
                "prefix": "/",
                "groups": [],
                "self_id": "",
                "events": 0,
                "replies": 0,
                "errors": 0,
                "last_event_at": None,
                "last_event_type": "",
                "last_error": "",
                "access_token_set": False,
                "webhook_secret_set": False,
                "napcat_webui": QQConfig.from_values().napcat_webui,
            }
        if self.qq_config is not None:
            data.update(self.qq_config.public_dict())
            if self.qq is None:
                data["enabled"] = False
                data["connected"] = False
                data["webhook_path"] = "/onebot/event"
        return data

    def qq_config_view(self) -> Dict[str, Any]:
        if self.qq_config is not None:
            return self.qq_config.public_dict()
        return QQConfig.from_values().public_dict()

    def configure_qq(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("QQ 配置格式错误。")
        current = self.qq_config
        api_base = str(payload.get("api_base", current.api_base if current else "") or "").strip()
        groups_value = payload.get("groups", current.groups if current else "")
        trigger = payload.get("trigger", current.trigger if current else "mention_or_prefix")
        prefix = payload.get("prefix", current.prefix if current else "/")
        napcat_webui = payload.get("napcat_webui", current.napcat_webui if current else "")
        enabled = bool(payload.get("enabled", True))
        if enabled and not api_base:
            raise ValueError("启用 QQ 桥前需要填写 OneBot API 地址。")
        token_value = payload.get("access_token")
        if token_value is None or str(token_value) == "":
            access_token = current.access_token if current else ""
        else:
            access_token = str(token_value)
        secret_value = payload.get("webhook_secret")
        if secret_value is None or str(secret_value) == "":
            webhook_secret = current.webhook_secret if current else ""
        else:
            webhook_secret = str(secret_value)
        new_config = QQConfig.from_values(
            api_base=api_base,
            access_token=access_token,
            groups=groups_value,
            trigger=trigger,
            prefix=prefix,
            webhook_secret=webhook_secret,
            napcat_webui=napcat_webui,
            enabled=enabled,
        )
        if new_config.enabled:
            self.qq = QQBridge(new_config, model=self.model, assistant=self.assistant).start()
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
        if not wants_stream:
            try:
                with self.lock:
                    self.turns += 1
                    reply = self.chat_once(message, mode, options)
            except Exception as exc:  # pragma: no cover - defensive
                _send_json(handler, 500, {"ok": False, "error": str(exc)})
                return
            _send_json(handler, 200, {
                "ok": True,
                "reply": reply,
                "mode": mode,
                "engine": self.engine_label(mode),
                "elapsed_ms": int((time.time() - started) * 1000),
            })
            return

        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Accel-Buffering", "no")
        handler.send_header("Connection", "close")
        for key, value in _SECURITY_HEADERS.items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.close_connection = True

        def emit(event: Dict[str, Any]) -> bool:
            try:
                handler.wfile.write(_json_bytes(event) + b"\n")
                handler.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        emit({
            "type": "start",
            "mode": mode,
            "engine": self.engine_label(mode),
        })
        disconnected = False
        try:
            with self.lock:
                self.turns += 1
                if mode == "assistant":
                    reply = str(self.assistant.respond(message))
                    if reply and not emit({"type": "delta", "text": reply}):
                        disconnected = True
                else:
                    previous = [""]

                    def stream(text: str) -> None:
                        nonlocal disconnected
                        if disconnected:
                            return
                        chunk = text[len(previous[0]):]
                        previous[0] = text
                        if chunk and not emit({"type": "delta", "text": chunk}):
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
            emit({"type": "error", "error": str(exc)})
            return
        if not disconnected:
            emit({
                "type": "done",
                "mode": mode,
                "engine": self.engine_label(mode),
                "elapsed_ms": int((time.time() - started) * 1000),
            })

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------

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
                self.wfile.write(body)

            def do_GET(self):
                route, query = self._route()
                if route == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                if route == "/api/health":
                    _send_json(self, 200, {
                        "ok": True,
                        "app": "moonshadow-console",
                        "version": __version__,
                    })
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

            def do_POST(self):
                route, query = self._route()
                if route == "/onebot/event":
                    if console.qq is None:
                        _send_json(self, 404, {"ok": False, "error": "qq_disabled"})
                        return
                    if not console.qq.webhook_authorized(self.headers):
                        _send_json(self, 401, {"ok": False, "error": "unauthorized"})
                        return
                    payload = _read_json(self)
                    if payload is None:
                        _send_json(self, 400, {"ok": False, "error": "invalid_json"})
                        return
                    try:
                        sent = console.qq.handle_event(payload)
                    except Exception as exc:
                        _send_json(self, 500, {"ok": False, "error": str(exc)})
                        return
                    _send_json(self, 200, {"ok": True, "sent": sent})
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
    qq_config: Optional[QQConfig] = None,
    qq_config_path: Optional[str] = None,
) -> int:
    """Run the web console until Ctrl+C."""
    if not _is_loopback(host) and not token:
        raise ValueError("绑定非本机地址时必须设置访问 token。")
    if qq_config is None and qq_config_path:
        qq_config = QQConfig.load(qq_config_path)
    console = WebConsole(
        model=model,
        model_path=model_path,
        token=token,
        qq_config=qq_config,
        qq_config_path=qq_config_path,
    )
    server = make_server(console, host=host, port=port)
    if qq_config is not None and qq_config.enabled:
        console.qq = QQBridge(qq_config, model=model, assistant=console.assistant).start()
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
    if console.qq is not None:
        print("  QQ     : %s" % console.qq.config.api_base)
        print("  回调   : %sonebot/event" % url.split("?")[0])
    else:
        print("  QQ     : 未启用（--qq-api 或 --qq 开启）")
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
