"""Minimal OneBot 11 QQ adapter for MoonShadowAI.

The adapter is deliberately dependency-free:

* NapCat / LLOneBot / other OneBot 11 implementations POST message events to
  ``/onebot/event`` on the web console;
* replies are sent with the OneBot HTTP API (``send_group_msg`` /
  ``send_private_msg``);
* no QQ password, protocol library or AGPL code is bundled.

This is a OneBot 11 HTTP adapter, not the official QQ Open Platform bot API.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__, backend
from .assistant import CAPABILITIES, create_assistant
from .generate import generate
from .model import NeuralLM

DEFAULT_API_BASE = "http://127.0.0.1:3000"
DEFAULT_NAPCAT_WEBUI = "http://127.0.0.1:6099/webui"
TRIGGERS = ("mention", "prefix", "mention_or_prefix", "all")
_CQ_RE = re.compile(r"\[CQ:[^\]]+\]")
_AT_CQ_RE = re.compile(r"\[CQ:at,qq=([^,\]]+)[^\]]*\]")
_GROUP_SPLIT_RE = re.compile(r"[,，\s]+")


@dataclass
class QQConfig:
    """Configuration for the OneBot HTTP bridge."""

    api_base: str = ""
    access_token: str = ""
    groups: Tuple[str, ...] = field(default_factory=tuple)
    trigger: str = "mention_or_prefix"
    prefix: str = "/"
    webhook_secret: str = ""
    napcat_webui: str = DEFAULT_NAPCAT_WEBUI
    enabled: bool = False
    rate_limit_seconds: float = 0.8
    reply_max_chars: int = 900
    story_tokens: int = 80

    @classmethod
    def from_values(
        cls,
        api_base: str = "",
        access_token: str = "",
        groups: Any = "",
        trigger: str = "mention_or_prefix",
        prefix: str = "/",
        webhook_secret: str = "",
        napcat_webui: str = DEFAULT_NAPCAT_WEBUI,
        enabled: Any = None,
        rate_limit_seconds: Any = 0.8,
        reply_max_chars: Any = 900,
        story_tokens: Any = 80,
    ) -> "QQConfig":
        base = str(api_base or "").strip()
        if isinstance(groups, (list, tuple, set)):
            group_values = [str(item).strip() for item in groups]
        else:
            group_values = [part.strip() for part in _GROUP_SPLIT_RE.split(str(groups or ""))]
        normalized = tuple(dict.fromkeys(item for item in group_values if item))
        trigger_value = str(trigger or "mention_or_prefix").strip().lower()
        if trigger_value not in TRIGGERS:
            trigger_value = "mention_or_prefix"
        prefix_value = str(prefix if prefix is not None else "/")
        if not prefix_value:
            prefix_value = "/"
        try:
            rate = max(0.0, min(30.0, float(rate_limit_seconds)))
        except (TypeError, ValueError):
            rate = 0.8
        try:
            max_chars = max(200, min(2000, int(reply_max_chars)))
        except (TypeError, ValueError):
            max_chars = 900
        try:
            tokens = max(8, min(400, int(story_tokens)))
        except (TypeError, ValueError):
            tokens = 80
        active = bool(base) if enabled is None else bool(enabled) and bool(base)
        return cls(
            api_base=base,
            access_token=str(access_token or "").strip(),
            groups=normalized,
            trigger=trigger_value,
            prefix=prefix_value,
            webhook_secret=str(webhook_secret or "").strip(),
            napcat_webui=str(napcat_webui or DEFAULT_NAPCAT_WEBUI).strip() or DEFAULT_NAPCAT_WEBUI,
            enabled=active,
            rate_limit_seconds=rate,
            reply_max_chars=max_chars,
            story_tokens=tokens,
        )

    def public_dict(self) -> Dict[str, Any]:
        """Safe view for the web console; never includes secrets."""
        return {
            "enabled": self.enabled,
            "api_base": self.api_base,
            "groups": list(self.groups),
            "trigger": self.trigger,
            "prefix": self.prefix,
            "napcat_webui": self.napcat_webui,
            "access_token_set": bool(self.access_token),
            "webhook_secret_set": bool(self.webhook_secret),
            "rate_limit_seconds": self.rate_limit_seconds,
            "reply_max_chars": self.reply_max_chars,
            "story_tokens": self.story_tokens,
        }

    def save(self, path: str) -> None:
        """Persist QQ settings; the file contains secrets and must be 600."""
        import tempfile

        target = os.path.abspath(os.path.expanduser(path))
        directory = os.path.dirname(target)
        if directory:
            os.makedirs(directory, exist_ok=True)
        payload = {
            "enabled": self.enabled,
            "api_base": self.api_base,
            "access_token": self.access_token,
            "groups": list(self.groups),
            "trigger": self.trigger,
            "prefix": self.prefix,
            "webhook_secret": self.webhook_secret,
            "napcat_webui": self.napcat_webui,
            "rate_limit_seconds": self.rate_limit_seconds,
            "reply_max_chars": self.reply_max_chars,
            "story_tokens": self.story_tokens,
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
    def load(cls, path: str, fallback: Optional["QQConfig"] = None) -> Optional["QQConfig"]:
        try:
            with open(os.path.expanduser(path), "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return fallback
        if not isinstance(data, dict):
            return fallback
        return cls.from_values(
            api_base=data.get("api_base", ""),
            access_token=data.get("access_token", ""),
            groups=data.get("groups", ""),
            trigger=data.get("trigger", "mention_or_prefix"),
            prefix=data.get("prefix", "/"),
            webhook_secret=data.get("webhook_secret", ""),
            napcat_webui=data.get("napcat_webui", DEFAULT_NAPCAT_WEBUI),
            enabled=data.get("enabled", True),
            rate_limit_seconds=data.get("rate_limit_seconds", 0.8),
            reply_max_chars=data.get("reply_max_chars", 900),
            story_tokens=data.get("story_tokens", 80),
        )


class OneBotError(RuntimeError):
    """Raised when the OneBot HTTP API rejects a call."""


class OneBotClient:
    """Tiny OneBot 11 HTTP API client using only urllib."""

    def __init__(self, api_base: str, access_token: str = "", timeout: float = 12.0):
        self.api_base = (api_base or "").rstrip("/")
        self.access_token = access_token or ""
        self.timeout = timeout

    def call(self, action: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if not self.api_base:
            raise OneBotError("OneBot HTTP API 地址未配置。")
        endpoint = self.api_base + "/" + action.lstrip("/")
        body = json.dumps(params or {}, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "MoonShadowAI-QQ/" + __version__,
        }
        if self.access_token:
            headers["Authorization"] = "Bearer " + self.access_token
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise OneBotError("OneBot HTTP %s: %s" % (exc.code, detail))
        except urllib.error.URLError as exc:
            raise OneBotError("无法连接 OneBot API：%s" % (exc.reason,))
        except TimeoutError:
            raise OneBotError("OneBot API 请求超时。")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            raise OneBotError("OneBot API 返回的不是 JSON。")
        if not isinstance(payload, dict):
            raise OneBotError("OneBot API 返回格式错误。")
        retcode = payload.get("retcode")
        status = str(payload.get("status", "")).lower()
        if status == "failed" or (retcode not in (None, 0)):
            message = payload.get("message") or payload.get("wording") or "unknown error"
            raise OneBotError("OneBot 调用失败：%s" % (message,))
        return payload.get("data")

    def get_login_info(self) -> Dict[str, Any]:
        data = self.call("get_login_info")
        return data if isinstance(data, dict) else {}

    def send_group_msg(self, group_id: Any, message: str) -> Any:
        return self.call("send_group_msg", {"group_id": _as_id(group_id), "message": message})

    def send_private_msg(self, user_id: Any, message: str) -> Any:
        return self.call("send_private_msg", {"user_id": _as_id(user_id), "message": message})


def _as_id(value: Any) -> Any:
    text = str(value)
    return int(text) if text.isdigit() else text


def _short_error(value: Any, limit: int = 240) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text[:limit]


class QQBridge:
    """Turn OneBot message events into MoonShadow replies."""

    def __init__(
        self,
        config: QQConfig,
        model: Optional[NeuralLM] = None,
        assistant: Any = None,
    ):
        self.config = config
        self.model = model
        self.assistant = assistant if assistant is not None else create_assistant()
        self.client = OneBotClient(config.api_base, config.access_token)
        self.lock = threading.Lock()
        self._started = False
        self._last_reply_at: Dict[str, float] = {}
        self.self_id = ""
        self.connected = False
        self.events = 0
        self.replies = 0
        self.errors = 0
        self.last_event_at = 0.0
        self.last_event_type = ""
        self.last_error = ""

    # ------------------------------------------------------------------
    # Lifecycle / status
    # ------------------------------------------------------------------

    def start(self) -> "QQBridge":
        if self._started:
            return self
        self._started = True
        if self.config.enabled:
            thread = threading.Thread(target=self._probe, daemon=True)
            thread.start()
        return self

    def _probe(self) -> None:
        try:
            info = self.client.get_login_info()
            self.self_id = str(info.get("user_id", "") or "")
            self.connected = True
            self.last_error = ""
        except Exception as exc:
            self.connected = False
            self.last_error = _short_error(exc)

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "connected": self.connected,
            "api_base": self.config.api_base,
            "webhook_path": "/onebot/event",
            "trigger": self.config.trigger,
            "prefix": self.config.prefix,
            "groups": list(self.config.groups),
            "self_id": self.self_id,
            "events": self.events,
            "replies": self.replies,
            "errors": self.errors,
            "last_event_at": self.last_event_at or None,
            "last_event_type": self.last_event_type,
            "last_error": self.last_error,
            "access_token_set": bool(self.config.access_token),
            "webhook_secret_set": bool(self.config.webhook_secret),
            "napcat_webui": self.config.napcat_webui,
        }

    def webhook_authorized(self, headers: Any) -> bool:
        secret = self.config.webhook_secret
        if not secret:
            return True
        auth = str(headers.get("Authorization", "") or "")
        if hmac.compare_digest(auth, "Bearer " + secret):
            return True
        supplied = str(headers.get("X-OneBot-Secret", "") or "")
        return bool(supplied) and hmac.compare_digest(supplied, secret)

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def handle_event(self, event: Dict[str, Any]) -> int:
        """Process one OneBot event and send any replies. Returns sent count."""
        try:
            replies, target = self._build_replies(event)
        except Exception as exc:  # defensive: webhook must not crash
            self._record_error(exc)
            return 0
        if not replies or target is None:
            return 0
        sent = 0
        for chunk in replies:
            try:
                if target["type"] == "group":
                    self.client.send_group_msg(target["id"], chunk)
                else:
                    self.client.send_private_msg(target["id"], chunk)
                with self.lock:
                    self.replies += 1
                    self.connected = True
                    self.last_error = ""
                sent += 1
            except Exception as exc:
                self._record_error(exc)
                break
        return sent

    def _build_replies(
        self, event: Dict[str, Any]
    ) -> Tuple[List[str], Optional[Dict[str, Any]]]:
        if not self.config.enabled:
            return [], None
        if not isinstance(event, dict) or event.get("post_type") != "message":
            return [], None
        message_type = str(event.get("message_type", ""))
        if message_type not in ("group", "private"):
            return [], None
        self_id = str(event.get("self_id", "") or self.self_id or "")
        user_id = str(event.get("user_id", ""))
        if self_id and user_id == self_id:
            return [], None
        sender = event.get("sender")
        if isinstance(sender, dict) and sender.get("is_bot") is True:
            return [], None

        text, mentioned = self._extract_text(event, self_id)
        group_id = str(event.get("group_id", ""))
        is_group = message_type == "group"
        if is_group:
            if self.config.groups and group_id not in self.config.groups:
                return [], None
            if self.config.trigger == "mention":
                triggered = mentioned
            elif self.config.trigger == "prefix":
                triggered = text.startswith(self.config.prefix)
            elif self.config.trigger == "all":
                triggered = True
            else:
                triggered = mentioned or text.startswith(self.config.prefix)
            if not triggered:
                return [], None
        elif not text:
            return [], None

        self.events += 1
        self.last_event_at = time.time()
        self.last_event_type = "group" if is_group else "private"
        if self_id and not self.self_id:
            self.self_id = self_id

        text = self._strip_prefix(text)
        if not text:
            return [], None
        key = ("group:" + group_id) if is_group else ("private:" + user_id)
        if self._rate_limited(key):
            return [], None

        reply = self._reply_text(text)
        if not reply:
            return [], None
        target = {"type": "group" if is_group else "private",
                  "id": group_id if is_group else user_id}
        return self._split_reply(reply), target

    def _extract_text(self, event: Dict[str, Any], self_id: str) -> Tuple[str, bool]:
        parts: List[str] = []
        mentioned = False
        message = event.get("message")
        if isinstance(message, list):
            for segment in message:
                if not isinstance(segment, dict):
                    continue
                segment_type = str(segment.get("type", ""))
                data = segment.get("data") or {}
                if segment_type == "text":
                    parts.append(str(data.get("text", "")))
                elif segment_type == "at":
                    qq = str(data.get("qq", ""))
                    if qq and qq == self_id:
                        mentioned = True
        elif isinstance(message, str):
            parts.append(message)
        elif event.get("raw_message"):
            parts.append(str(event.get("raw_message", "")))

        text = "".join(parts)
        for match in _AT_CQ_RE.finditer(text):
            if self_id and str(match.group(1)) == self_id:
                mentioned = True
        text = _AT_CQ_RE.sub("", text)
        text = _CQ_RE.sub("", text).strip()
        raw = str(event.get("raw_message", "") or "")
        if raw and not text:
            for match in _AT_CQ_RE.finditer(raw):
                if self_id and str(match.group(1)) == self_id:
                    mentioned = True
            text = _CQ_RE.sub("", raw).strip()
        return text, mentioned

    def _strip_prefix(self, text: str) -> str:
        prefix = self.config.prefix
        if prefix and text.startswith(prefix):
            return text[len(prefix):].strip()
        return text.strip()

    def _rate_limited(self, key: str) -> bool:
        now = time.time()
        with self.lock:
            previous = self._last_reply_at.get(key, 0.0)
            if now - previous < self.config.rate_limit_seconds:
                return True
            self._last_reply_at[key] = now
        return False

    def _reply_text(self, text: str) -> str:
        lowered = text.lower()
        if lowered in ("help", "菜单", "帮助", "你能做什么"):
            return CAPABILITIES
        if lowered in ("status", "状态"):
            params = self.model.param_count if self.model is not None else 0
            return "MoonShadowAI %s\n模型参数：%d\n后端：%s\nQQ 触发：%s" % (
                __version__, params, backend.backend_name(), self.config.trigger)
        if lowered in ("ping", "在吗"):
            return "pong"
        if lowered.startswith("story ") or lowered.startswith("续写 "):
            prompt = text.split(None, 1)[1].strip() if len(text.split(None, 1)) > 1 else ""
            if not prompt:
                return "用法：/story 开头文字"
            return self._story_reply(prompt)
        try:
            return str(self.assistant.respond(text)).strip()
        except Exception as exc:
            self._record_error(exc)
            return ""

    def _story_reply(self, prompt: str) -> str:
        if self.model is None:
            return "续写功能不可用：没有加载模型。"
        try:
            text = generate(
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
        return (prompt + text).strip()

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
            self.last_error = _short_error(exc)
