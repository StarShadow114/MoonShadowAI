# -*- coding: utf-8 -*-
"""Model Provider：可替换的神经网络推理缝（对齐 DeepSeek Harness 的 model plugin）。

端侧本体无权重；神经网络部署在魔搭创空间（Qwen2.5-0.5B GGUF / llama.cpp）。
本模块只用标准库 urllib 实现 OpenAI 兼容 /v1/chat/completions 调用：
  - 配置只从环境变量或插件清单注入，凭据不写进代码/语料
  - 短超时 + 健康检查 + 熔断，云端挂了自动降级到本地无权重路径
  - 系统提示词作为真的 messages[0] 发出去（服务端也会保证注入）
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system_prompt import SystemPrompt


@dataclass
class ModelConfig:
    base_url: str = ""
    token: str = ""
    model: str = "qwen2.5-0.5b-instruct-q4_k_m"
    timeout: float = 6.0
    max_tokens: int = 192
    temperature: float = 0.7
    enabled: bool = True
    source: str = "env"

    @classmethod
    def from_env(cls) -> "ModelConfig":
        return cls(
            base_url=os.environ.get("TIYA_MODEL_BASE_URL", "").rstrip("/"),
            token=os.environ.get("TIYA_MODEL_TOKEN", ""),
            model=os.environ.get("TIYA_MODEL_ID", "qwen2.5-0.5b-instruct-q4_k_m"),
            timeout=float(os.environ.get("TIYA_MODEL_TIMEOUT", "6")),
            max_tokens=int(os.environ.get("TIYA_MODEL_MAX_TOKENS", "192")),
            enabled=os.environ.get("TIYA_MODEL_ENABLED", "1") != "0",
        )

    def to_dict(self) -> dict:
        return {"base_url": self.base_url or "-", "model": self.model,
                "enabled": self.enabled, "timeout": self.timeout,
                "max_tokens": self.max_tokens,
                "authenticated": bool(self.token), "source": self.source}


class ModelProvider:
    """一次进程内共享：健康检查缓存 + 连续失败熔断。"""

    def __init__(self, config: ModelConfig, prompt: "SystemPrompt"):
        self.config = config
        self.prompt = prompt
        self.state = "off"             # off / ready / degraded / circuit_open
        self.last_error = ""
        self.calls = 0
        self.failures = 0
        self._checked_at = 0.0
        self._open_until = 0.0

    def available(self) -> bool:
        c = self.config
        if not c.enabled or not c.base_url:
            self.state = "off"
            return False
        if time.monotonic() < self._open_until:
            self.state = "circuit_open"
            return False
        return True

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json", "User-Agent": "MoonShadowAI-Tiya/3.1"}
        if self.config.token:
            h["Authorization"] = f"Bearer {self.config.token}"
        return h

    def _request(self, path: str, payload: dict | None = None,
                 timeout: float | None = None) -> tuple[int, dict | None, str]:
        url = self.config.base_url + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.config.timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8")), ""
        except urllib.error.HTTPError as e:
            return e.code, None, f"HTTP {e.code}"
        except Exception as e:
            return 0, None, type(e).__name__ + ": " + str(e)[:120]

    def health(self, force: bool = False) -> dict:
        if not self.available():
            return {"ok": False, "state": self.state, "config": self.config.to_dict()}
        if not force and time.monotonic() - self._checked_at < 30:
            return {"ok": self.state == "ready", "state": self.state,
                    "config": self.config.to_dict()}
        self._checked_at = time.monotonic()
        code, body, err = self._request("/health", timeout=3.0)
        ok = code == 200
        self.state = "ready" if ok else "degraded"
        self.last_error = "" if ok else err
        return {"ok": ok, "state": self.state, "upstream": body,
                "config": self.config.to_dict(), "error": err}

    def chat(self, query: str, history: list[tuple[str, str]] | None = None,
             grounding: str = "") -> tuple[str | None, dict]:
        """返回 (生成文本 或 None, 诊断 dict)。grounding 为端侧检索到的证据片段。"""
        if not self.available():
            return None, {"ok": False, "reason": f"provider {self.state}"}
        msgs: list[dict] = [{"role": "system", "content": self.prompt.render()}]
        # 证据片段作为 system 的补充上下文注入，让小模型少编事实
        if grounding:
            msgs.append({"role": "system", "content":
                         "Use only these sourced passages as facts; if they do not cover "
                         "the question, say you cannot answer reliably:\n" + grounding[:1600]})
        for role, text in (history or [])[-6:]:
            msgs.append({"role": "user" if role == "user" else "assistant",
                         "content": text[:300]})
        msgs.append({"role": "user", "content": query})
        payload = {"model": self.config.model, "messages": msgs,
                   "max_tokens": self.config.max_tokens,
                   "temperature": self.config.temperature, "stream": False}
        t0 = time.perf_counter()
        code, body, err = self._request("/chat/completions", payload)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        self.calls += 1
        if code != 200 or not body:
            self.failures += 1
            self.last_error = err
            if self.failures >= 3:
                self._open_until = time.monotonic() + 30
                self.state = "circuit_open"
            else:
                self.state = "degraded"
            return None, {"ok": False, "reason": err or f"HTTP {code}", "latency_ms": ms}
        self.failures = 0
        self.state = "ready"
        try:
            text = body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            return None, {"ok": False, "reason": "bad response shape", "latency_ms": ms}
        return text, {"ok": True, "latency_ms": ms,
                      "usage": body.get("usage", {}), "model": self.config.model,
                      "tiya": body.get("tiya", {})}

    def stats(self) -> dict:
        return {"state": self.state, "calls": self.calls, "failures": self.failures,
                "last_error": self.last_error, **self.config.to_dict()}
