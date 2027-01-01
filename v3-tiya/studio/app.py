# -*- coding: utf-8 -*-
"""魔搭创空间 API 服务器：Qwen2.5-0.5B-Instruct GGUF（CPU，llama.cpp）。

不使用 PyTorch：推理由 llama.cpp 的 llama-server 承担，本文件只做
OpenAI 兼容代理 + 系统提示词注入 + 鉴权 + 健康检查。

端口固定 7860（魔搭创空间 Docker 类型要求）。
环境变量（创空间 Secret 注入）：
  TIYA_API_TOKEN      Bearer 令牌，必填
  MODEL_URL           GGUF 备用直链（魔搭 SDK 下载失败时才用）
  MODEL_PATH          本地缓存路径，默认 /app/models/qwen2.5-0.5b-q4_k_m.gguf
  LLAMA_SERVER        llama-server 可执行文件路径
  LLAMA_PORT          llama-server 内部端口，默认 8081
  MAX_TOKENS          单次生成上限，默认 256
  CTX_SIZE            上下文窗口，默认 2048
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN = os.environ.get("TIYA_API_TOKEN", "")
MODEL_URL = os.environ.get("MODEL_URL", "")
MODEL_REPO = os.environ.get("MODEL_REPO", "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
MODEL_FILE = os.environ.get("MODEL_FILE", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"))
LLAMA_SERVER = os.environ.get("LLAMA_SERVER", "/app/bin/llama-server")
LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "8081"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
CTX_SIZE = int(os.environ.get("CTX_SIZE", "2048"))
MODEL_ID = os.environ.get("MODEL_ID", "qwen2.5-0.5b-instruct-q4_k_m")

# 系统提示词：这次是**真的模型 prompt**，与端侧 moon/system_prompt.py 的契约同源
SYSTEM_PROMPT = os.environ.get("TIYA_SYSTEM_PROMPT", (
    "You are MoonShadowAI V3 Tiya, a small local AI assistant. "
    "Answer briefly and honestly in the language of the question. "
    "Do not invent facts: if you are unsure, say you cannot answer reliably. "
    "Prefer short paragraphs over lists."
))

_server_proc: subprocess.Popen | None = None


def log(msg: str) -> None:
    print(f"[tiya-studio] {msg}", flush=True)


def _url_download(url: str) -> None:
    log(f"备用直链下载 GGUF: {url}")
    tmp = MODEL_PATH.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "MoonShadowAI-Tiya/3.1"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done % (50 * 1024 * 1024) < 1024 * 1024:
                log(f"  {done / 1e6:.0f}/{total / 1e6:.0f} MB")
    tmp.replace(MODEL_PATH)


def download_model() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000_000:
        log(f"模型已缓存: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.0f} MB)")
        return
    # 首选魔搭 SDK：创空间与模型库同内网，避开 HF 直链在国内不可达的问题
    try:
        from modelscope import snapshot_download
        log(f"从魔搭模型库下载 {MODEL_REPO}/{MODEL_FILE}")
        d = snapshot_download(MODEL_REPO, allow_patterns=[MODEL_FILE],
                              local_dir=str(MODEL_PATH.parent))
        src = Path(d) / MODEL_FILE
        if src.exists() and src.stat().st_size > 100_000_000:
            if src != MODEL_PATH:
                src.replace(MODEL_PATH)
            log(f"模型就绪: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.0f} MB)")
            return
        log("SDK 下载结果异常，尝试备用直链")
    except Exception as e:
        log(f"SDK 下载失败: {type(e).__name__}: {str(e)[:160]}")
    if not MODEL_URL:
        raise RuntimeError("模型下载失败且未配置 MODEL_URL 备用直链")
    _url_download(MODEL_URL)
    log(f"模型就绪: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.0f} MB)")


def start_llama() -> None:
    global _server_proc
    if not Path(LLAMA_SERVER).exists():
        log(f"llama-server 不存在: {LLAMA_SERVER}（Docker 镜像应已内置）")
        sys.exit(1)
    cmd = [LLAMA_SERVER, "-m", str(MODEL_PATH), "--host", "127.0.0.1",
           "--port", str(LLAMA_PORT), "-c", str(CTX_SIZE), "-t", "2",
           "--n-gpu-layers", "0"]
    log("启动 llama-server: " + " ".join(cmd))
    _server_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2):
                log("llama-server 就绪")
                return
        except Exception:
            if _server_proc.poll() is not None:
                log("llama-server 提前退出")
                sys.exit(1)
            time.sleep(1)
    log("llama-server 启动超时")
    sys.exit(1)


def upstream(path: str, payload: dict | None = None, method: str = "GET",
             token: str = "") -> tuple[int, dict | bytes]:
    url = f"http://127.0.0.1:{LLAMA_PORT}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return 502, json.dumps({"error": {"message": str(e), "type": "upstream_error"}}).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, obj: dict | bytes, extra: dict | None = None):
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _auth(self) -> bool:
        if not TOKEN:
            return True                     # 未配 Secret 时仅本机调试用
        return self.headers.get("Authorization", "") == f"Bearer {TOKEN}"

    def do_OPTIONS(self):
        self._send(204, b"")

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            code, body = upstream("/health")
            return self._send(200, {"ok": code == 200, "model": MODEL_ID,
                                    "engine": "llama.cpp (GGUF, no PyTorch)",
                                    "upstream": code})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "MoonShadowAI"}]})
        if self.path == "/":
            return self._send(200, {"service": "MoonShadowAI V3 Tiya API (ModelScope Studio)",
                                    "endpoints": ["/v1/chat/completions", "/v1/models", "/health"]})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self._auth():
            return self._send(401, {"error": {"message": "invalid token"}})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": {"message": "not found"}})
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, {"error": {"message": "bad json"}})
        msgs = list(req.get("messages") or [])
        # 服务端保证系统提示词：客户端可给但会被替换为契约版本
        msgs = [m for m in msgs if m.get("role") != "system"]
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        payload = {"model": MODEL_ID, "messages": msgs,
                   "max_tokens": min(int(req.get("max_tokens", MAX_TOKENS)), MAX_TOKENS),
                   "temperature": float(req.get("temperature", 0.7)),
                   "stream": bool(req.get("stream", False))}
        if payload["stream"]:
            return self._send(400, {"error": {"message": "stream not supported by this studio"}})
        code, body = upstream("/v1/chat/completions", payload, "POST")
        if code != 200:
            return self._send(code, body)
        try:
            d = json.loads(body)
            d["tiya"] = {"grounded_by": "FatFishHarness (client-side)",
                         "system_prompt": True, "engine": "llama.cpp"}
            return self._send(200, d)
        except json.JSONDecodeError:
            return self._send(502, {"error": {"message": "bad upstream response"}})


def main() -> None:
    if not TOKEN:
        log("警告：未设置 TIYA_API_TOKEN，接口将不鉴权（仅限本机调试）")
    download_model()
    start_llama()
    srv = ThreadingHTTPServer(("0.0.0.0", 7860), Handler)
    log("API 服务器就绪 :7860  (OpenAI 兼容)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if _server_proc:
            _server_proc.terminate()
        srv.server_close()


if __name__ == "__main__":
    main()
