"""Opt-in corpus ingestion API for v2.

AstrBot / other chat adapters can POST messages here.  The server is deliberately
small, dependency-free and privacy-first by default:

* binds to 127.0.0.1 unless explicitly configured otherwise;
* requires a bearer token;
* requires ``consent: true`` in every payload;
* drops private data patterns (URLs, e-mail, phone/QQ-like long numbers);
* stores only sanitized text plus hashed sender/group identifiers;
* never stores raw platform IDs or usernames.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import unicodedata
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_DATA_DIR = Path("data") / "collected"
DEFAULT_FILE = DEFAULT_DATA_DIR / "messages.jsonl"
MAX_BODY = 64 * 1024
MIN_CHARS = 8
MAX_CHARS = 500

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CQ_RE = re.compile(r"\[CQ:[^\]]+\]")
_LONG_DIGITS_RE = re.compile(r"\b\d{6,}\b")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_AT_RE = re.compile(r"@\S+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = _CQ_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    value = _EMAIL_RE.sub(" ", value)
    value = _PHONE_RE.sub(" ", value)
    value = _LONG_DIGITS_RE.sub(" ", value)
    value = _AT_RE.sub(" ", value)
    value = _CONTROL_RE.sub(" ", value)
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    value = re.sub(r"\s+", " ", value).strip()
    if value.startswith("/"):
        return ""
    return value


def has_meaningful_content(text: str) -> bool:
    if len(text) < MIN_CHARS or len(text) > MAX_CHARS:
        return False
    # Require at least a few letters/CJK characters, not just punctuation.
    meaningful = sum(1 for char in text if char.isalnum() or "\u4e00" <= char <= "\u9fff")
    return meaningful >= 4


class CorpusStore:
    def __init__(
        self,
        path: Path = DEFAULT_FILE,
        salt: Optional[str] = None,
        min_chars: int = MIN_CHARS,
        max_chars: int = MAX_CHARS,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.salt = salt or os.environ.get("MOONSHADOW_INGEST_SALT") or "moonshadow-local"
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._lock = threading.Lock()
        self._hashes = set()
        self._load_hashes()

    def _load_hashes(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                digest = item.get("text_hash")
                if isinstance(digest, str):
                    self._hashes.add(digest)

    def _digest(self, text: str) -> str:
        return hashlib.sha256((self.salt + "\x00" + text).encode("utf-8")).hexdigest()[:24]

    def _identity_hash(self, value: str) -> str:
        value = str(value or "")
        if not value:
            return ""
        return hmac.new(
            self.salt.encode("utf-8"), value.encode("utf-8"), hashlib.sha256
        ).hexdigest()[:16]

    def add(
        self,
        text: str,
        source: str = "unknown",
        group_id: str = "",
        sender_id: str = "",
        consent: bool = False,
    ) -> Tuple[bool, str]:
        if consent is not True:
            return False, "consent_required"
        cleaned = sanitize_text(text)
        if len(cleaned) < self.min_chars:
            return False, "too_short"
        if len(cleaned) > self.max_chars:
            return False, "too_long"
        if not has_meaningful_content(cleaned):
            return False, "not_meaningful"
        digest = self._digest(cleaned)
        with self._lock:
            if digest in self._hashes:
                return False, "duplicate"
            record = {
                "text": cleaned,
                "text_hash": digest,
                "source": str(source or "unknown")[:32],
                "group": self._identity_hash(group_id),
                "sender": self._identity_hash(sender_id),
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "consent": True,
                "version": 1,
            }
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._hashes.add(digest)
        return True, "stored"

    def stats(self) -> Dict[str, object]:
        count = 0
        chars = 0
        last_ts = None
        sources: Dict[str, int] = {}
        with self._lock:
            if self.path.is_file():
                with self.path.open("r", encoding="utf-8") as file:
                    for line in file:
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        count += 1
                        chars += len(str(item.get("text", "")))
                        last_ts = item.get("ts", last_ts)
                        source = str(item.get("source", "unknown"))
                        sources[source] = sources.get(source, 0) + 1
        return {
            "messages": count,
            "chars": chars,
            "last_ts": last_ts,
            "sources": sources,
            "path": str(self.path),
        }


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Dict[str, object]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(store: CorpusStore, token: str, allow_remote_log: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MoonShadowIngest/1.0"

        def _authorized(self) -> bool:
            if not token:
                return True
            auth = self.headers.get("Authorization", "")
            expected = "Bearer " + token
            return hmac.compare_digest(auth, expected)

        def _read_json(self) -> Optional[dict]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length <= 0 or length > MAX_BODY:
                return None
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            return data if isinstance(data, dict) else None

        def do_GET(self):
            if self.path == "/health":
                _send_json(self, 200, {"ok": True, "service": "moonshadow-ingest"})
                return
            if not self._authorized():
                _send_json(self, 401, {"ok": False, "error": "unauthorized"})
                return
            if self.path == "/v1/stats":
                _send_json(self, 200, {"ok": True, "stats": store.stats()})
                return
            _send_json(self, 404, {"ok": False, "error": "not_found"})

        def do_POST(self):
            if self.path != "/v1/ingest":
                _send_json(self, 404, {"ok": False, "error": "not_found"})
                return
            if not self._authorized():
                _send_json(self, 401, {"ok": False, "error": "unauthorized"})
                return
            payload = self._read_json()
            if payload is None:
                _send_json(self, 400, {"ok": False, "error": "bad_json"})
                return
            stored, reason = store.add(
                text=str(payload.get("text", "")),
                source=str(payload.get("source", "unknown")),
                group_id=str(payload.get("group_id", "")),
                sender_id=str(payload.get("sender_id", "")),
                consent=payload.get("consent") is True,
            )
            status = 200 if stored else 422
            _send_json(self, status, {"ok": stored, "result": reason})

        def log_message(self, fmt, *args):
            # Avoid logging message contents or raw URLs.
            if allow_remote_log:
                print("%s - %s" % (self.address_string(), fmt % args))

    return Handler


class IngestServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        token: str = "",
        data_file: Path = DEFAULT_FILE,
        salt: Optional[str] = None,
    ):
        self.store = CorpusStore(Path(data_file), salt=salt)
        self.host = host
        self.port = int(port)
        self.token = token
        self.httpd: Optional[ThreadingHTTPServer] = None
        self.thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return "http://%s:%d" % (self.host, self.port)

    def start(self, background: bool = True) -> "IngestServer":
        handler = make_handler(self.store, self.token)
        self.httpd = ThreadingHTTPServer((self.host, self.port), handler)
        if background:
            self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
            self.thread.start()
        return self

    def serve_forever(self) -> None:
        if self.httpd is None:
            self.start(background=False)
        assert self.httpd is not None
        print("MoonShadow corpus ingest listening on %s" % self.url)
        print("Endpoint: %s/v1/ingest" % self.url)
        print("Token: %s" % (self.token or "(disabled)"))
        self.httpd.serve_forever()

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None


def new_token() -> str:
    return secrets.token_urlsafe(24)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MoonShadow opt-in corpus ingest API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default=os.environ.get("MOONSHADOW_INGEST_TOKEN", ""))
    parser.add_argument("--data-file", default=str(DEFAULT_FILE))
    parser.add_argument("--salt", default=os.environ.get("MOONSHADOW_INGEST_SALT", ""))
    args = parser.parse_args(argv)
    token = args.token or new_token()
    server = IngestServer(
        host=args.host,
        port=args.port,
        token=token,
        data_file=Path(args.data_file),
        salt=args.salt or None,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
