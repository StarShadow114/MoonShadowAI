"""Self-hosted API platform: accounts, email verification, API keys and billing.

The platform is deliberately dependency-free and uses the standard library:

* SQLite for accounts, sessions, keys, usage and ledger;
* PBKDF2-HMAC-SHA256 password hashes and hashed session/API-key tokens;
* optional SMTP delivery for email verification codes;
* an OpenAI-compatible ``/v1/chat/completions`` gateway lives in ``web.py``.

Billing is only for the HTTP API.  The local web console and QQ bot remain free.
One billed unit is one token and costs ``0.00000001`` CNY; at that unit price
1M tokens cost ``0.01`` CNY.  A new account receives ``10`` CNY (1,000,000,000
tokens).  If you want ``0.1`` CNY per million, set the per-token price to
``0.0000001`` instead (see PRICE_YUAN_PER_TOKEN).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
import sys
import threading
import time
from decimal import Decimal
from email.message import EmailMessage
from typing import Any, Dict, List, Optional, Sequence, Tuple

PRICE_YUAN_PER_TOKEN = Decimal("0.00000001")
INITIAL_GRANT_YUAN = Decimal("10")
INITIAL_GRANT_TOKENS = int(INITIAL_GRANT_YUAN / PRICE_YUAN_PER_TOKEN)  # 1,000,000,000
SESSION_TTL_SECONDS = 7 * 24 * 3600
CODE_TTL_SECONDS = 10 * 60
CODE_RESEND_SECONDS = 60
CODE_MAX_ATTEMPTS = 5
PBKDF2_ITERATIONS = 200_000
MAX_BODY_TOKENS = 8_000

_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,24}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff]{3,24}$")
_CJK_RE = re.compile(r"[\u3400-\u9fff]")


class ApiError(Exception):
    """An error that should be returned to an HTTP caller."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class EmailDeliveryError(Exception):
    pass


def estimate_tokens(text: str) -> int:
    """Small deterministic token estimate for billing.

    Chinese characters and punctuation count as one token each; runs of ASCII
    letters/digits count roughly one token per four characters.  This keeps the
    price predictable without shipping a large tokenizer.
    """
    if not text:
        return 0
    count = 0
    for match in re.finditer(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text):
        part = match.group(0)
        if part[0].isascii() and part.isalnum():
            count += max(1, (len(part) + 3) // 4)
        else:
            count += 1
    return count


def estimate_messages_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    total = 2
    for item in messages:
        total += 4
        content = item.get("content", "") if isinstance(item, dict) else ""
        if isinstance(content, list):
            content = " ".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
        total += estimate_tokens(str(content or ""))
    return total


def format_cny(tokens: int) -> str:
    value = Decimal(int(tokens)) * PRICE_YUAN_PER_TOKEN
    return format(value.quantize(Decimal("0.00000001")), "f")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return "pbkdf2_sha256$%d$%s$%s" % (PBKDF2_ITERATIONS, salt.hex(), digest.hex())


def _password_verify(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def _validate_email(email: str) -> str:
    value = str(email or "").strip().lower()
    if len(value) > 254 or not _EMAIL_RE.match(value):
        raise ApiError(400, "invalid_email", "请输入有效的邮箱地址。")
    return value


def _validate_username(username: str) -> str:
    value = str(username or "").strip()
    if not _USERNAME_RE.match(value):
        raise ApiError(400, "invalid_username", "用户名需为 3-24 位，只能包含字母、数字、下划线、短横线或中文。")
    return value


def _validate_password(password: str) -> str:
    value = str(password or "")
    if len(value) < 8 or len(value) > 200:
        raise ApiError(400, "invalid_password", "密码长度需为 8-200 位。")
    return value


class EmailSender:
    """Interface used by the platform; easy to replace in tests."""

    kind = "smtp"

    def send_code(self, email: str, username: str, code: str) -> None:
        raise NotImplementedError


class DevEmailSender(EmailSender):
    """Explicit development mode: prints the code to stderr instead of email."""

    kind = "dev"

    def __init__(self, stream: Any = None):
        self.stream = stream or sys.stderr

    def send_code(self, email: str, username: str, code: str) -> None:
        print(
            "[MoonShadow API] 开发模式验证码 %s -> %s（用户名 %s）" % (code, email, username),
            file=self.stream,
            flush=True,
        )


class SmtpEmailSender(EmailSender):
    kind = "smtp"

    def __init__(
        self,
        host: str,
        port: int = 587,
        username: str = "",
        password: str = "",
        from_addr: str = "",
        use_ssl: bool = False,
        starttls: bool = True,
        timeout: float = 15.0,
    ):
        self.host = host
        self.port = int(port)
        self.username = username
        self.password = password
        self.from_addr = from_addr or username
        self.use_ssl = bool(use_ssl)
        self.starttls = bool(starttls)
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> Optional[EmailSender]:
        host = os.environ.get("MOONSHADOW_SMTP_HOST", "").strip()
        if not host:
            if os.environ.get("MOONSHADOW_SMTP_DEV_LOG", "").strip().lower() in ("1", "true", "yes", "on"):
                return DevEmailSender()
            return None
        port = int(os.environ.get("MOONSHADOW_SMTP_PORT", "587") or "587")
        use_ssl = os.environ.get("MOONSHADOW_SMTP_SSL", "").strip().lower() in ("1", "true", "yes", "on")
        starttls = os.environ.get("MOONSHADOW_SMTP_STARTTLS", "1").strip().lower() not in ("0", "false", "no", "off")
        return cls(
            host=host,
            port=port,
            username=os.environ.get("MOONSHADOW_SMTP_USER", "").strip(),
            password=os.environ.get("MOONSHADOW_SMTP_PASSWORD", ""),
            from_addr=os.environ.get("MOONSHADOW_SMTP_FROM", "").strip(),
            use_ssl=use_ssl,
            starttls=starttls,
        )

    def send_code(self, email: str, username: str, code: str) -> None:
        if not self.from_addr:
            raise EmailDeliveryError("SMTP 发件人未配置（MOONSHADOW_SMTP_FROM）。")
        message = EmailMessage()
        message["Subject"] = "MoonShadow API 注册验证码"
        message["From"] = self.from_addr
        message["To"] = email
        message.set_content(
            "你好 %s，\n\n"
            "你的 MoonShadow API 注册验证码是：%s\n"
            "验证码 10 分钟内有效，请勿转发给他人。\n\n"
            "如果不是你本人操作，请忽略这封邮件。\n" % (username, code)
        )
        try:
            if self.use_ssl:
                with smtplib.SMTP_SSL(self.host, self.port, timeout=self.timeout, context=ssl.create_default_context()) as client:
                    if self.username:
                        client.login(self.username, self.password)
                    client.send_message(message)
            else:
                with smtplib.SMTP(self.host, self.port, timeout=self.timeout) as client:
                    client.ehlo()
                    if self.starttls:
                        client.starttls(context=ssl.create_default_context())
                        client.ehlo()
                    if self.username:
                        client.login(self.username, self.password)
                    client.send_message(message)
        except Exception as exc:
            raise EmailDeliveryError("邮件发送失败：%s" % exc) from exc


def default_db_path() -> str:
    return os.environ.get("MOONSHADOW_API_DB", os.path.join("data", "api.sqlite3"))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    balance_tokens INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS pending_registrations (
    email TEXT PRIMARY KEY COLLATE NOCASE,
    username TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    code_hash TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    last_sent_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL,
    last_used_at INTEGER,
    revoked_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_api_keys_user ON api_keys(user_id);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key_id INTEGER,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_tokens INTEGER NOT NULL,
    request_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_user ON usage(user_id, created_at);
CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    delta_tokens INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_user ON ledger(user_id, created_at);
"""


class ApiPlatform:
    """Accounts, API keys and prepaid token billing backed by SQLite."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        email_sender: Optional[EmailSender] = None,
        now: Any = None,
    ):
        self.db_path = os.path.abspath(os.path.expanduser(db_path or default_db_path()))
        self.email_sender = email_sender
        self._now = now or time.time
        self._lock = threading.RLock()
        directory = os.path.dirname(self.db_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # Storage helpers
    # ------------------------------------------------------------------

    def now(self) -> int:
        return int(self._now())

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as connection:
                connection.executescript(_SCHEMA)
                connection.execute("PRAGMA journal_mode = WAL")

    def _user_public(self, row: sqlite3.Row) -> Dict[str, Any]:
        balance = int(row["balance_tokens"])
        return {
            "id": int(row["id"]),
            "email": row["email"],
            "username": row["username"],
            "balance_tokens": balance,
            "balance_yuan": format_cny(balance),
            "created_at": int(row["created_at"]),
        }

    # ------------------------------------------------------------------
    # Registration / login
    # ------------------------------------------------------------------

    def _assert_email_available(self, connection: sqlite3.Connection, email: str) -> None:
        row = connection.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if row:
            raise ApiError(409, "email_taken", "这个邮箱已经注册。")

    def _assert_username_available(self, connection: sqlite3.Connection, username: str) -> None:
        row = connection.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if row:
            raise ApiError(409, "username_taken", "这个用户名已经被占用。")

    def _send_code(self, email: str, username: str, code: str) -> None:
        if self.email_sender is None:
            raise ApiError(
                503,
                "email_not_configured",
                "邮件服务未配置。请设置 MOONSHADOW_SMTP_HOST 等环境变量，或开启 MOONSHADOW_SMTP_DEV_LOG=1 进行本地测试。",
            )
        try:
            self.email_sender.send_code(email, username, code)
        except EmailDeliveryError as exc:
            raise ApiError(503, "email_delivery_failed", str(exc)) from exc

    def request_registration(self, email: str, username: str, password: str) -> Dict[str, Any]:
        email = _validate_email(email)
        username = _validate_username(username)
        password = _validate_password(password)
        now = self.now()
        code = "%06d" % secrets.randbelow(1_000_000)
        code_hash = _token_hash(code)
        password_hash = _password_hash(password)
        with self._lock:
            with self._connect() as connection:
                self._assert_email_available(connection, email)
                self._assert_username_available(connection, username)
                existing = connection.execute(
                    "SELECT last_sent_at FROM pending_registrations WHERE email = ?", (email,)
                ).fetchone()
                if existing and now - int(existing["last_sent_at"]) < CODE_RESEND_SECONDS:
                    raise ApiError(429, "code_too_soon", "验证码发送太频繁，请稍后再试。")
                connection.execute(
                    """
                    INSERT INTO pending_registrations
                        (email, username, password_hash, code_hash, expires_at, attempts, created_at, last_sent_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    ON CONFLICT(email) DO UPDATE SET
                        username = excluded.username,
                        password_hash = excluded.password_hash,
                        code_hash = excluded.code_hash,
                        expires_at = excluded.expires_at,
                        attempts = 0,
                        created_at = excluded.created_at,
                        last_sent_at = excluded.last_sent_at
                    """,
                    (email, username, password_hash, code_hash, now + CODE_TTL_SECONDS, now, now),
                )
                connection.commit()
        try:
            self._send_code(email, username, code)
        except ApiError:
            with self._lock:
                with self._connect() as connection:
                    connection.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
                    connection.commit()
            raise
        result: Dict[str, Any] = {
            "email": email,
            "expires_in": CODE_TTL_SECONDS,
            "delivery": getattr(self.email_sender, "kind", "smtp"),
        }
        if isinstance(self.email_sender, DevEmailSender):
            # Explicit opt-in dev mode only: never expose codes for real SMTP.
            result["dev_code"] = code
        return result

    def resend_code(self, email: str) -> Dict[str, Any]:
        email = _validate_email(email)
        now = self.now()
        with self._lock:
            with self._connect() as connection:
                pending = connection.execute(
                    "SELECT username, last_sent_at FROM pending_registrations WHERE email = ?", (email,)
                ).fetchone()
                if not pending:
                    raise ApiError(404, "not_pending", "没有待验证的注册，请重新填写注册信息。")
                if now - int(pending["last_sent_at"]) < CODE_RESEND_SECONDS:
                    raise ApiError(429, "code_too_soon", "验证码发送太频繁，请稍后再试。")
                code = "%06d" % secrets.randbelow(1_000_000)
                connection.execute(
                    "UPDATE pending_registrations SET code_hash = ?, expires_at = ?, attempts = 0, last_sent_at = ? WHERE email = ?",
                    (_token_hash(code), now + CODE_TTL_SECONDS, now, email),
                )
                connection.commit()
        self._send_code(email, pending["username"], code)
        result = {"email": email, "expires_in": CODE_TTL_SECONDS, "delivery": getattr(self.email_sender, "kind", "smtp")}
        if isinstance(self.email_sender, DevEmailSender):
            result["dev_code"] = code
        return result

    def verify_registration(self, email: str, code: str) -> Tuple[Dict[str, Any], str]:
        email = _validate_email(email)
        code = str(code or "").strip()
        if not re.match(r"^\d{6}$", code):
            raise ApiError(400, "invalid_code", "请输入 6 位验证码。")
        now = self.now()
        with self._lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                pending = connection.execute(
                    "SELECT * FROM pending_registrations WHERE email = ?", (email,)
                ).fetchone()
                if not pending:
                    raise ApiError(400, "invalid_code", "验证码无效或已过期。")
                if int(pending["expires_at"]) < now:
                    connection.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
                    connection.commit()
                    raise ApiError(400, "code_expired", "验证码已过期，请重新注册。")
                if int(pending["attempts"]) >= CODE_MAX_ATTEMPTS:
                    connection.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
                    connection.commit()
                    raise ApiError(429, "too_many_attempts", "尝试次数过多，请重新注册。")
                if not hmac.compare_digest(str(pending["code_hash"]), _token_hash(code)):
                    connection.execute(
                        "UPDATE pending_registrations SET attempts = attempts + 1 WHERE email = ?", (email,)
                    )
                    connection.commit()
                    raise ApiError(400, "invalid_code", "验证码不正确。")
                self._assert_email_available(connection, email)
                self._assert_username_available(connection, pending["username"])
                cursor = connection.execute(
                    "INSERT INTO users (email, username, password_hash, balance_tokens, created_at) VALUES (?, ?, ?, ?, ?)",
                    (email, pending["username"], pending["password_hash"], INITIAL_GRANT_TOKENS, now),
                )
                user_id = int(cursor.lastrowid)
                connection.execute(
                    "INSERT INTO ledger (user_id, delta_tokens, reason, created_at) VALUES (?, ?, '新用户注册赠送 10 元测试额度', ?)",
                    (user_id, INITIAL_GRANT_TOKENS, now),
                )
                connection.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
                session_token = self._create_session(connection, user_id, now)
                connection.commit()
                row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
                return self._user_public(row), session_token
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise
            finally:
                connection.close()

    def login(self, identifier: str, password: str) -> Tuple[Dict[str, Any], str]:
        value = str(identifier or "").strip()
        password = str(password or "")
        if not value or not password:
            raise ApiError(400, "invalid_credentials", "请输入邮箱/用户名和密码。")
        with self._lock:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM users WHERE email = ? OR username = ?", (value, value)
                ).fetchone()
                if not row or not _password_verify(password, row["password_hash"]):
                    raise ApiError(401, "invalid_credentials", "邮箱/用户名或密码不正确。")
                token = self._create_session(connection, int(row["id"]), self.now())
                connection.commit()
                return self._user_public(row), token

    def _create_session(self, connection: sqlite3.Connection, user_id: int, now: int) -> str:
        token = secrets.token_urlsafe(32)
        connection.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_token_hash(token), user_id, now, now + SESSION_TTL_SECONDS),
        )
        return token

    def user_for_session(self, token: str) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        now = self.now()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (_token_hash(token), now),
            ).fetchone()
            return self._user_public(row) if row else None

    def delete_session(self, token: str) -> None:
        if not token:
            return
        with self._lock:
            with self._connect() as connection:
                connection.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
                connection.commit()

    def _session_user_id(self, token: str) -> Optional[int]:
        user = self.user_for_session(token)
        return int(user["id"]) if user else None

    # ------------------------------------------------------------------
    # API keys
    # ------------------------------------------------------------------

    def _key_public(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "prefix": row["prefix"],
            "created_at": int(row["created_at"]),
            "last_used_at": int(row["last_used_at"]) if row["last_used_at"] else None,
            "revoked_at": int(row["revoked_at"]) if row["revoked_at"] else None,
        }

    def list_keys(self, user_id: int) -> List[Dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM api_keys WHERE user_id = ? AND revoked_at IS NULL ORDER BY id DESC",
                (int(user_id),),
            ).fetchall()
            return [self._key_public(row) for row in rows]

    def create_key(self, user_id: int, name: str = "") -> Dict[str, Any]:
        label = str(name or "默认密钥").strip()[:40] or "默认密钥"
        raw = "msk_" + secrets.token_urlsafe(32)
        with self._lock:
            with self._connect() as connection:
                cursor = connection.execute(
                    "INSERT INTO api_keys (user_id, name, prefix, key_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (int(user_id), label, raw[:12], _token_hash(raw), self.now()),
                )
                connection.commit()
                row = connection.execute("SELECT * FROM api_keys WHERE id = ?", (cursor.lastrowid,)).fetchone()
                public = self._key_public(row)
        public["key"] = raw
        return public

    def revoke_key(self, user_id: int, key_id: int) -> bool:
        with self._lock:
            with self._connect() as connection:
                cursor = connection.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND user_id = ? AND revoked_at IS NULL",
                    (self.now(), int(key_id), int(user_id)),
                )
                connection.commit()
                return cursor.rowcount > 0

    def user_for_api_key(self, raw_key: str) -> Optional[Dict[str, Any]]:
        value = str(raw_key or "").strip()
        if not value.startswith("msk_"):
            return None
        now = self.now()
        with self._lock:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT u.*, k.id AS key_id, k.name AS key_name, k.prefix AS key_prefix
                    FROM api_keys k JOIN users u ON u.id = k.user_id
                    WHERE k.key_hash = ? AND k.revoked_at IS NULL
                    """,
                    (_token_hash(value),),
                ).fetchone()
                if not row:
                    return None
                connection.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (now, int(row["key_id"])))
                connection.commit()
                result = self._user_public(row)
                result["key_id"] = int(row["key_id"])
                result["key_name"] = row["key_name"]
                result["key_prefix"] = row["key_prefix"]
                return result

    # ------------------------------------------------------------------
    # Billing / usage
    # ------------------------------------------------------------------

    def _balance_tokens(self, connection: sqlite3.Connection, user_id: int) -> int:
        row = connection.execute("SELECT balance_tokens FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if not row:
            raise ApiError(401, "user_not_found", "账户不存在。")
        return int(row["balance_tokens"])

    def has_balance(self, user_id: int, minimum_tokens: int = 1) -> bool:
        with self._connect() as connection:
            return self._balance_tokens(connection, user_id) >= max(0, int(minimum_tokens))

    def charge(
        self,
        user_id: int,
        key_id: Optional[int],
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        request_id: str,
        status: str = "ok",
    ) -> Dict[str, Any]:
        prompt_tokens = max(0, int(prompt_tokens))
        completion_tokens = max(0, int(completion_tokens))
        total = prompt_tokens + completion_tokens
        cost = total  # 1 token == 1 billing unit
        now = self.now()
        with self._lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                balance = self._balance_tokens(connection, user_id)
                if cost > balance:
                    raise ApiError(402, "insufficient_balance", "余额不足，请充值后再试。")
                connection.execute(
                    "UPDATE users SET balance_tokens = balance_tokens - ? WHERE id = ?", (cost, int(user_id))
                )
                connection.execute(
                    """
                    INSERT INTO usage
                        (user_id, key_id, model, prompt_tokens, completion_tokens, total_tokens, cost_tokens, request_id, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (int(user_id), key_id, str(model or "moonshadow-v2"), prompt_tokens, completion_tokens, total, cost, str(request_id), status, now),
                )
                connection.execute(
                    "INSERT INTO ledger (user_id, delta_tokens, reason, created_at) VALUES (?, ?, ?, ?)",
                    (int(user_id), -cost, "API 调用 %s" % (request_id or ""), now),
                )
                connection.commit()
                return {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total,
                    "cost_tokens": cost,
                    "cost_yuan": format_cny(cost),
                    "balance_tokens": balance - cost,
                    "balance_yuan": format_cny(balance - cost),
                }
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise
            finally:
                connection.close()

    def overview(self, user_id: int) -> Dict[str, Any]:
        now = self.now()
        with self._connect() as connection:
            user = connection.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if not user:
                raise ApiError(401, "user_not_found", "账户不存在。")
            spent = connection.execute(
                "SELECT COALESCE(SUM(cost_tokens), 0) AS total, COUNT(*) AS calls FROM usage WHERE user_id = ? AND status = 'ok'",
                (int(user_id),),
            ).fetchone()
            keys = connection.execute(
                "SELECT COUNT(*) AS count FROM api_keys WHERE user_id = ? AND revoked_at IS NULL", (int(user_id),)
            ).fetchone()
            month_start = now - (now % (30 * 24 * 3600))
            month = connection.execute(
                "SELECT COALESCE(SUM(cost_tokens), 0) AS total, COUNT(*) AS calls FROM usage WHERE user_id = ? AND created_at >= ? AND status = 'ok'",
                (int(user_id), month_start),
            ).fetchone()
            public = self._user_public(user)
        return {
            "user": public,
            "pricing": {
                "price_yuan_per_token": str(PRICE_YUAN_PER_TOKEN),
                "price_yuan_per_million": format(PRICE_YUAN_PER_TOKEN * 1_000_000, "f"),
                "initial_grant_yuan": str(INITIAL_GRANT_YUAN),
                "currency": "CNY",
                "billing": "仅 HTTP API 计费；本地控制台和 QQ 机器人免费。",
            },
            "balance": {
                "tokens": public["balance_tokens"],
                "yuan": public["balance_yuan"],
            },
            "spent": {
                "tokens": int(spent["total"]),
                "yuan": format_cny(int(spent["total"])),
                "calls": int(spent["calls"]),
            },
            "month": {
                "tokens": int(month["total"]),
                "yuan": format_cny(int(month["total"])),
                "calls": int(month["calls"]),
            },
            "keys": int(keys["count"]),
        }

    def usage(self, user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM usage WHERE user_id = ? ORDER BY id DESC LIMIT ?", (int(user_id), limit)
            ).fetchall()
            return [
                {
                    "id": int(row["id"]),
                    "model": row["model"],
                    "prompt_tokens": int(row["prompt_tokens"]),
                    "completion_tokens": int(row["completion_tokens"]),
                    "total_tokens": int(row["total_tokens"]),
                    "cost_tokens": int(row["cost_tokens"]),
                    "cost_yuan": format_cny(int(row["cost_tokens"])),
                    "request_id": row["request_id"],
                    "status": row["status"],
                    "created_at": int(row["created_at"]),
                }
                for row in rows
            ]

    def ledger(self, user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM ledger WHERE user_id = ? ORDER BY id DESC LIMIT ?", (int(user_id), limit)
            ).fetchall()
            return [
                {
                    "id": int(row["id"]),
                    "delta_tokens": int(row["delta_tokens"]),
                    "delta_yuan": format_cny(int(row["delta_tokens"])),
                    "reason": row["reason"],
                    "created_at": int(row["created_at"]),
                }
                for row in rows
            ]
