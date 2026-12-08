"""Tests for the self-hosted API platform (accounts, keys, billing, docs)."""

from __future__ import annotations

import http.cookiejar
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from moonshadow import backend
from moonshadow.api_platform import ApiPlatform, DevEmailSender, INITIAL_GRANT_TOKENS
from moonshadow.model import NeuralLM
from moonshadow.tokenizer import CharTokenizer
from moonshadow.web import WebConsole, make_server

TEXT = "月光下的影子，月亮升起来了。影子说：今晚的月色真好。"


class ApiPlatformHttpTest(unittest.TestCase):
    def setUp(self):
        backend.set_backend("pure")
        self.tempdir = tempfile.TemporaryDirectory()
        self.sender = DevEmailSender(io.StringIO())
        self.platform = ApiPlatform(
            os.path.join(self.tempdir.name, "api.db"),
            email_sender=self.sender,
        )
        model = NeuralLM.create(
            CharTokenizer.from_text(TEXT, max_vocab=32),
            config={"emb_dim": 8, "hidden_dim": 12},
            seed=3,
        )
        self.console = WebConsole(model, platform=self.platform)
        self.server = make_server(self.console, host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tempdir.cleanup()

    def request(self, path, payload=None, headers=None, method=None):
        data = None
        request_headers = dict(headers or {})
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers=request_headers,
            method=method or ("POST" if data is not None else "GET"),
        )
        return self.opener.open(request, timeout=15)

    def json_request(self, path, payload=None, headers=None, method=None):
        with self.request(path, payload=payload, headers=headers, method=method) as response:
            return json.loads(response.read().decode("utf-8"))

    def register(self, email="owner@example.com", username="owner1", password="password123"):
        result = self.json_request("/api/auth/register/request", {
            "email": email,
            "username": username,
            "password": password,
        })
        self.assertIn("dev_code", result)
        return self.json_request("/api/auth/register/verify", {
            "email": email,
            "code": result["dev_code"],
        })

    def create_key(self):
        return self.json_request("/api/platform/keys", {"name": "test-key"})["key"]["key"]

    def test_registration_login_and_initial_balance(self):
        user = self.register()["user"]
        self.assertEqual(user["username"], "owner1")
        self.assertEqual(user["balance_tokens"], INITIAL_GRANT_TOKENS)
        self.assertEqual(user["balance_yuan"], "10.00000000")

        me = self.json_request("/api/auth/me")
        self.assertEqual(me["user"]["email"], "owner@example.com")
        overview = self.json_request("/api/platform/overview")
        self.assertEqual(overview["balance"]["yuan"], "10.00000000")
        self.assertEqual(overview["spent"]["calls"], 0)

        self.json_request("/api/auth/logout", {})
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/platform/overview")
        self.assertEqual(context.exception.code, 401)

        login = self.json_request("/api/auth/login", {
            "identifier": "owner@example.com",
            "password": "password123",
        })
        self.assertEqual(login["user"]["id"], user["id"])

    def test_keys_and_openai_billing(self):
        user = self.register()["user"]
        key = self.create_key()
        self.assertTrue(key.startswith("msk_"))
        keys = self.json_request("/api/platform/keys")["keys"]
        self.assertEqual(len(keys), 1)
        self.assertEqual(keys[0]["prefix"], key[:12])

        response = self.json_request("/v1/chat/completions", {
            "model": "moonshadow-v2",
            "messages": [{"role": "user", "content": "你好"}],
            "max_tokens": 16,
            "stream": False,
        }, headers={"Authorization": "Bearer " + key})
        self.assertEqual(response["object"], "chat.completion")
        self.assertTrue(response["choices"][0]["message"]["content"])
        self.assertGreater(response["usage"]["total_tokens"], 0)
        self.assertAlmostEqual(
            float(response["usage"]["cost_yuan"]),
            response["usage"]["total_tokens"] * 0.00000001,
        )

        overview = self.json_request("/api/platform/overview")
        self.assertLess(overview["balance"]["tokens"], user["balance_tokens"])
        usage = self.json_request("/api/platform/usage")["usage"]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["request_id"], response["request_id"])

        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/v1/chat/completions", {
                "model": "moonshadow-v2",
                "messages": [{"role": "user", "content": "你好"}],
            }, headers={"Authorization": "Bearer msk_invalid"})
        self.assertEqual(context.exception.code, 401)

        self.json_request("/api/platform/keys/%d" % keys[0]["id"], method="DELETE")
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/v1/models", headers={"Authorization": "Bearer " + key})
        self.assertEqual(context.exception.code, 401)

    def test_streaming_chat(self):
        self.register()
        key = self.create_key()
        with self.request("/v1/chat/completions", {
            "model": "moonshadow-v2",
            "messages": [{"role": "user", "content": "你好"}],
            "max_tokens": 16,
            "stream": True,
        }, headers={"Authorization": "Bearer " + key}) as response:
            self.assertIn("text/event-stream", response.headers.get("Content-Type", ""))
            body = response.read().decode("utf-8")
        self.assertIn("chat.completion.chunk", body)
        self.assertIn("[DONE]", body)

    def test_platform_pages_and_unauthenticated_access(self):
        for path in ("/platform", "/platform/", "/docs", "/docs/"):
            with self.request(path) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("MoonShadow", response.read().decode("utf-8"))
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/platform/keys")
        self.assertEqual(context.exception.code, 401)

    def test_duplicate_email_and_wrong_code(self):
        self.register(email="dup@example.com", username="dupuser")
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/auth/register/request", {
                "email": "dup@example.com",
                "username": "otheruser",
                "password": "password123",
            })
        self.assertEqual(context.exception.code, 409)

        result = self.json_request("/api/auth/register/request", {
            "email": "new@example.com",
            "username": "newuser",
            "password": "password123",
        })
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/auth/register/verify", {"email": "new@example.com", "code": "000000"})
        self.assertEqual(context.exception.code, 400)
        self.assertNotEqual(result["dev_code"], "000000")


class ApiPlatformUnitTest(unittest.TestCase):
    def test_registration_requires_email_sender(self):
        with tempfile.TemporaryDirectory() as directory:
            platform = ApiPlatform(os.path.join(directory, "api.db"), email_sender=None)
            from moonshadow.api_platform import ApiError
            with self.assertRaises(ApiError) as context:
                platform.request_registration("a@example.com", "tester", "password123")
            self.assertEqual(context.exception.status, 503)

    def test_password_and_token_hashing(self):
        with tempfile.TemporaryDirectory() as directory:
            sender = DevEmailSender(io.StringIO())
            platform = ApiPlatform(os.path.join(directory, "api.db"), email_sender=sender)
            result = platform.request_registration("hash@example.com", "hashuser", "password123")
            user, session = platform.verify_registration("hash@example.com", result["dev_code"])
            self.assertNotIn("password123", platform._connect().execute(
                "SELECT password_hash FROM users WHERE id = ?", (user["id"],)
            ).fetchone()["password_hash"])
            self.assertEqual(platform.user_for_session(session)["id"], user["id"])
