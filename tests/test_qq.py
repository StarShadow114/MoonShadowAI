"""Tests for the OneBot 11 QQ adapter (no real QQ account needed)."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from moonshadow import backend
from moonshadow.assistant import LocalInstructionAssistant
from moonshadow.model import NeuralLM
from moonshadow.qq import OneBotClient, QQBridge, QQConfig
from moonshadow.tokenizer import CharTokenizer
from moonshadow.web import WebConsole, make_server

TEXT = "月光下的影子，月亮升起来了。影子说：今晚的月色真好。"


class FakeOneBot:
    def __init__(self):
        self.calls = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    payload = {}
                outer.calls.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "payload": payload,
                })
                body = json.dumps({"status": "ok", "retcode": 0, "data": {}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_port

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def tiny_model():
    backend.set_backend("pure")
    tokenizer = CharTokenizer.from_text(TEXT, max_vocab=32)
    return NeuralLM.create(tokenizer, config={"emb_dim": 8, "hidden_dim": 12}, seed=3)


def group_event(text="", at=False, group_id=100, user_id=200, self_id=999):
    segments = []
    if at:
        segments.append({"type": "at", "data": {"qq": str(self_id)}})
    if text:
        segments.append({"type": "text", "data": {"text": text}})
    return {
        "post_type": "message",
        "message_type": "group",
        "group_id": group_id,
        "user_id": user_id,
        "self_id": self_id,
        "message": segments,
        "raw_message": text,
    }


class QQBridgeTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOneBot()
        self.model = tiny_model()
        self.config = QQConfig.from_values(
            api_base=self.fake.url,
            groups="100, 101",
            trigger="mention_or_prefix",
            prefix="/",
            rate_limit_seconds=0,
        )
        self.bridge = QQBridge(
            self.config,
            model=self.model,
            assistant=LocalInstructionAssistant(),
        )

    def tearDown(self):
        self.fake.close()

    def test_mention_replies_in_group(self):
        sent = self.bridge.handle_event(group_event("1+1 等于几", at=True))
        self.assertEqual(sent, 1)
        call = self.fake.calls[-1]
        self.assertEqual(call["path"], "/send_group_msg")
        self.assertEqual(str(call["payload"]["group_id"]), "100")
        self.assertIn("2", call["payload"]["message"])
        self.assertEqual(self.bridge.replies, 1)

    def test_prefix_replies_without_mention(self):
        sent = self.bridge.handle_event(group_event("/help", at=False))
        self.assertEqual(sent, 1)
        self.assertIn("本地指令", self.fake.calls[-1]["payload"]["message"])

    def test_group_requires_trigger(self):
        sent = self.bridge.handle_event(group_event("你好", at=False))
        self.assertEqual(sent, 0)
        self.assertEqual(self.fake.calls, [])
        self.assertEqual(self.bridge.events, 0)

    def test_group_allowlist(self):
        sent = self.bridge.handle_event(group_event("/help", group_id=999))
        self.assertEqual(sent, 0)
        self.assertEqual(self.fake.calls, [])

    def test_private_message(self):
        event = {
            "post_type": "message",
            "message_type": "private",
            "user_id": 200,
            "self_id": 999,
            "message": [{"type": "text", "data": {"text": "你好"}}],
            "raw_message": "你好",
        }
        sent = self.bridge.handle_event(event)
        self.assertEqual(sent, 1)
        self.assertEqual(self.fake.calls[-1]["path"], "/send_private_msg")
        self.assertEqual(str(self.fake.calls[-1]["payload"]["user_id"]), "200")

    def test_self_message_is_ignored(self):
        event = group_event("/help", user_id=999, self_id=999)
        self.assertEqual(self.bridge.handle_event(event), 0)
        self.assertEqual(self.fake.calls, [])

    def test_cq_string_fallback(self):
        event = group_event("", at=False)
        event["message"] = "[CQ:at,qq=999] 1+1 等于几"
        event["raw_message"] = "[CQ:at,qq=999] 1+1 等于几"
        sent = self.bridge.handle_event(event)
        self.assertEqual(sent, 1)
        self.assertIn("2", self.fake.calls[-1]["payload"]["message"])

    def test_story_command(self):
        sent = self.bridge.handle_event(group_event("/story 月亮", at=False))
        self.assertEqual(sent, 1)
        self.assertTrue(self.fake.calls[-1]["payload"]["message"])

    def test_status_and_webhook_secret(self):
        status = self.bridge.status()
        self.assertTrue(status["enabled"])
        self.assertEqual(status["trigger"], "mention_or_prefix")
        self.assertEqual(status["groups"], ["100", "101"])
        self.assertTrue(self.bridge.webhook_authorized({}))

        secured = QQBridge(
            QQConfig.from_values(api_base=self.fake.url, webhook_secret="hook-secret"),
            model=self.model,
            assistant=LocalInstructionAssistant(),
        )
        self.assertFalse(secured.webhook_authorized({}))
        self.assertTrue(secured.webhook_authorized({"Authorization": "Bearer hook-secret"}))
        self.assertTrue(secured.webhook_authorized({"X-OneBot-Secret": "hook-secret"}))

    def test_config_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "qq.json")
            config = QQConfig.from_values(
                api_base="http://127.0.0.1:3000",
                access_token="secret-token",
                groups="100, 101",
                trigger="mention",
                napcat_webui="http://127.0.0.1:6099/webui",
                enabled=True,
            )
            config.save(path)
            loaded = QQConfig.load(path)
            self.assertIsNotNone(loaded)
            self.assertTrue(loaded.enabled)
            self.assertEqual(loaded.access_token, "secret-token")
            self.assertEqual(loaded.groups, ("100", "101"))
            self.assertEqual(loaded.trigger, "mention")
            self.assertEqual(loaded.napcat_webui, "http://127.0.0.1:6099/webui")
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_client_token_header(self):
        client = OneBotClient(self.fake.url, "onebot-token")
        client.send_group_msg(100, "hello")
        self.assertEqual(self.fake.calls[-1]["auth"], "Bearer onebot-token")


class QQConfigEndpointTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOneBot()
        self.model = tiny_model()
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp.name, "qq.json")
        self.console = WebConsole(
            self.model,
            model_path="",
            token="console-token",
            qq_config_path=self.config_path,
        )
        self.server = make_server(self.console, host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.fake.close()
        self.temp.cleanup()

    def post_config(self, payload):
        request = urllib.request.Request(
            self.base + "/api/qq/config",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer console-token",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_web_can_start_and_stop_qq_bridge(self):
        result = self.post_config({
            "enabled": True,
            "api_base": self.fake.url,
            "access_token": "onebot-secret",
            "groups": "100",
            "trigger": "mention_or_prefix",
            "prefix": "/",
            "napcat_webui": "http://127.0.0.1:6099/webui",
        })
        self.assertTrue(result["ok"])
        self.assertTrue(result["config"]["enabled"])
        self.assertTrue(result["config"]["access_token_set"])
        self.assertNotIn("access_token", result["config"])
        self.assertIsNotNone(self.console.qq)

        request = urllib.request.Request(
            self.base + "/api/qq/config",
            headers={"Authorization": "Bearer console-token"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            public = json.loads(response.read().decode("utf-8"))
        self.assertTrue(public["enabled"])
        self.assertEqual(public["groups"], ["100"])
        self.assertEqual(public["napcat_webui"], "http://127.0.0.1:6099/webui")
        self.assertNotIn("access_token", public)

        self.assertEqual(stat.S_IMODE(os.stat(self.config_path).st_mode), 0o600)
        with open(self.config_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        self.assertEqual(saved["access_token"], "onebot-secret")
        self.assertTrue(saved["enabled"])

        event = group_event("1+1 等于几", at=True)
        request = urllib.request.Request(
            self.base + "/onebot/event",
            data=json.dumps(event).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(json.loads(response.read().decode("utf-8"))["sent"], 1)

        result = self.post_config({
            "enabled": False,
            "api_base": self.fake.url,
            "groups": "100",
            "trigger": "mention_or_prefix",
            "prefix": "/",
            "napcat_webui": "http://127.0.0.1:6099/webui",
        })
        self.assertFalse(result["config"]["enabled"])
        self.assertIsNone(self.console.qq)
        self.assertEqual(self.console.qq_status()["enabled"], False)

    def test_web_config_requires_api_when_enabled(self):
        request = urllib.request.Request(
            self.base + "/api/qq/config",
            data=json.dumps({"enabled": True, "api_base": ""}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer console-token",
            },
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(context.exception.code, 400)


class QQWebhookTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOneBot()
        self.model = tiny_model()
        self.bridge = QQBridge(
            QQConfig.from_values(
                api_base=self.fake.url,
                groups="100",
                trigger="mention_or_prefix",
                rate_limit_seconds=0,
            ),
            model=self.model,
            assistant=LocalInstructionAssistant(),
        )
        self.console = WebConsole(
            self.model,
            model_path="",
            token="console-token",
            qq=self.bridge,
        )
        self.server = make_server(self.console, host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.fake.close()

    def test_webhook_and_qq_status(self):
        event = group_event("1+1 等于几", at=True)
        request = urllib.request.Request(
            self.base + "/onebot/event",
            data=json.dumps(event, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["sent"], 1)
        self.assertEqual(self.fake.calls[-1]["path"], "/send_group_msg")

        request = urllib.request.Request(
            self.base + "/api/qq/status",
            headers={"Authorization": "Bearer console-token"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            status = json.loads(response.read().decode("utf-8"))
        self.assertTrue(status["enabled"])
        self.assertEqual(status["events"], 1)
        self.assertEqual(status["replies"], 1)

    def test_webhook_secret_enforced(self):
        self.bridge.config.webhook_secret = "hook-secret"
        event = group_event("/help")
        data = json.dumps(event).encode("utf-8")
        request = urllib.request.Request(
            self.base + "/onebot/event", data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(context.exception.code, 401)

        request.add_header("Authorization", "Bearer hook-secret")
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.status, 200)

    def test_qq_webhook_does_not_use_console_token(self):
        event = group_event("/help")
        request = urllib.request.Request(
            self.base + "/onebot/event",
            data=json.dumps(event).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.status, 200)


if __name__ == "__main__":
    unittest.main()
