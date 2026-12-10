"""Tests for the official QQ bot console (qq-botpy, no network)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from moonshadow import backend
from moonshadow.assistant import LocalInstructionAssistant
from moonshadow.model import NeuralLM
from moonshadow.qqbot import QQBotConfig, QQBotService, _clean_content
from moonshadow.tokenizer import CharTokenizer
from moonshadow.web import WebConsole, make_server

TEXT = "月光下的影子，月亮升起来了。影子说：今晚的月色真好。"


def tiny_model():
    backend.set_backend("pure")
    tokenizer = CharTokenizer.from_text(TEXT, max_vocab=32)
    return NeuralLM.create(tokenizer, config={"emb_dim": 8, "hidden_dim": 12}, seed=3)


class FakeReplyMessage:
    def __init__(self, content):
        self.content = content
        self.replies = []
        self.group_openid = "group-1"
        self.id = "msg-1"

    async def reply(self, **kwargs):
        self.replies.append(kwargs.get("content", ""))


class QQBotConfigTest(unittest.TestCase):
    def test_save_load_and_public_dict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "qq.json")
            config = QQBotConfig.from_values(
                app_id="1024", app_secret="secret-value", sandbox=True, enabled=True,
            )
            config.save(path)
            loaded = QQBotConfig.load(path)
            self.assertTrue(loaded.enabled)
            self.assertTrue(loaded.sandbox)
            self.assertEqual(loaded.app_id, "1024")
            self.assertEqual(loaded.app_secret, "secret-value")
            self.assertEqual(loaded.think_mode, "hide")
            public = loaded.public_dict()
            self.assertTrue(public["app_secret_set"])
            self.assertNotIn("app_secret", public)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_enabled_requires_credentials(self):
        config = QQBotConfig.from_values(app_id="1024", app_secret="", enabled=True)
        self.assertFalse(config.enabled)
        self.assertFalse(config.configured)

    def test_clean_content_removes_mentions(self):
        self.assertEqual(_clean_content("<@!123456> 1+1 等于几"), "1+1 等于几")
        self.assertEqual(_clean_content("  hello   world  "), "hello world")


class FakeThinkingAssistant:
    name = "fake-deepseek"
    is_remote = False
    last_reasoning = ""

    def describe(self):
        return "fake"

    def _load(self):
        return None

    def respond(self, text):
        self.last_reasoning = "内部推理"
        return "最终回答"


class QQThinkModeTest(unittest.TestCase):
    def test_reply_uses_last_reasoning(self):
        assistant = FakeThinkingAssistant()
        service = QQBotService(
            QQBotConfig.from_values(app_id="1", app_secret="2", enabled=True),
            assistant=assistant,
        )
        self.assertEqual(service._reply_text("你好"), "最终回答")
        self.assertTrue(assistant.last_reasoning)
        self.assertEqual(service.last_reasoning, "内部推理")
        self.assertEqual(service.last_answer, "最终回答")
        marked = QQBotService(
            QQBotConfig.from_values(
                app_id="1", app_secret="2", enabled=True, think_mode="mark"
            ),
            assistant=assistant,
        )
        reply = marked._reply_text("你好")
        self.assertIn("【思考】", reply)
        self.assertIn("内部推理", reply)
        self.assertIn("最终回答", reply)

    def test_inline_thinking_is_hidden(self):
        service = QQBotService(
            QQBotConfig.from_values(app_id="1", app_secret="2", enabled=True),
            assistant=LocalInstructionAssistant(),
        )
        reply = service._format_reply("<think>内部推理</think>最终回答")
        self.assertEqual(reply, "最终回答")

    def test_thinking_can_be_marked(self):
        service = QQBotService(
            QQBotConfig.from_values(
                app_id="1", app_secret="2", enabled=True, think_mode="mark"
            ),
            assistant=LocalInstructionAssistant(),
        )
        reply = service._format_reply("最终回答", "内部推理")
        self.assertIn("【思考】", reply)
        self.assertIn("内部推理", reply)
        self.assertIn("【/思考】", reply)
        self.assertTrue(reply.rstrip().endswith("最终回答"))

    def test_invalid_think_mode_falls_back_to_hide(self):
        config = QQBotConfig.from_values(
            app_id="1", app_secret="2", enabled=True, think_mode="bogus"
        )
        self.assertEqual(config.think_mode, "hide")


class QQBotServiceTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.service = QQBotService(
            QQBotConfig.from_values(app_id="1024", app_secret="secret", enabled=True),
            model=self.model,
            assistant=LocalInstructionAssistant(),
        )

    def test_status_fields(self):
        status = self.service.status()
        self.assertEqual(status["app_id"], "1024")
        self.assertIn("dependencies_installed", status)
        self.assertEqual(status["dependency"], "qq-botpy")
        self.assertTrue(status["app_secret_set"])

    def test_help_reply_via_message_handler(self):
        message = FakeReplyMessage("<@!999> /help")
        asyncio.run(self.service._handle(message, "group"))
        self.assertEqual(len(message.replies), 1)
        self.assertIn("本地指令", message.replies[0])
        self.assertEqual(self.service.events, 1)
        self.assertEqual(self.service.replies, 1)

    def test_missing_dependency_is_reported(self):
        with mock.patch("moonshadow.qqbot.botpy_available", return_value=False):
            service = QQBotService(
                QQBotConfig.from_values(app_id="1", app_secret="2", enabled=True),
                model=self.model,
                assistant=LocalInstructionAssistant(),
            )
            service.start()
            self.assertFalse(service.running)
            self.assertIn("qq-botpy", service.status()["last_error"])


class QQBotWebTest(unittest.TestCase):
    def setUp(self):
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
        self.temp.cleanup()

    def post(self, payload):
        request = urllib.request.Request(
            self.base + "/api/qq/config",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer console-token",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_web_can_save_and_start_qqbot(self):
        with mock.patch("moonshadow.qqbot.QQBotService.start", lambda self: self):
            result = self.post({
                "enabled": True,
                "app_id": "1024",
                "app_secret": "secret-value",
                "sandbox": True,
                "think_mode": "mark",
            })
        self.assertTrue(result["ok"])
        self.assertTrue(result["config"]["enabled"])
        self.assertEqual(result["config"]["think_mode"], "mark")
        self.assertTrue(result["config"]["configured"])
        self.assertNotIn("app_secret", result["config"])
        self.assertIsNotNone(self.console.qq)
        self.assertEqual(self.console.qq.config.app_id, "1024")

        request = urllib.request.Request(
            self.base + "/api/qq/config",
            headers={"Authorization": "Bearer console-token"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            public = json.loads(response.read().decode("utf-8"))
        self.assertTrue(public["configured"])
        self.assertTrue(public["app_secret_set"])
        self.assertNotIn("app_secret", public)
        self.assertEqual(stat.S_IMODE(os.stat(self.config_path).st_mode), 0o600)

        with open(self.config_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        self.assertEqual(saved["app_secret"], "secret-value")

    def test_enabled_without_credentials_returns_400(self):
        request = urllib.request.Request(
            self.base + "/api/qq/config",
            data=json.dumps({"enabled": True, "app_id": "1024", "app_secret": ""}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer console-token",
            },
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(context.exception.code, 400)

    def test_disable_stops_bot(self):
        with mock.patch("moonshadow.qqbot.QQBotService.start", lambda self: self):
            self.post({"enabled": True, "app_id": "1024", "app_secret": "secret"})
        self.post({"enabled": False, "app_id": "1024"})
        self.assertIsNone(self.console.qq)
        self.assertFalse(self.console.qq_status()["enabled"])


if __name__ == "__main__":
    unittest.main()
