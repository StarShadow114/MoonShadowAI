"""Tests for the local instruction layer (no network / no Textual needed)."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from moonshadow.assistant import (
    LocalInstructionAssistant,
    OpenAICompatibleAssistant,
    create_assistant,
)


class LocalAssistantTest(unittest.TestCase):
    def setUp(self):
        self.assistant = LocalInstructionAssistant()

    def test_greeting_and_identity(self):
        self.assertIn("你好", self.assistant.respond("你好！"))
        self.assertIn("GRU", self.assistant.respond("你是谁？"))

    def test_arithmetic(self):
        self.assertIn("18", self.assistant.respond("计算 3*(4+2)"))
        self.assertIn("2", self.assistant.respond("1+1 等于几"))
        self.assertIn("不能", self.assistant.respond("计算 1/0"))

    def test_text_transforms(self):
        self.assertEqual(
            self.assistant.respond("反转“月光下的影子”"),
            "反转后：子影的下光月",
        )
        self.assertIn("6", self.assistant.respond("统计“月光下的影子”"))
        self.assertEqual(self.assistant.respond("大写“hello”"), "HELLO")
        self.assertEqual(self.assistant.respond("小写“HELLO”"), "hello")
        self.assertEqual(self.assistant.respond("重复 3 次“月”"), "月月月")

    def test_time_and_joke(self):
        self.assertIn("现在", self.assistant.respond("现在几点"))
        self.assertIn("程序员", self.assistant.respond("讲个笑话"))

    def test_unsupported_stops_story_continuation(self):
        answer = self.assistant.respond("请写一个关于龙的故事")
        self.assertIn("不能可靠", answer)
        self.assertIn("/mode story", answer)

    def test_factory_fallback(self):
        local = create_assistant(api_base="", api_key="", api_model="")
        self.assertIsInstance(local, LocalInstructionAssistant)
        remote = create_assistant(
            api_base="https://example.invalid/v1",
            api_key="test-key",
            api_model="test-model",
        )
        self.assertIsInstance(remote, OpenAICompatibleAssistant)
        self.assertNotIn("test-key", remote.describe())

    def test_openai_compatible_backend(self):
        captured = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["auth"] = self.headers.get("Authorization")
                captured["payload"] = json.loads(self.rfile.read(length))
                body = json.dumps({
                    "choices": [{"message": {"content": "测试回答"}}]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assistant = OpenAICompatibleAssistant(
                "http://127.0.0.1:%d/v1" % server.server_port,
                "secret-key",
                "test-model",
            )
            self.assertEqual(assistant.respond("你好"), "测试回答")
            self.assertEqual(captured["path"], "/v1/chat/completions")
            self.assertEqual(captured["auth"], "Bearer secret-key")
            self.assertEqual(captured["payload"]["model"], "test-model")
            self.assertEqual(captured["payload"]["messages"][-1]["content"], "你好")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
