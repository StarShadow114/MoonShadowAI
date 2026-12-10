"""Tests for DeepSeek think-tag handling."""

from __future__ import annotations

import unittest

from moonshadow.thinking import split_think, strip_think


class ThinkTest(unittest.TestCase):
    def test_inline_think(self):
        reasoning, answer = split_think("<think>先算 1+1</think>答案是 2。")
        self.assertEqual(reasoning, "先算 1+1")
        self.assertEqual(answer, "答案是 2。")

    def test_unclosed_think_is_reasoning(self):
        reasoning, answer = split_think("<think>还在思考")
        self.assertEqual(reasoning, "还在思考")
        self.assertEqual(answer, "")

    def test_plain_answer(self):
        self.assertEqual(split_think("普通回答"), ("", "普通回答"))

    def test_multiple_blocks(self):
        reasoning, answer = split_think("<think>a</think>中间<think>b</think>尾巴")
        self.assertIn("a", reasoning)
        self.assertIn("b", reasoning)
        self.assertEqual(answer, "中间尾巴")

    def test_strip_think(self):
        self.assertEqual(strip_think("<think>x</think>答案"), "答案")


if __name__ == "__main__":
    unittest.main()


class _FakeThinkAssistant:
    name = "fake-think"
    is_remote = True
    last_reasoning = ""

    def respond(self, text):
        self.last_reasoning = "先想一下这个问题"
        return "最终答案是 42。"

    def describe(self):
        return "测试 think 引擎"


class ThinkWebTest(unittest.TestCase):
    def setUp(self):
        import http.cookiejar
        import os
        import tempfile
        import threading
        import urllib.request

        from moonshadow import backend
        from moonshadow.model import NeuralLM
        from moonshadow.tokenizer import CharTokenizer
        from moonshadow.web import WebConsole, make_server

        backend.set_backend("pure")
        self.tempdir = tempfile.TemporaryDirectory()
        model = NeuralLM.create(
            CharTokenizer.from_text("月光下的影子。你好。", max_vocab=24),
            config={"emb_dim": 8, "hidden_dim": 12},
            seed=1,
        )
        self.console = WebConsole(model, assistant=_FakeThinkAssistant())
        self.server = make_server(self.console, host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.urllib = urllib.request

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tempdir.cleanup()

    def test_non_stream_reasoning(self):
        import json

        request = self.urllib.Request(
            self.base + "/api/chat",
            data=json.dumps({"message": "问题", "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(request, timeout=15) as response:
            payload = json.loads(response.read().decode())
        self.assertEqual(payload["reply"], "最终答案是 42。")
        self.assertEqual(payload["reasoning"], "先想一下这个问题")
        self.assertEqual(payload["schema"], "moonshadow.harness/1")
        self.assertEqual(payload["output"]["text"], "最终答案是 42。")
        self.assertEqual(payload["output"]["reasoning"], "先想一下这个问题")

    def test_stream_reasoning_event(self):
        import json

        request = self.urllib.Request(
            self.base + "/api/chat",
            data=json.dumps({"message": "问题", "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(request, timeout=15) as response:
            raw = response.read().decode()
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.assertTrue(any(event.get("type") == "reasoning" for event in events))
        self.assertEqual(events[0]["schema"], "moonshadow.harness/1")
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["output"]["text"], "最终答案是 42。")
        self.assertEqual(
            "".join(event.get("text", "") for event in events if event.get("type") == "delta"),
            "最终答案是 42。",
        )
