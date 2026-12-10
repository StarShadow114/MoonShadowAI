"""Tests for the dependency-free web console (no browser required)."""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from moonshadow import backend
from moonshadow.model import NeuralLM
from moonshadow.tokenizer import CharTokenizer
from moonshadow.web import WebConsole, make_server

TEXT = "月光下的影子，月亮升起来了。影子说：今晚的月色真好。"
TOKEN = "test-console-token"


class WebConsoleTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.corpus_path = os.path.join(self.tempdir.name, "messages.jsonl")
        with open(self.corpus_path, "w", encoding="utf-8") as file:
            file.write(json.dumps({
                "text": "这是一段有明确同意来源的测试语料",
                "source": "qq",
                "ts": "2026-01-02T03:04:05+00:00",
            }, ensure_ascii=False) + "\n")
            file.write(json.dumps({
                "text": "第二段测试语料",
                "source": "web",
                "ts": "2026-01-03T03:04:05+00:00",
            }, ensure_ascii=False) + "\n")

        backend.set_backend("pure")
        tokenizer = CharTokenizer.from_text(TEXT, max_vocab=32)
        model = NeuralLM.create(
            tokenizer,
            config={"emb_dim": 8, "hidden_dim": 12},
            seed=3,
        )
        model.training_meta = {
            "steps": 12,
            "best_val_loss": 2.5,
            "seq_len": 8,
            "batch_size": 2,
            "elapsed_seconds": 1.5,
            "created_at": "2026-01-01T00:00:00",
        }
        self.console = WebConsole(
            model,
            model_path=os.path.join(self.tempdir.name, "demo.json"),
            token=TOKEN,
            corpus_path=self.corpus_path,
        )
        self.server = make_server(self.console, host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tempdir.cleanup()

    def request(self, path, payload=None, token=TOKEN, method=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers=headers,
            method=method or ("POST" if data is not None else "GET"),
        )
        return urllib.request.urlopen(request, timeout=15)

    def test_static_assets_and_health(self):
        with self.request("/", token="") as response:
            self.assertEqual(response.status, 200)
            body = response.read().decode("utf-8")
            self.assertIn("MoonShadow", body)
            self.assertIn("/app.js", body)
        with self.request("/app.css", token="") as response:
            self.assertEqual(response.status, 200)
            self.assertIn(".chat-panel", response.read().decode("utf-8"))
        with self.request("/app.js", token="") as response:
            self.assertEqual(response.status, 200)
            self.assertIn("sendMessage", response.read().decode("utf-8"))
        with self.request("/api/health", token="") as response:
            health = json.loads(response.read().decode("utf-8"))
        self.assertTrue(health["ok"])

    def test_auth_and_status(self):
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/status", token="")
        self.assertEqual(context.exception.code, 401)

        with self.request("/api/status") as response:
            status = json.loads(response.read().decode("utf-8"))
        self.assertTrue(status["ok"])
        self.assertEqual(status["version"].split(".")[0], "2")
        self.assertGreater(status["model"]["parameters"], 0)
        self.assertGreater(status["model"]["vocab_size"], 10)
        self.assertLessEqual(status["model"]["vocab_size"], 32)
        self.assertIn("本地", status["engine"]["description"])
        self.assertEqual(status["training"]["steps"], 12)

    def test_chat_stream_assistant(self):
        with self.request("/api/chat", {
            "message": "1+1 等于几",
            "mode": "assistant",
            "stream": True,
        }) as response:
            self.assertIn("application/x-ndjson", response.headers.get("Content-Type", ""))
            raw = response.read().decode("utf-8")
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.assertEqual(events[0]["type"], "start")
        self.assertEqual(events[-1]["type"], "done")
        text = "".join(event.get("text", "") for event in events if event["type"] == "delta")
        self.assertIn("2", text)

    def test_chat_non_stream_story(self):
        with self.request("/api/chat", {
            "message": "月亮",
            "mode": "story",
            "stream": False,
            "max_tokens": 4,
            "seed": 1,
        }) as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "story")
        self.assertEqual(len(payload["reply"]), 4)

        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/chat", {"message": "", "mode": "assistant"})
        self.assertEqual(context.exception.code, 400)

    def test_console_commands_status_and_last_reply(self):
        with self.request("/api/chat", {"message": "/status", "stream": False}) as response:
            status = json.loads(response.read().decode("utf-8"))
        self.assertEqual(status["engine"], "控制台指令")
        self.assertIn("MoonShadowAI", status["reply"])
        self.assertIn("后端", status["reply"])

        with self.request("/api/chat", {"message": "/status", "stream": True}) as response:
            raw = response.read().decode("utf-8")
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.assertEqual(events[0]["type"], "start")
        self.assertEqual(events[0]["engine"], "控制台指令")
        self.assertEqual(events[-1]["type"], "done")
        self.assertIn("MoonShadowAI", "".join(
            event.get("text", "") for event in events if event["type"] == "delta"
        ))

        with self.request("/api/chat", {"message": "/LastReply", "stream": False}) as response:
            before = json.loads(response.read().decode("utf-8"))
        self.assertIn("还没有上一轮", before["reply"])

        with self.request("/api/chat", {
            "message": "1+1 等于几",
            "mode": "assistant",
            "stream": False,
        }) as response:
            self.assertTrue(json.loads(response.read().decode("utf-8"))["ok"])

        with self.request("/api/chat", {"message": "/lastreply", "stream": False}) as response:
            after = json.loads(response.read().decode("utf-8"))
        self.assertIn("上一轮", after["reply"])
        self.assertIn("输出速率", after["reply"])

    def test_last_reply_reports_tokens_and_rate(self):
        assistant = self.console.assistant
        assistant.last_prompt_tokens = 5
        assistant.last_token_count = 10
        assistant.last_total_tokens = 15
        assistant.last_generation_seconds = 2.0
        self.console._remember_turn("assistant", "测试引擎", "回答", "", 2300)
        text = self.console._last_reply_text()
        self.assertIn("Tokens 总数：15", text)
        self.assertIn("输出速率：5.00 tok/s", text)

    def test_port_conflict_has_friendly_error(self):
        port = self.server.server_address[1]
        with self.assertRaises(RuntimeError) as context:
            make_server(self.console, host="127.0.0.1", port=port)
        message = str(context.exception)
        self.assertIn("已被占用", message)
        self.assertIn("--port", message)

    def test_qq_console_entry_uses_same_port(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        try:
            connection.request("GET", "/qq")
            response = connection.getresponse()
            self.assertEqual(response.status, 302)
            self.assertEqual(response.getheader("Location"), "/?view=qq")
        finally:
            connection.close()

    def test_corpus_endpoint(self):
        with self.request("/api/corpus") as response:
            corpus = json.loads(response.read().decode("utf-8"))
        self.assertEqual(corpus["messages"], 2)
        self.assertGreater(corpus["chars"], 0)
        self.assertEqual(corpus["sources"]["qq"], 1)
        self.assertEqual(corpus["sources"]["web"], 1)
        self.assertIn("ingest_command", corpus)

    def test_token_in_query_and_traversal(self):
        with urllib.request.urlopen(
            self.base + "/api/status?token=" + TOKEN, timeout=10
        ) as response:
            self.assertEqual(response.status, 200)
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/../README.md", token="")
        self.assertEqual(context.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError) as context:
            self.request("/api/unknown", token="")
        self.assertEqual(context.exception.code, 404)


class CommandLineTest(unittest.TestCase):
    def test_web_command_replaced_astrbot(self):
        import contextlib
        import io

        from moonshadow.cli import build_parser

        args = build_parser().parse_args(["web"])
        self.assertEqual(args.command, "web")
        self.assertEqual(args.port, 6185)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit):
                build_parser().parse_args(["astrbot"])
        self.assertIn("invalid choice", stderr.getvalue())

    def test_web_assets_are_packaged(self):
        from moonshadow.web import WEB_ROOT

        for name in ("index.html", "app.css", "app.js", "favicon.svg"):
            self.assertTrue((WEB_ROOT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
