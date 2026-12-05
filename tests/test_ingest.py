"""Tests for the opt-in QQ/AstrBot corpus ingest service."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from moonshadow.ingest import CorpusStore, IngestServer, sanitize_text


class SanitizeTest(unittest.TestCase):
    def test_private_patterns_are_removed(self):
        text = sanitize_text("联系我 13800138000 看 https://example.com 或 a@b.com QQ 123456789")
        self.assertNotIn("13800138000", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("a@b.com", text)
        self.assertNotIn("123456789", text)

    def test_commands_and_short_text(self):
        self.assertEqual(sanitize_text("/help 今天天气"), "")
        self.assertEqual(sanitize_text("  \n "), "")

    def test_store_requires_consent_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "messages.jsonl"
            store = CorpusStore(path, salt="test-salt")
            ok, reason = store.add("这是一段用于测试的聊天内容", consent=False)
            self.assertFalse(ok)
            self.assertEqual(reason, "consent_required")
            ok, reason = store.add("这是一段用于测试的聊天内容", consent=True)
            self.assertTrue(ok, reason)
            ok, reason = store.add("这是一段用于测试的聊天内容", consent=True)
            self.assertFalse(ok)
            self.assertEqual(reason, "duplicate")
            self.assertEqual(store.stats()["messages"], 1)
            line = path.read_text(encoding="utf-8").strip()
            item = json.loads(line)
            self.assertTrue(item["consent"])
            self.assertNotIn("sender_id", item)
            self.assertNotIn("group_id", item)


class IngestServerTest(unittest.TestCase):
    def test_auth_and_ingest(self):
        with tempfile.TemporaryDirectory() as directory:
            server = IngestServer(
                host="127.0.0.1", port=0, token="secret",
                data_file=Path(directory) / "messages.jsonl",
            ).start()
            try:
                port = server.httpd.server_address[1]
                endpoint = "http://127.0.0.1:%d/v1/ingest" % port
                payload = json.dumps({
                    "text": "这是一条明确同意采集的群聊消息",
                    "source": "astrbot-qq",
                    "group_id": "123456",
                    "sender_id": "654321",
                    "consent": True,
                }).encode("utf-8")
                request = urllib.request.Request(
                    endpoint, data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as context:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(context.exception.code, 401)

                request.add_header("Authorization", "Bearer secret")
                with urllib.request.urlopen(request, timeout=5) as response:
                    result = json.loads(response.read().decode("utf-8"))
                self.assertTrue(result["ok"])
                self.assertEqual(result["result"], "stored")
            finally:
                server.stop()


if __name__ == "__main__":
    unittest.main()
