"""Tests for the stable Harness JSON event protocol."""

from __future__ import annotations

import json
import unittest

from moonshadow import harness


class HarnessTest(unittest.TestCase):
    def test_event_envelope(self):
        event = harness.event("delta", text="你好")
        self.assertEqual(event["schema"], harness.SCHEMA)
        self.assertEqual(event["type"], "delta")
        self.assertEqual(event["text"], "你好")
        self.assertIn("ts", event)

    def test_output_is_one_json_object(self):
        output = harness.output(
            "答案",
            reasoning="思考",
            engine="test-engine",
            mode="assistant",
            elapsed_ms=12,
            tokens=2,
        )
        self.assertEqual(output["type"], "output")
        self.assertEqual(output["text"], "答案")
        self.assertEqual(output["reasoning"], "思考")
        self.assertEqual(json.loads(json.dumps(output, ensure_ascii=False))["text"], "答案")

    def test_encode_is_ndjson(self):
        raw = harness.encode(harness.event("done"))
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(json.loads(raw.decode("utf-8"))["type"], "done")


if __name__ == "__main__":
    unittest.main()
