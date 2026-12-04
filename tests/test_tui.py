"""Headless tests for the optional Textual UI.

Run with:
    python3 -m unittest discover -s tests -v

Textual is optional, so these tests are skipped if it is not installed.
"""

from __future__ import annotations

import unittest

import importlib.util

HAS_TEXTUAL = importlib.util.find_spec("textual") is not None

from moonshadow import backend
from moonshadow.model import NeuralLM
from moonshadow.tokenizer import CharTokenizer

if HAS_TEXTUAL:
    from textual.widgets import Input, TabbedContent


@unittest.skipUnless(HAS_TEXTUAL, "Textual is not installed")
class TUITest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        backend.set_backend("pure")
        tokenizer = CharTokenizer.from_text("月光下的影子，月亮升起来了。", max_vocab=32)
        self.model = NeuralLM.create(
            tokenizer,
            config={"emb_dim": 8, "hidden_dim": 12},
            seed=1,
        )

    async def test_generate_and_commands(self):
        from moonshadow.tui import MoonShadowTUI

        app = MoonShadowTUI(
            self.model, model_path="tiny.json", max_tokens=6,
            temperature=0.8, seed=1, mode="assistant",
        )
        async with app.run_test(size=(90, 30)) as pilot:
            await pilot.pause()
            self.assertEqual(len(app.query(".msg")), 1)
            prompt = app.query_one("#prompt", Input)
            self.assertGreater(prompt.content_region.height, 0)
            prompt.value = "你好"
            await pilot.press("enter")
            for _ in range(30):
                await pilot.pause(0.05)
                if not app._busy:
                    break
            self.assertFalse(app._busy)
            messages = app.query(".msg")
            self.assertEqual(len(messages), 3)
            self.assertIn("你 ▸", str(messages[1].content))
            self.assertIn("影 ▸", str(messages[2].content))
            self.assertIn("你好", str(messages[2].content))
            self.assertFalse(prompt.disabled)

            await pilot.press("f2")
            await pilot.pause()
            self.assertEqual(app.query_one(TabbedContent).active, "tab-debug")
            await pilot.press("f2")

            prompt.value = "/temp 0.5"
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.temperature, 0.5)

            prompt.value = "/tokens 9"
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.max_tokens, 9)

            prompt.value = "/topp 0.8"
            await pilot.press("enter")
            await pilot.pause()
            self.assertAlmostEqual(app.top_p, 0.8)

            prompt.value = "/mode story"
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.mode, "story")
            prompt.value = "/mode assistant"
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.mode, "assistant")


if __name__ == "__main__":
    unittest.main()
