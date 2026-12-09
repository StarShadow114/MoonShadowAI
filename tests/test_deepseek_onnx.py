"""Tests for the Torch-free DeepSeek backend selection."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from moonshadow.deepseek_onnx import find_onnx_model


class OnnxBackendTest(unittest.TestCase):
    def test_prefers_q4_model(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("model_q4f16.onnx", "model_q4.onnx"):
                with open(os.path.join(directory, name), "wb") as handle:
                    handle.write(b"x" * 2048)
            self.assertEqual(
                find_onnx_model(directory),
                os.path.join(directory, "model_q4.onnx"),
            )

    def test_missing_directory_returns_none(self):
        self.assertIsNone(find_onnx_model("/path/that/does/not/exist"))

    def test_local_model_from_env_uses_onnx(self):
        from moonshadow.deepseek import local_model_from_env

        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "model_q4.onnx"), "wb") as handle:
                handle.write(b"x" * 2048)
            with mock.patch.dict(
                os.environ,
                {
                    "MOONSHADOW_LLM_MODEL": directory,
                    "MOONSHADOW_LLM_BACKEND": "onnx",
                },
                clear=False,
            ):
                model = local_model_from_env()
            self.assertIsNotNone(model)
            self.assertEqual(model.name, "deepseek-local-onnx")


if __name__ == "__main__":
    unittest.main()
