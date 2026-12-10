"""Tests for config/MainConfig.json and its CLI editing command."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from moonshadow import main_config


class MainConfigTest(unittest.TestCase):
    def test_at_path_means_project_root(self):
        resolved = main_config.resolve_path("@models/example")
        self.assertEqual(resolved, str((main_config.PROJECT_ROOT / "models" / "example").resolve()))
        self.assertEqual(
            main_config.resolve_path("models/example"),
            str((main_config.PROJECT_ROOT / "models" / "example").resolve()),
        )

    def test_missing_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "MainConfig.json")
            config = main_config.load_main_config(path)
            self.assertEqual(config["schema"], main_config.SCHEMA)
            self.assertIn("weights", config["model"])

    def test_set_and_save_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "MainConfig.json")
            config = main_config.load_main_config(path)
            main_config.set_value(config, "model.weights", "@models/custom")
            main_config.set_value(config, "model.backend", "onnx")
            main_config.save_main_config(config, path)
            loaded = main_config.load_main_config(path)
            self.assertEqual(loaded["model"]["weights"], "@models/custom")
            self.assertEqual(loaded["model"]["backend"], "onnx")
            self.assertEqual(
                main_config.public_config(path)["resolved"]["weights"],
                str((main_config.PROJECT_ROOT / "models" / "custom").resolve()),
            )

    def test_cli_config_set_and_json(self):
        from moonshadow.cli import main

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "MainConfig.json")
            output = io.StringIO()
            with mock.patch.dict(os.environ, {"MOONSHADOW_MAIN_CONFIG": path}, clear=False):
                with contextlib.redirect_stdout(output):
                    code = main([
                        "config",
                        "--set", "model.weights=@models/from-cli",
                        "--set", "model.thinking=true",
                        "--json",
                    ])
            self.assertEqual(code, 0)
            payload = json.loads(output.getvalue().split("\n", 1)[1])
            self.assertEqual(payload["config"]["model"]["weights"], "@models/from-cli")
            self.assertTrue(payload["config"]["model"]["thinking"])

    def test_apply_to_environment_does_not_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "MainConfig.json")
            config = main_config.load_main_config(path)
            main_config.set_value(config, "model.weights", "@models/configured")
            main_config.set_value(config, "model.backend", "onnx")
            main_config.save_main_config(config, path)
            env = {
                "MOONSHADOW_MAIN_CONFIG": path,
                "MOONSHADOW_LLM_MODEL": "/explicit/model",
                "MOONSHADOW_LLM_BACKEND": "",
                "MOONSHADOW_LLM_THINK": "",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("MOONSHADOW_LLM_BACKEND", None)
                os.environ.pop("MOONSHADOW_LLM_THINK", None)
                _, weights = main_config.apply_to_environment()
                self.assertEqual(weights, str((main_config.PROJECT_ROOT / "models" / "configured").resolve()))
                self.assertEqual(os.environ["MOONSHADOW_LLM_MODEL"], "/explicit/model")
                self.assertEqual(os.environ["MOONSHADOW_LLM_BACKEND"], "onnx")


if __name__ == "__main__":
    unittest.main()
