"""Tests for installer planning and the Textual install wizard."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from unittest import mock

from moonshadow.install import InstallOptions, _command_text, build_plan, run_install


class InstallerCoreTest(unittest.TestCase):
    def test_dry_run_does_not_install_or_write(self):
        logs = []
        with tempfile.TemporaryDirectory() as directory:
            options = InstallOptions(
                profile="v2", mirror="tsinghua", dry_run=True,
                collected_dir=directory, ingest_token="token",
            )
            result = run_install(options, logs.append)
        self.assertTrue(result.ok)
        self.assertTrue(result.dry_run)
        self.assertTrue(any("清华" in line or "tuna" in line for line in logs))
        self.assertTrue(any("5000" in line for line in logs))

    def test_numpy_is_optional(self):
        with mock.patch("moonshadow.install._has_module", return_value=False):
            commands, _ = build_plan(InstallOptions(install_numpy=False, install_qqbot=False))
            labels = " ".join(label for label, _ in commands)
            self.assertNotIn("numpy", labels)
            commands, _ = build_plan(InstallOptions(install_numpy=True, install_qqbot=False))
            labels = " ".join(label for label, _ in commands)
            self.assertIn("numpy", labels)

    def test_qqbot_dependency_is_optional(self):
        with mock.patch("moonshadow.install._has_module", return_value=False):
            commands, _ = build_plan(InstallOptions(install_numpy=False, install_qqbot=True))
            packages = " ".join(label for label, _ in commands)
            self.assertIn("qq-botpy", packages)
            commands, _ = build_plan(InstallOptions(install_numpy=False, install_qqbot=False))
            packages = " ".join(label for label, _ in commands)
            self.assertNotIn("qq-botpy", packages)

    def test_deepseek_weights_are_optional(self):
        commands, plan = build_plan(InstallOptions(download_weights=False, install_qqbot=False))
        self.assertNotIn("DeepSeek", " ".join(label for label, _ in commands))
        self.assertFalse(plan["deepseek"]["download_weights"])
        commands, plan = build_plan(InstallOptions(download_weights=True, install_qqbot=False))
        labels = " ".join(label for label, _ in commands)
        self.assertIn("DeepSeek", labels)
        command_text = " ".join(_command_text(command) for _, command in commands)
        self.assertIn("download_deepseek_weights.py", command_text)
        self.assertIn("--onnx", command_text)
        self.assertTrue(plan["deepseek"]["download_weights"])

    def test_root_installer_download_dry_run(self):
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                str(root / "install.py"),
                "--download-weights",
                "--dry-run",
                "--weights-dir", "@models/installer-test",
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("download_deepseek_weights.py", result.stdout)
        self.assertIn("--onnx", result.stdout)
        self.assertIn("models/installer-test", result.stdout)

    def test_custom_mirror_requires_url(self):
        options = InstallOptions(profile="v2", mirror="custom", custom_index="")
        commands, plan = build_plan(options)
        self.assertEqual(plan["index_url"], "https://pypi.org/simple")
        self.assertIsInstance(commands, list)


@unittest.skipUnless(importlib.util.find_spec("textual"), "Textual is not installed")
class InstallerTUITest(unittest.IsolatedAsyncioTestCase):
    async def test_confirm_and_dry_run(self):
        from textual.widgets import RichLog, Static

        from moonshadow.installer_tui import InstallerApp

        app = InstallerApp(dry_run=True)
        async with app.run_test(size=(100, 36)) as pilot:
            await pilot.pause()
            await pilot.click("#install")
            await pilot.pause(0.1)
            self.assertEqual(type(app.screen).__name__, "ConfirmScreen")
            await pilot.click("#confirm-yes")
            for _ in range(40):
                await pilot.pause(0.05)
                if not app._installing:
                    break
            self.assertFalse(app._installing)
            self.assertIn("部署完成", str(app.query_one("#status", Static).content))
            self.assertIn("train", str(app.query_one("#log", RichLog).lines))


if __name__ == "__main__":
    unittest.main()
