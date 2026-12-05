from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from moonshadow import astrbot_runtime


class AstrBotRuntimeTest(unittest.TestCase):
    def test_runtime_paths_and_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"MOONSHADOW_ASTRBOT_HOME": directory}):
                self.assertEqual(astrbot_runtime.runtime_home(), Path(directory))
                self.assertEqual(astrbot_runtime.site_dir(), Path(directory) / "site-packages")
                self.assertFalse(astrbot_runtime.installed())
        self.assertTrue(astrbot_runtime.VENDORED_WHEEL.is_file())
        self.assertIn("astrbot-4.30.3", astrbot_runtime.VENDORED_WHEEL.name)

    def test_python_requirement(self):
        if sys.version_info < (3, 12):
            with self.assertRaises(RuntimeError):
                astrbot_runtime.check_python()
        else:
            astrbot_runtime.check_python()


if __name__ == "__main__":
    unittest.main()
