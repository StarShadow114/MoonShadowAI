#!/usr/bin/env python3
"""Bootstrap the Textual installer (Textual is the only prerequisite).

Usage:
    python3 install.py
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys

TSINGHUA = "https://pypi.tuna.tsinghua.edu.cn/simple"


def ensure_textual(mirror: bool) -> None:
    if importlib.util.find_spec("textual") is not None:
        return
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    if mirror:
        command += ["--index-url", TSINGHUA]
    command.append("textual")
    print("Textual 未安装，先安装它：")
    print("$ " + " ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--official-pypi", action="store_true", help="bootstrap Textual from official PyPI")
    parser.add_argument(
        "--download-weights", action="store_true",
        help="pre-select DeepSeek ONNX weights download (~2.0 GiB, off by default)",
    )
    args = parser.parse_args()
    installed = importlib.util.find_spec("textual") is not None
    if not installed:
        answer = input("是否切换清华大学 PyPI 镜像来安装 Textual？[Y/n] ").strip().lower()
        mirror = answer not in ("n", "no", "否")
        ensure_textual(mirror)
    from moonshadow.installer_tui import run_installer
    run_installer(dry_run=args.dry_run, download_weights=args.download_weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
