#!/usr/bin/env python3
"""MoonShadowAI installer.

Two modes:

* no flags: bootstrap the Textual installer (the old behaviour);
* ``--download-weights``: download DeepSeek weights directly, install the
  runtime dependencies, update ``config/MainConfig.json`` and exit.  This mode
  does not require Textual.

Examples::

    python3 install.py --download-weights
    python3 install.py --download-weights --weights-format original
    python3 install.py --download-weights --no-deps --weights-dir @models/ds
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TSINGHUA = "https://pypi.tuna.tsinghua.edu.cn/simple"
DEFAULT_WEIGHTS_DIR = "@models/deepseek-r1-distill-qwen-1.5b"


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


def resolve_project_path(value: str) -> Path:
    """Resolve a path where ``@`` means the project root."""
    text = str(value or "").strip()
    if text.startswith("@"):
        return (PROJECT_ROOT / text[1:].lstrip("/\\")).resolve()
    path = Path(os.path.expanduser(text))
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _run(command: list[str]) -> int:
    print("$ " + " ".join(command))
    return subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode


def _ensure_runtime_deps(official: bool) -> bool:
    """Install the Torch-free ONNX runtime deps if they are missing."""
    missing = [
        name for name in ("numpy", "tokenizers", "onnxruntime")
        if importlib.util.find_spec(name) is None
    ]
    if not missing:
        return True
    index = "https://pypi.org/simple" if official else TSINGHUA
    command = [
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "--index-url", index,
    ] + missing
    return _run(command) == 0


def _write_weights_config(weights_dir: Path, backend: str = "auto") -> None:
    """Point MainConfig at the downloaded weights (portable @ path when possible)."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from moonshadow.main_config import (
        load_main_config,
        save_main_config,
        set_value,
        config_path,
    )

    try:
        relative = weights_dir.resolve().relative_to(PROJECT_ROOT.resolve())
        value = "@" + relative.as_posix()
    except ValueError:
        value = str(weights_dir.resolve())
    config = load_main_config()
    set_value(config, "model.weights", value)
    set_value(config, "model.backend", backend)
    saved = save_main_config(config)
    print("")
    print("已更新主配置: %s" % saved)
    print("  model.weights = %s" % value)
    print("  model.backend = %s" % backend)


def download_weights(args: argparse.Namespace) -> int:
    if args.weights_format not in ("onnx", "original"):
        print("error: --weights-format 必须是 onnx 或 original", file=sys.stderr)
        return 2
    weights_dir = resolve_project_path(args.weights_dir)
    script = PROJECT_ROOT / "scripts" / "download_deepseek_weights.py"
    if not script.is_file():
        print("error: 找不到下载脚本 %s" % script, file=sys.stderr)
        return 2

    command = [
        sys.executable, str(script),
        "--out", str(weights_dir),
    ]
    if args.weights_format == "onnx":
        command.append("--onnx")
    if args.mirror:
        command += ["--mirror", args.mirror]

    if args.dry_run:
        if args.weights_format == "onnx" and not args.no_deps:
            print("[dry-run] 将安装缺少的 onnxruntime/tokenizers/numpy")
        print("[dry-run] 权重目录: %s" % weights_dir)
        print("[dry-run] $ " + " ".join(command))
        print("[dry-run] 之后写入 %s 的 model.weights" % "config/MainConfig.json")
        return 0

    if args.weights_format == "onnx" and not args.no_deps:
        if not _ensure_runtime_deps(official=args.official_pypi):
            print("error: 安装 onnxruntime/tokenizers 失败", file=sys.stderr)
            return 2

    code = _run(command)
    if code != 0:
        print("error: 权重下载失败，退出码 %d" % code, file=sys.stderr)
        return code
    if args.weights_format == "onnx":
        model_file = weights_dir / "model_q4.onnx"
        if not model_file.is_file():
            print("error: 下载完成但缺少 %s" % model_file, file=sys.stderr)
            return 2
    else:
        model_file = weights_dir / "model.safetensors"
        if not model_file.is_file():
            print("error: 下载完成但缺少 %s" % model_file, file=sys.stderr)
            return 2

    _write_weights_config(weights_dir, backend="auto")
    print("")
    print("权重已就绪：%s" % model_file)
    print("启动 Web 控制台：python3 moonshadow.py web")
    if args.weights_format == "original":
        print("原始 safetensors 需要 PyTorch：python3 -m pip install torch transformers safetensors")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MoonShadowAI 安装器 / 权重下载器")
    parser.add_argument("--dry-run", action="store_true", help="show the plan without changing anything")
    parser.add_argument("--official-pypi", action="store_true", help="bootstrap Textual / install deps from official PyPI")
    parser.add_argument(
        "--download-weights", action="store_true",
        help="直接下载 DeepSeek 权重、安装 ONNX 运行依赖并更新 MainConfig（不打开 TUI）",
    )
    parser.add_argument(
        "--weights-format", choices=["onnx", "original"], default="onnx",
        help="onnx=4-bit ONNX（默认，无 Torch）；original=原始 safetensors",
    )
    parser.add_argument(
        "--weights-dir", default=DEFAULT_WEIGHTS_DIR,
        help="权重目录（默认 @models/deepseek-r1-distill-qwen-1.5b；@ 表示项目根）",
    )
    parser.add_argument("--mirror", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
                        help="权重镜像，默认读取 HF_ENDPOINT 或 hf-mirror.com")
    parser.add_argument("--no-deps", action="store_true", help="只下载文件，不安装 onnxruntime/tokenizers")
    parser.add_argument(
        "--installer", action="store_true",
        help="打开 Textual 安装器（可与 --download-weights 组合，预先勾选权重下载）",
    )
    args = parser.parse_args()

    if args.download_weights and not args.installer:
        return download_weights(args)

    installed = importlib.util.find_spec("textual") is not None
    if not installed:
        if not sys.stdin.isatty():
            print("error: Textual 未安装，且当前不是交互终端。", file=sys.stderr)
            print("  安装 Textual：python3 -m pip install textual", file=sys.stderr)
            print("  或只下载权重：python3 install.py --download-weights", file=sys.stderr)
            return 2
        answer = input("是否切换清华大学 PyPI 镜像来安装 Textual？[Y/n] ").strip().lower()
        mirror = answer not in ("n", "no", "否")
        ensure_textual(mirror)
    from moonshadow.installer_tui import run_installer
    run_installer(dry_run=args.dry_run, download_weights=args.download_weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
