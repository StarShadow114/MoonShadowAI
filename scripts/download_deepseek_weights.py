#!/usr/bin/env python3
"""Download DeepSeek-R1-Distill-Qwen-1.5B weights and runtime files.

Two formats are supported:

* default: the original ``model.safetensors`` (about 3.3 GiB) for the optional
  PyTorch backend;
* ``--onnx``: a 4-bit ONNX export (about 2.0 GiB) for the Torch-free ONNX
  Runtime backend.  This is not GGUF and does not use llama.cpp.

The weight files are intentionally ignored by git.  The config/tokenizer files
are fetched too.  Use ``--weights-only`` to skip them for the original format.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request

REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
ONNX_REPO = "onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX"
MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
DEFAULT_DIR = os.path.join("models", "deepseek-r1-distill-qwen-1.5b")
WEIGHT_FILE = "model.safetensors"
ONNX_WEIGHT_FILE = "model_q4.onnx"
SUPPORT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
ONNX_SUPPORT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def human_size(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return "%.1f %s" % (size, unit)
        size /= 1024
    return "%.1f GiB" % size


def download(url: str, target: str) -> None:
    temporary = target + ".part"
    existing = os.path.getsize(temporary) if os.path.exists(temporary) else 0
    headers = {"User-Agent": "MoonShadowAI-v2u-downloader"}
    if existing:
        headers["Range"] = "bytes=%d-" % existing
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing:
            os.replace(temporary, target)
            return
        raise
    mode = "ab" if existing and response.status == 206 else "wb"
    content_length = int(response.headers.get("Content-Length", "0") or "0")
    if mode == "wb":
        existing = 0
    total = content_length + existing
    print("下载 %s" % url)
    print("大小：%s" % (human_size(total) if total else "未知"))
    done = existing
    try:
        with open(temporary, mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if total:
                    print("\r  %5.1f%%  %s / %s" % (done * 100.0 / total, human_size(done), human_size(total)), end="", flush=True)
    except KeyboardInterrupt:
        print("\n已暂停；重新运行会从 .part 继续。")
        raise
    print()
    os.replace(temporary, target)


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 DeepSeek 1.5B 权重（原始 safetensors 或 ONNX）")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--mirror", default=MIRROR)
    parser.add_argument("--out", default=DEFAULT_DIR)
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument(
        "--onnx", action="store_true",
        help="下载无 Torch 的 4-bit ONNX 权重（约 2.0 GiB）",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.onnx:
        repo = ONNX_REPO
        files = list(ONNX_SUPPORT_FILES) + ["onnx/" + ONNX_WEIGHT_FILE]
    else:
        repo = args.repo
        files = [WEIGHT_FILE] if args.weights_only else [WEIGHT_FILE] + list(SUPPORT_FILES)
    for name in files:
        target = os.path.join(args.out, os.path.basename(name))
        if os.path.isfile(target) and os.path.getsize(target) > 0:
            print("已存在：%s（%s）" % (target, human_size(os.path.getsize(target))))
            continue
        url = "%s/%s/resolve/main/%s" % (args.mirror.rstrip("/"), repo, name)
        download(url, target)
    print("权重目录：%s" % os.path.abspath(args.out))
    if args.onnx:
        print("无 Torch 示例：MOONSHADOW_LLM_MODEL=%s python3 moonshadow.py web" % os.path.abspath(args.out))
    else:
        print("加载示例：MOONSHADOW_LLM_MODEL=%s python3 moonshadow.py web" % os.path.abspath(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
