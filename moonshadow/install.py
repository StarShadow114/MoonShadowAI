"""Installation / deployment core for the Textual installer."""

from __future__ import annotations

import importlib.util
import json
import os
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TSINGHUA_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
OFFICIAL_INDEX = "https://pypi.org/simple"
CONFIG_DIR = PROJECT_ROOT / "configs"
INSTALL_CONFIG = CONFIG_DIR / "install.json"
INGEST_ENV = CONFIG_DIR / "ingest.env"
DEEPSEEK_DIR = PROJECT_ROOT / "models" / "deepseek-r1-distill-qwen-1.5b"

PROFILES: Dict[str, Dict[str, object]] = {
    "nano": {
        "label": "nano · 0.1M 参数",
        "emb": 32, "hidden": 96, "vocab": 512,
        "seq": 32, "batch": 32, "steps": 2000, "lr": 0.003,
    },
    "v2": {
        "label": "v2 · 0.58M 参数（推荐）",
        "emb": 64, "hidden": 256, "vocab": 1024,
        "seq": 32, "batch": 32, "steps": 5000, "lr": 0.002,
    },
    "v2-large": {
        "label": "v2-large · ~1.2M 参数（较慢）",
        "emb": 64, "hidden": 384, "vocab": 1536,
        "seq": 32, "batch": 24, "steps": 8000, "lr": 0.0015,
    },
}


def index_url(mirror: str, custom: str = "") -> str:
    if mirror == "tsinghua":
        return TSINGHUA_INDEX
    if mirror == "custom":
        return custom.strip() or OFFICIAL_INDEX
    return OFFICIAL_INDEX


def new_ingest_token() -> str:
    return secrets.token_urlsafe(24)


@dataclass
class InstallOptions:
    profile: str = "v2"
    mirror: str = "tsinghua"
    custom_index: str = ""
    install_numpy: bool = False
    install_textual: bool = True
    install_qqbot: bool = True
    build_corpus: bool = True
    download_weights: bool = False
    enable_ingest: bool = True
    ingest_port: int = 8765
    ingest_token: str = field(default_factory=new_ingest_token)
    collected_dir: str = str(PROJECT_ROOT / "data" / "collected")
    dry_run: bool = False


@dataclass
class InstallResult:
    ok: bool
    commands: List[str]
    errors: List[str]
    config_path: str
    ingest_env_path: str
    next_steps: List[str]
    dry_run: bool


def _command_text(command: List[str]) -> str:
    return " ".join(command)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def build_plan(options: InstallOptions) -> Tuple[List[Tuple[str, List[str]]], Dict[str, object]]:
    if options.profile not in PROFILES:
        raise ValueError("unknown profile: " + options.profile)
    profile = PROFILES[options.profile]
    index = index_url(options.mirror, options.custom_index)
    commands: List[Tuple[str, List[str]]] = []

    packages = []
    if options.install_numpy and not _has_module("numpy"):
        packages.append("numpy")
    if options.install_textual and not _has_module("textual"):
        packages.append("textual")
    if options.install_qqbot and not _has_module("botpy"):
        packages.append("qq-botpy")
    if options.download_weights:
        if not _has_module("numpy") and "numpy" not in packages:
            packages.append("numpy")
        if not _has_module("tokenizers"):
            packages.append("tokenizers")
        if not _has_module("onnxruntime"):
            packages.append("onnxruntime")
    if packages:
        commands.append((
            "安装 Python 依赖：" + ", ".join(packages),
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
             "--index-url", index] + packages,
        ))

    if options.build_corpus:
        commands.append((
            "构建训练语料 data/v2_corpus.txt",
            [sys.executable, str(PROJECT_ROOT / "scripts" / "build_corpus.py"),
             "--include-collected"],
        ))

    if options.download_weights:
        commands.append((
            "下载 DeepSeek-R1-Distill-Qwen-1.5B ONNX 权重（约 2.0 GiB，无 Torch）",
            [sys.executable, str(PROJECT_ROOT / "scripts" / "download_deepseek_weights.py"),
             "--onnx", "--out", str(DEEPSEEK_DIR)],
        ))

    train_command = [
        sys.executable, "moonshadow.py", "train",
        "--data", "data/v2_corpus.txt",
        "--out", "checkpoints/moonshadow-v2.json.gz",
        "--compress",
        "--steps", str(profile["steps"]),
        "--batch-size", str(profile["batch"]),
        "--seq-len", str(profile["seq"]),
        "--emb", str(profile["emb"]),
        "--hidden", str(profile["hidden"]),
        "--max-vocab", str(profile["vocab"]),
        "--lr", str(profile["lr"]),
        "--dropout", "0.1",
    ]
    plan = {
        "profile": options.profile,
        "profile_label": profile["label"],
        "mirror": options.mirror,
        "index_url": index,
        "train_command": _command_text(train_command),
        "deepseek": {
            "download_weights": bool(options.download_weights),
            "format": "onnx-q4",
            "backend": "onnxruntime",
            "model_dir": str(DEEPSEEK_DIR),
        },
        "ingest": {
            "enabled": bool(options.enable_ingest),
            "port": int(options.ingest_port),
            "collected_dir": options.collected_dir,
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return commands, plan


def _run_stream(command: List[str], log: Callable[[str], None], env: Optional[dict] = None) -> int:
    log("$ " + _command_text(command))
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        log(line.rstrip())
    return process.wait()


def run_install(
    options: InstallOptions,
    log: Callable[[str], None],
) -> InstallResult:
    log("MoonShadowAI v2 / 安装与部署")
    log("项目目录: %s" % PROJECT_ROOT)
    plan_commands, plan = build_plan(options)
    errors: List[str] = []
    commands_text = [_command_text(command) for _, command in plan_commands]
    commands_text.append(plan["train_command"])

    log("模型配置: %s" % plan["profile_label"])
    log("PyPI 源: %s" % plan["index_url"])
    log("")

    if options.dry_run:
        for label, command in plan_commands:
            log("[dry-run] %s" % label)
            log("[dry-run] $ " + _command_text(command))
        log("[dry-run] 将写入 %s" % INSTALL_CONFIG)
        log("[dry-run] 将写入 %s" % INGEST_ENV)
        log("[dry-run] 训练命令: " + plan["train_command"])
        return InstallResult(
            ok=True, commands=commands_text, errors=[], dry_run=True,
            config_path=str(INSTALL_CONFIG), ingest_env_path=str(INGEST_ENV),
            next_steps=["python3 moonshadow.py tui", plan["train_command"]],
        )

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    Path(options.collected_dir).mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    for label, command in plan_commands:
        log("")
        log("== " + label + " ==")
        code = _run_stream(command, log, env)
        if code != 0:
            errors.append("%s 失败，退出码 %d" % (label, code))
            log("失败，退出码 %d" % code)
            break

    INSTALL_CONFIG.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    log("")
    log("配置已写入: %s" % INSTALL_CONFIG)

    if options.enable_ingest:
        INGEST_ENV.write_text(
            "MOONSHADOW_INGEST_TOKEN=%s\nMOONSHADOW_INGEST_PORT=%d\n"
            "MOONSHADOW_COLLECTED_DIR=%s\n"
            % (options.ingest_token, options.ingest_port, options.collected_dir),
            encoding="utf-8",
        )
        try:
            INGEST_ENV.chmod(0o600)
        except OSError:
            pass
        log("语料服务配置已写入: %s" % INGEST_ENV)
        log("启动: set -a; . %s; set +a; python3 moonshadow.py ingest"
            % INGEST_ENV)

    if options.download_weights and not errors:
        try:
            from .main_config import (
                load_main_config,
                save_main_config,
                set_value,
            )

            target = DEEPSEEK_DIR.resolve()
            try:
                weights_value = "@" + target.relative_to(PROJECT_ROOT.resolve()).as_posix()
            except ValueError:
                weights_value = str(target)
            config = load_main_config()
            set_value(config, "model.weights", weights_value)
            set_value(config, "model.backend", "auto")
            saved = save_main_config(config)
            log("主配置已更新: %s（model.weights=%s）" % (saved, weights_value))
        except Exception as exc:  # pragma: no cover - optional config write
            log("警告：写入 MainConfig 失败：%s" % exc)

    next_steps = []
    if options.build_corpus:
        next_steps.append("python3 scripts/build_corpus.py --include-collected")
    next_steps.append("python3 moonshadow.py train ...（完整命令见配置）")
    next_steps.append("python3 moonshadow.py tui")
    if options.enable_ingest:
        next_steps.append("python3 moonshadow.py ingest  # 可选：QQ 语料接收")
    if options.download_weights:
        next_steps.append("python3 moonshadow.py web  # MainConfig 已指向下载的权重")
    else:
        next_steps.append("python3 moonshadow.py web  # 打开控制台，QQ 页签配置官方机器人")

    ok = not errors
    log("")
    log("部署完成。" if ok else "部署未完全成功，请查看上面的错误。")
    return InstallResult(
        ok=ok, commands=commands_text, errors=errors, dry_run=False,
        config_path=str(INSTALL_CONFIG), ingest_env_path=str(INGEST_ENV),
        next_steps=next_steps,
    )
