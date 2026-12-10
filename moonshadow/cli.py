"""Command line interface for MoonShadowAI-v1-fast."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

from . import __version__, backend

_V2_CHECKPOINT = os.path.join("checkpoints", "moonshadow-v2.json.gz")
_V1_CHECKPOINT = os.path.join("checkpoints", "moonshadow-v1-fast.json")
DEFAULT_CHECKPOINT = _V2_CHECKPOINT if os.path.isfile(_V2_CHECKPOINT) else _V1_CHECKPOINT
DEFAULT_DATA = (os.path.join("data", "v2_corpus.txt")
                if os.path.isfile(os.path.join("data", "v2_corpus.txt"))
                else os.path.join("data", "xiyouji_excerpt.txt"))


def _add_backend_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=["auto", "numpy", "pure"],
        default=os.environ.get("MOONSHADOW_BACKEND", "auto"),
        help="compute backend (default: auto; pure-python needs no dependencies)",
    )


def _activate_backend(name: str) -> bool:
    try:
        backend.set_backend(name)
    except Exception as exc:
        print("backend error: %s" % (exc,), file=sys.stderr)
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moonshadow.py",
        description="MoonShadowAI-v1-fast - Arm32-friendly tiny neural language model",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---------------------------------------------------------------- train
    train_parser = subparsers.add_parser("train", help="train a model on a UTF-8 text file")
    _add_backend_argument(train_parser)
    train_parser.add_argument("--data", default=DEFAULT_DATA, help="training corpus (.txt)")
    train_parser.add_argument("--out", default=None, help="output checkpoint (default: demo or <resume>-finetuned)")
    train_parser.add_argument("--steps", type=int, default=2000)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--seq-len", type=int, default=32, help="BPTT sequence length")
    train_parser.add_argument("--emb", type=int, default=32)
    train_parser.add_argument("--hidden", type=int, default=96)
    train_parser.add_argument("--max-vocab", type=int, default=512)
    train_parser.add_argument("--lr", type=float, default=3e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--val-ratio", type=float, default=0.1)
    train_parser.add_argument("--eval-every", type=int, default=250)
    train_parser.add_argument("--log-every", type=int, default=100)
    train_parser.add_argument("--grad-clip", type=float, default=1.0)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--resume", default=None, metavar="CHECKPOINT",
                              help="continue training / fine-tune from a checkpoint")
    train_parser.add_argument("--compress", action="store_true", help="write gzip checkpoint")
    train_parser.add_argument("--quiet", action="store_true")

    # ------------------------------------------------------------- generate
    generate_parser = subparsers.add_parser("generate", help="continue a prompt")
    _add_backend_argument(generate_parser)
    generate_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)
    generate_parser.add_argument("--prompt", default="却说")
    generate_parser.add_argument("--tokens", type=int, default=120)
    generate_parser.add_argument("--temperature", type=float, default=0.8)
    generate_parser.add_argument("--top-k", type=int, default=20)
    generate_parser.add_argument("--top-p", type=float, default=1.0,
                                 help="nucleus sampling threshold, (0, 1]")
    generate_parser.add_argument("--repetition-penalty", type=float, default=1.05)
    generate_parser.add_argument("--seed", type=int, default=7)
    generate_parser.add_argument("--stream", action="store_true", help="print as it is generated")

    # ----------------------------------------------------------------- chat
    chat_parser = subparsers.add_parser("chat", help="instruction chat shell")
    _add_backend_argument(chat_parser)
    chat_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)
    chat_parser.add_argument("--tokens", type=int, default=120)
    chat_parser.add_argument("--temperature", type=float, default=0.8)
    chat_parser.add_argument("--top-k", type=int, default=20)
    chat_parser.add_argument("--top-p", type=float, default=1.0)
    chat_parser.add_argument("--seed", type=int, default=7)
    chat_parser.add_argument("--mode", choices=["assistant", "story"], default="assistant")

    # ------------------------------------------------------------------ tui
    tui_parser = subparsers.add_parser("tui", help="Textual terminal chat UI")
    _add_backend_argument(tui_parser)
    tui_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)
    tui_parser.add_argument("--tokens", type=int, default=120)
    tui_parser.add_argument("--temperature", type=float, default=0.8)
    tui_parser.add_argument("--top-k", type=int, default=20)
    tui_parser.add_argument("--top-p", type=float, default=1.0)
    tui_parser.add_argument("--seed", type=int, default=7)
    tui_parser.add_argument("--mode", choices=["assistant", "story"], default="assistant")

    # ---------------------------------------------------------------- bench
    bench_parser = subparsers.add_parser("bench", help="measure decode speed on this device")
    _add_backend_argument(bench_parser)
    bench_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)
    bench_parser.add_argument("--tokens", type=int, default=64)
    bench_parser.add_argument("--prompt", default="却说")
    bench_parser.add_argument("--temperature", type=float, default=0.8)
    bench_parser.add_argument("--top-k", type=int, default=20)
    bench_parser.add_argument("--top-p", type=float, default=1.0)

    # ---------------------------------------------------------------- config
    config_parser = subparsers.add_parser(
        "config",
        help="show or edit config/MainConfig.json (model weights path)",
    )
    config_parser.add_argument("--path", action="store_true", help="print the config file path")
    config_parser.add_argument("--show", action="store_true", help="print the current config")
    config_parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    config_parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set a dotted key, e.g. model.weights=@models/foo (repeatable)",
    )
    config_parser.add_argument("--weights", default=None, help="set model.weights")
    config_parser.add_argument(
        "--backend",
        choices=["auto", "onnx", "torch", "numpy"],
        default=None,
        help="set model.backend",
    )
    config_parser.add_argument("--thinking", action="store_true", default=None, help="set model.thinking=true")
    config_parser.add_argument("--no-thinking", action="store_true", default=None, help="set model.thinking=false")
    config_parser.add_argument("--yes", action="store_true", help="do not prompt; write changes directly")

    # --------------------------------------------------------------- install
    install_parser = subparsers.add_parser("install", help="Textual installer / deployment wizard")
    install_parser.add_argument("--dry-run", action="store_true", help="show the plan without changing anything")

    # ------------------------------------------------------------------ web
    web_parser = subparsers.add_parser("web", help="local web console (chat, model, corpus)")
    _add_backend_argument(web_parser)
    web_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)
    web_parser.add_argument("--llm-model", default=os.environ.get("MOONSHADOW_LLM_MODEL", ""),
                            help="DeepSeek 原始权重目录（model.safetensors）")
    web_parser.add_argument("--llm-device", default=os.environ.get("MOONSHADOW_LLM_DEVICE", "cpu"),
                            help="DeepSeek 推理设备，默认 cpu")
    web_parser.add_argument("--host", default="127.0.0.1")
    web_parser.add_argument("--port", type=int, default=6185,
                            help="listen port (default: 6185; 0 = random free port)")
    web_parser.add_argument("--token", default=os.environ.get("MOONSHADOW_WEB_TOKEN", ""),
                            help="access token; required when binding a non-loopback host")
    web_parser.add_argument("--open", action="store_true", help="open the console in a browser")
    web_parser.add_argument(
        "--light", action="store_true",
        help="忽略 MainConfig 中的本地大模型，直接用轻量 GRU/指令层启动网页",
    )
    web_parser.add_argument("--qq", action="store_true",
                            help="enable QQ official bot (qq-botpy) if credentials are saved")
    web_parser.add_argument("--qq-appid", default=os.environ.get("MOONSHADOW_QQ_APPID", ""),
                            help="QQ Open Platform AppID")
    web_parser.add_argument("--qq-secret", default=os.environ.get("MOONSHADOW_QQ_SECRET", ""),
                            help="QQ Open Platform AppSecret")
    web_parser.add_argument("--qq-sandbox", action="store_true",
                            default=os.environ.get("MOONSHADOW_QQ_SANDBOX", "").lower() in ("1", "true", "yes", "on"),
                            help="connect to the QQ sandbox environment")
    web_parser.add_argument("--qq-config",
                            default=os.environ.get("MOONSHADOW_QQ_CONFIG", "configs/qq.json"),
                            help="saved QQ settings path (secrets, chmod 600)")

    # ---------------------------------------------------------------- ingest
    ingest_parser = subparsers.add_parser("ingest", help="opt-in corpus ingest API for chat adapters")
    ingest_parser.add_argument("--host", default="127.0.0.1")
    ingest_parser.add_argument("--port", type=int, default=8765)
    ingest_parser.add_argument("--token", default=None, help="Bearer token (generated if omitted)")
    ingest_parser.add_argument("--data-file", default=os.path.join("data", "collected", "messages.jsonl"))
    ingest_parser.add_argument("--salt", default=None, help="salt for hashing sender/group ids")

    # ----------------------------------------------------------------- eval
    eval_parser = subparsers.add_parser("eval", help="measure validation loss / perplexity")
    _add_backend_argument(eval_parser)
    eval_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)
    eval_parser.add_argument("--data", default=DEFAULT_DATA)
    eval_parser.add_argument("--val-ratio", type=float, default=0.1)
    eval_parser.add_argument("--seq-len", type=int, default=32)
    eval_parser.add_argument("--samples", type=int, default=0,
                             help="also generate N sample continuations")
    eval_parser.add_argument("--prompt", default="却说")
    eval_parser.add_argument("--temperature", type=float, default=0.8)
    eval_parser.add_argument("--top-k", type=int, default=20)
    eval_parser.add_argument("--top-p", type=float, default=1.0)
    eval_parser.add_argument("--seed", type=int, default=7)

    # ---------------------------------------------------------------- doctor
    doctor_parser = subparsers.add_parser("doctor", help="check the local environment")
    _add_backend_argument(doctor_parser)

    # ----------------------------------------------------------------- info
    info_parser = subparsers.add_parser("info", help="show checkpoint details")
    _add_backend_argument(info_parser)
    info_parser.add_argument("--model", default=DEFAULT_CHECKPOINT)

    return parser


def _load_model(path: str):
    from .model import NeuralLM

    return NeuralLM.load(path)


def command_train(args: argparse.Namespace) -> int:
    from .trainer import train

    out_path = args.out
    if not out_path:
        if args.resume:
            if args.resume.endswith(".json.gz"):
                out_path = args.resume[:-8] + "-finetuned.json.gz"
            else:
                root, extension = os.path.splitext(args.resume)
                out_path = root + "-finetuned" + extension
        else:
            out_path = DEFAULT_CHECKPOINT
    start = time.time()
    result = train(
        data_path=args.data,
        out_path=out_path,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        emb_dim=args.emb,
        hidden_dim=args.hidden,
        max_vocab=args.max_vocab,
        lr=args.lr,
        seed=args.seed,
        val_ratio=args.val_ratio,
        eval_every=args.eval_every,
        log_every=args.log_every,
        grad_clip=args.grad_clip,
        compress=args.compress,
        quiet=args.quiet,
        dropout=args.dropout,
        resume_from=args.resume,
    )
    if args.quiet:
        print("checkpoint: %s" % result["checkpoint"])
        print("parameters: %d | vocab: %d | backend: %s | %.1fs" % (
            result["parameters"], result["vocab_size"], result["backend"],
            time.time() - start))
    return 0


def command_generate(args: argparse.Namespace) -> int:
    from .generate import generate

    model = _load_model(args.model)
    if args.tokens < 0:
        raise ValueError("--tokens must be >= 0")
    if args.stream:
        print(args.prompt, end="", flush=True)
        previous = [""]

        def stream(text: str) -> None:
            chunk = text[len(previous[0]):]
            previous[0] = text
            sys.stdout.write(chunk)
            sys.stdout.flush()

        generate(
            model,
            model.tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            stream=stream,
        )
        print()
    else:
        text = generate(
            model,
            model.tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )
        print(args.prompt + text)
    return 0


def command_chat(args: argparse.Namespace) -> int:
    from .assistant import CAPABILITIES, create_assistant
    from .generate import generate

    model = _load_model(args.model)
    from .main_config import apply_to_environment

    apply_to_environment()
    assistant = create_assistant()
    mode = args.mode
    temperature = args.temperature
    top_k = args.top_k
    top_p = args.top_p
    tokens = args.tokens
    print("MoonShadowAI-v1-fast / 指令对话")
    print("本地模式只处理有限指令；配置 MOONSHADOW_API_* 后可使用外部模型。")
    print("当前模式: %s | 引擎: %s" % (mode, assistant.describe()))
    print("输入 /help 查看命令，/mode story 切换续写，/exit 退出。\n")
    turn = 0
    while True:
        try:
            prompt = input("你 > ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        stripped = prompt.strip()
        if not stripped:
            continue
        if stripped in ("/exit", "/quit"):
            break
        if stripped == "/help":
            print(CAPABILITIES)
            continue
        if stripped.startswith("/mode"):
            parts = stripped.split(maxsplit=1)
            if len(parts) == 1:
                print("当前模式:", mode)
                continue
            requested = parts[1].strip()
            if requested not in ("assistant", "story"):
                print("模式必须是 assistant 或 story。")
                continue
            mode = requested
            print("已切换到 %s 模式。" % mode)
            continue
        if stripped == "/stats":
            print("模型: %s | 模式: %s | 引擎: %s" % (
                args.model, mode, assistant.describe()))
            continue
        if stripped.startswith("/temp "):
            try:
                temperature = float(stripped.split(maxsplit=1)[1])
            except ValueError:
                print("温度需要是数字")
            continue
        if stripped.startswith("/topk "):
            try:
                top_k = int(stripped.split(maxsplit=1)[1])
            except ValueError:
                print("top-k 需要是整数")
            continue
        if stripped.startswith("/topp "):
            try:
                top_p = float(stripped.split(maxsplit=1)[1])
                if top_p <= 0.0 or top_p > 1.0:
                    raise ValueError
            except ValueError:
                print("top-p 需要是 (0, 1] 之间的数字")
            continue
        if stripped.startswith("/tokens "):
            try:
                tokens = int(stripped.split(maxsplit=1)[1])
            except ValueError:
                print("tokens 需要是整数")
            continue
        if stripped.startswith("/seed "):
            try:
                args.seed = int(stripped.split(maxsplit=1)[1])
            except ValueError:
                print("seed 需要是整数")
            continue

        turn += 1
        if mode == "assistant":
            try:
                print("影 > " + assistant.respond(stripped))
            except Exception as exc:
                print("影 > 出错了：%s" % (exc,))
            print()
            continue

        print("影 > ", end="", flush=True)
        previous = [""]

        def stream(text: str) -> None:
            chunk = text[len(previous[0]):]
            previous[0] = text
            sys.stdout.write(chunk)
            sys.stdout.flush()

        try:
            generate(
                model,
                model.tokenizer,
                prompt=stripped,
                max_new_tokens=max(0, tokens),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=1.05,
                seed=args.seed + turn,
                stream=stream,
            )
        except Exception as exc:
            print("\n生成失败: %s" % (exc,))
            continue
        print("\n")
    return 0

def command_tui(args: argparse.Namespace) -> int:
    from .main_config import apply_to_environment

    apply_to_environment()
    try:
        from .tui import run_tui
    except ImportError:
        print(
            "error: Textual 未安装。请运行：python3 -m pip install textual",
            file=sys.stderr,
        )
        return 2
    run_tui(
        args.model,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=args.tokens,
        seed=args.seed,
        mode=args.mode,
    )
    return 0


def command_bench(args: argparse.Namespace) -> int:
    from .generate import benchmark

    model = _load_model(args.model)
    # Warm up the allocator / caches before timing.
    benchmark(model, model.tokenizer, prompt=args.prompt, tokens=2,
              temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    stats = benchmark(
        model,
        model.tokenizer,
        prompt=args.prompt,
        tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print("MoonShadowAI-v1-fast / benchmark")
    print("  backend       : %s" % backend.backend_name())
    print("  parameters    : %d" % model.param_count)
    print("  tokens        : %d" % stats["tokens"])
    print("  time          : %.3f s" % stats["seconds"])
    print("  speed         : %.2f tok/s (%.1f ms/token)" % (
        stats["tokens_per_second"], stats["milliseconds_per_token"]))
    return 0


def _config_value(text: str):
    """Parse a CLI config value as JSON when possible, else keep text."""
    import json

    value = str(text).strip()
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def command_config(args: argparse.Namespace) -> int:
    import json

    from .main_config import (
        apply_to_environment,
        get_value,
        load_main_config,
        public_config,
        resolve_path,
        save_main_config,
        set_value,
        config_path,
    )

    path = config_path()
    if args.path:
        print(path)
        return 0

    config = load_main_config()
    changed = False
    if args.weights is not None:
        set_value(config, "model.weights", str(args.weights).strip())
        changed = True
    if args.backend is not None:
        set_value(config, "model.backend", args.backend)
        changed = True
    if args.thinking:
        set_value(config, "model.thinking", True)
        changed = True
    if args.no_thinking:
        set_value(config, "model.thinking", False)
        changed = True
    for item in args.set:
        if "=" not in item:
            raise ValueError("--set 需要 KEY=VALUE 格式：%s" % item)
        key, value = item.split("=", 1)
        set_value(config, key.strip(), _config_value(value))
        changed = True

    interactive = (
        not changed
        and not args.show
        and not args.json
        and not args.yes
        and sys.stdin.isatty()
    )
    if interactive:
        print("MainConfig: %s" % path)
        raw_weights = str(get_value(config, "model.weights", "") or "")
        print("模型权重路径: %s" % (raw_weights or "(未设置)"))
        print("@ 表示项目根目录；留空保持当前值。")
        try:
            weights = input("模型权重路径: ").strip()
            if weights:
                set_value(config, "model.weights", weights)
                changed = True
            backend = input("后端 [auto/onnx/torch/numpy，留空不改]: ").strip()
            if backend:
                if backend not in ("auto", "onnx", "torch", "numpy"):
                    raise ValueError("后端必须是 auto/onnx/torch/numpy")
                set_value(config, "model.backend", backend)
                changed = True
        except EOFError:
            pass

    if changed:
        saved = save_main_config(config)
        print("已保存: %s" % saved)
    elif not args.show and not args.json and not interactive:
        print("配置未改动: %s" % path)

    if args.show or args.json or changed or not interactive:
        view = public_config()
        if args.json:
            print(json.dumps(view, ensure_ascii=False, indent=2))
        else:
            print("配置文件: %s" % view["path"])
            print("模型权重: %s" % (view["resolved"]["weights"] or "(未设置)"))
            print("权重存在: %s" % ("是" if view["resolved"]["weights_exists"] else "否"))
            print("后端    : %s" % (get_value(view["config"], "model.backend", "auto")))
            print("思考块  : %s" % ("开启" if get_value(view["config"], "model.thinking", False) else "关闭"))
    return 0


def command_install(args: argparse.Namespace) -> int:
    try:
        from .installer_tui import run_installer
    except ImportError:
        print("error: Textual 未安装。请先运行：python3 install.py", file=sys.stderr)
        return 2
    run_installer(dry_run=args.dry_run)
    return 0


def command_web(args: argparse.Namespace) -> int:
    import secrets

    from .web import serve

    if getattr(args, "llm_model", ""):
        os.environ["MOONSHADOW_LLM_MODEL"] = args.llm_model
    if getattr(args, "llm_device", ""):
        os.environ["MOONSHADOW_LLM_DEVICE"] = args.llm_device
    from .main_config import apply_to_environment, load_main_config

    if getattr(args, "light", False):
        os.environ.pop("MOONSHADOW_LLM_MODEL", None)
        os.environ.pop("MOONSHADOW_LLM_BACKEND", None)
        config = load_main_config()
        model_section = config.get("model")
        if isinstance(model_section, dict):
            model_section["weights"] = ""
        apply_to_environment(config)
    else:
        apply_to_environment()
    if args.port < 0 or args.port > 65535:
        raise ValueError("--port must be in 0..65535")
    token = (args.token or "").strip()
    if not token and args.host not in ("127.0.0.1", "localhost", "::1"):
        token = secrets.token_urlsafe(18)
        print("远程访问已启用，自动生成 token: %s" % token)
    model = _load_model(args.model)

    from .qqbot import QQBotConfig

    qq_config = None
    qq_app_id = (args.qq_appid or "").strip()
    qq_secret = (args.qq_secret or "").strip()
    if qq_app_id or qq_secret:
        if not (qq_app_id and qq_secret):
            raise ValueError("--qq-appid 和 --qq-secret 必须同时提供。")
        qq_config = QQBotConfig.from_values(
            app_id=qq_app_id,
            app_secret=qq_secret,
            sandbox=args.qq_sandbox,
            enabled=True,
        )

    return serve(
        model,
        model_path=args.model,
        host=args.host,
        port=args.port,
        token=token,
        open_browser=args.open,
        qq_config=qq_config,
        qq_config_path=args.qq_config,
    )


def command_ingest(args: argparse.Namespace) -> int:
    from .ingest import IngestServer, new_token

    token = args.token or new_token()
    server = IngestServer(
        host=args.host,
        port=args.port,
        token=token,
        data_file=args.data_file,
        salt=args.salt,
    )
    print("MoonShadow 语料接收服务（仅本地，需显式 consent=true）")
    print("  endpoint: http://%s:%d/v1/ingest" % (args.host, args.port))
    print("  token   : %s" % token)
    print("  data    : %s" % args.data_file)
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    finally:
        server.stop()
    return 0


def command_eval(args: argparse.Namespace) -> int:
    import math

    from .generate import generate
    from .tokenizer import UNK_ID
    from .trainer import evaluate, read_corpus, split_corpus

    model = _load_model(args.model)
    raw_text = read_corpus(args.data)
    _, val_text = split_corpus(raw_text, args.val_ratio)
    if not val_text:
        raise ValueError("validation split is empty; use a lower --val-ratio")
    val_ids = model.tokenizer.encode(val_text)
    loss = evaluate(model, val_ids, seq_len=args.seq_len)
    if not math.isfinite(loss):
        raise ValueError("validation text is too short for the chosen seq_len")
    unknown = sum(1 for token_id in val_ids if token_id == UNK_ID)
    print("MoonShadowAI-v1-fast / evaluation")
    print("  checkpoint    : %s" % args.model)
    print("  backend       : %s" % backend.backend_name())
    print("  corpus        : %s" % args.data)
    print("  val chars     : %d" % len(val_text))
    print("  val loss      : %.4f" % loss)
    print("  perplexity    : %.2f" % math.exp(min(loss, 20.0)))
    if unknown:
        print("  OOV chars     : %d (%.1f%%)" % (unknown, 100.0 * unknown / len(val_ids)))
    if args.samples > 0:
        for index in range(args.samples):
            text = generate(
                model,
                model.tokenizer,
                prompt=args.prompt,
                max_new_tokens=80,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=1.05,
                seed=args.seed + index,
            )
            print("  sample %d      : %s%s" % (index + 1, args.prompt, text))
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    import importlib.util
    import platform

    print("MoonShadowAI-v1-fast / doctor")
    print("  python        : %s" % platform.python_version())
    print("  platform      : %s %s" % (platform.system(), platform.machine()))
    print("  backend       : %s" % backend.backend_name())
    print("  numpy         : %s" % ("yes" if importlib.util.find_spec("numpy") else "no"))
    print("  textual       : %s" % ("yes" if importlib.util.find_spec("textual") else "no"))
    for path in (
        "checkpoints/moonshadow-v2.json.gz",
        "checkpoints/moonshadow-v1-fast.json",
        "data/v2_corpus.txt",
        "data/xiyouji_full.txt",
        "data/poetry_subset.txt",
        "data/collected/messages.jsonl",
        "configs/install.json",
        os.path.join("moonshadow", "webui", "index.html"),
    ):
        print("  %-29s %s" % (path + ":", "yes" if os.path.exists(path) else "no"))
    return 0


def command_info(args: argparse.Namespace) -> int:
    model = _load_model(args.model)
    info = model.model_info
    size = os.path.getsize(args.model)
    print("MoonShadowAI-v1-fast / checkpoint")
    print("  file          : %s" % args.model)
    print("  size          : %.1f KiB" % (size / 1024.0))
    print("  backend       : %s" % info["backend"])
    print("  parameters    : %d" % info["parameters"])
    print("  vocabulary    : %d (char-level)" % info["vocab_size"])
    print("  emb_dim       : %d" % info["emb_dim"])
    print("  hidden_dim    : %d" % info["hidden_dim"])
    print("  dropout       : %.2f" % info.get("dropout", 0.0))
    meta = model.training_meta or {}
    if meta:
        print("  seq_len       : %s" % meta.get("seq_len", "?"))
        print("  trained at    : %s" % meta.get("created_at", "?"))
        print("  best val loss : %s" % meta.get("best_val_loss", "?"))
        print("  steps         : %s" % meta.get("steps", "?"))
        if meta.get("resumed_from"):
            print("  resumed from  : %s" % meta.get("resumed_from"))
        print("  training time : %s s" % meta.get("elapsed_seconds", "?"))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not _activate_backend(getattr(args, "backend", "auto")):
        return 2
    handlers = {
        "train": command_train,
        "generate": command_generate,
        "chat": command_chat,
        "tui": command_tui,
        "bench": command_bench,
        "web": command_web,
        "ingest": command_ingest,
        "install": command_install,
        "config": command_config,
        "doctor": command_doctor,
        "eval": command_eval,
        "info": command_info,
    }
    try:
        return handlers[args.command](args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print("error: %s" % (exc,), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
