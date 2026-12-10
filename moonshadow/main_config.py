"""Main configuration for MoonShadowAI.

The config lives at ``config/MainConfig.json`` (or the path in
``MOONSHADOW_MAIN_CONFIG``).  It is intentionally a small, versioned JSON
document so future Harness frontends can read the same file without importing
any project code.

Path values use this convention:

* ``@models/foo`` means ``<project root>/models/foo``;
* other relative paths are also resolved against the project root;
* absolute paths and ``~`` are passed through.

The model ``weights`` value may point at a directory (the usual case) or at an
individual ``.onnx`` / ``.safetensors`` file.  A file path is reduced to its
parent directory for backends that load a model directory.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_RELATIVE = Path("config") / "MainConfig.json"
SCHEMA = "moonshadow.main-config/1"

DEFAULT_CONFIG: Dict[str, Any] = {
    "schema": SCHEMA,
    "harness": {"protocol": "moonshadow.harness/1"},
    "model": {
        "weights": "@models/deepseek-r1-distill-qwen-1.5b",
        "backend": "auto",
        "thinking": False,
        "max_tokens": 512,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 0,
    },
}


def config_path(path: Optional[str] = None) -> Path:
    """Return the active MainConfig path (env override is supported)."""
    raw = path or os.environ.get("MOONSHADOW_MAIN_CONFIG", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (PROJECT_ROOT / CONFIG_RELATIVE).resolve()


def _merge(base: Dict[str, Any], value: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, item in value.items():
        if isinstance(item, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], item)
        else:
            result[key] = item
    return result


def load_main_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and normalize MainConfig; a missing file yields defaults."""
    target = config_path(path)
    if not target.is_file():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("MainConfig 读取失败（%s）：%s" % (target, exc)) from exc
    if not isinstance(raw, dict):
        raise ValueError("MainConfig 必须是一个 JSON 对象：%s" % target)
    config = _merge(DEFAULT_CONFIG, raw)
    config["schema"] = str(config.get("schema") or SCHEMA)
    if not isinstance(config.get("model"), dict):
        raise ValueError("MainConfig.model 必须是 JSON 对象")
    return config


def save_main_config(config: Dict[str, Any], path: Optional[str] = None) -> Path:
    """Atomically write MainConfig as UTF-8 JSON."""
    target = config_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    try:
        os.chmod(temp, 0o644)
    except OSError:
        pass
    os.replace(temp, target)
    return target


def get_value(config: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = config
    for part in str(dotted).split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_value(config: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = [part for part in str(dotted).split(".") if part]
    if not parts:
        raise ValueError("配置键不能为空")
    current = config
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def resolve_path(value: str, root: Optional[Path] = None) -> str:
    """Resolve a MainConfig path; ``@`` is the project root."""
    base = Path(root) if root is not None else PROJECT_ROOT
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith("@"):
        suffix = text[1:].lstrip("/\\")
        return str((base / suffix).resolve() if suffix else base.resolve())
    expanded = Path(os.path.expanduser(text))
    if expanded.is_absolute():
        return str(expanded)
    return str((base / expanded).resolve())


def config_weights(config: Optional[Dict[str, Any]] = None) -> str:
    cfg = config if config is not None else load_main_config()
    value = get_value(cfg, "model.weights", "")
    return resolve_path(str(value or ""))


def model_dir(value: str) -> str:
    """Return a model directory for a configured file or directory path."""
    resolved = resolve_path(value)
    if not resolved:
        return ""
    path = Path(resolved)
    if path.is_file():
        return str(path.parent)
    suffix = path.suffix.lower()
    if suffix in (".onnx", ".safetensors", ".bin", ".gguf"):
        return str(path.parent)
    return resolved


def apply_to_environment(config: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
    """Apply MainConfig defaults to env vars without overriding explicit values.

    Returns ``(config, resolved_weights)``.  This is called by local backends and
    by the web/chat entry points, so a configured weight path works with no
    extra environment variables.
    """
    cfg = config if config is not None else load_main_config()
    weights = config_weights(cfg)
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}

    def put(name: str, value: Any) -> None:
        if value is None:
            return
        current = os.environ.get(name, "")
        if current.strip():
            return
        os.environ[name] = str(value)

    if weights:
        put("MOONSHADOW_LLM_MODEL", model_dir(weights))
    backend = str(model.get("backend", "") or "").strip()
    if backend and backend != "auto":
        put("MOONSHADOW_LLM_BACKEND", backend)
    thinking = model.get("thinking")
    if thinking is not None:
        put("MOONSHADOW_LLM_THINK", "1" if bool(thinking) else "0")
    for env_name, key in (
        ("MOONSHADOW_LLM_MAX_TOKENS", "max_tokens"),
        ("MOONSHADOW_LLM_TEMPERATURE", "temperature"),
        ("MOONSHADOW_LLM_TOP_P", "top_p"),
        ("MOONSHADOW_LLM_TOP_K", "top_k"),
    ):
        value = model.get(key)
        if value is not None:
            put(env_name, value)
    return cfg, weights


def public_config(path: Optional[str] = None) -> Dict[str, Any]:
    """A JSON-safe view for the config CLI and Harness clients."""
    cfg = load_main_config(path)
    weights = config_weights(cfg)
    return {
        "path": str(config_path(path)),
        "config": cfg,
        "resolved": {
            "weights": weights,
            "weights_dir": model_dir(weights) if weights else "",
            "weights_exists": bool(weights and Path(weights).exists()),
        },
    }
