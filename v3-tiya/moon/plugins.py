# -*- coding: utf-8 -*-
"""插件系统：一切皆插件（对齐 DeepSeek Harness / Cordis 的组合思想，纯标准库实现）。

DSH 是 TypeScript + Cordis monorepo、需要 Node 22 和模型 API；直接搬源码会破坏
"手机本地、断网可跑、只用标准库"的硬约束。这里保留的是**架构契约**：
  - 声明式清单（.dsh-plugin.json）注册能力，不执行任意代码
  - 组合树（composition tree）可 dump，像 dsh web --dump-config
  - 插件可以贡献：系统提示词片段 / 语料 / 对话卡 / UI 面板 / 工具开关

安全：插件只提供数据与声明，不 import 任意 Python 模块；越权提示词片段由
SystemPrompt.guard 拒绝，清单校验不过的插件直接不启用。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PLUGIN_DIR = "plugins"
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")
KINDS = ("prompt", "corpus", "dialog", "panel", "tool", "model")


@dataclass
class PluginManifest:
    name: str
    version: str = "0.1.0"
    description: str = ""
    kind: str = "prompt"
    enabled: bool = True
    text: str = ""                 # prompt 片段 / panel 标题
    path: str = ""                 # corpus / dialog 的 jsonl 路径（相对插件目录）
    tools: list[str] = field(default_factory=list)
    base_url_env: str = ""         # model: 从哪个环境变量读 base_url
    token_env: str = ""            # model: 从哪个环境变量读令牌（清单里绝不放明文）
    model_id: str = ""
    timeout: float = 6.0
    source: str = ""               # 清单文件路径

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version,
                "description": self.description, "kind": self.kind,
                "enabled": self.enabled, "text": self.text,
                "path": self.path, "tools": self.tools,
                "base_url_env": self.base_url_env, "token_env": self.token_env,
                "model_id": self.model_id, "timeout": self.timeout,
                "source": self.source}


def validate(m: PluginManifest, registry: "PluginRegistry") -> list[str]:
    errs: list[str] = []
    if not _NAME.match(m.name):
        errs.append(f"非法插件名: {m.name!r}")
    if m.kind not in KINDS:
        errs.append(f"未知类型: {m.kind}")
    if m.kind in ("corpus", "dialog"):
        if not m.path:
            errs.append(f"{m.name}: corpus/dialog 必须给 path")
        elif not (registry.dir / m.path).exists():
            errs.append(f"{m.name}: 语料文件不存在 {m.path}")
    if m.kind == "prompt" and not m.text.strip():
        errs.append(f"{m.name}: prompt 片段为空")
    if m.kind == "tool":
        unknown = [t for t in m.tools if t not in registry.known_tools]
        if unknown:
            errs.append(f"{m.name}: 未注册工具 {unknown}")
    if m.kind == "model" and (not m.base_url_env or not m.model_id):
        errs.append(f"{m.name}: model 必须给 base_url_env 与 model_id")
    return errs


class PluginRegistry:
    """扫描插件目录 → 校验 → 组合树。清单为 .dsh-plugin.json。"""

    def __init__(self, directory: str | Path = DEFAULT_PLUGIN_DIR,
                 known_tools: list[str] | None = None):
        self.dir = Path(directory)
        self.known_tools = set(known_tools or [])
        self.manifests: list[PluginManifest] = []
        self.errors: list[str] = []
        self.load()

    def load(self) -> None:
        self.manifests, self.errors = [], []
        if not self.dir.exists():
            return
        for p in sorted(self.dir.glob("*.dsh-plugin.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                m = PluginManifest(
                    name=d.get("name", p.name.split(".")[0]),
                    version=str(d.get("version", "0.1.0")),
                    description=d.get("description", ""),
                    kind=d.get("kind", "prompt"),
                    enabled=bool(d.get("enabled", True)),
                    text=d.get("text", ""), path=d.get("path", ""),
                    tools=list(d.get("tools", [])),
                    base_url_env=d.get("base_url_env", ""),
                    token_env=d.get("token_env", ""),
                    model_id=d.get("model_id", ""),
                    timeout=float(d.get("timeout", 6.0)), source=str(p),
                )
                errs = validate(m, self)
                if errs:
                    self.errors.extend(errs)
                    continue
                self.manifests.append(m)
            except (OSError, json.JSONDecodeError, TypeError) as e:
                self.errors.append(f"{p.name}: {e}")

    def active(self) -> list[PluginManifest]:
        return [m for m in self.manifests if m.enabled]

    def prompt_fragments(self) -> list[tuple[str, str]]:
        return [(m.name, m.text) for m in self.active() if m.kind == "prompt"]

    def corpus_paths(self) -> list[str]:
        return [str(self.dir / m.path) for m in self.active() if m.kind == "corpus"]

    def dialog_paths(self) -> list[str]:
        return [str(self.dir / m.path) for m in self.active() if m.kind == "dialog"]

    def panels(self) -> list[dict]:
        return [{"name": m.name, "title": m.text or m.name,
                 "description": m.description} for m in self.active() if m.kind == "panel"]

    def model_config(self) -> dict | None:
        """只返回环境变量名与参数，真实令牌由进程环境注入，绝不进清单/组合树。"""
        for m in self.active():
            if m.kind == "model":
                return {"name": m.name, "base_url_env": m.base_url_env,
                        "token_env": m.token_env, "model_id": m.model_id,
                        "timeout": m.timeout}
        return None

    def disabled_tools(self) -> set[str]:
        out: set[str] = set()
        for m in self.active():
            if m.kind == "tool":
                out.update(m.tools)
        return out

    def set_enabled(self, name: str, enabled: bool) -> tuple[bool, str]:
        """运行时启用/禁用（同步写回清单，重启后仍生效）。"""
        for m in self.manifests:
            if m.name == name:
                m.enabled = enabled
                try:
                    p = Path(m.source)
                    d = json.loads(p.read_text(encoding="utf-8"))
                    d["enabled"] = enabled
                    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
                except (OSError, json.JSONDecodeError):
                    pass
                return True, ""
        return False, f"未找到插件 {name}"

    def composition(self) -> dict:
        """组合树：对齐 dsh web --dump-config 的可审计视图。"""
        return {
            "plugin_dir": str(self.dir),
            "count": len(self.manifests),
            "errors": self.errors,
            "plugins": [
                {**m.to_dict(), "contributes": (
                    "prompt-fragment" if m.kind == "prompt" else
                    f"corpus:{m.path}" if m.kind == "corpus" else
                    f"dialog:{m.path}" if m.kind == "dialog" else
                    "ui-panel" if m.kind == "panel" else
                    f"model-provider:{m.model_id}" if m.kind == "model" else
                    f"tool-toggle:{m.tools}")}
                for m in self.manifests
            ],
        }
