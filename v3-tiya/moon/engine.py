# -*- coding: utf-8 -*-
"""MoonShadowAI V3 Tiya 对外的唯一入口：ask / converse / ask_text / reload / stats。"""
from __future__ import annotations

import os
import time
from typing import Iterable

from . import tokenizer as _tk
from .corpus import clean_text, load_corpus, load_jsonl
from .dialog import DialogManager
from .harness import FatFishHarness
from .index import BM25Index
from .model_provider import ModelConfig, ModelProvider
from .plugins import PluginRegistry
from .system_prompt import SystemPrompt
from .tokenizer import cut, has_jieba
from .tools import TOOLS, Context, list_tools
from .trainer import load_compiled

DEFAULT_INDEX_PATH = "data/moon.idx"
DEFAULT_DIALOG_PATH = "data/dialog_corpus.jsonl"
DEFAULT_PLUGIN_DIR = "plugins"


class MoonShadowAI:
    """端云混合内核：本地无权重编排 + 可选创空间小模型。

    手机端始终断网可跑；神经网络推理是**可替换插件**（model provider），
    部署在魔搭创空间，不可用或脱离证据时自动回落到本地 BM25/工具路径。
    """

    def __init__(self, corpus_paths: Iterable[str] = (), show_meta: bool = True,
                 index_path: str | None = DEFAULT_INDEX_PATH,
                 profile: str | None = None,
                 compiled: str | None = None,
                 dialog_path: str | None = DEFAULT_DIALOG_PATH,
                 plugin_dir: str | None = DEFAULT_PLUGIN_DIR):
        self.compiled_path = compiled
        self.dialog_path = dialog_path
        self.plugin_dir = plugin_dir
        if profile and profile != _tk.PROFILE:
            _tk.configure(profile)
        self.corpus_paths = list(corpus_paths)
        self.index_path = index_path
        self.system_prompt = SystemPrompt()
        self.prompt_notes: list[str] = []
        self.plugins = PluginRegistry(plugin_dir or "", known_tools=list_tools())
        self._apply_plugins()
        self.model_provider = ModelProvider(self._model_config(), self.system_prompt)
        self.harness = FatFishHarness(show_meta=show_meta, prompt=self.system_prompt)
        self.dialog = DialogManager()
        self.cache_state = "off"
        self.build_ms = 0.0
        self.warmup_ms = 0.0
        t0 = time.perf_counter()
        self._build()
        self.build_ms = round((time.perf_counter() - t0) * 1000, 2)

    # ---------------- 插件 / 提示词 / 模型
    def _apply_plugins(self) -> None:
        for name, text in self.plugins.prompt_fragments():
            ok, why = self.system_prompt.add_fragment(name, text)
            self.prompt_notes.append(f"{name}: {'accepted' if ok else 'rejected(' + why + ')'}")

    def _model_config(self) -> ModelConfig:
        cfg = ModelConfig.from_env()
        m = self.plugins.model_config()
        if m:
            cfg.base_url = os.environ.get(m["base_url_env"], "").rstrip("/")
            cfg.token = os.environ.get(m["token_env"], "") if m["token_env"] else ""
            cfg.model = m["model_id"] or cfg.model
            cfg.timeout = float(m["timeout"] or cfg.timeout)
            cfg.source = "plugin:" + m["name"]
        return cfg

    def reload_plugins(self) -> int:
        """重载清单（网页 UI 的启用/禁用会走这里），不重启进程。"""
        self.plugins = PluginRegistry(self.plugin_dir or "", known_tools=list_tools())
        self.system_prompt = SystemPrompt()
        self.prompt_notes = []
        self._apply_plugins()
        self.model_provider = ModelProvider(self._model_config(), self.system_prompt)
        self.harness.prompt = self.system_prompt
        self.harness.show_meta = self.harness.show_meta and self.system_prompt.meta_policy
        self._build()
        return len(self.plugins.manifests)

    # ---------------- 索引与语料
    def _live_facts(self) -> dict[str, float]:
        """从实际索引/工具表派生的活事实，写进语料会漂移，这里永不漂移。"""
        s = self.index.stats()
        return {
            "已注册工具数": float(len(TOOLS)),
            "内置知识卡数": float(len(self.docs)),
            "对话卡数": float(len(self.dialog_docs)),
            "插件数": float(len(self.plugins.manifests)),
            "检索置信下限": float(s["confidence_floor"]),
            "工具调用预算": float(self.harness.max_calls),
            "词表规模": float(s["vocab"]),
        }

    def _build(self) -> None:
        sources = self.corpus_paths + self.plugins.corpus_paths()
        self.docs = load_corpus(*sources)
        # 对话卡单独索引：混进主索引会改变词表规模与自适应置信下限
        dpaths = ([self.dialog_path] if self.dialog_path else []) + self.plugins.dialog_paths()
        self.dialog_docs: list[dict] = []
        for p in dpaths:
            self.dialog_docs.extend(load_jsonl(p))
        self.dialog_docs = [d for d in self.dialog_docs if d.get("kind") == "dialog"]
        # 缓存命中时不走建索引路径，jieba 词典会推迟到首次提问才加载；
        # 这里显式预热，让构造完成即处于可服务状态，冷启动成本可度量。
        tw = time.perf_counter()
        cut("预热中文分词")
        self.warmup_ms = round((time.perf_counter() - tw) * 1000, 2)
        if self.index_path:
            cached = BM25Index.load(self.index_path, self.docs)
            if cached is not None:
                self.index = cached
                self.cache_state = "hit"
            else:
                self.index = BM25Index(self.docs)
                self.index.save(self.index_path)
                self.cache_state = "rebuilt"
        else:
            self.index = BM25Index(self.docs)
            self.cache_state = "off"
        self.dialog_index = BM25Index(self.dialog_docs) if self.dialog_docs else None
        self.ctx = Context(
            self.index, self.docs, self._live_facts(),
            load_compiled(self.compiled_path) if self.compiled_path else [],
            self.dialog_docs, self.dialog_index, self.model_provider,
        )

    def reload(self, *extra_paths: str) -> int:
        self.corpus_paths.extend(extra_paths)
        self._build()
        return len(self.docs)

    # ---------------- 推理
    def ask(self, query: str, session_id: str | None = None) -> dict:
        if session_id is not None:
            return self.converse(query, session_id)
        t0 = time.perf_counter()
        result = self.harness.solve(clean_text(query), self.ctx)
        payload = result.to_dict()
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        payload["trace_text"] = result.format_trace()
        return payload

    def converse(self, query: str, session_id: str = "default") -> dict:
        """多轮对话：会话状态 → 追问继承 → Harness 求解 → 状态回写。"""
        t0 = time.perf_counter()
        resolved = self.dialog.resolve(session_id, clean_text(query))
        session = self.dialog.get(session_id)
        self.ctx.history = list(session.history)
        result = self.harness.solve(resolved.query, self.ctx,
                                    resolved.initial_prev, resolved.hints)
        payload = result.to_dict()
        final = next((r.value for r in reversed(result.results)
                      if r.ok and self.harness.verify(r) and r.value is not None), None)
        if final is None:
            final = session.last_value
        session.record(resolved.query, result.answer, final, payload["tools"])
        payload["dialog"] = {
            "session": session_id, "turn": session.turn, "mode": resolved.mode,
            "inherited": resolved.initial_prev is not None,
            "inherited_value": resolved.initial_prev,
            "last_value": final,
        }
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        payload["trace_text"] = result.format_trace()
        return payload

    def ask_text(self, query: str) -> str:
        return self.ask(query)["answer"]

    def history(self, session_id: str = "default") -> str:
        return self.dialog.get(session_id).brief()

    @staticmethod
    def tools() -> list[str]:
        return list_tools()

    def stats(self) -> dict:
        idx = self.index.stats()
        idx.update({
            "jieba": has_jieba(),
            "profile": _tk.PROFILE,
            "effective_profile": _tk.EFFECTIVE_PROFILE,
            "tools": [t.name for t in TOOLS],
            "harness_max_calls": self.harness.max_calls,
            "index_cache": self.cache_state,
            "index_signature": self.index.signature,
            "cold_start_ms": self.build_ms,
            "warmup_ms": self.warmup_ms,
            "live_facts": self.ctx.live_facts,
            "compiled_facts": len(self.ctx.compiled_facts),
            "dialog_cards": len(self.dialog_docs),
            "sessions": len(self.dialog.sessions),
            "plugins": len(self.plugins.manifests),
            "plugin_errors": self.plugins.errors,
            "prompt_hash": self.system_prompt.summary()["hash"],
            "prompt_notes": self.prompt_notes,
            "model": self.model_provider.stats(),
        })
        return idx
