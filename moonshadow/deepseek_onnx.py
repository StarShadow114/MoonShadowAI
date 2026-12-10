"""Torch-free DeepSeek inference through ONNX Runtime.

The raw DeepSeek weights are distributed as ``model.safetensors`` and normally
need PyTorch + Transformers.  This module uses the official-compatible
``onnx-community`` int4 export instead: the same DeepSeek weights converted to
ONNX, run by ONNX Runtime CPU.  No Torch install is required.

The ONNX export in this repository is *not* GGUF and does not use llama.cpp.
It is a 4-bit ONNX file (about 2.0 GiB), downloaded by
``scripts/download_deepseek_weights.py --onnx``.  Generation uses the exported
KV cache so a phone CPU only runs one token per step; the q4f16 export has a
broken cache reshape and falls back to full-context decoding.
"""

from __future__ import annotations

import glob
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .qwen_numpy import ChatTokenizer
from .thinking import split_think

ONNX_FILENAMES = (
    "model_q4.onnx",
    "model_int8.onnx",
    "model_q4f16.onnx",
    "model_quantized.onnx",
    "model.onnx",
)


def find_onnx_model(model_dir: str) -> Optional[str]:
    """Return the first runnable ONNX model in ``model_dir``."""
    if not model_dir or not os.path.isdir(model_dir):
        return None
    for name in ONNX_FILENAMES:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path) and os.path.getsize(path) > 1024:
            return path
    for path in sorted(glob.glob(os.path.join(model_dir, "*.onnx"))):
        if os.path.isfile(path) and os.path.getsize(path) > 1024:
            return path
    return None


class OnnxDeepSeekAssistant:
    """Instruction engine backed by a 4-bit ONNX DeepSeek export."""

    name = "deepseek-local-onnx"
    is_remote = False

    def __init__(
        self,
        model_path: str,
        max_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.05,
        seed: Optional[int] = None,
    ):
        self.model_path = os.path.abspath(os.path.expanduser(model_path))
        self.max_tokens = max(1, min(2048, int(max_tokens)))
        self.temperature = max(0.0, min(2.0, float(temperature)))
        self.top_p = max(0.01, min(1.0, float(top_p)))
        self.top_k = max(0, int(top_k))
        self.repetition_penalty = max(1.0, float(repetition_penalty))
        self._rng = np.random.default_rng(seed)
        self._load_lock = threading.Lock()
        self._session: Any = None
        self._tokenizer: Optional[ChatTokenizer] = None
        self._input_names: List[str] = []
        self._past_shapes: Dict[str, Tuple[int, ...]] = {}
        self._past_dtypes: Dict[str, Any] = {}
        self._past: Dict[str, np.ndarray] = {}
        self._output_names: List[str] = []
        self._use_cache = True
        candidate = find_onnx_model(self.model_path)
        self._model_file = os.path.basename(candidate) if candidate else ""
        self._config: Dict[str, Any] = {}
        self.thinking = os.environ.get("MOONSHADOW_LLM_THINK", "0").strip().lower() not in (
            "0", "false", "no", "off", ""
        )
        self.last_reasoning = ""
        self.last_token_count = 0
        self.last_prompt_tokens = 0
        self.last_total_tokens = 0
        self.last_generation_seconds = 0.0

    def describe(self) -> str:
        labels = {
            "model_int8.onnx": "int8",
            "model_q4.onnx": "int4",
            "model_q4f16.onnx": "int4-fp16",
            "model_quantized.onnx": "quantized",
        }
        label = labels.get(self._model_file, "ONNX")
        return "DeepSeek-R1-Distill-Qwen-1.5B · ONNX %s（无 Torch）" % label

    def _load(self) -> None:
        if self._session is not None:
            return
        with self._load_lock:
            if self._session is not None:
                return
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        model_file = find_onnx_model(self.model_path)
        if model_file is None:
            raise RuntimeError(
                "未找到 ONNX 模型（%s）。请运行：python3 scripts/download_deepseek_weights.py --onnx"
                % self.model_path
            )
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "加载 ONNX 模型需要 onnxruntime。请运行："
                "python3 -m pip install onnxruntime tokenizers"
            ) from exc

        with open(os.path.join(self.model_path, "config.json"), "r", encoding="utf-8") as handle:
            self._config = json.load(handle)
        kv_heads = int(self._config.get("num_key_value_heads", 2))
        head_dim = int(self._config["hidden_size"]) // int(self._config["num_attention_heads"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_file,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [item.name for item in self._session.get_inputs()]
        self._output_names = [item.name for item in self._session.get_outputs()]
        self._past_shapes = {
            name: (1, kv_heads, 0, head_dim)
            for name in self._input_names
            if name.startswith("past_key_values.")
        }
        for item in self._session.get_inputs():
            if item.name.startswith("past_key_values."):
                self._past_dtypes[item.name] = np.float16 if "float16" in item.type else np.float32
        # The q4f16 export has a broken present/past reshape for 1-token
        # decoding; fall back to full-context inference for that file.
        self._model_file = os.path.basename(model_file)
        self._use_cache = self._model_file != "model_q4f16.onnx"
        self._tokenizer = ChatTokenizer(self.model_path)

    def _sample(self, logits: np.ndarray, generated: List[int]) -> int:
        if self.repetition_penalty > 1.0 and generated:
            for token in set(int(item) for item in generated):
                if 0 <= token < logits.shape[0]:
                    score = logits[token]
                    logits[token] = (
                        score / self.repetition_penalty
                        if score > 0
                        else score * self.repetition_penalty
                    )
        if self.temperature <= 0:
            return int(np.argmax(logits))
        values = logits.astype(np.float64) / self.temperature
        if self.top_k > 0 and self.top_k < values.shape[0]:
            threshold = np.partition(values, -self.top_k)[-self.top_k]
            values = np.where(values < threshold, -np.inf, values)
        maximum = np.max(values)
        probabilities = np.exp(values - maximum)
        probabilities /= np.sum(probabilities)
        if 0.0 < self.top_p < 1.0:
            order = np.argsort(probabilities)[::-1]
            keep = np.cumsum(probabilities[order]) <= self.top_p
            keep[0] = True
            remove = order[~keep]
            if remove.size:
                probabilities[remove] = 0.0
                total = np.sum(probabilities)
                if total > 0:
                    probabilities /= total
        return int(self._rng.choice(values.shape[0], p=probabilities))

    def _reset_cache(self) -> None:
        self._past = {
            name: np.zeros(shape, dtype=self._past_dtypes.get(name, np.float32))
            for name, shape in self._past_shapes.items()
        }

    def _run(self, ids: List[int]) -> np.ndarray:
        assert self._session is not None
        if not self._use_cache:
            self._reset_cache()
        total = len(ids)
        position_start = int(self._past[next(iter(self._past))].shape[2]) if self._past else 0
        mask_total = position_start + total if self._use_cache else total
        feed: Dict[str, np.ndarray] = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.ones((1, mask_total), dtype=np.int64),
            "position_ids": np.arange(total, dtype=np.int64)[None, :],
        }
        if self._use_cache:
            feed["position_ids"] = np.arange(
                position_start, position_start + total, dtype=np.int64
            )[None, :]
            feed.update(self._past)
        else:
            feed["position_ids"] = np.arange(total, dtype=np.int64)[None, :]
            feed.update(self._past)
        outputs = self._session.run(None, feed)
        if self._use_cache:
            values = dict(zip(self._output_names, outputs))
            for input_name in self._past:
                output_name = input_name.replace("past_key_values.", "present.", 1)
                self._past[input_name] = values[output_name]
        return outputs[0][0, -1]

    def respond(
        self,
        text: str,
        on_text: Optional[Callable[[str], None]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> str:
        self._load()
        assert self._tokenizer is not None
        generation_started = time.time()
        messages = (
            "你是 MoonShadowAI，由本地部署的 DeepSeek-R1-Distill-Qwen-1.5B "
            "权重驱动，不是 DeepSeek 公司官方产品。"
            "直接、简洁、诚实地回答；不要声称自己是 DeepSeek 公司开发的助手，"
            "不确定时明确说明，不要编造。"
        )
        ids = self._tokenizer.encode_chat(messages, str(text), thinking=self.thinking)
        generated: List[int] = []
        raw = ""
        emitted_answer = 0
        emitted_reasoning = 0
        self.last_token_count = 0
        self._reset_cache()
        logits = self._run(ids)
        for _ in range(self.max_tokens):
            token = self._sample(logits, generated)
            if token == self._tokenizer.eos_id:
                break
            generated.append(token)
            raw = self._tokenizer.decode(generated)
            if self.thinking:
                reasoning_so_far, answer_so_far = split_think("<think>" + raw)
            else:
                reasoning_so_far, answer_so_far = "", raw
            if on_reasoning is not None and len(reasoning_so_far) > emitted_reasoning:
                on_reasoning(reasoning_so_far[emitted_reasoning:])
                emitted_reasoning = len(reasoning_so_far)
            if on_text is not None and len(answer_so_far) > emitted_answer:
                on_text(answer_so_far[emitted_answer:])
                emitted_answer = len(answer_so_far)
            logits = self._run([token]) if self._use_cache else self._run(ids + generated)
        self.last_token_count = len(generated)
        self.last_prompt_tokens = len(ids)
        self.last_total_tokens = len(ids) + len(generated)
        self.last_generation_seconds = time.time() - generation_started
        if self.thinking:
            reasoning, answer = split_think("<think>" + raw)
        else:
            reasoning, answer = "", raw
        self.last_reasoning = reasoning.strip()
        return answer.strip()

    def respond_stream(
        self,
        text: str,
        on_text: Callable[[str], None],
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Generate while streaming answer and optional reasoning suffixes."""
        return self.respond(text, on_text=on_text, on_reasoning=on_reasoning)


def local_onnx_model_from_env() -> Optional[OnnxDeepSeekAssistant]:
    path = (
        os.environ.get("MOONSHADOW_LLM_MODEL", "").strip()
        or os.environ.get("MOONSHADOW_DEEPSEEK_MODEL", "").strip()
    )
    if path and os.path.isfile(path):
        path = os.path.dirname(path)
    if not path or find_onnx_model(path) is None:
        return None
    return OnnxDeepSeekAssistant(
        path,
        max_tokens=int(os.environ.get("MOONSHADOW_LLM_MAX_TOKENS", "512") or "512"),
        temperature=float(os.environ.get("MOONSHADOW_LLM_TEMPERATURE", "0.6") or "0.6"),
        top_p=float(os.environ.get("MOONSHADOW_LLM_TOP_P", "0.95") or "0.95"),
        top_k=int(os.environ.get("MOONSHADOW_LLM_TOP_K", "0") or "0"),
        seed=int(os.environ["MOONSHADOW_LLM_SEED"]) if os.environ.get("MOONSHADOW_LLM_SEED") else None,
    )
