"""Torch-free inference for the original DeepSeek-R1-Distill-Qwen-1.5B weights.

This is deliberately a *small* Qwen2 implementation: it reads the original
``model.safetensors`` file directly (BF16) and runs the decoder with NumPy and
the Rust ``tokenizers`` package.  No PyTorch or Transformers installation is
required.

It is CPU-only and optimized for correctness and low dependencies, not for
high throughput.  On a phone expect several seconds per generated token; the
optional Torch backend remains available for users who need faster decoding.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DTYPE_MAP = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
}


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """Expand a uint16 BF16 view into float32 without an external dependency."""
    values = raw.astype(np.uint32)
    values <<= 16
    return values.view(np.float32)


class SafetensorsFile:
    """Memory-mapped safetensors reader with per-tensor float32 conversion."""

    def __init__(self, path: str):
        self.path = path
        self._handle = open(path, "rb")
        header_length = struct.unpack("<Q", self._handle.read(8))[0]
        self.header = json.loads(self._handle.read(header_length))
        self._data_start = 8 + header_length
        self._mmap = mmap.mmap(self._handle.fileno(), 0, access=mmap.ACCESS_READ)
        self._metadata = self.header.pop("__metadata__", {})

    def close(self) -> None:
        try:
            self._mmap.close()
        finally:
            self._handle.close()

    def _entry(self, name: str) -> Dict[str, Any]:
        try:
            return self.header[name]
        except KeyError:
            raise KeyError("safetensors 中缺少张量：%s" % name)

    def raw(self, name: str) -> np.ndarray:
        entry = self._entry(name)
        dtype = DTYPE_MAP.get(str(entry["dtype"]))
        if dtype is None:
            raise RuntimeError("不支持的数据类型：%s" % entry["dtype"])
        start, end = entry["data_offsets"]
        return np.ndarray(
            tuple(entry["shape"]),
            dtype=dtype,
            buffer=self._mmap,
            offset=self._data_start + start,
        )

    def float32(self, name: str) -> np.ndarray:
        entry = self._entry(name)
        raw = self.raw(name)
        if entry["dtype"] == "BF16":
            return _bf16_to_f32(raw)
        return raw.astype(np.float32)

    def float32_rows(self, name: str, start: int, end: int) -> np.ndarray:
        entry = self._entry(name)
        raw = self.raw(name)[start:end]
        if entry["dtype"] == "BF16":
            return _bf16_to_f32(raw)
        return raw.astype(np.float32)


class ChatTokenizer:
    """The tokenizer files are Qwen/DeepSeek BPE; ``tokenizers`` is torch-free."""

    def __init__(self, model_dir: str):
        from tokenizers import Tokenizer

        path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.isfile(path):
            raise RuntimeError("缺少 tokenizer.json：%s" % path)
        self._tokenizer = Tokenizer.from_file(path)
        self.bos_id = self._special_id("<｜begin▁of▁sentence｜>", 151646)
        self.eos_id = self._special_id("<｜end▁of▁sentence｜>", 151643)
        self.user_tag = "<｜User｜>"
        self.assistant_tag = "<｜Assistant｜>"

    def _special_id(self, token: str, fallback: int) -> int:
        value = self._tokenizer.token_to_id(token)
        return int(value) if value is not None else int(fallback)

    def encode_chat(self, system: str, user: str, thinking: bool = True) -> List[int]:
        text = (
            "<｜begin▁of▁sentence｜>"
            + str(system or "").strip()
            + self.user_tag
            + str(user or "").strip()
            + self.assistant_tag
        )
        if thinking:
            text += "<think>\n"
        else:
            # Force an empty reasoning block so the distilled model starts with
            # the final answer instead of spending hundreds of tokens thinking.
            text += "<think>\n</think>\n"
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: List[int]) -> str:
        return self._tokenizer.decode([int(item) for item in ids], skip_special_tokens=True)


class Qwen2Numpy:
    """Minimal Qwen2 decoder used by the DeepSeek 1.5B distilled weights."""

    def __init__(
        self,
        model_dir: str,
        max_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.05,
        seed: Optional[int] = None,
    ):
        self.model_dir = os.path.abspath(os.path.expanduser(model_dir))
        config_path = os.path.join(self.model_dir, "config.json")
        if not os.path.isfile(config_path):
            raise RuntimeError("缺少 config.json：%s" % config_path)
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = json.load(handle)
        self.max_tokens = max(1, min(2048, int(max_tokens)))
        self.temperature = max(0.0, min(2.0, float(temperature)))
        self.top_p = max(0.01, min(1.0, float(top_p)))
        self.top_k = max(0, int(top_k))
        self.repetition_penalty = max(1.0, float(repetition_penalty))
        self._rng = np.random.default_rng(seed)
        self._safetensors: Optional[SafetensorsFile] = None
        self._tokenizer: Optional[ChatTokenizer] = None
        self._cache: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
        self._last_reasoning = ""

        self.hidden_size = int(self.config["hidden_size"])
        self.intermediate_size = int(self.config["intermediate_size"])
        self.num_layers = int(self.config["num_hidden_layers"])
        self.num_heads = int(self.config["num_attention_heads"])
        self.num_kv_heads = int(self.config["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.rope_theta = float(self.config.get("rope_theta", 10000.0))
        self.rms_norm_eps = float(self.config.get("rms_norm_eps", 1e-6))
        self.vocab_size = int(self.config["vocab_size"])
        self.eos_id = int(self.config.get("eos_token_id", 151643))
        self.kv_repeat = self.num_heads // self.num_kv_heads
        if self.hidden_size % self.num_heads:
            raise RuntimeError("hidden_size 必须能被 num_attention_heads 整除")

    @property
    def last_reasoning(self) -> str:
        return self._last_reasoning

    def _weight_file(self) -> str:
        path = os.path.join(self.model_dir, "model.safetensors")
        if not os.path.isfile(path):
            raise RuntimeError(
                "缺少 model.safetensors。请运行：python3 scripts/download_deepseek_weights.py"
            )
        return path

    def _load(self) -> None:
        if self._safetensors is not None:
            return
        self._safetensors = SafetensorsFile(self._weight_file())
        self._tokenizer = ChatTokenizer(self.model_dir)

    def _rms_norm(self, values: np.ndarray, weight: np.ndarray) -> np.ndarray:
        variance = np.mean(values * values, axis=-1, keepdims=True)
        return values / np.sqrt(variance + self.rms_norm_eps) * weight

    def _rope(self, positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        inverse = 1.0 / (
            self.rope_theta
            ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim)
        )
        frequencies = np.outer(positions.astype(np.float32), inverse)
        embedding = np.concatenate([frequencies, frequencies], axis=-1)
        return np.cos(embedding).astype(np.float32), np.sin(embedding).astype(np.float32)

    @staticmethod
    def _rotate_half(values: np.ndarray) -> np.ndarray:
        half = values.shape[-1] // 2
        return np.concatenate([-values[..., half:], values[..., :half]], axis=-1)

    def _apply_rope(
        self,
        query: np.ndarray,
        key: np.ndarray,
        positions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cos, sin = self._rope(positions)
        cos = cos[None, :, :]
        sin = sin[None, :, :]
        query = query * cos + self._rotate_half(query) * sin
        key = key * cos + self._rotate_half(key) * sin
        return query, key

    def _layer_weights(self, layer: int) -> Dict[str, np.ndarray]:
        assert self._safetensors is not None
        prefix = "model.layers.%d" % layer
        names = {
            "input_norm": prefix + ".input_layernorm.weight",
            "post_norm": prefix + ".post_attention_layernorm.weight",
            "q": prefix + ".self_attn.q_proj.weight",
            "q_bias": prefix + ".self_attn.q_proj.bias",
            "k": prefix + ".self_attn.k_proj.weight",
            "k_bias": prefix + ".self_attn.k_proj.bias",
            "v": prefix + ".self_attn.v_proj.weight",
            "v_bias": prefix + ".self_attn.v_proj.bias",
            "o": prefix + ".self_attn.o_proj.weight",
            "gate": prefix + ".mlp.gate_proj.weight",
            "up": prefix + ".mlp.up_proj.weight",
            "down": prefix + ".mlp.down_proj.weight",
        }
        return {key: self._safetensors.float32(name) for key, name in names.items()}

    def _embed(self, ids: np.ndarray) -> np.ndarray:
        assert self._safetensors is not None
        raw = self._safetensors.raw("model.embed_tokens.weight")[ids]
        return _bf16_to_f32(raw)

    def _logits(self, hidden: np.ndarray) -> np.ndarray:
        assert self._safetensors is not None
        output = np.empty(self.vocab_size, dtype=np.float32)
        chunk = 8192
        for start in range(0, self.vocab_size, chunk):
            end = min(self.vocab_size, start + chunk)
            weight = self._safetensors.float32_rows("lm_head.weight", start, end)
            output[start:end] = weight @ hidden
        return output

    def _forward(self, input_ids: np.ndarray) -> np.ndarray:
        assert self._safetensors is not None
        past_len = 0 if not self._cache else int(self._cache[0][0].shape[1])
        hidden = self._embed(input_ids)
        query_length = hidden.shape[0]

        for layer in range(self.num_layers):
            weights = self._layer_weights(layer)
            residual = hidden
            normed = self._rms_norm(hidden, weights["input_norm"])

            query = normed @ weights["q"].T + weights["q_bias"]
            key = normed @ weights["k"].T + weights["k_bias"]
            value = normed @ weights["v"].T + weights["v_bias"]

            query = query.reshape(query_length, self.num_heads, self.head_dim).transpose(1, 0, 2)
            key = key.reshape(query_length, self.num_kv_heads, self.head_dim).transpose(1, 0, 2)
            value = value.reshape(query_length, self.num_kv_heads, self.head_dim).transpose(1, 0, 2)

            positions = np.arange(past_len, past_len + query_length, dtype=np.int64)
            query, key = self._apply_rope(query, key, positions)

            if layer >= len(self._cache):
                self._cache.append(None)
            previous = self._cache[layer]
            if previous is None:
                key_all, value_all = key, value
            else:
                key_all = np.concatenate([previous[0], key], axis=1)
                value_all = np.concatenate([previous[1], value], axis=1)
            self._cache[layer] = (key_all, value_all)

            key_rep = np.repeat(key_all, self.kv_repeat, axis=0)
            value_rep = np.repeat(value_all, self.kv_repeat, axis=0)
            scores = np.matmul(query, key_rep.transpose(0, 2, 1))
            scores = scores / np.sqrt(np.float32(self.head_dim))
            if query_length > 1:
                query_positions = past_len + np.arange(query_length)[:, None]
                key_positions = np.arange(past_len + query_length)[None, :]
                scores = np.where(
                    (key_positions > query_positions)[None, :, :],
                    np.float32(-1e9),
                    scores,
                )
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
            context = np.matmul(probabilities, value_rep)
            context = context.transpose(1, 0, 2).reshape(query_length, self.hidden_size)
            attention = context @ weights["o"].T
            hidden = residual + attention

            residual = hidden
            normed = self._rms_norm(hidden, weights["post_norm"])
            gate = normed @ weights["gate"].T
            up = normed @ weights["up"].T
            activated = gate / (1.0 + np.exp(-gate)) * up
            hidden = residual + activated @ weights["down"].T
            del weights, residual, normed, query, key, value, key_all, value_all
            del key_rep, value_rep, scores, probabilities, context, attention, gate, up, activated

        assert self._safetensors is not None
        final_norm = self._safetensors.float32("model.norm.weight")
        return self._rms_norm(hidden, final_norm)

    def _sample(self, logits: np.ndarray, generated: List[int]) -> int:
        if self.repetition_penalty > 1.0 and generated:
            for token in set(int(item) for item in generated):
                if 0 <= token < logits.shape[0]:
                    score = logits[token]
                    logits[token] = score / self.repetition_penalty if score > 0 else score * self.repetition_penalty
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
            cumulative = np.cumsum(probabilities[order])
            cutoff = cumulative > self.top_p
            remove = order[cutoff]
            if remove.size:
                probabilities[remove] = 0.0
                probabilities /= np.sum(probabilities)
        return int(self._rng.choice(values.shape[0], p=probabilities))

    def generate(self, system: str, user: str, max_tokens: Optional[int] = None) -> str:
        self._load()
        assert self._tokenizer is not None
        prompt = self._tokenizer.encode_chat(system, user)
        if not prompt:
            raise RuntimeError("提示词为空")
        self._cache = []
        generated: List[int] = []
        limit = self.max_tokens if max_tokens is None else max(1, min(2048, int(max_tokens)))
        next_token = prompt
        for _ in range(limit):
            hidden = self._forward(np.asarray(next_token, dtype=np.int64))
            logits = self._logits(hidden[-1])
            token = self._sample(logits, generated)
            if token == self.eos_id:
                break
            generated.append(token)
            next_token = [token]
        raw = self._tokenizer.decode(generated)
        reasoning, answer = _split_think(raw)
        self._last_reasoning = reasoning
        return answer


def _split_think(text: str) -> Tuple[str, str]:
    from .thinking import split_think

    if "<think" in text or "</think>" in text:
        return split_think(text)
    return split_think("<think>" + text)
