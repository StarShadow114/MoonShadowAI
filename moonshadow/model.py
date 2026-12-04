"""MoonShadowAI-v1-fast: a tiny GRU character-level language model.

Architecture (all ops implemented from scratch, no PyTorch / TensorFlow):

    character id -> 32-d embedding
                 -> single-layer GRU (96 hidden units, ~3 gates)
                 -> linear projection -> softmax over the vocabulary

Why a GRU for low-end ARM32?

* inference keeps one small hidden state, so cost per character is constant;
* no attention matrix and no KV cache that grows with the prompt;
* the whole model is a handful of small matrices, easily kept in RAM;
* the pure-Python fallback only needs basic arithmetic.

The trade-off is that this is a *small character continuation model*, not a
chatbot or an instruction-following model.  With a 68k-character demo corpus it
learns local style and short phrases; it does not know facts.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import backend
from .tokenizer import CharTokenizer

MODEL_NAME = "MoonShadowAI-v1-fast"
ARCHITECTURE = "gru-v1"
CHECKPOINT_FORMAT = "moonshadow-ai-checkpoint"
CHECKPOINT_VERSION = 2

DEFAULT_CONFIG: Dict[str, Any] = {
    "emb_dim": 32,
    "hidden_dim": 96,
    "dropout": 0.0,
}


def _open_text(path: str, mode: str):
    if path.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


class NeuralLM:
    """Single-layer GRU language model with a from-scratch training path."""

    def __init__(
        self,
        tokenizer: CharTokenizer,
        config: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        training_meta: Optional[Dict[str, Any]] = None,
    ):
        self.tokenizer = tokenizer
        self.config = {
            "emb_dim": int(config["emb_dim"]),
            "hidden_dim": int(config["hidden_dim"]),
            "dropout": float(config.get("dropout", 0.0)),
        }
        self.training_meta: Dict[str, Any] = dict(training_meta or {})
        self._validate_config()
        if params is None:
            self.params = self._init_params(seed=1234)
        else:
            self.params = params
            self._validate_params()
        self._param_count = backend.count_parameters(self.params)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        tokenizer: CharTokenizer,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> "NeuralLM":
        cfg = dict(DEFAULT_CONFIG)
        if config:
            cfg.update(config)
        model = cls(tokenizer, cfg)
        model.params = model._init_params(seed=seed)
        model._param_count = backend.count_parameters(model.params)
        return model

    def _validate_config(self) -> None:
        emb = self.config["emb_dim"]
        hidden = self.config["hidden_dim"]
        if emb < 2 or emb > 1024:
            raise ValueError("emb_dim must be between 2 and 1024")
        if hidden < 2 or hidden > 4096:
            raise ValueError("hidden_dim must be between 2 and 4096")
        dropout = self.config["dropout"]
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.tokenizer.vocab_size < 12:
            raise ValueError("vocabulary is too small")

    def _init_params(self, seed: int) -> Dict[str, Any]:
        rng = backend.make_rng(seed)
        vocab = self.tokenizer.vocab_size
        emb = self.config["emb_dim"]
        hidden = self.config["hidden_dim"]
        embed_std = 0.08
        w_std = math.sqrt(2.0 / (emb + hidden))
        u_std = 0.08
        out_std = math.sqrt(2.0 / (hidden + vocab))
        return {
            "embed": backend.randn2(vocab, emb, embed_std, rng),
            "Wz": backend.randn2(emb, hidden, w_std, rng),
            "Uz": backend.randn2(hidden, hidden, u_std, rng),
            "bz": backend.zeros1(hidden),
            "Wr": backend.randn2(emb, hidden, w_std, rng),
            "Ur": backend.randn2(hidden, hidden, u_std, rng),
            "br": backend.zeros1(hidden),
            "Wn": backend.randn2(emb, hidden, w_std, rng),
            "Un": backend.randn2(hidden, hidden, u_std, rng),
            "bn": backend.zeros1(hidden),
            "Wo": backend.randn2(hidden, vocab, out_std, rng),
            "bo": backend.zeros1(vocab),
        }

    def _validate_params(self) -> None:
        vocab = self.tokenizer.vocab_size
        emb = self.config["emb_dim"]
        hidden = self.config["hidden_dim"]
        expected = {
            "embed": (vocab, emb),
            "Wz": (emb, hidden), "Uz": (hidden, hidden), "bz": (hidden,),
            "Wr": (emb, hidden), "Ur": (hidden, hidden), "br": (hidden,),
            "Wn": (emb, hidden), "Un": (hidden, hidden), "bn": (hidden,),
            "Wo": (hidden, vocab), "bo": (vocab,),
        }
        for name, shape in expected.items():
            if name not in self.params:
                raise ValueError("checkpoint is missing weight: " + name)
            value = self.params[name]
            if backend.using_numpy():
                actual = tuple(int(x) for x in value.shape)
            elif len(shape) == 2:
                actual = (len(value), len(value[0]) if value else 0)
            else:
                actual = (len(value),)
            if actual != shape:
                raise ValueError(
                    "weight %s has shape %s, expected %s" % (name, actual, shape)
                )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _check_inputs(self, inputs: Sequence[Sequence[int]]) -> Tuple[int, int]:
        if not inputs:
            raise ValueError("inputs must not be empty")
        if not inputs[0]:
            raise ValueError("sequences must not be empty")
        batch = len(inputs)
        steps = len(inputs[0])
        for sequence in inputs:
            if len(sequence) != steps:
                raise ValueError("all training sequences must have the same length")
        return batch, steps

    def _check_targets(self, targets: Sequence[Sequence[int]], batch: int, steps: int) -> None:
        if len(targets) != batch:
            raise ValueError("targets must match the batch size")
        for sequence in targets:
            if len(sequence) != steps:
                raise ValueError("targets must match the sequence length")
            for token_id in sequence:
                if token_id < 0 or token_id >= self.tokenizer.vocab_size:
                    raise ValueError("target id out of range")

    def _forward_sequence(
        self,
        inputs: Sequence[Sequence[int]],
        keep_cache: bool = False,
        dropout_rng: Optional[Any] = None,
    ) -> Tuple[List[Any], Optional[List[Tuple[Any, ...]]], Any]:
        batch, steps = self._check_inputs(inputs)
        p = self.params
        hidden_dim = self.config["hidden_dim"]
        dropout = self.config.get("dropout", 0.0)
        x_all = backend.embedding_sequence(p["embed"], inputs)
        hidden = backend.zeros2(batch, hidden_dim)
        logits_list: List[Any] = []
        caches: Optional[List[Tuple[Any, ...]]] = [] if keep_cache else None

        for t in range(steps):
            x_t = backend.slice_batch(x_all, t)
            hidden_prev = hidden
            z = backend.sigmoid(
                backend.add_bias(
                    backend.add(
                        backend.matmul(x_t, p["Wz"]),
                        backend.matmul(hidden_prev, p["Uz"]),
                    ),
                    p["bz"],
                )
            )
            r = backend.sigmoid(
                backend.add_bias(
                    backend.add(
                        backend.matmul(x_t, p["Wr"]),
                        backend.matmul(hidden_prev, p["Ur"]),
                    ),
                    p["br"],
                )
            )
            rh = backend.elementwise_mul(r, hidden_prev)
            n = backend.tanh(
                backend.add_bias(
                    backend.add(
                        backend.matmul(x_t, p["Wn"]),
                        backend.matmul(rh, p["Un"]),
                    ),
                    p["bn"],
                )
            )
            hidden = backend.add(
                backend.elementwise_mul(backend.one_minus(z), n),
                backend.elementwise_mul(z, hidden_prev),
            )
            mask = None
            hidden_out = hidden
            if dropout > 0.0 and dropout_rng is not None:
                mask = backend.dropout_mask(batch, hidden_dim, dropout, dropout_rng)
                hidden_out = backend.elementwise_mul(hidden, mask)
            logits = backend.add_bias(backend.matmul(hidden_out, p["Wo"]), p["bo"])
            logits_list.append(logits)
            if caches is not None:
                caches.append((x_t, hidden_prev, z, r, rh, n, hidden, mask, hidden_out))
        return logits_list, caches, hidden

    def step(
        self,
        token_ids: Sequence[int],
        hidden: Optional[Any] = None,
    ) -> Tuple[Any, Any]:
        """Advance the recurrent state by one character.

        ``token_ids`` is a batch (a list with one id for normal generation).
        Returns ``(logits, new_hidden)``.
        """
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        p = self.params
        hidden_dim = self.config["hidden_dim"]
        if hidden is None:
            hidden = backend.zeros2(len(token_ids), hidden_dim)
        x = backend.lookup_embeddings(p["embed"], token_ids)
        z = backend.sigmoid(
            backend.add_bias(
                backend.add(backend.matmul(x, p["Wz"]), backend.matmul(hidden, p["Uz"])),
                p["bz"],
            )
        )
        r = backend.sigmoid(
            backend.add_bias(
                backend.add(backend.matmul(x, p["Wr"]), backend.matmul(hidden, p["Ur"])),
                p["br"],
            )
        )
        rh = backend.elementwise_mul(r, hidden)
        n = backend.tanh(
            backend.add_bias(
                backend.add(backend.matmul(x, p["Wn"]), backend.matmul(rh, p["Un"])),
                p["bn"],
            )
        )
        new_hidden = backend.add(
            backend.elementwise_mul(backend.one_minus(z), n),
            backend.elementwise_mul(z, hidden),
        )
        logits = backend.add_bias(backend.matmul(new_hidden, p["Wo"]), p["bo"])
        return logits, new_hidden

    # ------------------------------------------------------------------
    # Loss / backpropagation through time
    # ------------------------------------------------------------------

    def mean_loss(
        self,
        inputs: Sequence[Sequence[int]],
        targets: Sequence[Sequence[int]],
    ) -> float:
        batch, steps = self._check_inputs(inputs)
        self._check_targets(targets, batch, steps)
        logits_list, _, _ = self._forward_sequence(inputs, keep_cache=False)
        total = 0.0
        for t, logits in enumerate(logits_list):
            probs = backend.softmax_rows(logits)
            for i in range(batch):
                probability = probs[i][targets[i][t]]
                if backend.using_numpy():
                    probability = float(probability)
                total -= math.log(max(float(probability), 1e-12))
        return total / (batch * steps)

    def loss_and_grads(
        self,
        inputs: Sequence[Sequence[int]],
        targets: Sequence[Sequence[int]],
        dropout_rng: Optional[Any] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        batch, steps = self._check_inputs(inputs)
        self._check_targets(targets, batch, steps)
        p = self.params
        hidden_dim = self.config["hidden_dim"]
        vocab = self.tokenizer.vocab_size

        logits_list, caches, _ = self._forward_sequence(
            inputs, keep_cache=True, dropout_rng=dropout_rng
        )
        assert caches is not None

        loss = 0.0
        dlogits_list: List[Any] = []
        dWo = backend.zeros2(hidden_dim, vocab)
        dbo = backend.zeros1(vocab)
        scale = 1.0 / (batch * steps)
        for t, logits in enumerate(logits_list):
            probs = backend.softmax_rows(logits)
            for i in range(batch):
                target = targets[i][t]
                probability = probs[i][target]
                if backend.using_numpy():
                    probability = float(probability)
                loss -= math.log(max(float(probability), 1e-12))
                probs[i][target] -= 1.0
            backend.scale_tree(probs, scale)
            dlogits_list.append(probs)
            h_t = caches[t][8]
            backend.add_inplace(dWo, backend.matmul(backend.transpose(h_t), probs))
            backend.add_inplace(dbo, backend.sum_rows(probs))
        loss /= batch * steps

        dWz = backend.zeros2(self.config["emb_dim"], hidden_dim)
        dUz = backend.zeros2(hidden_dim, hidden_dim)
        dbz = backend.zeros1(hidden_dim)
        dWr = backend.zeros2(self.config["emb_dim"], hidden_dim)
        dUr = backend.zeros2(hidden_dim, hidden_dim)
        dbr = backend.zeros1(hidden_dim)
        dWn = backend.zeros2(self.config["emb_dim"], hidden_dim)
        dUn = backend.zeros2(hidden_dim, hidden_dim)
        dbn = backend.zeros1(hidden_dim)
        dembed = backend.zeros2(vocab, self.config["emb_dim"])

        dh_next = backend.zeros2(batch, hidden_dim)
        for t in range(steps - 1, -1, -1):
            x_t, hidden_prev, z, r, rh, n, _, mask, _ = caches[t]
            dh_out = backend.matmul(dlogits_list[t], backend.transpose(p["Wo"]))
            if mask is not None:
                dh_out = backend.elementwise_mul(dh_out, mask)
            dh = backend.add(dh_out, dh_next)
            dn = backend.elementwise_mul(dh, backend.one_minus(z))
            dz = backend.elementwise_mul(dh, backend.sub(hidden_prev, n))
            dh_prev = backend.elementwise_mul(dh, z)

            dn_pre = backend.tanh_backward(n, dn)
            dz_pre = backend.sigmoid_backward(z, dz)

            drh = backend.matmul(dn_pre, backend.transpose(p["Un"]))
            dr = backend.elementwise_mul(drh, hidden_prev)
            dh_prev = backend.add(dh_prev, backend.elementwise_mul(drh, r))
            dr_pre = backend.sigmoid_backward(r, dr)

            backend.add_inplace(dWz, backend.matmul(backend.transpose(x_t), dz_pre))
            backend.add_inplace(dUz, backend.matmul(backend.transpose(hidden_prev), dz_pre))
            backend.add_inplace(dbz, backend.sum_rows(dz_pre))
            backend.add_inplace(dWr, backend.matmul(backend.transpose(x_t), dr_pre))
            backend.add_inplace(dUr, backend.matmul(backend.transpose(hidden_prev), dr_pre))
            backend.add_inplace(dbr, backend.sum_rows(dr_pre))
            backend.add_inplace(dWn, backend.matmul(backend.transpose(x_t), dn_pre))
            backend.add_inplace(dUn, backend.matmul(backend.transpose(rh), dn_pre))
            backend.add_inplace(dbn, backend.sum_rows(dn_pre))

            dx = backend.add(
                backend.add(
                    backend.matmul(dz_pre, backend.transpose(p["Wz"])),
                    backend.matmul(dr_pre, backend.transpose(p["Wr"])),
                ),
                backend.matmul(dn_pre, backend.transpose(p["Wn"])),
            )
            token_ids = [inputs[i][t] for i in range(batch)]
            backend.embedding_scatter_add(dembed, token_ids, dx)

            dh_next = dh_prev

        grads = {
            "embed": dembed,
            "Wz": dWz, "Uz": dUz, "bz": dbz,
            "Wr": dWr, "Ur": dUr, "br": dbr,
            "Wn": dWn, "Un": dUn, "bn": dbn,
            "Wo": dWo, "bo": dbo,
        }
        return loss, grads

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def model_info(self) -> Dict[str, Any]:
        return {
            "model": MODEL_NAME,
            "architecture": ARCHITECTURE,
            "backend": backend.backend_name(),
            "parameters": self.param_count,
            "vocab_size": self.tokenizer.vocab_size,
            "emb_dim": self.config["emb_dim"],
            "hidden_dim": self.config["hidden_dim"],
            "dropout": self.config.get("dropout", 0.0),
        }

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save(self, path: str, training_meta: Optional[Dict[str, Any]] = None) -> str:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        payload = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "model_name": MODEL_NAME,
            "architecture": ARCHITECTURE,
            "config": dict(self.config),
            "tokenizer": self.tokenizer.to_dict(),
            "weights": backend.to_serialisable(self.params),
            "training": training_meta if training_meta is not None else self.training_meta,
        }
        if path.endswith(".gz"):
            tmp_path = path[:-3] + ".tmp.gz"
        else:
            tmp_path = path + ".tmp"
        with _open_text(tmp_path, "wt") as file:
            json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, path)
        return path

    @classmethod
    def load(cls, path: str) -> "NeuralLM":
        if not os.path.isfile(path):
            raise FileNotFoundError("checkpoint not found: " + path)
        started = time.time()
        with _open_text(path, "rt") as file:
            payload = json.load(file)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("not a MoonShadowAI checkpoint")
        if payload.get("version") != CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version: %r" % (payload.get("version"),))
        if payload.get("architecture") != ARCHITECTURE:
            raise ValueError("checkpoint architecture is not %s" % ARCHITECTURE)
        config = payload.get("config")
        tokenizer_payload = payload.get("tokenizer")
        weights = payload.get("weights")
        if not isinstance(config, dict) or not isinstance(tokenizer_payload, dict):
            raise ValueError("checkpoint is missing config or tokenizer")
        if not isinstance(weights, dict):
            raise ValueError("checkpoint is missing weights")
        tokenizer = CharTokenizer.from_dict(tokenizer_payload)
        params = backend.from_serialisable(weights)
        model = cls(
            tokenizer,
            config,
            params=params,
            training_meta=payload.get("training", {}),
        )
        model.training_meta.setdefault("load_seconds", round(time.time() - started, 3))
        return model
