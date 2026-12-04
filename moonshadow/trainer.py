"""Training code for MoonShadowAI-v1-fast.

Everything is written from scratch: Adam, gradient clipping, cross-entropy and
backpropagation through time.  There is no PyTorch / TensorFlow dependency and
no C extension requirement.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import backend
from .model import NeuralLM
from .tokenizer import UNK_ID, CharTokenizer


def read_corpus(path: str) -> str:
    with open(path, "r", encoding="utf-8-sig") as file:
        text = file.read()
    return text.replace("\r\n", "\n").replace("\r", "\n")


def split_corpus(text: str, val_ratio: float) -> Tuple[str, str]:
    if not text:
        raise ValueError("the training corpus is empty")
    if val_ratio <= 0.0:
        return text, ""
    if val_ratio >= 0.9:
        raise ValueError("val_ratio must be below 0.9")
    if len(text) < 64:
        raise ValueError("the corpus needs at least 64 characters")
    split = max(1, min(len(text) - 1, int(len(text) * (1.0 - val_ratio))))
    return text[:split], text[split:]


def make_sequence_batch(
    token_ids: Sequence[int],
    batch_size: int,
    seq_len: int,
    rng: Any,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Sample contiguous training sequences of ``seq_len`` input characters."""
    max_start = len(token_ids) - seq_len - 1
    if max_start < 0:
        raise ValueError("corpus is shorter than seq_len + 1")
    starts = backend.sample_indices(rng, max_start + 1, batch_size)
    inputs: List[List[int]] = []
    targets: List[List[int]] = []
    for start in starts:
        inputs.append(list(token_ids[start : start + seq_len]))
        targets.append(list(token_ids[start + 1 : start + seq_len + 1]))
    return inputs, targets


class Adam:
    """A small Adam optimiser working on nested lists / NumPy arrays."""

    def __init__(
        self,
        params: Dict[str, Any],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        grad_clip: float = 1.0,
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.grad_clip = grad_clip
        self.m = backend.zeros_like(params)
        self.v = backend.zeros_like(params)
        self.t = 0

    def step(self, params: Dict[str, Any], grads: Dict[str, Any], lr: float) -> float:
        self.t += 1
        grad_norm = backend.tree_global_norm(grads)
        if self.grad_clip > 0 and grad_norm > self.grad_clip:
            backend.scale_tree(grads, self.grad_clip / (grad_norm + 1e-12))

        b1t = 1.0 - self.beta1 ** self.t
        b2t = 1.0 - self.beta2 ** self.t
        step_size = lr * math.sqrt(b2t) / b1t

        if backend.using_numpy():
            import numpy as np

            for name in params:
                p = params[name]
                g = grads[name]
                m = self.m[name]
                v = self.v[name]
                m *= self.beta1
                m += (1.0 - self.beta1) * g
                v *= self.beta2
                v += (1.0 - self.beta2) * (g * g)
                denominator = np.sqrt(v) + self.eps * math.sqrt(b2t)
                p -= (step_size * m / denominator).astype(np.float32)
            return grad_norm

        for name in params:
            p = params[name]
            g = grads[name]
            m = self.m[name]
            v = self.v[name]
            if p and isinstance(p[0], list):
                for i in range(len(p)):
                    p_row = p[i]
                    g_row = g[i]
                    m_row = m[i]
                    v_row = v[i]
                    for j in range(len(p_row)):
                        gj = g_row[j]
                        m_row[j] = self.beta1 * m_row[j] + (1.0 - self.beta1) * gj
                        v_row[j] = self.beta2 * v_row[j] + (1.0 - self.beta2) * gj * gj
                        denominator = math.sqrt(v_row[j]) + self.eps * math.sqrt(b2t)
                        p_row[j] -= step_size * m_row[j] / denominator
            else:
                for j in range(len(p)):
                    gj = g[j]
                    m[j] = self.beta1 * m[j] + (1.0 - self.beta1) * gj
                    v[j] = self.beta2 * v[j] + (1.0 - self.beta2) * gj * gj
                    denominator = math.sqrt(v[j]) + self.eps * math.sqrt(b2t)
                    p[j] -= step_size * m[j] / denominator
        return grad_norm


def learning_rate_at(base_lr: float, step: int, total_steps: int) -> float:
    """Warm-up followed by cosine decay to 10% of the base rate."""
    warmup = max(1, min(100, total_steps // 20))
    if step <= warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate(
    model: NeuralLM,
    token_ids: Sequence[int],
    seq_len: int,
    batch_size: int = 32,
    max_sequences: int = 1024,
) -> float:
    if len(token_ids) < seq_len + 2:
        return float("nan")
    starts = list(range(0, len(token_ids) - seq_len - 1, seq_len))
    stride = max(1, len(starts) // max_sequences)
    starts = starts[::stride][:max_sequences]
    total_loss = 0.0
    total_tokens = 0
    for offset in range(0, len(starts), batch_size):
        chunk = starts[offset : offset + batch_size]
        inputs = [list(token_ids[s : s + seq_len]) for s in chunk]
        targets = [list(token_ids[s + 1 : s + seq_len + 1]) for s in chunk]
        loss = model.mean_loss(inputs, targets)
        count = len(chunk) * seq_len
        total_loss += loss * count
        total_tokens += count
    return total_loss / max(1, total_tokens)


def _make_meta(
    args: Dict[str, Any],
    model: NeuralLM,
    best_val_loss: Optional[float],
    best_step: Optional[int],
    history: List[Dict[str, Any]],
    elapsed: float,
) -> Dict[str, Any]:
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "backend": backend.backend_name(),
        "backend_version": backend.backend_version(),
        "data": os.path.basename(args["data"]),
        "corpus_chars": args.get("corpus_chars"),
        "vocab_size": model.tokenizer.vocab_size,
        "parameters": model.param_count,
        "steps": args["steps"],
        "batch_size": args["batch_size"],
        "seq_len": args["seq_len"],
        "learning_rate": args["lr"],
        "seed": args["seed"],
        "best_val_loss": None if best_val_loss is None else round(best_val_loss, 6),
        "best_step": best_step,
        "elapsed_seconds": round(elapsed, 2),
        "loss_history": history,
        "dropout": args.get("dropout", 0.0),
        "resumed_from": args.get("resume_from"),
        "optimizer_reset": bool(args.get("resume_from")),
        "notes": "GRU char-level model; not instruction-tuned",
    }


def train(
    data_path: str,
    out_path: str,
    steps: int = 2000,
    batch_size: int = 32,
    seq_len: int = 32,
    emb_dim: int = 32,
    hidden_dim: int = 96,
    max_vocab: int = 512,
    lr: float = 3e-3,
    seed: int = 42,
    val_ratio: float = 0.1,
    eval_every: int = 250,
    log_every: int = 100,
    grad_clip: float = 1.0,
    compress: bool = False,
    quiet: bool = False,
    dropout: float = 0.1,
    resume_from: Optional[str] = None,
) -> Dict[str, Any]:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    if dropout < 0.0 or dropout >= 1.0:
        raise ValueError("dropout must be in [0, 1)")
    if resume_from is not None and not os.path.isfile(resume_from):
        raise FileNotFoundError("resume checkpoint not found: " + resume_from)
    if out_path.endswith(".gz"):
        compress = True
    elif compress:
        out_path += ".gz"

    started = time.time()
    raw_text = read_corpus(data_path)
    train_text, val_text = split_corpus(raw_text, val_ratio)

    if resume_from:
        model = NeuralLM.load(resume_from)
        tokenizer = model.tokenizer
        model.config["dropout"] = float(dropout)
        model._validate_config()
        resumed = True
    else:
        tokenizer = CharTokenizer.from_text(train_text, max_vocab=max_vocab)
        model = NeuralLM.create(
            tokenizer,
            config={
                "emb_dim": emb_dim,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
            },
            seed=seed,
        )
        resumed = False

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text) if val_text else []
    if len(train_ids) < seq_len + 2:
        raise ValueError("corpus is too short for seq_len")
    unknown = sum(1 for token_id in train_ids if token_id == UNK_ID)
    unknown_ratio = unknown / max(1, len(train_ids))

    optimiser = Adam(model.params, lr=lr, grad_clip=grad_clip)
    batch_rng = backend.make_rng(seed + 977)
    dropout_rng = backend.make_rng(seed + 1931)

    if not quiet:
        print("MoonShadowAI-v1-fast / training")
        print("  backend    : %s (%s)" % (backend.backend_name(), backend.backend_version()))
        print("  corpus     : %d chars (train %d / val %d)" % (
            len(raw_text), len(train_text), len(val_text)))
        if resumed:
            print("  resume     : %s (optimizer state reset)" % resume_from)
            print("  vocabulary : %d tokens from checkpoint" % tokenizer.vocab_size)
            print("  model      : loaded GRU emb=%d hidden=%d | %d parameters" % (
                model.config["emb_dim"], model.config["hidden_dim"], model.param_count))
        else:
            print("  vocabulary : %d tokens (char-level)" % tokenizer.vocab_size)
            print("  model      : GRU emb=%d hidden=%d | %d parameters" % (
                model.config["emb_dim"], model.config["hidden_dim"], model.param_count))
        print("  training   : seq_len=%d batch=%d dropout=%.2f | %d steps" % (
            seq_len, batch_size, dropout, steps))
        if unknown:
            print("  OOV chars  : %d (%.1f%%, mapped to <unk>)" % (
                unknown, unknown_ratio * 100.0))
        print("  device     : CPU (no PyTorch)")
        print("")

    history: List[Dict[str, Any]] = []
    best_val_loss: Optional[float] = None
    best_step: Optional[int] = None
    saved_any = False
    last_log_time = time.time()
    last_log_step = 0
    running_loss = 0.0
    running_count = 0
    args = {
        "data": data_path,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "lr": lr,
        "seed": seed,
        "corpus_chars": len(raw_text),
        "dropout": dropout,
        "resume_from": os.path.basename(resume_from) if resume_from else None,
    }

    def save_now(step_value: int, val_loss: Optional[float]) -> None:
        meta = _make_meta(
            args, model, best_val_loss, best_step, history, time.time() - started,
        )
        if val_loss is not None:
            meta["saved_val_loss"] = round(val_loss, 6)
        meta["saved_at_step"] = step_value
        model.save(out_path, meta)

    if resumed and val_ids:
        initial_val = evaluate(model, val_ids, seq_len=seq_len)
        if math.isfinite(initial_val):
            best_val_loss = initial_val
            best_step = 0
            save_now(0, initial_val)
            saved_any = True
            if not quiet:
                print(
                    "  baseline   : val loss %.4f | ppl %.2f | checkpoint copied to %s"
                    % (initial_val, math.exp(min(initial_val, 20.0)), out_path),
                    flush=True,
                )

    for step in range(1, steps + 1):
        inputs, targets = make_sequence_batch(
            train_ids, batch_size=batch_size, seq_len=seq_len, rng=batch_rng,
        )
        loss, grads = model.loss_and_grads(inputs, targets, dropout_rng=dropout_rng)
        if not math.isfinite(loss):
            raise RuntimeError("training diverged at step %d (loss=%r)" % (step, loss))
        current_lr = learning_rate_at(lr, step, steps)
        optimiser.step(model.params, grads, current_lr)
        running_loss += loss
        running_count += 1

        if log_every > 0 and (step % log_every == 0 or step == 1):
            now = time.time()
            interval = max(1e-9, now - last_log_time)
            sequences_per_second = (step - last_log_step) / interval
            last_log_time = now
            last_log_step = step
            average_loss = running_loss / running_count
            history.append({"step": step, "loss": round(average_loss, 5), "lr": round(current_lr, 6)})
            if not quiet:
                print(
                    "  step %5d/%d | loss %.4f | ppl %7.2f | lr %.2e | %5.1f seq/s"
                    % (
                        step,
                        steps,
                        average_loss,
                        math.exp(min(average_loss, 20.0)),
                        current_lr,
                        sequences_per_second,
                    ),
                    flush=True,
                )
            running_loss = 0.0
            running_count = 0

        if eval_every > 0 and val_ids and (step % eval_every == 0 or step == steps):
            val_loss = evaluate(model, val_ids, seq_len=seq_len)
            if math.isfinite(val_loss) and (best_val_loss is None or val_loss < best_val_loss):
                best_val_loss = val_loss
                best_step = step
                save_now(step, val_loss)
                saved_any = True
            if not quiet:
                improved = best_step == step
                print(
                    "  eval  step %5d | val loss %.4f | ppl %7.2f%s"
                    % (step, val_loss, math.exp(min(val_loss, 20.0)), " * saved" if improved else ""),
                    flush=True,
                )

    if not saved_any:
        final_val = None
        if val_ids:
            final_val = evaluate(model, val_ids, seq_len=seq_len)
            best_val_loss = final_val
        best_step = steps
        save_now(steps, final_val)
        saved_any = True

    elapsed = time.time() - started
    if not quiet:
        print("")
        print("saved checkpoint:", out_path)
        if best_val_loss is not None:
            print("best val loss: %.4f (ppl %.2f) at step %s" % (
                best_val_loss, math.exp(min(best_val_loss, 20.0)), best_step))
        print("elapsed: %.1fs" % elapsed)
        print("try: python moonshadow.py generate --model %s --prompt 却说" % out_path)

    return {
        "checkpoint": out_path,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "elapsed_seconds": round(elapsed, 2),
        "parameters": model.param_count,
        "vocab_size": tokenizer.vocab_size,
        "backend": backend.backend_name(),
        "resumed_from": resume_from,
        "dropout": dropout,
    }
