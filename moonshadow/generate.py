"""Sampling / text generation for MoonShadowAI-v1-fast."""

from __future__ import annotations

import math
import random
import time
from typing import Callable, Optional, Sequence

from .model import NeuralLM
from .tokenizer import CharTokenizer, SPECIAL_TOKENS


def _softmax_sample(scores: Sequence[float], rng: random.Random, temperature: float) -> int:
    if temperature <= 0:
        return max(range(len(scores)), key=lambda i: scores[i])
    scaled = [score / temperature for score in scores]
    peak = max(scaled)
    exp_scores = [math.exp(score - peak) for score in scaled]
    total = sum(exp_scores)
    threshold = rng.random() * total
    running = 0.0
    for index, weight in enumerate(exp_scores):
        running += weight
        if running >= threshold:
            return index
    return len(scores) - 1


def sample_next_token(
    logits: Sequence[float],
    rng: random.Random,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 1.0,
    repetition_penalty: float = 1.05,
    recent_ids: Optional[Sequence[int]] = None,
    banned_ids: Optional[Sequence[int]] = None,
) -> int:
    """Turn logits into a token id with temperature / top-k / top-p control."""
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError("top_p must be in (0, 1]")
    scores = [float(value) for value in logits]
    if repetition_penalty and repetition_penalty > 1.0 and recent_ids:
        seen = set(int(token_id) for token_id in recent_ids)
        for token_id in seen:
            if 0 <= token_id < len(scores):
                if scores[token_id] > 0:
                    scores[token_id] /= repetition_penalty
                else:
                    scores[token_id] *= repetition_penalty
    if banned_ids:
        for token_id in banned_ids:
            if 0 <= token_id < len(scores):
                scores[token_id] = -math.inf
    for token_id in range(min(len(SPECIAL_TOKENS), len(scores))):
        scores[token_id] = -math.inf

    if top_k and 0 < top_k < len(scores):
        allowed = set(
            sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        )
        for index in range(len(scores)):
            if index not in allowed:
                scores[index] = -math.inf

    if 0.0 < top_p < 1.0 and temperature > 0.0:
        # Nucleus sampling: keep the shortest prefix of the sorted distribution
        # whose cumulative probability reaches top_p.
        scaled = [score / temperature if math.isfinite(score) else -math.inf
                  for score in scores]
        finite = [score for score in scaled if math.isfinite(score)]
        if finite:
            peak = max(finite)
            exp_scores = [
                math.exp(score - peak) if math.isfinite(score) else 0.0
                for score in scaled
            ]
            total = sum(exp_scores)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            keep = set()
            cumulative = 0.0
            for index in ranked:
                if not math.isfinite(scores[index]):
                    continue
                keep.add(index)
                cumulative += exp_scores[index]
                if cumulative / total >= top_p:
                    break
            for index in range(len(scores)):
                if index not in keep:
                    scores[index] = -math.inf

    return _softmax_sample(scores, rng, temperature)


def generate(
    model: NeuralLM,
    tokenizer: CharTokenizer,
    prompt: str = "",
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 1.0,
    repetition_penalty: float = 1.05,
    seed: Optional[int] = None,
    stream: Optional[Callable[[str], None]] = None,
    banned_ids: Optional[Sequence[int]] = None,
) -> str:
    """Continue *prompt* using the GRU state, for at most *max_new_tokens* chars.

    This is a character continuation model, not a chat/instruct model.  The
    recurrent state makes the cost per generated character constant; the whole
    prompt does not need to be re-fed to the network.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if max_new_tokens == 0:
        return ""
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        # Start from the most frequent character in the training corpus.
        prompt_ids = [tokenizer.first_normal_id]

    hidden = None
    logits = None
    for token_id in prompt_ids:
        logits, hidden = model.step([token_id], hidden)
    assert logits is not None

    rng = random.Random(seed)
    recent = list(prompt_ids[-32:])
    output = ""
    for _ in range(max_new_tokens):
        next_id = sample_next_token(
            logits[0],
            rng=rng,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            recent_ids=recent,
            banned_ids=banned_ids,
        )
        recent.append(next_id)
        if len(recent) > 32:
            recent = recent[-32:]
        char = tokenizer.decode([next_id])
        output += char
        if stream is not None:
            stream(output)
        logits, hidden = model.step([next_id], hidden)
    return output


def benchmark(
    model: NeuralLM,
    tokenizer: CharTokenizer,
    prompt: str = "却说",
    tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 1.0,
    seed: int = 7,
) -> dict:
    """Measure autoregressive decode speed (including Python sampling costs)."""
    started = time.perf_counter()
    generate(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
    )
    elapsed = time.perf_counter() - started
    return {
        "tokens": tokens,
        "seconds": elapsed,
        "tokens_per_second": tokens / max(elapsed, 1e-9),
        "milliseconds_per_token": 1000.0 * elapsed / max(1, tokens),
    }
