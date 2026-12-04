"""Tiny compute backend for MoonShadowAI-v1-fast.

The project has **zero required dependencies**.  If NumPy is importable it is
used for fast matrix maths; otherwise every operation falls back to ordinary
Python lists.  The pure-Python path is intentionally simple and works on 32-bit
ARM devices where NumPy wheels are often unavailable.

The backend is selected once and used by the model / trainer / generator.  It
can be switched with ``set_backend("pure")`` or the environment variable
``MOONSHADOW_BACKEND=pure``.
"""

from __future__ import annotations

import math
import os
import random
from operator import mul
from typing import Any, List, Sequence

try:  # NumPy is optional
    import numpy as np  # type: ignore

    _NUMPY_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the machine
    np = None  # type: ignore
    _NUMPY_AVAILABLE = False


_BACKEND = os.environ.get("MOONSHADOW_BACKEND", "auto").strip().lower()
if _BACKEND not in ("auto", "numpy", "pure"):
    _BACKEND = "auto"
if _BACKEND == "auto":
    _BACKEND = "numpy" if _NUMPY_AVAILABLE else "pure"
if _BACKEND == "numpy" and not _NUMPY_AVAILABLE:
    _BACKEND = "pure"


def numpy_available() -> bool:
    return _NUMPY_AVAILABLE


def using_numpy() -> bool:
    return _BACKEND == "numpy" and _NUMPY_AVAILABLE


def backend_name() -> str:
    return "numpy" if using_numpy() else "pure-python"


def set_backend(name: str) -> str:
    """Select ``auto``, ``numpy`` or ``pure``.  Returns the active backend."""
    global _BACKEND
    name = (name or "auto").strip().lower()
    if name == "auto":
        _BACKEND = "numpy" if _NUMPY_AVAILABLE else "pure"
    elif name == "numpy":
        if not _NUMPY_AVAILABLE:
            raise RuntimeError("NumPy is not installed; use --backend pure")
        _BACKEND = "numpy"
    elif name == "pure":
        _BACKEND = "pure"
    else:
        raise ValueError("backend must be one of: auto, numpy, pure")
    return _BACKEND


def backend_version() -> str:
    if using_numpy():
        return "numpy " + getattr(np, "__version__", "?")
    import platform

    return "pure-python " + platform.python_version()


def make_rng(seed: int) -> Any:
    if using_numpy():
        return np.random.default_rng(int(seed))
    return random.Random(int(seed))


# ---------------------------------------------------------------------------
# Allocation / initialisation
# ---------------------------------------------------------------------------

def zeros1(size: int) -> Any:
    if using_numpy():
        return np.zeros(size, dtype=np.float32)
    return [0.0] * size


def zeros2(rows: int, cols: int) -> Any:
    if using_numpy():
        return np.zeros((rows, cols), dtype=np.float32)
    return [[0.0] * cols for _ in range(rows)]


def zeros_like(tree: Any) -> Any:
    if using_numpy() and _NUMPY_AVAILABLE:
        if isinstance(tree, np.ndarray):
            return np.zeros_like(tree)
        if isinstance(tree, dict):
            return {key: zeros_like(value) for key, value in tree.items()}
        if isinstance(tree, (list, tuple)):
            return [zeros_like(value) for value in tree]
        return 0.0
    if isinstance(tree, dict):
        return {key: zeros_like(value) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        if tree and not isinstance(tree[0], (list, tuple, dict)):
            return [0.0] * len(tree)
        return [zeros_like(value) for value in tree]
    return 0.0


def randn1(size: int, std: float, rng: Any) -> Any:
    if using_numpy():
        return (rng.normal(0.0, std, size)).astype(np.float32)
    return [rng.gauss(0.0, std) for _ in range(size)]


def randn2(rows: int, cols: int, std: float, rng: Any) -> Any:
    if using_numpy():
        return (rng.normal(0.0, std, (rows, cols))).astype(np.float32)
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def sample_indices(rng: Any, n: int, k: int) -> List[int]:
    if using_numpy():
        return rng.integers(0, n, size=k).tolist()
    return [rng.randrange(n) for _ in range(k)]


def dropout_mask(rows: int, cols: int, rate: float, rng: Any) -> Any:
    """Inverted dropout mask: 0 for dropped units, 1/(1-rate) otherwise."""
    if rate <= 0.0:
        if using_numpy():
            return np.ones((rows, cols), dtype=np.float32)
        return [[1.0] * cols for _ in range(rows)]
    scale = 1.0 / (1.0 - rate)
    if using_numpy():
        keep = rng.random((rows, cols)) >= rate
        return (keep.astype(np.float32) * scale)
    return [
        [(scale if rng.random() >= rate else 0.0) for _ in range(cols)]
        for _ in range(rows)
    ]


# ---------------------------------------------------------------------------
# Dense operations (2-D Python lists or float32 NumPy arrays)
# ---------------------------------------------------------------------------

def matmul(a: Any, b: Any) -> Any:
    if using_numpy():
        return np.matmul(a, b)
    b_t = list(zip(*b))
    dot = lambda row, col: sum(map(mul, row, col))
    return [[dot(row, col) for col in b_t] for row in a]


def add_bias(matrix: Any, bias: Any) -> Any:
    if using_numpy():
        return matrix + bias
    return [[v + b for v, b in zip(row, bias)] for row in matrix]


def tanh(matrix: Any) -> Any:
    if using_numpy():
        return np.tanh(matrix)
    return [[math.tanh(v) for v in row] for row in matrix]


def sigmoid(matrix: Any) -> Any:
    if using_numpy():
        return 1.0 / (1.0 + np.exp(-matrix))
    return [[1.0 / (1.0 + math.exp(-v)) for v in row] for row in matrix]


def add(a: Any, b: Any) -> Any:
    if using_numpy():
        return a + b
    if a and isinstance(a[0], list):
        return [[av + bv for av, bv in zip(arow, brow)] for arow, brow in zip(a, b)]
    return [av + bv for av, bv in zip(a, b)]


def add_inplace(target: Any, value: Any) -> None:
    if using_numpy():
        target += value
        return
    if target and isinstance(target[0], list):
        for t_row, v_row in zip(target, value):
            for j, v in enumerate(v_row):
                t_row[j] += v
        return
    for j, v in enumerate(value):
        target[j] += v


def elementwise_mul(a: Any, b: Any) -> Any:
    if using_numpy():
        return a * b
    if a and isinstance(a[0], list):
        return [[av * bv for av, bv in zip(arow, brow)] for arow, brow in zip(a, b)]
    return [av * bv for av, bv in zip(a, b)]


def sigmoid_backward(s: Any, d: Any) -> Any:
    if using_numpy():
        return d * s * (1.0 - s)
    return [[dv * sv * (1.0 - sv) for sv, dv in zip(srow, drow)] for srow, drow in zip(s, d)]


def transpose(matrix: Any) -> Any:
    if using_numpy():
        return matrix.T
    return [list(col) for col in zip(*matrix)]


def sum_rows(matrix: Any) -> Any:
    """Sum a matrix over its first axis (used for bias gradients)."""
    if using_numpy():
        return matrix.sum(axis=0)
    if not matrix:
        return []
    out = [0.0] * len(matrix[0])
    for row in matrix:
        for j, v in enumerate(row):
            out[j] += v
    return out


def softmax_rows(logits: Any) -> Any:
    if using_numpy():
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)
    out = []
    for row in logits:
        m = max(row)
        exp = [math.exp(v - m) for v in row]
        total = sum(exp)
        out.append([v / total for v in exp])
    return out


def lookup_embeddings(embedding: Any, token_ids: Sequence[int]) -> Any:
    """Return a ``[batch][emb]`` matrix for one token per sequence."""
    if using_numpy():
        return embedding[np.asarray(token_ids, dtype=np.int64)]
    return [list(embedding[token_id]) for token_id in token_ids]


def embedding_sequence(embedding: Any, inputs: Sequence[Sequence[int]]) -> Any:
    """Return a rank-3 ``[batch][time][emb]`` structure."""
    if using_numpy():
        return embedding[np.asarray(inputs, dtype=np.int64)]
    return [[list(embedding[token_id]) for token_id in sequence] for sequence in inputs]


def slice_batch(sequence: Any, time_index: int) -> Any:
    """Slice ``[batch][time][...]`` at *time_index*."""
    if using_numpy():
        return sequence[:, time_index]
    return [step[time_index] for step in sequence]


def embedding_scatter_add(grad: Any, token_ids: Sequence[int], dx: Any) -> None:
    """Add one-step input gradients into the embedding gradient matrix."""
    if using_numpy():
        np.add.at(grad, np.asarray(token_ids, dtype=np.int64), dx)
        return
    for row, token_id in enumerate(token_ids):
        target = grad[token_id]
        source = dx[row]
        for j in range(len(source)):
            target[j] += source[j]


def tanh_backward(h: Any, dh: Any) -> Any:
    if using_numpy():
        return dh * (1.0 - h * h)
    return [[dv * (1.0 - hv * hv) for hv, dv in zip(h_row, d_row)] for h_row, d_row in zip(h, dh)]


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def to_serialisable(tree: Any) -> Any:
    """Convert NumPy arrays / tuples into plain JSON-friendly Python values."""
    if _NUMPY_AVAILABLE and isinstance(tree, np.ndarray):
        return tree.tolist()
    if isinstance(tree, dict):
        return {k: to_serialisable(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [to_serialisable(v) for v in tree]
    if _NUMPY_AVAILABLE and isinstance(tree, (np.float32, np.float64)):
        return float(tree)
    return tree


def from_serialisable(value: Any) -> Any:
    """Create tensors for the *active* backend from decoded JSON."""
    if isinstance(value, dict):
        return {key: from_serialisable(item) for key, item in value.items()}
    if using_numpy():
        return np.asarray(value, dtype=np.float32)
    if isinstance(value, list):
        return [from_serialisable(v) for v in value]
    return float(value)


# ---------------------------------------------------------------------------
# Optimiser helpers
# ---------------------------------------------------------------------------

def tree_global_norm(tree: Any) -> float:
    if using_numpy() and _NUMPY_AVAILABLE:
        if isinstance(tree, np.ndarray):
            return float(np.sqrt(np.sum(np.square(tree, dtype=np.float64))))
        if isinstance(tree, dict):
            return math.sqrt(sum(tree_global_norm(v) ** 2 for v in tree.values()))
        if isinstance(tree, (list, tuple)):
            return math.sqrt(sum(tree_global_norm(v) ** 2 for v in tree))
        return 0.0
    total = 0.0

    def walk(x: Any) -> None:
        nonlocal total
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                if isinstance(v, (list, tuple, dict)):
                    walk(v)
                else:
                    total += float(v) * float(v)

    walk(tree)
    return math.sqrt(total)


def scale_tree(tree: Any, factor: float) -> None:
    if using_numpy() and _NUMPY_AVAILABLE:
        if isinstance(tree, np.ndarray):
            tree *= factor
        elif isinstance(tree, dict):
            for v in tree.values():
                scale_tree(v, factor)
        elif isinstance(tree, (list, tuple)):
            for v in tree:
                scale_tree(v, factor)
        return

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                if isinstance(v, (list, tuple, dict)):
                    walk(v)
                else:
                    x[i] = float(v) * factor

    walk(tree)


def count_parameters(tree: Any) -> int:
    if using_numpy() and _NUMPY_AVAILABLE:
        if isinstance(tree, np.ndarray):
            return int(tree.size)
        if isinstance(tree, dict):
            return sum(count_parameters(v) for v in tree.values())
        if isinstance(tree, (list, tuple)):
            return sum(count_parameters(v) for v in tree)
        return 0
    if isinstance(tree, dict):
        return sum(count_parameters(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        if tree and not isinstance(tree[0], (list, tuple, dict)):
            return len(tree)
        return sum(count_parameters(v) for v in tree)
    return 0


def sub(a: Any, b: Any) -> Any:
    if using_numpy():
        return a - b
    if a and isinstance(a[0], list):
        return [[av - bv for av, bv in zip(arow, brow)] for arow, brow in zip(a, b)]
    return [av - bv for av, bv in zip(a, b)]


def one_minus(x: Any) -> Any:
    if using_numpy():
        return 1.0 - x
    if x and isinstance(x[0], list):
        return [[1.0 - v for v in row] for row in x]
    return [1.0 - v for v in x]
