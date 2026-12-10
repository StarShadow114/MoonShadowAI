"""Original-weight DeepSeek backend for the v2u branch.

The v2u branch supports three backends for the original DeepSeek weights:

* ``onnx`` (default when an ONNX export is present): ONNX Runtime 4-bit model,
  no PyTorch required.  Download it with
  ``python3 scripts/download_deepseek_weights.py --onnx``.
* ``torch``: PyTorch + Transformers, fastest on machines where they are available.
* ``numpy``: pure NumPy reading ``model.safetensors`` directly.  No Torch, but
  very slow (tens of seconds per token); intended as a last-resort fallback.

``MOONSHADOW_LLM_THINK=1`` asks the ONNX model for its full reasoning block; by
default it is prefilled with an empty think block so chat answers start directly.

Set ``MOONSHADOW_LLM_BACKEND`` to force a specific backend.  Without the variable
the ONNX backend is preferred, then Torch, then NumPy.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from .thinking import split_think


class DeepSeekWeightsAssistant:
    """Instruction engine backed by the original DeepSeek safetensors weights."""

    name = "deepseek-local"
    is_remote = False

    def __init__(
        self,
        model_path: str,
        max_tokens: int = 512,
        temperature: float = 0.6,
        device: str = "cpu",
    ):
        self.model_path = os.path.abspath(os.path.expanduser(model_path))
        self.max_tokens = max(1, min(2048, int(max_tokens)))
        self.temperature = max(0.0, min(2.0, float(temperature)))
        self.device = device
        self._model: Any = None
        self._tokenizer: Any = None
        self.last_reasoning = ""

    def describe(self) -> str:
        return "DeepSeek-R1-Distill-Qwen-1.5B · 原始权重"

    def _load(self) -> None:
        if self._model is not None:
            return
        if not os.path.isdir(self.model_path):
            raise RuntimeError("DeepSeek 权重目录不存在：%s" % self.model_path)
        weight_file = os.path.join(self.model_path, "model.safetensors")
        if not os.path.isfile(weight_file):
            raise RuntimeError(
                "缺少 model.safetensors。请运行：python3 scripts/download_deepseek_weights.py"
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover - optional heavy dependencies
            raise RuntimeError(
                "加载原始权重需要 PyTorch + Transformers。请运行："
                "python3 -m pip install torch transformers safetensors"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=False)
        dtype = torch.float32 if self.device == "cpu" else "auto"
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        self._model.to(self.device)
        self._model.eval()

    def respond(self, text: str) -> str:
        self._load()
        messages = [
            {
                "role": "system",
                "content": (
                    "你是 MoonShadowAI，一个简洁、诚实的中文助手。"
                    "先认真思考，再给出最终回答；不确定时明确说明，不要编造。"
                ),
            },
            {"role": "user", "content": str(text)},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        import torch

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=self.temperature > 0,
                temperature=max(0.01, self.temperature),
                top_p=0.95,
                repetition_penalty=1.05,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1]:]
        raw = self._tokenizer.decode(generated, skip_special_tokens=True)
        reasoning, answer = split_think(raw)
        self.last_reasoning = reasoning.strip()
        return answer.strip()


class NumpyDeepSeekAssistant:
    """Last-resort pure-NumPy reader for the original safetensors weights."""

    name = "deepseek-local-numpy"
    is_remote = False

    def __init__(self, model_path: str, **kwargs: Any):
        self.model_path = model_path
        self._kwargs = kwargs
        self._engine: Any = None
        self.last_reasoning = ""

    def describe(self) -> str:
        return "DeepSeek-R1-Distill-Qwen-1.5B · 原始 safetensors / 纯 NumPy（极慢）"

    def _load(self) -> None:
        if self._engine is not None:
            return
        from .qwen_numpy import Qwen2Numpy

        self._engine = Qwen2Numpy(self.model_path, **self._kwargs)

    def respond(self, text: str) -> str:
        self._load()
        answer = self._engine.generate(
            "你是 MoonShadowAI，一个简洁、诚实的中文助手。"
            "先认真思考，再给出最终回答；不确定时明确说明，不要编造。",
            str(text),
        )
        self.last_reasoning = self._engine.last_reasoning
        return answer


def local_model_from_env() -> Optional[Any]:
    from .main_config import model_dir
    path = (
        os.environ.get("MOONSHADOW_LLM_MODEL", "").strip()
        or os.environ.get("MOONSHADOW_DEEPSEEK_MODEL", "").strip()
    )
    if not path:
        return None
    if model_dir is not None and os.path.isfile(path):
        path = model_dir(path)
    backend = (os.environ.get("MOONSHADOW_LLM_BACKEND", "auto") or "auto").strip().lower()
    common = {
        "max_tokens": int(os.environ.get("MOONSHADOW_LLM_MAX_TOKENS", "512") or "512"),
        "temperature": float(os.environ.get("MOONSHADOW_LLM_TEMPERATURE", "0.6") or "0.6"),
    }
    if backend in ("auto", "onnx"):
        from .deepseek_onnx import local_onnx_model_from_env

        model = local_onnx_model_from_env()
        if model is not None:
            return model
        if backend == "onnx":
            raise RuntimeError(
                "指定了 MOONSHADOW_LLM_BACKEND=onnx，但目录中没有 ONNX 模型。"
                "请运行：python3 scripts/download_deepseek_weights.py --onnx"
            )
    if backend in ("auto", "torch"):
        import importlib.util

        if importlib.util.find_spec("torch") is not None:
            return DeepSeekWeightsAssistant(
                path,
                device=os.environ.get("MOONSHADOW_LLM_DEVICE", "cpu") or "cpu",
                **common,
            )
        if backend == "torch":
            raise RuntimeError(
                "指定了 MOONSHADOW_LLM_BACKEND=torch，但没有安装 PyTorch。"
                "请改用 ONNX：python3 scripts/download_deepseek_weights.py --onnx"
            )
    if backend in ("auto", "numpy"):
        if backend == "numpy" or os.environ.get("MOONSHADOW_ALLOW_SLOW_NUMPY") == "1":
            return NumpyDeepSeekAssistant(
                path,
                top_p=float(os.environ.get("MOONSHADOW_LLM_TOP_P", "0.95") or "0.95"),
                top_k=int(os.environ.get("MOONSHADOW_LLM_TOP_K", "0") or "0"),
                **common,
            )
    raise RuntimeError(
        "没有可用的 DeepSeek 推理后端。请运行："
        "python3 scripts/download_deepseek_weights.py --onnx "
        "（或安装 PyTorch 并设置 MOONSHADOW_LLM_BACKEND=torch）"
    )
