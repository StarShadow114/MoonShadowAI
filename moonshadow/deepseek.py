"""Original-weight DeepSeek backend for the v2u branch.

The v2u branch uses the original ``DeepSeek-R1-Distill-Qwen-1.5B`` safetensors
weights (about 3.3 GiB), not a GGUF file.  Loading them requires PyTorch and
Transformers; both are optional and deliberately not imported until the model is
actually used, so the lightweight local GRU console still starts without them.

Download weights with::

    python3 scripts/download_deepseek_weights.py
    MOONSHADOW_LLM_MODEL=models/deepseek-r1-distill-qwen-1.5b \
        python3 moonshadow.py web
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


def local_model_from_env() -> Optional[DeepSeekWeightsAssistant]:
    path = (
        os.environ.get("MOONSHADOW_LLM_MODEL", "").strip()
        or os.environ.get("MOONSHADOW_DEEPSEEK_MODEL", "").strip()
    )
    if not path:
        return None
    return DeepSeekWeightsAssistant(
        path,
        max_tokens=int(os.environ.get("MOONSHADOW_LLM_MAX_TOKENS", "512") or "512"),
        temperature=float(os.environ.get("MOONSHADOW_LLM_TEMPERATURE", "0.6") or "0.6"),
        device=os.environ.get("MOONSHADOW_LLM_DEVICE", "cpu") or "cpu",
    )
