"""Dependency-free smoke tests: python -m unittest discover -s tests -v."""

from __future__ import annotations

import os
import tempfile
import unittest

import math
import random

from moonshadow import backend
from moonshadow.generate import generate, sample_next_token
from moonshadow.model import NeuralLM
from moonshadow.tokenizer import CharTokenizer
from moonshadow.trainer import train


TEXT = "月光下的影子，月亮升起来了。影子说：今晚的月色真好。"


def tiny_model(mode: str = "numpy") -> NeuralLM:
    backend.set_backend(mode)
    tokenizer = CharTokenizer.from_text(TEXT, max_vocab=40)
    model = NeuralLM.create(
        tokenizer,
        config={"emb_dim": 4, "hidden_dim": 5},
        seed=7,
    )
    return model


class TokenizerTest(unittest.TestCase):
    def test_round_trip_and_unknown(self):
        tokenizer = CharTokenizer.from_text("月亮月亮", max_vocab=12)
        ids = tokenizer.encode("月亮")
        self.assertEqual(tokenizer.decode(ids), "月亮")
        unknown = tokenizer.encode("不存在")
        self.assertTrue(all(token_id == 1 for token_id in unknown))
        self.assertEqual(tokenizer.decode(unknown), "")


class GradientTest(unittest.TestCase):
    def test_numeric_gradients_both_backends(self):
        for mode in ("numpy", "pure"):
            if mode == "numpy" and not backend.numpy_available():
                continue
            with self.subTest(mode=mode):
                model = tiny_model(mode)
                ids = model.tokenizer.encode(TEXT)
                inputs = [ids[0:3], ids[3:6]]
                targets = [ids[1:4], ids[4:7]]
                loss, grads = model.loss_and_grads(inputs, targets)
                self.assertTrue(loss > 0.0)
                eps = 1e-3

                def numeric(param_name, i, j):
                    param = model.params[param_name]
                    if j is None:
                        old = param[i]
                        param[i] = old + eps
                        plus = model.mean_loss(inputs, targets)
                        param[i] = old - eps
                        minus = model.mean_loss(inputs, targets)
                        param[i] = old
                    else:
                        old = param[i][j]
                        param[i][j] = old + eps
                        plus = model.mean_loss(inputs, targets)
                        param[i][j] = old - eps
                        minus = model.mean_loss(inputs, targets)
                        param[i][j] = old
                    return (plus - minus) / (2 * eps)

                # Recurrent weights, output bias and an embedding row that is used.
                checks = [
                    ("Uz", 0, 1, grads["Uz"][0][1]),
                    ("Wr", 0, 1, grads["Wr"][0][1]),
                    ("Wo", 1, 2, grads["Wo"][1][2]),
                    ("bo", 2, None, grads["bo"][2]),
                    ("embed", ids[0], 0, grads["embed"][ids[0]][0]),
                ]
                for name, i, j, analytic in checks:
                    numerical = numeric(name, i, j)
                    self.assertAlmostEqual(numerical, analytic, delta=2e-3,
                                           msg="%s[%s][%s]" % (name, i, j))


class SamplingTest(unittest.TestCase):
    def test_top_p_nucleus(self):
        logits = [-100.0] * 20
        logits[4] = 5.0
        logits[5] = 3.0
        rng = random.Random(0)
        narrow = set()
        wide = set()
        for _ in range(100):
            narrow.add(sample_next_token(
                logits, rng, temperature=1.0, top_k=0, top_p=0.5,
                repetition_penalty=1.0,
            ))
            wide.add(sample_next_token(
                logits, rng, temperature=1.0, top_k=0, top_p=0.95,
                repetition_penalty=1.0,
            ))
        self.assertEqual(narrow, {4})
        self.assertEqual(wide, {4, 5})


class DropoutGradientTest(unittest.TestCase):
    def test_output_dropout_gradients_with_fixed_mask(self):
        if not backend.numpy_available():
            self.skipTest("NumPy is not installed")
        backend.set_backend("numpy")
        import numpy as np

        tokenizer = CharTokenizer.from_text(TEXT, max_vocab=32)
        model = NeuralLM.create(
            tokenizer,
            config={"emb_dim": 6, "hidden_dim": 8, "dropout": 0.2},
            seed=5,
        )
        ids = tokenizer.encode(TEXT)
        inputs = [ids[0:3], ids[3:6]]
        targets = [ids[1:4], ids[4:7]]
        mask = np.ones((2, 8), dtype=np.float32)
        mask[:, 7] = 0.0
        mask /= 0.8
        original = backend.dropout_mask
        backend.dropout_mask = lambda rows, cols, rate, rng: mask.copy()
        try:
            loss, grads = model.loss_and_grads(inputs, targets, dropout_rng=object())
            self.assertTrue(math.isfinite(loss))

            def loss_with_mask():
                logits_list, _, _ = model._forward_sequence(
                    inputs, dropout_rng=object()
                )
                total = 0.0
                for t, logits in enumerate(logits_list):
                    probs = backend.softmax_rows(logits)
                    for i in range(2):
                        total -= math.log(max(float(probs[i][targets[i][t]]), 1e-12))
                return total / (2 * 3)

            eps = 1e-3
            # Hidden unit 0 is kept, so Wo[0][target] has a non-zero gradient.
            i, j = 0, targets[0][0]
            old = model.params["Wo"][i][j]
            model.params["Wo"][i][j] = old + eps
            plus = loss_with_mask()
            model.params["Wo"][i][j] = old - eps
            minus = loss_with_mask()
            model.params["Wo"][i][j] = old
            numerical = (plus - minus) / (2 * eps)
            self.assertAlmostEqual(numerical, grads["Wo"][i][j], delta=2e-3)
        finally:
            backend.dropout_mask = original


class ResumeTest(unittest.TestCase):
    def test_resume_finetunes_existing_tokenizer(self):
        backend.set_backend("numpy" if backend.numpy_available() else "pure")
        import tempfile

        corpus = (TEXT + "\n") * 4
        with tempfile.TemporaryDirectory() as directory:
            data_path = os.path.join(directory, "data.txt")
            base_path = os.path.join(directory, "base.json")
            fine_path = os.path.join(directory, "fine.json")
            with open(data_path, "w", encoding="utf-8") as file:
                file.write(corpus)
            train(
                data_path=data_path, out_path=base_path, steps=1,
                batch_size=2, seq_len=4, emb_dim=4, hidden_dim=5,
                max_vocab=24, val_ratio=0.2, eval_every=1, log_every=0,
                dropout=0.1, quiet=True,
            )
            train(
                data_path=data_path, out_path=fine_path, steps=1,
                batch_size=2, seq_len=4, val_ratio=0.2, eval_every=1,
                log_every=0, dropout=0.15, lr=1e-3, quiet=True,
                resume_from=base_path,
            )
            loaded = NeuralLM.load(fine_path)
            self.assertEqual(loaded.training_meta.get("resumed_from"), "base.json")
            self.assertAlmostEqual(loaded.config["dropout"], 0.15)
            self.assertTrue(os.path.exists(fine_path))


class CheckpointTest(unittest.TestCase):
    def test_save_load_and_generate(self):
        backend.set_backend("numpy")
        model = tiny_model("numpy")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.json")
            model.save(path, {"note": "test"})
            self.assertTrue(os.path.getsize(path) > 0)
            loaded = NeuralLM.load(path)
            self.assertEqual(loaded.param_count, model.param_count)
            text = generate(
                loaded,
                loaded.tokenizer,
                prompt="月亮",
                max_new_tokens=8,
                temperature=0.8,
                top_k=5,
                seed=1,
            )
            self.assertEqual(len(text), 8)

            gz_path = os.path.join(directory, "model.json.gz")
            loaded.save(gz_path)
            again = NeuralLM.load(gz_path)
            self.assertEqual(again.tokenizer.vocab_size, loaded.tokenizer.vocab_size)

    def test_pure_backend_can_load_numpy_checkpoint(self):
        if not backend.numpy_available():
            return
        backend.set_backend("numpy")
        model = tiny_model("numpy")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.json")
            model.save(path, {})
            backend.set_backend("pure")
            loaded = NeuralLM.load(path)
            text = generate(
                loaded,
                loaded.tokenizer,
                prompt="影子",
                max_new_tokens=5,
                temperature=0.7,
                top_k=5,
                seed=2,
            )
            self.assertEqual(len(text), 5)


if __name__ == "__main__":
    unittest.main()
