"""Unit tests proving analytical backprop gradient correctness, training convergence, and checkpointing."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_llm import CharTokenizer, MiniLLM, generate, train_on_text


class TestMiniLLMBackprop(unittest.TestCase):
    def test_analytical_gradients_match_finite_differences(self) -> None:
        model = MiniLLM(vocab_size=12, d_model=8, num_heads=2, num_layers=2, max_seq_len=16, d_ff=16, seed=7)
        x_ids = [1, 4, 2, 7, 3]
        y_ids = [4, 2, 7, 3, 5]

        model.zero_grad()
        logits = model.forward(x_ids)
        _ = model.compute_loss_and_grads(logits, y_ids)

        eps = 1e-5
        rng = np.random.default_rng(99)
        max_rel_err = 0.0
        for p_idx, (param, grad) in enumerate(model.parameters()):
            flat_p = param.reshape(-1)
            flat_g = grad.reshape(-1)
            sample_indices = rng.choice(len(flat_p), size=min(6, len(flat_p)), replace=False)
            for idx in sample_indices:
                orig = float(flat_p[idx])
                flat_p[idx] = orig + eps
                loss_plus = model.compute_loss(model.forward(x_ids), y_ids)
                flat_p[idx] = orig - eps
                loss_minus = model.compute_loss(model.forward(x_ids), y_ids)
                flat_p[idx] = orig

                num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                ana_grad = float(flat_g[idx])
                denom = max(1e-7, abs(num_grad) + abs(ana_grad))
                err = abs(num_grad - ana_grad) / denom
                if abs(num_grad - ana_grad) < 1e-7:
                    err = 0.0
                max_rel_err = max(max_rel_err, err)
                self.assertLess(
                    err,
                    1e-4,
                    f"Gradient mismatch in param[{p_idx}][{idx}]: analytical={ana_grad}, numerical={num_grad}",
                )
        self.assertLess(max_rel_err, 1e-4)

    def test_training_convergence_reduces_loss_significantly(self) -> None:
        corpus = "abcde abcde abcde abcde abcde "
        tok = CharTokenizer.from_corpus(corpus)
        model = MiniLLM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, num_layers=2, max_seq_len=16, d_ff=48, seed=12)
        losses = train_on_text(model, tok, corpus, epochs=60, lr=0.03)
        self.assertLess(losses[-1], losses[0] * 0.25)
        self.assertLess(losses[-1], 0.35)

        out = generate(model, tok, "abc", max_new_tokens=5, do_sample=False, return_full_text=False)
        self.assertTrue(out.startswith("de "), f"Expected greedy completion starting with 'de ', got {out!r}")

    def test_checkpoint_roundtrip_and_sampling_modes(self) -> None:
        tok = CharTokenizer("abcd ")
        model = MiniLLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, num_layers=1, max_seq_len=16, d_ff=32)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = str(Path(tmp) / "model.json")
            model.save_checkpoint(ckpt)
            restored = MiniLLM.load_checkpoint(ckpt)

        self.assertEqual(model.count_parameters(), restored.count_parameters())
        np.testing.assert_allclose(model.forward([0, 1, 2]), restored.forward([0, 1, 2]), atol=1e-7)

        sampled = generate(restored, tok, "ab", max_new_tokens=6, temperature=0.7, top_k=3, top_p=0.85, repetition_penalty=1.1, seed=5)
        self.assertEqual(len(sampled), 8)
        self.assertTrue(math.isfinite(restored.compute_perplexity(restored.forward([0, 1]), [1, 2])))


if __name__ == "__main__":
    unittest.main()
