"""Granular unit, numerical gradient, checkpoint, sampling, and CLI tests for MiniLLM."""

from __future__ import annotations

import ast
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_llm import AdamW, CharTokenizer, MiniLLM, generate, train_on_text
from mini_llm.cli import main as cli_main
from mini_llm.layers import (
    CausalSelfAttention,
    FeedForward,
    LayerNorm,
    Linear,
    TransformerBlock,
    gelu_backward,
    gelu_forward,
    softmax,
)


def _finite_diff_rel_err(param: np.ndarray, grad: np.ndarray, loss_fn, eps: float = 1e-6) -> float:
    max_err = 0.0
    flat_p = param.reshape(-1)
    flat_g = grad.reshape(-1)
    for idx in range(len(flat_p)):
        orig = float(flat_p[idx])
        flat_p[idx] = orig + eps
        l_plus = float(loss_fn())
        flat_p[idx] = orig - eps
        l_minus = float(loss_fn())
        flat_p[idx] = orig
        num = (l_plus - l_minus) / (2.0 * eps)
        ana = float(flat_g[idx])
        if abs(num - ana) < 1e-7:
            err = 0.0
        else:
            err = abs(num - ana) / max(1e-7, abs(num) + abs(ana))
        max_err = max(max_err, err)
    return max_err


class TestTokenizerAndLayers(unittest.TestCase):
    def test_char_tokenizer_determinism_unk_and_bounds(self) -> None:
        default_tok = CharTokenizer()
        self.assertEqual(default_tok.vocab_size, 96)
        self.assertEqual(default_tok.decode(default_tok.encode("Hello!\n")), "Hello!\n")

        tok = CharTokenizer.from_corpus("cbacba ")
        self.assertEqual(tok.chars, [" ", "a", "b", "c"])
        self.assertEqual(tok.vocab_size, 4)
        self.assertEqual(tok.encode(""), [])
        self.assertEqual(tok.decode([]), "")
        # Unknown character maps to unk_id (' ' -> 0)
        self.assertEqual(tok.encode("z"), [tok.unk_id])
        # Out-of-range IDs are safely ignored during decode
        self.assertEqual(tok.decode([-1, 1, 999, 2]), "ab")

    def test_individual_layer_analytical_gradients_match_finite_differences(self) -> None:
        rng = np.random.default_rng(101)
        x = rng.standard_normal((4, 6))
        dout = rng.standard_normal((4, 6))

        # 1. GELU scalar derivative check
        ana_gelu = gelu_backward(dout, x)
        num_gelu = (gelu_forward(x + 1e-6) - gelu_forward(x - 1e-6)) / 2e-6 * dout
        np.testing.assert_allclose(ana_gelu, num_gelu, rtol=1e-5, atol=1e-7)

        # 2. Linear (with and without bias)
        for use_bias in (True, False):
            d_lin = rng.standard_normal((4, 5))
            x_var = x.copy()
            lin = Linear(6, 5, np.random.default_rng(7), bias=use_bias)
            lin.forward(x_var)
            dx = lin.backward(d_lin)
            self.assertLess(_finite_diff_rel_err(x_var, dx, lambda: float(np.sum(lin.forward(x_var) * d_lin))), 1e-5)
            for param, grad in lin.parameters():
                self.assertLess(_finite_diff_rel_err(param, grad, lambda: float(np.sum(lin.forward(x_var) * d_lin))), 1e-5)

        # 3. LayerNorm
        ln = LayerNorm(6)
        x_ln = x.copy()
        ln.forward(x_ln)
        dx_ln = ln.backward(dout)
        self.assertLess(_finite_diff_rel_err(x_ln, dx_ln, lambda: float(np.sum(ln.forward(x_ln) * dout))), 1e-5)
        for p, g in ln.parameters():
            self.assertLess(_finite_diff_rel_err(p, g, lambda: float(np.sum(ln.forward(x_ln) * dout))), 1e-5)

        # 4. CausalSelfAttention
        attn = CausalSelfAttention(6, num_heads=2, rng=np.random.default_rng(19))
        x_a = x.copy()
        attn.forward(x_a)
        dx_a = attn.backward(dout)
        self.assertLess(_finite_diff_rel_err(x_a, dx_a, lambda: float(np.sum(attn.forward(x_a) * dout))), 1e-5)
        for p, g in attn.parameters():
            self.assertLess(_finite_diff_rel_err(p, g, lambda: float(np.sum(attn.forward(x_a) * dout))), 1e-5)

        # 5. FeedForward + TransformerBlock
        blk = TransformerBlock(6, num_heads=2, d_ff=12, rng=np.random.default_rng(23))
        x_b = x.copy()
        blk.forward(x_b)
        dx_b = blk.backward(dout)
        self.assertLess(_finite_diff_rel_err(x_b, dx_b, lambda: float(np.sum(blk.forward(x_b) * dout))), 1e-5)
        for p, g in blk.parameters():
            self.assertLess(_finite_diff_rel_err(p, g, lambda: float(np.sum(blk.forward(x_b) * dout))), 1e-5)

    def test_layer_guards_on_invalid_dims_and_backward_before_forward(self) -> None:
        rng = np.random.default_rng(1)
        with self.assertRaises(ValueError):
            Linear(0, 4, rng)
        with self.assertRaises(ValueError):
            LayerNorm(4, eps=0.0)
        with self.assertRaises(ValueError):
            CausalSelfAttention(7, num_heads=2, rng=rng)
        with self.assertRaises(RuntimeError):
            Linear(4, 4, rng).backward(np.zeros((2, 4)))
        with self.assertRaises(RuntimeError):
            LayerNorm(4).backward(np.zeros((2, 4)))
        with self.assertRaises(RuntimeError):
            CausalSelfAttention(4, 2, rng).backward(np.zeros((2, 4)))
        with self.assertRaises(RuntimeError):
            FeedForward(4, 8, rng).backward(np.zeros((2, 4)))

    def test_causal_attention_mask_strict_future_invariance(self) -> None:
        model = MiniLLM(vocab_size=10, d_model=8, num_heads=2, num_layers=2, max_seq_len=12, d_ff=16, seed=11)
        seq_a = [1, 3, 5, 2, 7, 4]
        seq_b = [1, 3, 5, 9, 0, 8]  # Mutated at positions 3, 4, 5

        logits_a = model.forward(seq_a)
        # Upper triangle of attention weights must be identically 0.0
        for blk in model.blocks:
            attn_w = blk.attn._cache["attn"]
            upper = np.triu(np.ones((len(seq_a), len(seq_a)), dtype=bool), k=1)
            self.assertTrue(np.all(attn_w[:, upper] == 0.0))

        logits_b = model.forward(seq_b)
        # Prefix positions 0..2 cannot depend on future tokens 3..5
        np.testing.assert_allclose(logits_a[:3], logits_b[:3], atol=1e-12, rtol=0.0)
        # Mutated positions must diverge
        self.assertGreater(float(np.max(np.abs(logits_a[3:] - logits_b[3:]))), 1e-4)

        # Softmax stability with extreme logits
        probs = softmax(np.array([1000.0, 1001.0, -np.inf]))
        self.assertEqual(probs[2], 0.0)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=12)


class TestMiniLLMTrainingCheckpointsAndSampling(unittest.TestCase):
    def test_full_model_analytical_gradients_match_finite_differences(self) -> None:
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
            sample_indices = rng.choice(len(flat_p), size=min(8, len(flat_p)), replace=False)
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
                err = 0.0 if abs(num_grad - ana_grad) < 1e-7 else abs(num_grad - ana_grad) / denom
                max_rel_err = max(max_rel_err, err)
                self.assertLess(
                    err,
                    1e-4,
                    f"Gradient mismatch in param[{p_idx}][{idx}]: analytical={ana_grad}, numerical={num_grad}",
                )
        self.assertLess(max_rel_err, 1e-4)

    def test_model_input_bounds_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            MiniLLM(vocab_size=0)
        model = MiniLLM(vocab_size=6, d_model=8, num_heads=2, num_layers=1, max_seq_len=4, d_ff=16)

        with self.assertRaises(ValueError):
            model.forward([])
        with self.assertRaises(ValueError):
            model.forward([-1, 0])
        with self.assertRaises(ValueError):
            model.forward([0, 6])
        with self.assertRaises(RuntimeError):
            model.compute_loss_and_grads(np.zeros((2, 6)), [0, 1])

        logits = model.forward([0, 1, 2, 3, 4, 5])  # truncated to last max_seq_len=4
        self.assertEqual(logits.shape, (4, 6))
        with self.assertRaises(ValueError):
            model.compute_loss(logits, [0, 1])  # shorter than logits
        with self.assertRaises(ValueError):
            model.compute_loss(logits, [0, 1, 2, 99])  # out of vocab

    def test_adamw_decoupled_weight_decay_and_grad_clip_bounds(self) -> None:
        w2d = np.array([[2.0, -2.0], [1.0, -1.0]], dtype=np.float64)
        dw2d = np.zeros_like(w2d)
        b1d = np.array([3.0, -3.0], dtype=np.float64)
        db1d = np.zeros_like(b1d)

        opt = AdamW([(w2d, dw2d), (b1d, db1d)], lr=0.1, weight_decay=0.5)
        opt.step()
        # With zero gradients, decoupled weight decay shrinks 2D weight by (1 - lr*wd)=0.95 but leaves 1D bias intact
        np.testing.assert_allclose(w2d, np.array([[1.9, -1.9], [0.95, -0.95]]))
        np.testing.assert_allclose(b1d, np.array([3.0, -3.0]))

        # Gradient clipping enforces global L2 norm <= max_norm
        dw2d[...] = np.array([[3.0, 4.0], [0.0, 0.0]])
        db1d[...] = np.array([0.0, 12.0])  # total L2 norm = sqrt(9+16+144) = 13.0
        raw_norm = opt.clip_grad_norm(max_norm=2.5)
        self.assertAlmostEqual(raw_norm, 13.0, places=9)
        clipped_norm = math.sqrt(float(np.sum(dw2d * dw2d) + np.sum(db1d * db1d)))
        self.assertLessEqual(clipped_norm, 2.5 + 1e-9)

        with self.assertRaises(ValueError):
            opt.clip_grad_norm(-1.0)
        with self.assertRaises(ValueError):
            AdamW([(w2d, dw2d)], lr=0.0)
        with self.assertRaises(ValueError):
            AdamW([(w2d, dw2d)], beta1=1.0)

    def test_safe_json_checkpoint_atomic_validation_and_zero_pickle(self) -> None:
        # Static AST check: ensure zero pickle/marshal/shelve usage in package
        src_dir = Path(__file__).resolve().parents[1] / "src" / "mini_llm"
        for py_file in src_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, {"pickle", "marshal", "shelve"})
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, {"pickle", "marshal", "shelve"})

        model = MiniLLM(vocab_size=6, d_model=8, num_heads=2, num_layers=1, max_seq_len=8, d_ff=16, seed=5)
        before_emb = model.token_emb.copy()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.json"
            model.save_checkpoint(str(ckpt))
            parsed = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertIn("config", parsed)
            self.assertIn("weights", parsed)

            restored = MiniLLM.load_checkpoint(str(ckpt))
            self.assertEqual(model.count_parameters(), restored.count_parameters())
            np.testing.assert_allclose(model.forward([0, 1, 2]), restored.forward([0, 1, 2]), atol=1e-12)

            # Corrupt JSON rejected
            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                MiniLLM.load_checkpoint(str(bad_json))

        # Atomic rollback check: bad shape in later tensor must NOT mutate earlier token_emb!
        bad_state = model.state_dict()
        bad_state["weights"][0] = np.full_like(model.token_emb, 99.0).tolist()
        bad_state["weights"][-1] = [[1.0]]  # wrong shape for lm_head
        with self.assertRaises(ValueError):
            model.load_state_dict(bad_state)
        np.testing.assert_array_equal(model.token_emb, before_emb)

        # NaN weight rejected atomically
        nan_state = model.state_dict()
        nan_state["weights"][0][0][0] = float("nan")
        with self.assertRaises(ValueError):
            model.load_state_dict(nan_state)
        np.testing.assert_array_equal(model.token_emb, before_emb)

    def test_sampling_temperature_topk_topp_repetition_and_bounds(self) -> None:
        tok = CharTokenizer("abcd ")
        model = MiniLLM(vocab_size=tok.vocab_size, d_model=16, num_heads=2, num_layers=1, max_seq_len=6, d_ff=32, seed=9)

        # max_new_tokens=0 returns prompt unchanged (or empty when return_full_text=False)
        self.assertEqual(generate(model, tok, "ab", max_new_tokens=0, return_full_text=True), "ab")
        self.assertEqual(generate(model, tok, "ab", max_new_tokens=0, return_full_text=False), "")

        # Greedy determinism and equivalence with temperature=0.0 and top_k=1
        g1 = generate(model, tok, "ab", max_new_tokens=8, do_sample=False)
        g2 = generate(model, tok, "ab", max_new_tokens=8, temperature=0.0, do_sample=True)
        g3 = generate(model, tok, "ab", max_new_tokens=8, temperature=0.9, top_k=1, top_p=1.0, seed=1)
        self.assertEqual(g1, g2)
        self.assertEqual(g1, g3)

        # Seeded stochastic sampling is deterministic across runs
        s1 = generate(model, tok, "ab", max_new_tokens=10, temperature=0.8, top_k=3, top_p=0.85, seed=77)
        s2 = generate(model, tok, "ab", max_new_tokens=10, temperature=0.8, top_k=3, top_p=0.85, seed=77)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 12)

        # Empty prompt & prompt longer than max_seq_len (6) both succeed cleanly
        from_empty = generate(model, tok, "", max_new_tokens=4, do_sample=False, return_full_text=False)
        self.assertEqual(len(from_empty), 4)
        from_long = generate(model, tok, "abcd abcd abcd", max_new_tokens=3, do_sample=False, return_full_text=False)
        self.assertEqual(len(from_long), 3)

        # Unconditional repetition penalty verification for both positive and negative logits
        class _StubModel:
            max_seq_len = 8

            def __init__(self, row):
                self._row = np.asarray(row, dtype=np.float64)

            def forward(self, _ids):
                return self._row.reshape(1, -1)

        # Prompt 'a' -> token id 1; positive logit at index 1 is divided by penalty=3.0 (3.0 -> 1.0 < 2.0)
        pos_stub = _StubModel([0.5, 3.0, 2.0, 0.1, 0.0])
        self.assertEqual(generate(pos_stub, tok, "a", max_new_tokens=1, do_sample=False, repetition_penalty=1.0, return_full_text=False), "a")
        self.assertEqual(generate(pos_stub, tok, "a", max_new_tokens=1, do_sample=False, repetition_penalty=3.0, return_full_text=False), "b")

        # Negative logit at index 1 is multiplied by penalty=3.0 (-1.0 -> -3.0 < -2.0)
        neg_stub = _StubModel([-5.0, -1.0, -2.0, -4.0, -6.0])
        self.assertEqual(generate(neg_stub, tok, "a", max_new_tokens=1, do_sample=False, repetition_penalty=1.0, return_full_text=False), "a")
        self.assertEqual(generate(neg_stub, tok, "a", max_new_tokens=1, do_sample=False, repetition_penalty=3.0, return_full_text=False), "b")

        # Invalid sampling hyperparameters rejected
        with self.assertRaises(ValueError):
            generate(model, tok, "a", max_new_tokens=-1)
        with self.assertRaises(ValueError):
            generate(model, tok, "a", temperature=-0.1)
        with self.assertRaises(ValueError):
            generate(model, tok, "a", top_k=0)
        with self.assertRaises(ValueError):
            generate(model, tok, "a", top_p=0.0)
        with self.assertRaises(ValueError):
            generate(model, tok, "a", repetition_penalty=0.0)

    def test_training_convergence_perplexity_and_cli_smoke(self) -> None:
        corpus = "abcde abcde abcde abcde abcde "
        tok = CharTokenizer.from_corpus(corpus)
        model = MiniLLM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, num_layers=2, max_seq_len=16, d_ff=48, seed=12)

        ids = tok.encode("abcde abcde")
        ppl_before = model.compute_perplexity(model.forward(ids[:-1]), ids[1:])
        losses = train_on_text(model, tok, corpus, epochs=60, lr=0.03)
        ppl_after = model.compute_perplexity(model.forward(ids[:-1]), ids[1:])

        self.assertLess(losses[-1], losses[0] * 0.25)
        self.assertLess(losses[-1], 0.35)
        self.assertLess(ppl_after, ppl_before * 0.4)
        self.assertTrue(math.isfinite(ppl_after))

        out = generate(model, tok, "abc", max_new_tokens=5, do_sample=False, return_full_text=False)
        self.assertTrue(out.startswith("de "), f"Expected greedy completion starting with 'de ', got {out!r}")

        with self.assertRaises(ValueError):
            train_on_text(model, tok, "a", epochs=2)
        with self.assertRaises(ValueError):
            train_on_text(model, tok, corpus, epochs=0)

        # CLI in-process smoke + invalid argument error handling
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--epochs", "5", "--tokens", "6", "--prompt", "to be "])
        self.assertEqual(rc, 0)
        self.assertIn("Params:", buf.getvalue())
        self.assertIn("Sample:", buf.getvalue())

        err = io.StringIO()
        with redirect_stderr(err):
            rc_err = cli_main(["--epochs", "0"])
        self.assertEqual(rc_err, 1)
        self.assertIn("error:", err.getvalue())

        # Subprocess CLI smoke
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "mini_llm.cli", "--epochs", "3", "--tokens", "4"],
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(root / "src")},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Loss:", proc.stdout)


    def test_hardened_bounds_clip_zero_nonfinite_overflow_and_checkpoint_types(self) -> None:
        tok = CharTokenizer.from_corpus("abcd ")
        model = MiniLLM(vocab_size=tok.vocab_size, d_model=8, num_heads=2, num_layers=1, max_seq_len=8, d_ff=16, seed=3)

        # clip_grad_norm(0.0) zeroes gradients; NaN/Inf rejected
        opt = AdamW(model.parameters(), lr=1e-2)
        for _, g in model.parameters():
            g[...] = 3.0
        opt.clip_grad_norm(0.0)
        self.assertEqual(sum(float(np.sum(g * g)) for _, g in model.parameters()), 0.0)
        with self.assertRaises(ValueError):
            opt.clip_grad_norm(float("nan"))
        with self.assertRaises(ValueError):
            AdamW(model.parameters(), lr=float("nan"))
        with self.assertRaises(ValueError):
            AdamW(model.parameters(), lr=float("inf"))

        # Non-finite sampling parameters rejected
        for bad_kwargs in (
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"repetition_penalty": float("nan")},
            {"repetition_penalty": float("inf")},
            {"top_p": float("nan")},
        ):
            with self.assertRaises(ValueError):
                generate(model, tok, "a", max_new_tokens=2, **bad_kwargs)

        # Extreme logits + repetition_penalty + temperature + top_k + top_p stays overflow-free
        class ExtremeLogitsModel(MiniLLM):
            def forward(self, token_ids):
                return np.array([[1e300, -1e300, 1e299, 0.0, -1e299]], dtype=np.float64)

        em = ExtremeLogitsModel(vocab_size=tok.vocab_size, d_model=8, num_heads=2, num_layers=1, max_seq_len=8, d_ff=16)
        out = generate(
            em,
            tok,
            "a",
            max_new_tokens=3,
            temperature=1e-3,
            top_k=2,
            top_p=0.5,
            repetition_penalty=1e20,
            seed=0,
        )
        self.assertEqual(len(out), 4)

        # Perplexity saturates to inf instead of raising OverflowError
        huge = np.array([[1000.0, -1000.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        self.assertEqual(model.compute_perplexity(huge, [1]), float("inf"))

        # Float / bool token IDs and bool model dims rejected
        with self.assertRaises(ValueError):
            model.forward([0.9, 1.9])
        with self.assertRaises(ValueError):
            MiniLLM(vocab_size=True, d_model=8, num_heads=2, num_layers=1, max_seq_len=8, d_ff=16)

        # Checkpoint rejects bool / None / float config fields with ValueError
        with tempfile.TemporaryDirectory() as tmp:
            for bad_val in (True, None, 2.5, "2"):
                st = model.state_dict()
                st["config"]["num_layers"] = bad_val
                p = Path(tmp) / "bad_cfg.json"
                p.write_text(json.dumps(st), encoding="utf-8")
                with self.assertRaises(ValueError):
                    MiniLLM.load_checkpoint(str(p))


if __name__ == "__main__":
    unittest.main()
