"""CPU-only protocol tests. Synthetic logits here must not be used as GPU results."""
from types import SimpleNamespace
import json
from pathlib import Path
import random
import tempfile
import unittest

import torch

from gpu_ablation import METHODS, audit, order, reduce_pair, signature, summarize
from gpu_ablation_engine import decode_lookup
from run_main import DIGEST, format_report, verify


class Cache:
    def __init__(self):
        self.tokens = []

    def crop(self, length):
        if not 0 <= length <= len(self.tokens):
            raise RuntimeError("illegal crop")
        del self.tokens[length:]

    def get_seq_length(self):
        return len(self.tokens)


class CPUModel:
    def __init__(self, truth):
        self.truth = truth
        self.calls = []

    def parameters(self):
        return iter([torch.zeros(1, device="cpu")])

    def __call__(self, input_ids, past_key_values, use_cache):
        past = past_key_values if past_key_values is not None else Cache()
        ids = input_ids[0].tolist()
        self.calls.append((past.tokens[:], ids))
        logits = torch.zeros(1, len(ids), 32, device="cpu")
        for i, token in enumerate(ids):
            past.tokens.append(token)
            logits[0, i, self.truth(past.tokens)] = 1.0
        return SimpleNamespace(logits=logits, past_key_values=past)


def run(prompt, truth, n=16, eos=(), chooser=None):
    rows = {}
    for method in METHODS:
        model = CPUModel(truth)
        row = decode_lookup(model, prompt, max_new_tokens=n, eos_token_ids=eos,
                            choose_k=chooser if method != "ar" else None,
                            max_k=0 if method == "ar" else 4,
                            split_repair=method == "split")
        if len(model.calls) != 1 + row["target_forwards"]:
            raise AssertionError("counter differs from real invocation count")
        row["counts"] = audit(row, method, len(prompt), n, eos)
        rows[method] = row
    return rows


class Tests(unittest.TestCase):
    prompt = [4, 7, 8, 9, 10, 1, 3, 4, 5, 6, 7, 8, 9, 3]

    def scripted(self, seq, eos=(), chooser=None):
        def truth(prefix):
            return seq[len(prefix)-len(self.prompt)] if len(prefix) >= len(self.prompt) else 1
        return run(self.prompt, truth, len(seq)-1, eos, chooser)

    def test_correction_then_candidate(self):
        rows = self.scripted([4, 7, 8, 9, 10, 1, 2])
        self.assertEqual(rows["merged"]["counts"]["mergeable"], 1)
        self.assertEqual(rows["merged"]["target_forwards"], 2)
        self.assertEqual(rows["split"]["target_forwards"], 3)
        self.assertEqual(rows["ar"]["tokens"], rows["merged"]["tokens"])
        self.assertEqual(rows["ar"]["tokens"], rows["split"]["tokens"])
        self.assertEqual(signature(rows["merged"], True), signature(rows["split"], True))

    def test_correction_at_terminal_budget_or_eos(self):
        for seq, eos in [([4, 7, 8], ()), ([4, 7, 8, 9, 10, 1, 3], (7,))]:
            rows = self.scripted(seq, eos)
            self.assertEqual(rows["split"]["counts"]["repair_exit"], 1)
            self.assertEqual(rows["split"]["target_forwards"], 1)
            self.assertEqual(rows["split"]["tokens"], [4, 7])

    def test_correction_then_zero_depth(self):
        rows = self.scripted([4, 7, 8, 9, 10, 1, 2],
                             chooser=lambda d, r, b: d if r == 6 else 0)
        self.assertEqual(rows["merged"]["counts"]["repair_alone"], 1)
        self.assertEqual(rows["merged"]["target_forwards"], rows["split"]["target_forwards"])

    def test_exact_model_equivalence(self):
        rng = random.Random(29)
        for _ in range(32):
            prompt = [rng.randrange(5) for __ in range(24)]
            rows = run(prompt, lambda p: (sum(p[-3:]) + len(p)) % 5, n=29)
            a, m, s = (rows[k] for k in METHODS)
            self.assertEqual(a["tokens"], m["tokens"])
            self.assertEqual(a["tokens"], s["tokens"])
            self.assertEqual(signature(m, True), signature(s, True))
            self.assertEqual(s["target_forwards"] - m["target_forwards"], m["counts"]["mergeable"])

    def test_summary_pairs_all_requests(self):
        pairs = []
        for idx in range(2):
            for rep in range(3):
                rows = self.scripted([4, 7, 8, 9, 10, 1, 2])
                r = dict(profile="demo", rid=str(idx), old=rows["merged"], old_ar=rows["ar"])
                for name, value in zip(METHODS, (3, 1, 2)):
                    rows[name].update(decode_seconds=value, total_seconds=value + 1)
                if idx == 0 and rep == 1:  # A divergent pair must remain in the time ratio.
                    rows["split"]["tokens"][-1] = 31
                pairs.append(reduce_pair(rows, r, rep, order(42, idx, rep)))
        ag = summarize(pairs, 2, 3, 42)
        self.assertEqual(ag["request_counts_all_repeats"]["identical_outputs"], 1)
        self.assertEqual(ag["time_ratios"]["decode_seconds"]["split_over_merged"]["speedup"], 2)
        self.assertEqual(ag["time_ratios"]["total_seconds"]["split_over_merged"]["speedup"], 1.5)
        with self.assertRaises(ValueError):
            summarize(pairs[:-1], 2, 3, 42)
        self.assertEqual(set(order(42, 0, i)[0] for i in range(3)), set(METHODS))

    def test_recompute_and_report_synthetic_pairs(self):
        # Mock times for testing the denominator, sign and validation only.
        fixture = self.scripted([4, 7, 8, 9, 10, 1, 2], eos=(1,))
        old = dict(fixture["merged"], context_length=len(self.prompt))
        refs = [dict(profile="demo", rid=str(i), old=old, old_ar=fixture["ar"])
                for i in range(2)]
        meta = dict(archive_sha256=DIGEST, checkpoint_type="qwen2", dtype="torch.float16",
                    cli=dict(seed=42, selector="enumerate", repeats=3, limit_per_task=0),
                    input_ids_sha256={"0": "mock", "1": "mock"}, eos=[1],
                    gpu="test", torch="test", transformers="test", cuda="test")
        pairs, lines = [], []
        for rep in range(3):
            for idx, ref in enumerate(refs):
                seq = order(42, idx, rep)
                times = dict(merged=5., split=4., ar=3.)
                rows = {k: dict(fixture[k], decode_seconds=times[k], total_seconds=times[k]+1)
                        for k in seq}
                pair = reduce_pair(rows, ref, rep, seq)
                pairs.append(pair)
                lines.append(json.dumps(dict(pair=pair, raw=rows)) + "\n")
        expected = dict(summarize(pairs, 2, 3, 42), smoke_subset=False)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for name, data in (("manifest", meta), ("summary", expected)):
                (folder / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
            trace = folder / "paired.jsonl"
            trace.write_text("".join(lines), encoding="utf-8")
            report = format_report(*verify(folder, refs, False))
            self.assertIn("split/merged|8.0000|10.0000|0.80000", report)
            self.assertIn("-25.00%", report)
            with self.assertRaises(ValueError):
                format_report(meta, dict(expected, smoke_subset=True))
            trace.write_text("".join(lines[:-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify(folder, refs, False)
            trace.write_text("".join(lines[::-1]), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify(folder, refs, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
