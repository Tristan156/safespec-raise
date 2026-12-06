"""Statistical pairing and split integrity tests; no torch/GPU needed."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


analyze = module("lookup_analyze")
bench = module("lookup_bench")


def record(request, method, repeat, seconds, tokens=(1, 2), profile="code", **extras):
    return dict(record_type="request", profile=profile, request_id=request,
                method=method, repeat=repeat, decode_seconds=seconds,
                total_seconds=seconds + 1 if seconds is not None else None,
                tokens=list(tokens), status="ok", **extras)


def finished(methods=("ar", "cost_aware"), repeats=1):
    return dict(record_type="complete", methods=list(methods), repeats=repeats)


class AnalysisTests(unittest.TestCase):
    def test_ratio_of_sums_not_average_speedups(self):
        rows = [record("a", "ar", 0, 1), record("a", "cost_aware", 0, 0.5),
                record("b", "ar", 0, 9), record("b", "cost_aware", 0, 9), finished()]
        report = analyze.summarize(rows, bootstrap_samples=0)["methods"]["cost_aware"]
        self.assertAlmostEqual(report["speedup"], 10 / 9.5)
        self.assertNotAlmostEqual(report["speedup"], 1.5)

    def test_repeats_are_median_not_independent_samples(self):
        rows = [record("a", "ar", r, t) for r, t in enumerate((2, 3, 100))]
        rows += [record("a", "cost_aware", r, t) for r, t in enumerate((1, 2, 100))]
        rows += [finished(repeats=3)]
        report = analyze.summarize(rows)["methods"]["cost_aware"]
        self.assertEqual(report["n_requests"], 1)
        self.assertEqual(report["speedup"], 1.5)
        self.assertIsNone(report["speedup_ci95"])

    def test_output_mismatch_is_reported_without_removal(self):
        rows = [record("a", "ar", 0, 3), record("a", "cost_aware", 0, 1, tokens=(9,)), finished()]
        report = analyze.summarize(rows)["methods"]["cost_aware"]
        self.assertEqual(report["n_requests"], 1)
        self.assertEqual(report["identical_requests"], 0)
        self.assertEqual(report["same_token_count_requests"], 0)
        self.assertEqual(report["identical_only"]["n_requests"], 0)

    def test_missing_repeat_excludes_entire_pair_with_explicit_count(self):
        rows = [record("a", "ar", 0, 3), record("a", "ar", 1, 3),
                record("a", "cost_aware", 0, 1), finished(repeats=2)]
        report = analyze.summarize(rows)["methods"]["cost_aware"]
        self.assertEqual(report["n_requests"], 0)
        self.assertEqual(len(report["missing_pairs"]), 1)

    def test_error_is_not_silently_dropped(self):
        error = dict(record_type="request", profile="code", request_id="a", method="cost_aware",
                     repeat=0, status="error", error="failed")
        report = analyze.summarize([record("a", "ar", 0, 3), error, finished()])
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(len(report["methods"]["cost_aware"]["failed_pairs"]), 1)

    def test_hf_scope_unavailable_and_total_is_available(self):
        rows = [record("a", "ar", 0, 3), record("a", "hf_ar", 0, None),
                finished(methods=("ar", "hf_ar"))]
        rows[1]["total_seconds"] = 2
        report = analyze.summarize(rows)
        self.assertEqual(len(report["methods"]["hf_ar"]["scope_unavailable"]), 1)
        self.assertEqual(analyze.summarize(rows, scope="total")["methods"]["hf_ar"]["speedup"], 2)

    def test_duplicate_records_rejected(self):
        row = record("a", "ar", 0, 3)
        with self.assertRaises(ValueError):
            analyze.summarize([row, row, finished()])

    def test_bootstrap_reproducible_and_request_based(self):
        rows = [record(str(i), method, 0, time)
                for i in range(5) for method, time in (("ar", i + 2), ("cost_aware", i + 1))]
        rows += [finished()]
        first = analyze.summarize(rows, bootstrap_samples=100, seed=7)
        second = analyze.summarize(rows, bootstrap_samples=100, seed=7)
        self.assertEqual(first, second)
        self.assertGreater(first["methods"]["cost_aware"]["speedup_ci95"][0], 1)


class SplitTests(unittest.TestCase):
    def test_custom_split_and_effective_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prompts.jsonl"
            path.write_text("\n".join(json.dumps(dict(id=str(i), profile="code", prompt=str(i),
                                                     split="calib" if i < 2 else "eval"))
                                      for i in range(4)), encoding="utf-8")
            args = argparse.Namespace(profiles="code", prompts_jsonl=str(path), data_dir=None,
                                      calib_limit=1, eval_limit=1)
            rows = bench.load_requests(args)
            self.assertEqual([row["id"] for row in rows], ["0", "2"])
            self.assertEqual([row["split"] for row in rows], ["calib", "eval"])

    def test_overlapping_custom_prompts_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prompts.jsonl"
            path.write_text("\n".join(json.dumps(dict(id=str(i), profile="code", prompt="same",
                                                     split=split)) for i, split in enumerate(("calib", "eval"))),
                            encoding="utf-8")
            args = argparse.Namespace(profiles="code", prompts_jsonl=str(path), data_dir=None,
                                      calib_limit=1, eval_limit=1)
            with self.assertRaisesRegex(ValueError, "overlap"):
                bench.load_requests(args)


if __name__ == "__main__":
    unittest.main()
