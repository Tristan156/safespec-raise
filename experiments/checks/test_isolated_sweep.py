"""Synthetic software checks only. These are not decoding experiment results."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "raise_k_sweep_isolated.py"
spec = importlib.util.spec_from_file_location("isolated_sweep", SCRIPT)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def synthetic_directory():
    return tempfile.TemporaryDirectory(prefix="synthetic_", dir=Path(__file__).resolve().parent)


class FakeTokenizer:
    def __init__(self, vocab=None, eos_id=2):
        self.vocab = vocab or {"a": 0, "b": 1, "<eos>": 2}
        self.eos_token_id = eos_id
        self.all_special_tokens = ["<eos>"]
        self.all_special_ids = [eos_id]
        self.special_tokens_map = {"eos_token": "<eos>"}
        self.added_tokens_decoder = {}

    def get_vocab(self):
        return self.vocab


def record(method, rep, tokens, run_id="one", seconds=0.003):
    return {"method": method, "profile": "lcc", "req": 0, "pass": rep,
            "tokens": tokens, "n_tokens": len(tokens), "seconds": seconds,
            "run_id": run_id, "contract_sha256": "contract", "dtype": "fp16", "split": "eval"}


class PairingTests(unittest.TestCase):
    def test_rotated_order_and_distinct_pass_references(self):
        rows = [record("raise_k2", 0, [1]), record("ar", 1, [2]),
                record("raise_k2", 1, [1]), record("ar", 0, [1])]
        paired = sweep.pair_records(rows)
        results = {row["pass"]: row["consistent"] for row in paired if row["method"] != "ar"}
        self.assertEqual(results, {0: True, 1: False})
        self.assertEqual(sum(row["content_mismatch"] for row in paired), 1)

    def test_missing_and_duplicate_ar_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing same-pass"):
            sweep.pair_records([record("raise_k2", 0, [1])])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sweep.pair_records([record("ar", 0, [1]), record("ar", 0, [1])])


class IsolationTests(unittest.TestCase):
    def manifest(self):
        config = {"profiles": ["lcc"], "methods": ["ar", "raise_k2"],
                  "dtype": "fp16", "split": "eval", "repeats": 1}
        return {"run_id": "one", "contract_sha256": "contract", "contract": {
            "config": config, "requests": {"lcc": {"n_requests": 1}},
            "files": [sweep.cell_name(method, "fp16", "eval", "lcc") for method in config["methods"]]}}

    def test_only_manifest_files_are_read(self):
        with synthetic_directory() as temp:
            root, manifest = Path(temp), self.manifest()
            for method, name in zip(("ar", "raise_k2"), manifest["contract"]["files"]):
                sweep.write_cell(root / name, [record(method, 0, [1])])
            (root / "another_model.jsonl").write_text("not even JSON", encoding="utf-8")
            rows = sweep.read_run_records(root, manifest)
            self.assertEqual(len(rows), 2)
            summary = sweep.summarize(rows)
            self.assertTrue(all(row["compared"] == 1 for row in summary["rows"]))

    def test_foreign_run_and_incomplete_cell_fail(self):
        with synthetic_directory() as temp:
            root, manifest = Path(temp), self.manifest()
            name = manifest["contract"]["files"][0]
            sweep.write_cell(root / name, [record("ar", 0, [1], run_id="other-model")])
            with self.assertRaisesRegex(ValueError, "Foreign run"):
                sweep.read_run_records(root, manifest, [name])
            sweep.write_cell(root / name, [record("ar", 1, [1])])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                sweep.read_run_records(root, manifest, [name])

    def test_legacy_nonempty_directory_and_manifest_changes_fail(self):
        with synthetic_directory() as temp:
            root = Path(temp)
            (root / "old.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no valid manifest"):
                sweep.validate_existing_directory(root, {}, resume=False)
        with self.assertRaisesRegex(ValueError, "contract changed"):
            sweep.validate_contract({"contract": {"model": "Qwen"}}, {"model": "Llama"})

    def test_manifest_requires_explicit_resume(self):
        with synthetic_directory() as temp:
            root = Path(temp)
            contract = {"config": {"target": "Qwen"}}
            manifest = {"schema_version": 1, "run_id": "one", "contract": contract,
                        "contract_sha256": sweep.digest(contract)}
            sweep.atomic_json(root / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "explicit --resume"):
                sweep.validate_existing_directory(root, contract["config"])
            self.assertEqual(sweep.validate_existing_directory(root, contract["config"], True)["run_id"], "one")
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                sweep.validate_existing_directory(root, {"target": "Llama"}, True)


class CompatibilityTests(unittest.TestCase):
    def test_equal_size_different_vocab_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            sweep.check_tokenizer_compatibility(FakeTokenizer(), FakeTokenizer({"a": 1, "b": 0, "<eos>": 2}))

    def test_special_ids_are_checked(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            sweep.check_tokenizer_compatibility(FakeTokenizer(), FakeTokenizer(eos_id=1))
        self.assertTrue(sweep.check_tokenizer_compatibility(FakeTokenizer(), FakeTokenizer())["compatible"])

    def test_offline_cli_branches_do_not_import_torch(self):
        # A custom import hook fails if the CLI attempts any heavy import.
        harness = """import builtins,runpy,sys
original = builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('torch','transformers','safespec'):
        raise RuntimeError('forbidden heavy import '+name)
    return original(name,*args,**kwargs)
builtins.__import__=guarded
sys.argv = [sys.argv[1]] + sys.argv[2:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
        result = subprocess.run([sys.executable, "-c", harness, str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with synthetic_directory() as temp:
            result = subprocess.run([sys.executable, "-c", harness, str(SCRIPT), "--out-dir", str(Path(temp) / "unused"),
                                     "--target", "local-target", "--draft", "local-draft", "--validate-only"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["config_valid"])
            self.assertFalse((Path(temp) / "unused").exists())

    def test_generation_calls_preserve_original_flags(self):
        calls = []

        def greedy(*args, **kwargs):
            calls.append(("ar", args, kwargs))
            return [1], 0.001

        def raise_decode(*args, **kwargs):
            calls.append(("raise", args, kwargs))
            return [1], 0.002, [(1, 4)], {"target_fwd": 1}

        sweep.run_one("ar", "target", "draft", "tokenizer", [0], 128, greedy, raise_decode)
        sweep.run_one("raise_k4", "target", "draft", "tokenizer", [0], 128, greedy, raise_decode)
        self.assertEqual(calls[0], ("ar", ("target", "tokenizer", [0], 128), {}))
        self.assertEqual(calls[1][1], ("target", "draft", "tokenizer", [0]))
        self.assertEqual(calls[1][2], {"max_new": 128, "k_init": 4, "adapt_k": False,
                                      "use_early_stop": False, "eos_strict": False,
                                      "collect_margins": False})


if __name__ == "__main__":
    unittest.main(verbosity=2)
