"""Isolated multi-model wrapper for SafeSpec's original greedy k sweep.

Based on experiments/raise_k_sweep.py at c7a77ba708e964be611bf4855088aa0db4d06ff7.
Generation stays M1 + fixed k + eos_strict=False, without early stopping.
This patch fixes record isolation and pairing; it does not validate a new method.
Place this file in the original repository's experiments/ directory.
--help, --validate-only and --summarize-only need only the Python standard library.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid


ORIGINAL_COMMIT = "c7a77ba708e964be611bf4855088aa0db4d06ff7"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KS = (2, 4, 6, 8)
PROFILES = ("repobench-p", "lcc", "multi_news", "qmsum", "samsum-long",
            "gov_report", "narrativeqa", "multifieldqa", "hotpotqa-long", "qasper")
DTYPES = ("fp32", "fp16", "bf16")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prog(message):
    print("[%s] %s" % (time.strftime("%F %T"), message), flush=True)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(tmp, path)


def write_cell(path, records):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(canonical(record) + "\n")
    os.replace(tmp, path)


def parse_csv(value, allowed, name):
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values or len(values) != len(set(values)) or set(values) - set(allowed):
        raise ValueError("Invalid/duplicate %s: %s" % (name, value))
    return values


def config_from_args(args):
    methods = parse_csv(args.methods, ["ar"] + ["raise_k%d" % k for k in KS], "methods")
    if "ar" not in methods:
        raise ValueError("--methods must contain ar for same-run pairing")
    profiles = list(PROFILES) if args.profiles == "all" else parse_csv(args.profiles, PROFILES, "profiles")
    if not args.target or not args.draft:
        raise ValueError("Specify both --target and --draft as local model directories")
    if args.limit < 0 or args.repeats < 1 or args.max_new < 1 or args.max_input < 1:
        raise ValueError("limit >= 0, repeats >= 1, max-new >= 1 and max-input >= 1 required")
    return {"target": str(Path(args.target).expanduser().resolve()),
            "draft": str(Path(args.draft).expanduser().resolve()),
            "dtype": args.dtype, "split": args.split, "methods": methods,
            "profiles": profiles, "limit": args.limit, "repeats": args.repeats,
            "max_new": args.max_new, "max_input": args.max_input,
            "data_dir": str(Path(args.data_dir).expanduser().resolve()),
            "device": args.device, "decoding": "deterministic greedy argmax",
            "mechanisms": {"M1": True, "adapt_k": False, "early_stop": False,
                           "eos_strict": False, "collect_margins": False},
            "timing": "original engine internal seconds; prefill excluded; unchanged",
            "rotation": "idx modulo number of methods, independently within each profile",
            "consistency": "exact token list versus same-run AR by profile,req,pass"}


def read_manifest(out_dir):
    path = Path(out_dir) / "manifest.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if value.get("schema_version") != 1 or not value.get("run_id"):
        raise ValueError("Unsupported or incomplete manifest")
    if digest(value["contract"]) != value.get("contract_sha256"):
        raise ValueError("Manifest contract hash mismatch")
    return value


def validate_existing_directory(out_dir, config, resume=False):
    out_dir = Path(out_dir)
    manifest = read_manifest(out_dir)
    if manifest:
        if manifest["contract"]["config"] != config:
            raise ValueError("Existing manifest configuration differs; use a new --out-dir")
        if not resume:
            raise ValueError("Existing run requires explicit --resume or a new --out-dir")
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Nonempty --out-dir has no valid manifest; refusing legacy result reuse")
    elif resume:
        raise ValueError("--resume requires an existing matching manifest")
    return manifest


def validate_contract(existing, contract):
    if existing and existing["contract"] != contract:
        changed = sorted(k for k in set(existing["contract"]) | set(contract)
                         if existing["contract"].get(k) != contract.get(k))
        raise ValueError("Resume contract changed (%s); use a new --out-dir" % ", ".join(changed))


def token_text(value):
    if isinstance(value, (tuple, list)):
        return [token_text(v) for v in value]
    if isinstance(value, dict):
        return {str(k): token_text(v) for k, v in value.items()}
    return str(value) if value is not None else None


def tokenizer_signature(tokenizer):
    vocab = tokenizer.get_vocab()
    if not vocab or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in vocab.values()):
        raise ValueError("Tokenizer vocabulary must map token strings to nonnegative integer IDs")
    special = {key: getattr(tokenizer, key + "_token_id", None)
               for key in ("bos", "eos", "unk", "sep", "pad", "cls", "mask")}
    special["all_special_tokens"] = dict(zip(tokenizer.all_special_tokens,
                                              tokenizer.all_special_ids))
    added = {}
    for idx, token in getattr(tokenizer, "added_tokens_decoder", {}).items():
        added[str(idx)] = {key: getattr(token, key, None)
                           for key in ("content", "single_word", "lstrip", "rstrip", "normalized", "special")}
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return {"vocab_entries": len(vocab), "vocab_sha256": digest(vocab),
            "special_tokens_map": token_text(tokenizer.special_tokens_map),
            "special_token_ids": special, "added_tokens": added,
            "backend_sha256": digest(json.loads(backend.to_str())) if backend is not None else None}


def check_tokenizer_compatibility(target_tokenizer, draft_tokenizer):
    target = tokenizer_signature(target_tokenizer)
    draft = tokenizer_signature(draft_tokenizer)
    if target != draft:
        changed = [key for key in target if target[key] != draft[key]]
        raise ValueError("Target/draft tokenizers are incompatible (%s); this engine shares token IDs "
                         "and has no token remapping" % ", ".join(changed))
    return {"target": target, "draft": draft, "compatible": True,
            "check": "full vocabulary IDs, special mappings, added-token flags and fast backend"}


def source_identity(root):
    paths = [Path(__file__).resolve(), root / "safespec/spec_engine.py",
             root / "safespec/raise_engine.py", root / "safespec/data_loader.py"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError("Place the script in the original repo experiments/ directory; missing: " + ", ".join(missing))
    hashes = {(path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)): file_hash(path)
              for path in paths}
    try:
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"derived_from_commit": ORIGINAL_COMMIT, "repository_head": revision, "sha256": hashes}


def model_identity(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Local model directory does not exist: %s" % directory)
    small_names = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"}
    items = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if path.name in small_names or path.suffix in (".safetensors", ".bin", ".pt", ".pth", ".model") or path.name.endswith(".index.json"):
            stat = path.stat()
            item = {"name": path.relative_to(directory).as_posix(), "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns}
            if path.name in small_names or path.suffix == ".model" or path.name.endswith(".index.json"):
                item["sha256"] = file_hash(path)
            items.append(item)
    if not (directory / "config.json").is_file():
        raise ValueError("Model config.json missing: %s" % directory)
    return {"path": str(directory.resolve()), "files": items,
            "weights_identity": "filename/size/mtime only; small config/tokenizer files SHA256, not full weight hash"}


def package_versions():
    versions = {"python": sys.version, "platform": sys.platform}
    for name in ("torch", "transformers", "tokenizers", "accelerate"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_snapshot(torch, device):
    if not torch.cuda.is_available():
        raise ValueError("This unchanged engine requires CUDA; no experiment was run")
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append({"visible_index": index, "name": props.name,
                        "total_memory_bytes": props.total_memory,
                        "capability": list(torch.cuda.get_device_capability(index))})
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
                                 "--format=csv,noheader,nounits"], capture_output=True,
                                text=True, timeout=15, check=True)
        inventory = result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        inventory = None
    return {"device_argument": device, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "visible_properties": devices, "nvidia_smi_inventory": inventory,
            "torch_cuda": torch.version.cuda}


def cell_name(method, dtype, split, profile):
    return "%s_%s_%s_%s.jsonl" % (method, dtype, split, profile)


def request_key(record):
    return record["profile"], record["req"], record["pass"]


def pair_records(records):
    """Order-independent exact pairing, including the same repetition/pass."""
    refs, seen, result = {}, set(), []
    for record in records:
        identity = (record["method"],) + request_key(record)
        if identity in seen:
            raise ValueError("Duplicate method/request/pass: %r" % (identity,))
        seen.add(identity)
        if record["method"] == "ar":
            refs[request_key(record)] = record["tokens"]
    for record in records:
        key = request_key(record)
        if key not in refs:
            raise ValueError("Missing same-pass AR reference: %r" % (key,))
        row = dict(record)
        row["consistent"] = row["tokens"] == refs[key]
        row["length_mismatch"] = len(row["tokens"]) != len(refs[key])
        row["content_mismatch"] = not row["consistent"] and not row["length_mismatch"]
        result.append(row)
    return result


def read_run_records(out_dir, manifest, filenames=None):
    """Read an explicit manifest allowlist, never glob another model's files."""
    out_dir = Path(out_dir).resolve()
    allowed = manifest["contract"]["files"]
    filenames = allowed if filenames is None else filenames
    if set(filenames) - set(allowed):
        raise ValueError("Requested files are not in this run's manifest")
    records = []
    config = manifest["contract"]["config"]
    for name in filenames:
        path = (out_dir / name).resolve()
        if path.parent != out_dir or Path(name).name != name:
            raise ValueError("Manifest result filename must be local to --out-dir")
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if not rows:
            raise ValueError("Empty result cell: %s" % name)
        profile = rows[0]["profile"]
        method = rows[0]["method"]
        if profile not in config["profiles"] or method not in config["methods"]:
            raise ValueError("Result contains a foreign profile/method: %s" % name)
        expected = {(profile, req, rep) for req in range(manifest["contract"]["requests"][profile]["n_requests"])
                    for rep in range(config["repeats"])}
        for row in rows:
            if row.get("run_id") != manifest["run_id"] or row.get("contract_sha256") != manifest["contract_sha256"]:
                raise ValueError("Foreign run identity in %s" % name)
            if (row["profile"] != profile or row["method"] != method or
                    row.get("dtype") != config["dtype"] or row.get("split") != config["split"] or
                    cell_name(method, config["dtype"], config["split"], profile) != name):
                raise ValueError("Record/file identity mismatch in %s" % name)
            if row["n_tokens"] != len(row["tokens"]) or row["n_tokens"] < 1 or not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
                raise ValueError("Invalid tokens/time in %s" % name)
        actual = [request_key(row) for row in rows]
        if set(actual) != expected or len(actual) != len(expected):
            raise ValueError("Incomplete or duplicate request grid in %s" % name)
        records.extend(rows)
    return records


def summarize(records):
    records = pair_records(records)
    groups = collections.defaultdict(list)
    per_profile = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in records:
        groups[row["method"]].append(row)
        per_profile[row["profile"]][row["method"]].append(row)

    def stats(rows):
        total_tokens = sum(row["n_tokens"] for row in rows)
        rounds = sum(row.get("rounds", 0) for row in rows)
        return {"n": len(rows), "tokens": total_tokens,
                "tpot_ms": sum(row["seconds"] for row in rows) / total_tokens * 1000,
                "mean_request_tpot_ms": statistics.mean(row["seconds"] / row["n_tokens"] for row in rows) * 1000,
                "rounds": rounds, "tokens_per_round": total_tokens / rounds if rounds else None,
                "cons": sum(row["consistent"] for row in rows), "compared": len(rows),
                "length_mismatch": sum(row["length_mismatch"] for row in rows),
                "content_mismatch": sum(row["content_mismatch"] for row in rows),
                "target_fwd": sum(row.get("target_fwd", 0) for row in rows),
                "draft_fwd": sum(row.get("draft_fwd", 0) for row in rows),
                "rejected": sum(row.get("rejected", 0) for row in rows),
                "saved_fix_fwd": sum(row.get("saved_fix_fwd", 0) for row in rows)}

    rows = []
    baseline = stats(groups["ar"])["tpot_ms"]
    for method, values in groups.items():
        row = {"method": method, **stats(values)}
        row["speedup"] = baseline / row["tpot_ms"]
        row["consist_pct"] = row["cons"] / row["compared"] * 100
        rows.append(row)
    prof_stats = {}
    for profile, methods in per_profile.items():
        cells = {method: stats(values) for method, values in methods.items()}
        for cell in cells.values():
            cell["speedup_weighted"] = cells["ar"]["tpot_ms"] / cell["tpot_ms"]
            cell["speedup_mean_request"] = cells["ar"]["mean_request_tpot_ms"] / cell["mean_request_tpot_ms"]
        prof_stats[profile] = cells
    return {"rows": rows, "per_profile": prof_stats,
            "note": "Same-run and same-pass AR pairing. M1 + non-strict EOS; not a lossless guarantee. "
                    "Forward counters are not measured GPU milliseconds or a cluster compute budget."}


def wait_free_gb(need_gb, timeout_h=24):
    if need_gb <= 0:
        return True
    deadline = time.time() + timeout_h * 3600
    while time.time() < deadline:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=15)
        try:
            free = int(result.stdout.strip().splitlines()[0])
        except (ValueError, IndexError):
            free = 0
        if free >= need_gb * 1024:
            return True
        prog("Waiting for free GPU memory, first visible inventory row=%dMiB" % free)
        time.sleep(60)
    return False


def wait_proc_gone(pattern, timeout_h=12):
    if not pattern:
        return
    if os.name == "nt":
        raise ValueError("--wait-proc requires Linux pgrep; use --wait-proc '' on Windows")
    pattern_re = "[%s]%s" % (pattern[0], pattern[1:].replace(".", r"\.") + r"\.py")
    deadline = time.time() + timeout_h * 3600
    while time.time() < deadline:
        result = subprocess.run(["pgrep", "-cf", pattern_re], capture_output=True, text=True, timeout=15)
        if result.returncode not in (0, 1):
            raise ValueError("pgrep failed: %s" % result.stderr.strip())
        if int(result.stdout.strip() or 0) == 0:
            return
        time.sleep(60)
    raise ValueError("Timed out waiting for prior experiment")


def gpu_busy_pct():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=15, check=True)
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return -1


def run_one(method, model, draft, tokenizer, ids, max_new, greedy_decode, raise_decode):
    # Original generation calls and EOS settings, unchanged.
    if method == "ar":
        tokens, seconds = greedy_decode(model, tokenizer, ids, max_new)
        return tokens, seconds, {"target_fwd": len(tokens)}
    k = int(method.split("k")[1])
    tokens, seconds, rounds, stats = raise_decode(
        model, draft, tokenizer, ids, max_new=max_new, k_init=k,
        adapt_k=False, use_early_stop=False, eos_strict=False, collect_margins=False)
    stats["k"] = k
    return tokens, seconds, stats


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, help="Unique directory for one model-pair run")
    ap.add_argument("--target", help="Existing local target model directory")
    ap.add_argument("--draft", help="Existing local draft model directory")
    ap.add_argument("--dtype", default="fp16", choices=DTYPES)
    ap.add_argument("--split", default="eval", choices=("calib", "eval"))
    ap.add_argument("--profiles", default="all")
    ap.add_argument("--methods", default="ar," + ",".join("raise_k%d" % k for k in KS))
    ap.add_argument("--limit", type=int, default=8, help="Unique requests per profile; 0 means full split")
    ap.add_argument("--repeats", type=int, default=2, help="Repeated measurements, not independent requests")
    ap.add_argument("--max-new", type=int, default=int(os.environ.get("KS_MAX_NEW", "128")))
    ap.add_argument("--max-input", type=int, default=8192)
    ap.add_argument("--data-dir", default=str(ROOT / "data/longbench/data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wait-free-gb", type=float, default=22)
    ap.add_argument("--wait-proc", default="raise_framework_cmp")
    ap.add_argument("--resume", action="store_true", help="Explicit resume, exact manifest match required")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="Config/manifest check only; no torch/model/GPU imports, downloads or writes")
    mode.add_argument("--summarize-only", action="store_true", help="Recompute same-run pairing/summary from manifest-listed records; standard library only")
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()
    if args.summarize_only:
        manifest = read_manifest(out_dir)
        if not manifest:
            raise ValueError("--summarize-only requires manifest.json")
        summary = summarize(read_run_records(out_dir, manifest))
        summary.update(run_id=manifest["run_id"], contract_sha256=manifest["contract_sha256"])
        atomic_json(out_dir / "ksweep_summary.json", summary)
        prog("Recomputed summary using only manifest-listed files; no model/GPU used")
        return 0

    config = config_from_args(args)
    existing = validate_existing_directory(out_dir, config, args.resume)
    if args.validate_only:
        print(canonical({"config_valid": True, "matching_existing_manifest": bool(existing),
                         "checks_deferred": ["local model files", "tokenizer compatibility", "source/GPU/request identity"],
                         "config": config}))
        return 0

    # All heavyweight imports are below the offline validation branches.
    sources = source_identity(ROOT)
    models = {name: model_identity(config[name]) for name in ("target", "draft")}
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    target_tok = AutoTokenizer.from_pretrained(config["target"], trust_remote_code=True, local_files_only=True)
    draft_tok = AutoTokenizer.from_pretrained(config["draft"], trust_remote_code=True, local_files_only=True)
    tokenizers = check_tokenizer_compatibility(target_tok, draft_tok)
    from safespec.data_loader import build_profiles, load_longbench_from_dir
    tasks = load_longbench_from_dir(config["data_dir"])
    profiles = build_profiles(tasks, target_tok, max_input=config["max_input"])
    selected, requests = {}, {}
    for profile in config["profiles"]:
        values = profiles.get(profile, {}).get(config["split"], [])
        values = values[:config["limit"]] if config["limit"] else values
        if not values:
            raise ValueError("Missing/empty selected profile: %s" % profile)
        if config["limit"] and len(values) != config["limit"]:
            raise ValueError("Fewer unique requests than --limit in %s" % profile)
        selected[profile] = values
        requests[profile] = {"n_requests": len(values), "encoded_prompt_sha256": digest(values),
                             "prompt_token_lengths": [len(ids) for ids in values]}
    files = [cell_name(method, config["dtype"], config["split"], profile)
             for profile in config["profiles"] for method in config["methods"]]
    import torch
    contract = {"config": config, "sources": sources, "models": models, "tokenizers": tokenizers,
                "runtime": package_versions(), "gpu": gpu_snapshot(torch, config["device"]),
                "requests": requests, "files": files}
    validate_contract(existing, contract)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / "run.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError("Run lock exists; verify no process is active before manually removing run.lock") from exc
    os.close(descriptor)
    try:
        # Recheck after acquiring the lock, preventing a racing run from claiming this directory.
        current = read_manifest(out_dir)
        if current and not args.resume:
            raise ValueError("Another run has already created a manifest in --out-dir")
        if current:
            validate_contract(current, contract)
        manifest = current or {"schema_version": 1, "run_id": str(uuid.uuid4()),
                               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "contract": contract, "contract_sha256": digest(contract)}
        manifest["status"] = "running"
        atomic_json(out_dir / "manifest.json", manifest)
        wait_proc_gone(args.wait_proc)
        if not wait_free_gb(args.wait_free_gb):
            raise ValueError("Timed out waiting for GPU memory")
        from safespec.spec_engine import load_model, greedy_decode
        from safespec.raise_engine import raise_decode
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[config["dtype"]]
        model, tok = load_model(config["target"], device=config["device"], dtype=dtype)
        draft, loaded_draft_tok = load_model(config["draft"], device=config["device"], dtype=dtype)
        if check_tokenizer_compatibility(tok, loaded_draft_tok) != tokenizers:
            raise ValueError("Tokenizer identity changed while loading models")
        methods = config["methods"]
        for profile, reqs in selected.items():
            names = [cell_name(method, config["dtype"], config["split"], profile) for method in methods]
            if all((out_dir / name).is_file() for name in names):
                pair_records(read_run_records(out_dir, manifest, names))
                prog("RESUME validated complete profile %s" % profile)
                continue
            # With explicit --resume an interrupted profile is rerun as a whole, preserving rotation.
            recs = []
            for idx in range(config["repeats"] * len(reqs)):
                ridx = idx % len(reqs)
                rotation = idx % len(methods)
                util = gpu_busy_pct()
                for method in methods[rotation:] + methods[:rotation]:
                    tokens, seconds, stats = run_one(method, model, draft, tok, reqs[ridx], config["max_new"], greedy_decode, raise_decode)
                    record = {"run_id": manifest["run_id"], "contract_sha256": manifest["contract_sha256"],
                              "method": method, "profile": profile, "req": ridx, "pass": idx // len(reqs),
                              "dtype": config["dtype"], "split": config["split"],
                              "n_tokens": len(tokens), "seconds": seconds, "tokens": tokens, "gpu_util": util}
                    record.update({key: value for key, value in stats.items() if key != "margins"})
                    recs.append(record)
            recs = pair_records(recs)
            for method, name in zip(methods, names):
                rows = [record for record in recs if record["method"] == method]
                write_cell(out_dir / name, rows)
                prog("DONE %s n=%d TPOT=%.3fms" % (name, len(rows), sum(row["seconds"] for row in rows) / sum(row["n_tokens"] for row in rows) * 1000))
        summary = summarize(read_run_records(out_dir, manifest))
        summary.update(run_id=manifest["run_id"], contract_sha256=manifest["contract_sha256"])
        atomic_json(out_dir / "ksweep_summary.json", summary)
        manifest["status"] = "complete"
        manifest["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_json(out_dir / "manifest.json", manifest)
        prog("=== END ===")
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        sys.exit(2)
