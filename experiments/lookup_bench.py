#!/usr/bin/env python
"""Paired, calibrated lookup speculation experiments (single request, greedy).

Example:
    python experiments/lookup_bench.py --target MODEL --data-dir DATA \
        --profiles lcc,repobench-p --out experiments/results_lookup/run.jsonl --quick

The default evaluation freezes calibration evidence. All custom policies share
the same executor. HF anchors, when requested, report complete generate time;
they deliberately do not pretend that this is a decode-only measurement.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_METHODS = "ar,fixed2,fixed4,fixed8,heuristic,cost_aware,no_cost,pooled"
SCHEMA = "safespec.lookup.v1"


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default=os.environ.get("TARGET_MODEL"), required=not bool(os.environ.get("TARGET_MODEL")))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", help="LongBench data directory")
    source.add_argument("--prompts-jsonl", help="Each row: id, profile, prompt, split=calib|eval")
    p.add_argument("--profiles", default="lcc,repobench-p,multi_news")
    p.add_argument("--out", required=True)
    p.add_argument("--methods", default=DEFAULT_METHODS)
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--max-input", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--min-match", type=int, default=2)
    p.add_argument("--max-match", type=int, default=8)
    p.add_argument("--context-buckets", default="2048,8192,32768")
    p.add_argument("--calib-limit", type=int, default=8, help="Calibration requests per profile")
    p.add_argument("--eval-limit", type=int, default=20, help="Held-out requests per profile")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--calib-repeats", type=int, default=7)
    p.add_argument("--calib-warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--online-update", action="store_true", help="Update each method separately; reset evidence between repeats")
    p.add_argument("--hf-anchor", action="store_true", help="Add HF AR and official prompt lookup, total-time scope only")
    p.add_argument("--quick", action="store_true", help="Pilot only: 2 calibration, 4 evaluation, 1 repeat")
    return p


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_requests(args):
    """Keep the published LongBench split, or require explicit custom splits."""
    from safespec.data_loader import SPLIT, build_prompt, load_longbench_from_dir
    selected = set(args.profiles.split(","))
    rows = []
    if args.prompts_jsonl:
        with open(args.prompts_jsonl, encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["profile"] not in selected:
                    continue
                if row["split"] not in ("calib", "eval"):
                    raise ValueError("Custom prompts require split=calib or eval")
                rows.append({key: row[key] for key in ("id", "profile", "prompt", "split")})
    else:
        tasks = load_longbench_from_dir(args.data_dir)
        for profile in sorted(selected):
            if profile not in tasks:
                raise ValueError(f"Requested LongBench profile missing: {profile}")
            n_cal, n_eval = SPLIT[profile]
            for index, sample in enumerate(tasks[profile][:n_cal + n_eval]):
                rows.append(dict(id=f"{profile}:{index}", profile=profile,
                                 prompt=build_prompt(profile, sample),
                                 split="calib" if index < n_cal else "eval"))
    limited, counts = [], {}
    for row in rows:
        key = row["profile"], row["split"]
        limit = args.calib_limit if row["split"] == "calib" else args.eval_limit
        if counts.get(key, 0) < limit:
            row["id"] = str(row["id"])
            row["prompt_sha256"] = _digest(row["prompt"])
            limited.append(row)
            counts[key] = counts.get(key, 0) + 1
    identities = [(row["profile"], row["id"]) for row in limited]
    if len(identities) != len(set(identities)):
        raise ValueError("Request IDs must be unique within a profile, including across splits")
    hashes = {split: {row["prompt_sha256"] for row in limited if row["split"] == split}
              for split in ("calib", "eval")}
    if hashes["calib"] & hashes["eval"]:
        raise ValueError("The calibration and evaluation prompts overlap")
    for profile in selected:
        if not all(counts.get((profile, split), 0) for split in ("calib", "eval")):
            raise ValueError(f"Both independent splits are required for {profile}")
    return limited


def length_bucket(length, bounds):
    return next((bound for bound in bounds if length <= bound), bounds[-1])


def _sync(torch, device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _crop(cache, length):
    if hasattr(cache, "crop"):
        cache.crop(length)
    else:
        for layer in cache.layers:
            layer.crop(length)


def measure_costs(model, prompt_ids, max_k, warmup, repeats, min_match, max_match):
    """Measure each real width k+1 on a prefilled cache, plus CPU lookup.

Forward/argmax/readback/crop are timed together. Initial prefill and index
construction are excluded here and retained separately in full-request runs.
This is a local cost approximation, not an end-to-end speedup measurement.
"""
    import torch
    from safespec.lookup_engine import SuffixIndex
    device = next(model.parameters()).device
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    costs, samples = {}, {}
    with torch.inference_mode():
        output = model(input_ids=prompt, use_cache=True)
        cache = output.past_key_values
        root = int(output.logits[0, -1].argmax().item())
        del output
        length = len(prompt_ids)
        order = list(range(max_k + 1))
        for k in order:
            block = torch.tensor([[root] * (k + 1)], dtype=torch.long, device=device)
            measurements = []
            for repetition in range(warmup + repeats):
                _crop(cache, length)
                _sync(torch, device)
                started = time.perf_counter()
                out = model(input_ids=block, past_key_values=cache, use_cache=True)
                out.logits[0].argmax(dim=-1).cpu().tolist()
                cache = out.past_key_values
                del out
                _crop(cache, length + 1)
                _sync(torch, device)
                elapsed = (time.perf_counter() - started) * 1000
                if repetition >= warmup:
                    measurements.append(elapsed)
            costs[k] = statistics.median(measurements)
            samples[k] = measurements
    index = SuffixIndex(prompt_ids + [root], min_match=min_match, max_match=max_match)
    lookup_samples = []
    for repetition in range(warmup + repeats):
        started = time.perf_counter()
        index.propose(max_k)
        elapsed = (time.perf_counter() - started) * 1000
        if repetition >= warmup:
            lookup_samples.append(elapsed)
    return dict(target_ms=costs, target_samples_ms=samples,
                lookup_ms=statistics.median(lookup_samples), lookup_samples_ms=lookup_samples,
                context_length=length,
                scope="prefilled_forward_argmax_readback_crop_plus_lookup")


class AcceptanceHeuristic:
    """Simple acceptance-only baseline, restarted for each request."""
    def __init__(self, max_k):
        self.depth = min(4, max_k)
        self.max_k = max_k

    def choose(self, available, remaining, bucket=0):
        return min(self.depth, available, max(remaining - 1, 0))

    def update(self, proposed, matched, bucket=0):
        if proposed:
            self.depth = (min(self.max_k, self.depth + 1) if matched == proposed
                          else max(1, self.depth - 1))


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _hf_run(model, ids, max_new_tokens, eos_token_ids, lookup_k=None):
    import torch
    from transformers import GenerationConfig
    device = next(model.parameters()).device
    inputs = torch.tensor([ids], dtype=torch.long, device=device)
    # Some released model generation_config files enable repetition penalties.
    # Use a fresh greedy configuration so these anchors match the raw-logit
    # custom executor instead of silently comparing different decoding rules.
    generation = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                  bos_token_id=getattr(model.config, "bos_token_id", None),
                                  eos_token_id=list(eos_token_ids) if eos_token_ids else None,
                                  pad_token_id=eos_token_ids[0] if eos_token_ids else 0)
    kwargs = dict(generation_config=generation, attention_mask=torch.ones_like(inputs))
    if lookup_k is not None:
        generation.prompt_lookup_num_tokens = lookup_k
    _sync(torch, device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(inputs, **kwargs)
    _sync(torch, device)
    return dict(tokens=generated[0, len(ids):].tolist(), total_seconds=time.perf_counter() - started,
                decode_seconds=None, prefill_seconds=None, setup_seconds=None,
                rounds=[], target_forwards=None)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.quick:
        args.calib_limit = min(args.calib_limit, 2)
        args.eval_limit = min(args.eval_limit, 4)
        args.repeats = 1
        args.calib_repeats = min(args.calib_repeats, 3)
        args.calib_warmup = min(args.calib_warmup, 1)
    for key in ("max_input", "max_new_tokens", "max_k", "calib_limit", "eval_limit", "repeats", "calib_repeats"):
        if getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    bounds = sorted(set(int(x) for x in args.context_buckets.split(",")))
    if not bounds or bounds[0] < 1:
        raise ValueError("Context bucket bounds must be positive")
    methods = args.methods.split(",")
    allowed = {"ar", "heuristic", "cost_aware", "no_cost", "pooled"}
    for name in methods:
        if name not in allowed and not (name.startswith("fixed") and name[5:].isdigit()
                                         and 1 <= int(name[5:]) <= args.max_k):
            raise ValueError(f"Unknown method or depth outside --max-k: {name}")
    if "ar" not in methods or len(methods) != len(set(methods)):
        raise ValueError("Methods must be unique and include the paired ar baseline")
    requests = load_requests(args)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safespec.cost_aware_policy import CostTable, SurvivalEstimator, CostAwarePolicy
    from safespec.lookup_engine import decode_lookup
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.target, dtype=getattr(torch, args.dtype),
                                                attn_implementation=args.attn_implementation).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    raw_eos = getattr(model.generation_config, "eos_token_id", None)
    if raw_eos is None:
        raw_eos = tokenizer.eos_token_id
    eos_ids = () if raw_eos is None else tuple(raw_eos if isinstance(raw_eos, (tuple, list)) else [raw_eos])
    for row in requests:
        row["prompt_ids"] = tokenizer(row["prompt"], truncation=True, max_length=args.max_input)["input_ids"]
        row["context_length"] = len(row["prompt_ids"])
        row["context_bucket"] = length_bucket(row["context_length"], bounds)
    # Truncation can map previously distinct prompts to the same effective input.
    effective = {split: {tuple(row["prompt_ids"]) for row in requests if row["split"] == split}
                 for split in ("calib", "eval")}
    if effective["calib"] & effective["eval"]:
        raise ValueError("Calibration/evaluation token sequences overlap after truncation")
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        def write(record):
            stream.write(json.dumps(dict(schema=SCHEMA, **record), ensure_ascii=False) + "\n")
            stream.flush()
        write(dict(record_type="manifest", created_utc=datetime.now(timezone.utc).isoformat(),
                   args=vars(args), python=platform.python_version(), platform=platform.platform(),
                   versions={name: _version(name) for name in ("torch", "transformers", "numpy")},
                   model_type=model.config.model_type, model_revision=getattr(model.config, "_commit_hash", None),
                   device_name=torch.cuda.get_device_name() if str(args.device).startswith("cuda") else "cpu",
                   timing="decode excludes prefill and index setup; total includes both; model load excluded",
                   evaluation_learning="per-method online; repeat-reset" if args.online_update else "frozen calibration",
                   heuristic_learning="within-request acceptance feedback, restarted for each request",
                   request_ids={split: [f"{r['profile']}/{r['id']}" for r in requests if r["split"] == split]
                                for split in ("calib", "eval")}))
        calibration_started = time.perf_counter()
        calibrated, estimators = {}, {}
        cal_rows = [row for row in requests if row["split"] == "calib"]
        for profile in sorted({row["profile"] for row in requests}):
            profile_cal = [row for row in cal_rows if row["profile"] == profile]
            estimator = SurvivalEstimator()
            for bucket in sorted({row["context_bucket"] for row in profile_cal}):
                representatives = [row for row in profile_cal if row["context_bucket"] == bucket]
                representative = sorted(representatives, key=lambda row: row["context_length"])[len(representatives) // 2]
                measured = measure_costs(model, representative["prompt_ids"], args.max_k,
                                         args.calib_warmup, args.calib_repeats, args.min_match, args.max_match)
                calibrated[profile, bucket] = dict(table=CostTable(measured["target_ms"], measured["lookup_ms"]),
                                                    measured_length=measured["context_length"])
                write(dict(record_type="calibration_cost", profile=profile, context_bucket=bucket,
                           representative_id=representative["id"], **measured))
            for request in profile_cal:
                result = decode_lookup(model, request["prompt_ids"], max_new_tokens=args.max_new_tokens,
                                       eos_token_ids=eos_ids, max_k=args.max_k,
                                       min_match=args.min_match, max_match=args.max_match,
                                       choose_k=lambda available, remaining, bucket: min(available, remaining - 1, args.max_k),
                                       observe=estimator.update, record_rounds=True)
                write(dict(record_type="calibration_request", profile=profile, request_id=request["id"],
                           context_length=request["context_length"], **result))
            estimators[profile] = estimator.to_dict()
        calibration_seconds = time.perf_counter() - calibration_started
        write(dict(record_type="calibration_state", wall_seconds=calibration_seconds,
                   estimators=estimators,
                   costs=[dict(profile=profile, context_bucket=bucket, measured_length=value["measured_length"],
                               costs=value["table"].to_dict()) for (profile, bucket), value in calibrated.items()]))
        # Warm both paths before recording evaluation; do not update estimators.
        warm_ids = cal_rows[0]["prompt_ids"]
        for depth in (0, args.max_k):
            decode_lookup(model, warm_ids, max_new_tokens=min(16, args.max_new_tokens), eos_token_ids=eos_ids,
                          max_k=depth, min_match=args.min_match, max_match=args.max_match, record_rounds=False)
        if args.hf_anchor:
            for depth in (None, args.max_k):
                _hf_run(model, warm_ids, min(16, args.max_new_tokens), eos_ids, depth)
        eval_rows = [row for row in requests if row["split"] == "eval"]
        evaluated = methods + (["hf_ar", "hf_lookup"] if args.hf_anchor else [])
        for repeat in range(args.repeats):
            states = {(profile, method): SurvivalEstimator.from_dict(copy.deepcopy(state), pooled=method == "pooled")
                      for profile, state in estimators.items() for method in ("cost_aware", "no_cost", "pooled")}
            for request_index, request in enumerate(eval_rows):
                ordered = list(evaluated)
                random.Random(args.seed + repeat * 100003 + request_index).shuffle(ordered)
                results = {}
                available_buckets = [bucket for profile, bucket in calibrated if profile == request["profile"]]
                table_bucket = min(available_buckets, key=lambda b: abs(b - request["context_bucket"]))
                calibrated_cell = calibrated[request["profile"], table_bucket]
                for order_index, method in enumerate(ordered):
                    chooser, observer = None, None
                    policy = None
                    if method.startswith("fixed"):
                        fixed = int(method[5:])
                        chooser = lambda available, remaining, bucket, k=fixed: min(k, available, remaining - 1)
                    elif method == "heuristic":
                        heuristic = AcceptanceHeuristic(args.max_k)
                        chooser, observer = heuristic.choose, heuristic.update
                    elif method in ("cost_aware", "no_cost", "pooled"):
                        estimator = states[request["profile"], method]
                        policy = CostAwarePolicy(calibrated_cell["table"], estimator, ignore_cost=method == "no_cost")
                        chooser = policy.choose
                        observer = estimator.update if args.online_update else None
                    identity = dict(record_type="request", profile=request["profile"], request_id=request["id"],
                                    prompt_sha256=request["prompt_sha256"], repeat=repeat, method=method,
                                    order_index=order_index, context_length=request["context_length"],
                                    context_bucket=request["context_bucket"], calibration_bucket=table_bucket,
                                    calibration_context_length=calibrated_cell["measured_length"],
                                    calibration_extrapolated=table_bucket != request["context_bucket"])
                    try:
                        if method.startswith("hf_"):
                            result = _hf_run(model, request["prompt_ids"], args.max_new_tokens, eos_ids,
                                             args.max_k if method == "hf_lookup" else None)
                        else:
                            result = decode_lookup(model, request["prompt_ids"], max_new_tokens=args.max_new_tokens,
                                                   eos_token_ids=eos_ids, choose_k=chooser,
                                                   max_k=0 if method == "ar" else args.max_k,
                                                   min_match=args.min_match, max_match=args.max_match,
                                                   observe=observer, record_rounds=True)
                        result["token_count"] = len(result["tokens"])
                        result["status"] = "ok"
                        if policy is not None and not args.online_update:
                            for round_row in result["rounds"]:
                                choices = policy.scores(round_row["available"],
                                                        max(args.max_new_tokens - round_row["output_position"], 1),
                                                        round_row["bucket"])
                                round_row["frozen_policy_scores"] = choices
                        results[method] = dict(identity, **result)
                    except Exception as error:
                        write(dict(identity, status="error", error_type=type(error).__name__, error=str(error)))
                        raise
                reference = results["ar"]["tokens"]
                hf_reference = results.get("hf_ar", {}).get("tokens")
                for method in ordered:
                    result = results[method]
                    result["consistent_with_ar"] = result["tokens"] == reference
                    if hf_reference is not None:
                        result["consistent_with_hf_ar"] = result["tokens"] == hf_reference
                    write(result)
                print(f"[repeat {repeat + 1}/{args.repeats}] {request['profile']} {request['id']} "
                      + " ".join(f"{m}={results[m]['total_seconds']:.3f}s" for m in ordered), flush=True)
        write(dict(record_type="complete", evaluation_requests=len(eval_rows), repeats=args.repeats,
                   methods=evaluated, calibration_wall_seconds=calibration_seconds))
    print(f"Saved measured records to {output_path}")


if __name__ == "__main__":
    main()
