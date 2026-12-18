"""Pair merged and split correction schedules on live greedy GPU requests.

Archived decisions are checked against the frozen calibration before generation.
Archived answers are comparison targets, never inputs or forced actions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys

from gpu_ablation_reference import (CostAwarePolicy, CostTable, SurvivalEstimator,
                                    _paired_summary, build_prompt)

METHODS = ("ar", "merged", "split")
FIELDS = ("output_position", "bucket", "available", "chosen_k", "matched",
          "committed", "target_forward")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def signature(row, detailed=False):
    return [(tuple(t[k] for k in FIELDS),
             tuple(t["candidate_ids"]) if detailed else ()) for t in row["rounds"]]


def read_archive(path,selector='enumerate'):
    """Load one of the archived clean lookup campaigns, not the pilot."""
    man = cal = end = None
    refs = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            typ = row["record_type"]
            if typ == "manifest":
                man = row
            elif typ == "calibration_state":
                cal = row
            elif typ == "complete":
                end = row
            elif typ == "request" and row["method"] in ("ar", "cost_aware") and row["repeat"] == 0:
                require(row["status"] == "ok", "invalid reference row")
                key = row["request_id"], row["method"]
                require(key not in refs, "duplicate reference row")
                # Discard large per-choice score tables.
                for t in row["rounds"]:
                    t.pop("frozen_policy_scores", None)
                refs[key] = row
    require(man and cal and end and not man["args"]["online_update"], "incomplete or non-frozen archive")
    args = man["args"]
    costs = {(c["profile"], c["context_bucket"]): CostTable.from_dict(c["costs"])
             for c in cal["costs"]}
    states = {k: SurvivalEstimator.from_dict(v) for k, v in cal["estimators"].items()}
    require(selector in ('enumerate','bounded'),"invalid selector")
    compiled={}
    if selector=='bounded':
        from gpu_ablation_bound import BoundedPolicy
        for (p,cb),cost in costs.items():
            bounded=BoundedPolicy(cost,states[p],args["min_match"],args["max_match"])
            original=CostAwarePolicy(cost,states[p])
            for bucket,choices in bounded.entries.items():
                require(all(original.choose(d,d+1,bucket)==v for d,v in enumerate(choices)),
                        f"bounded table differs for {p}, {cb}, {bucket}")
            compiled[p,cb]=bounded
    requests = []
    for key in man["request_ids"]["eval"]:
        prof, rid = key.split("/")
        rec = refs[rid, "cost_aware"]
        ar = refs[rid, "ar"]
        require(rec["profile"] == prof and rec["prompt_sha256"] == ar["prompt_sha256"],
                f"unpaired reference {rid}")
        table = costs[prof, rec["calibration_bucket"]]
        policy = (compiled[prof,rec["calibration_bucket"]] if selector=="bounded" else CostAwarePolicy(table,states[prof]))
        for t in rec["rounds"]:
            remaining = args["max_new_tokens"] - t["output_position"]
            require(policy.choose(t["available"], remaining, t["bucket"]) == t["chosen_k"],
                    f"cannot reproduce frozen policy at {rid}")
        requests.append(dict(profile=prof, rid=rid, policy=policy, old=rec, old_ar=ar))
    require(len(requests) == end["evaluation_requests"] > 0, "archive size mismatch")
    return man, requests


def prepare_prompts(data_dir, tokenizer, man, requests):
    """Use archived zero-based indices, including one calibration warm-up per task."""
    cfg = man["args"]
    tasks = {r["profile"] for r in requests}
    by_task = {}
    for prof in tasks:
        require(prof in {"lcc", "multi_news", "qasper", "repobench-p"}, "unexpected task")
        with (data_dir / (prof + ".jsonl")).open(encoding="utf-8") as f:
            by_task[prof] = [json.loads(line) for line in f if line.strip()]

    def load(prof, rid):
        task, idx = rid.split(":")
        require(task == prof and int(idx) >= 0, "unexpected request id")
        prompt = build_prompt(prof, by_task[prof][int(idx)])
        ids = tokenizer(prompt, truncation=True, max_length=cfg["max_input"])["input_ids"]
        return ids, sha(prompt.encode("utf-8"))

    warm = {}
    for key in man["request_ids"]["calib"]:
        task, rid = key.split("/")
        if task in tasks and task not in warm:
            warm[task] = load(task, rid)[0]
    for r in requests:
        ids, h = load(r["profile"], r["rid"])
        require(h == r["old"]["prompt_sha256"], "LongBench prompt hash mismatch at " + r["rid"])
        require(len(ids) == r["old"]["context_length"], "tokenizer length mismatch at " + r["rid"])
        require(all(ids != w for w in warm.values()), "warm-up and evaluation overlap")
        r["ids"] = ids
    return warm


def audit(row, method, n_input, max_new, eos):
    """Reconstruct actual calls, unmaterialized terminal roots and merge opportunities."""
    ts = row["rounds"]
    c = Counter({k: 0 for k in ("calls", "forward_rounds", "proposals", "matched",
                                 "mismatch", "mergeable", "repair_alone", "repair_exit",
                                 "terminal", "tokens")})
    correction = False
    for i, t in enumerate(ts):
        k, m = t["chosen_k"], t["matched"]
        require(0 <= m <= k <= t["available"] and len(t["candidate_ids"]) == k,
                "bad candidate lengths")
        require(t["repair"] == correction and t["output_position"] == c["tokens"],
                "correction state or output position mismatch")
        require(t["committed"] == 1 + m, "bad commit")
        if not t["target_forward"]:
            require(i == len(ts) - 1 and k == 0 and t["calls"] == 0, "bad terminal root")
            c["terminal"] += 1
            c["repair_exit"] += int(correction)
        else:
            eligible = correction and k > 0
            require(t["calls"] == 1 + int(eligible and method == "split"), "bad call count")
            c["mergeable"] += int(eligible)
            c["repair_alone"] += int(correction and not k)
            c["forward_rounds"] += 1
        c["calls"] += t["calls"]
        c["tokens"] += t["committed"]
        c["proposals"] += k
        c["matched"] += m
        correction = m < k
        c["mismatch"] += int(correction)
    require(c["mismatch"] == c["mergeable"] + c["repair_alone"] + c["repair_exit"],
            "unaccounted correction")
    require(c["calls"] == row["target_forwards"] and c["proposals"] == row["proposed_tokens"]
            and c["matched"] == row["matched_tokens"], "counter mismatch")
    require(c["tokens"] == len(row["tokens"]) == row["committed_tokens"]
            and c["tokens"] == c["forward_rounds"] + c["matched"] + c["terminal"],
            "token accounting failed")
    require(0 < c["tokens"] <= max_new and not set(row["tokens"][:-1]).intersection(eos)
            and (c["tokens"] == max_new or row["tokens"][-1] in eos), "bad termination")
    require(row["final_cache_length"] == n_input + c["tokens"] - c["terminal"], "bad KV length")
    require(row["total_seconds"] >= row["decode_seconds"] > 0, "invalid timing")
    return dict(c)


def order(seed, idx, rep):
    # Randomized 3x3 cyclic order, balanced by position within each group of 3 passes.
    names = list(METHODS)
    random.Random(seed + idx + (rep // 3) * 100003).shuffle(names)
    j = rep % 3
    return names[j:] + names[:j]


def reduce_pair(rows, r, rep, sequence):
    a, m, s = (rows[k] for k in METHODS)
    actions = signature(m, True) == signature(s, True)
    same = m["tokens"] == s["tokens"]
    delta = s["target_forwards"] - m["target_forwards"]
    if actions:
        require(delta == m["counts"]["mergeable"], "extra-call identity failed")
    return dict(profile=r["profile"], request_id=r["rid"], repeat=rep, order=sequence,
                identical_outputs=same, identical_trace=actions,
                identical_output_and_trace=same and actions,
                merged_equals_ar=m["tokens"] == a["tokens"],
                split_equals_ar=s["tokens"] == a["tokens"],
                merged_equals_archive=m["tokens"] == r["old"]["tokens"],
                ar_equals_archive=a["tokens"] == r["old_ar"]["tokens"],
                merged_trace_equals_archive=signature(m) == signature(r["old"]),
                actual_extra_calls=delta,
                predicted_extra_given_merged_trace=m["counts"]["mergeable"],
                methods={k: {p: row[p] for p in ("counts", "decode_seconds", "total_seconds")}
                         for k, row in rows.items()})


def summarize(pairs, n_requests, repeats, seed):
    by_id = defaultdict(list)
    for x in pairs:
        by_id[x["profile"], x["request_id"]].append(x)
    require(len(by_id) == n_requests and all(sorted(v["repeat"] for v in g) == list(range(repeats))
                                             for g in by_id.values()), "incomplete repetitions")
    flags = [k for k, value in pairs[0].items() if type(value) is bool]
    summary = dict(n_requests=n_requests, repeats=repeats,
                   request_counts_all_repeats={k: sum(all(x[k] for x in g) for g in by_id.values())
                                               for k in flags},
                   all_requests_included=True, bootstrap_samples=1000, seed=seed,
                   call_counts_by_pass=[], time_ratios={})
    for rep in range(repeats):
        sub = [p for p in pairs if p["repeat"] == rep]
        counts = {}
        for method in METHODS:
            totals = Counter()
            for p in sub:
                totals.update(p["methods"][method]["counts"])
            counts[method] = dict(totals)
        summary["call_counts_by_pass"].append(dict(
            repeat=rep, methods=counts, actual_extra_calls=sum(p["actual_extra_calls"] for p in sub),
            changed_traces=sum(not p["identical_trace"] for p in sub)))
    for field in ("decode_seconds", "total_seconds"):
        summary["time_ratios"][field] = {}
        for base, candidate in (("split", "merged"), ("ar", "merged"), ("ar", "split")):
            sample = []
            for (prof, rid), group in sorted(by_id.items()):
                def med(method):
                    return median(x["methods"][method][field] for x in group)
                sample.append(dict(profile=prof, request_id=rid, ar=med(base), candidate=med(candidate)))
            stats = _paired_summary(sample, 1000, seed)
            stats["numerator_seconds"] = stats.pop("ar_seconds")
            stats["denominator_seconds"] = stats.pop("method_seconds")
            summary["time_ratios"][field][f"{base}_over_{candidate}"] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Original clean .jsonl.gz file")
    parser.add_argument("--selector",choices=["enumerate","bounded"],default="enumerate",help="Apply the same selector to both schedules.")
    parser.add_argument("--check-archive", action="store_true", help="Only check archived decisions, no GPU")
    parser.add_argument("--target", type=Path, help="Local model and tokenizer directory")
    parser.add_argument("--data-dir", type=Path, help="Original LongBench data directory")
    parser.add_argument("--out", type=Path, help="Fresh directory, never overwritten")
    parser.add_argument("--limit-per-task", type=int, default=0, help="0 = all, positive = smoke test")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    require(args.repeats > 0 and args.limit_per_task >= 0, "invalid repeats or limit")
    man, reqs = read_archive(args.archive,args.selector)
    cfg = man["args"]
    archive_hash = sha(args.archive.read_bytes())
    print(f"Archive SHA-256 {archive_hash}, {len(reqs)} requests, {args.selector} policy matches.", flush=True)
    if args.check_archive:
        return
    if not (args.target and args.data_dir and args.out):
        parser.error("GPU run requires --target --data-dir --out")
    require(not args.out.exists(), "choose a fresh output path")
    if args.limit_per_task:
        seen = Counter()
        subset = []
        for r in reqs:
            seen[r["profile"]] += 1
            if seen[r["profile"]] <= args.limit_per_task:
                subset.append(r)
        reqs = subset

    import torch
    import transformers
    from gpu_ablation_engine import decode_lookup
    require(torch.cuda.is_available(), "CUDA is required for live timings")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    warm = prepare_prompts(args.data_dir, tokenizer, man, reqs)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.target, dtype=getattr(torch, cfg["dtype"]), local_files_only=True,
        attn_implementation=cfg["attn_implementation"]).to("cuda").eval()
    require(model.config.model_type == man["model_type"], "model family mismatch")
    require(model.dtype == getattr(torch, cfg["dtype"]), "run dtype differs from archive")
    if Path(cfg["target"]).name == "Qwen2.5-7B-Instruct":
        require((model.config.hidden_size, model.config.num_hidden_layers,
                 model.config.vocab_size) == (3584, 28, 152064),
                "expected the Qwen2.5-7B-Instruct architecture")
    raw_eos = model.generation_config.eos_token_id
    if raw_eos is None:
        raw_eos = tokenizer.eos_token_id
    eos = () if raw_eos is None else tuple(raw_eos if isinstance(raw_eos, (tuple, list)) else [raw_eos])

    def execute(method, ids, policy):
        row = decode_lookup(model, ids, max_new_tokens=cfg["max_new_tokens"], eos_token_ids=eos,
                            min_match=cfg["min_match"], max_match=cfg["max_match"],
                            max_k=0 if method == "ar" else cfg["max_k"],
                            choose_k=None if method == "ar" else policy.choose,
                            split_repair=method == "split", record_rounds=True)
        row["counts"] = audit(row, method, len(ids), cfg["max_new_tokens"], eos)
        return row

    # Warm both schedules and AR identically on held-out calibration prompts.
    for prof, ids in sorted(warm.items()):
        policy = next(r["policy"] for r in reqs if r["profile"] == prof)
        for method in METHODS:
            execute(method, ids, policy)

    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="safespec.repair_ablation.v1", created=datetime.now(timezone.utc).isoformat(),
                    cli=vars(args), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    transformers=transformers.__version__, cuda=torch.version.cuda, python=sys.version,
                    checkpoint_type=model.config.model_type, dtype=str(model.dtype), eos=eos,
                    model_config_sha256=sha((args.target / "config.json").read_bytes()),
                    original_model=cfg["target"], original_args=cfg, archive_sha256=archive_hash,
                    input_ids_sha256={r["rid"]: sha(json.dumps(r["ids"]).encode()) for r in reqs},
                    source_sha256={f.name: sha(f.read_bytes()) for f in list(Path(__file__).parent.glob("gpu_ablation*.py"))+[Path(__file__).with_name("prefix_stop.py")]},
                    calibration="archived, frozen. No forced tokens, matches or choices.",
                    timing="decode excludes prefill/setup. total includes both. Excludes offline calibration.")
    def dump(file, data):
        with (args.out / file).open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)

    dump("manifest.json", manifest)
    pairs = []
    with (args.out / "paired.jsonl").open("x", encoding="utf-8") as stream:
        for rep in range(args.repeats):
            for idx, r in enumerate(reqs):
                sequence = order(args.seed, idx, rep)
                rows = {k: execute(k, r["ids"], r["policy"]) for k in sequence}
                pair = reduce_pair(rows, r, rep, sequence)
                pairs.append(pair)
                stream.write(json.dumps(dict(pair=pair, raw=rows), allow_nan=False) + "\n")
                stream.flush()
                print(rep, r["rid"], "delta", pair["actual_extra_calls"],
                      "same", pair["identical_output_and_trace"], flush=True)
    result = summarize(pairs, len(reqs), args.repeats, args.seed)
    result["smoke_subset"] = bool(args.limit_per_task)
    dump("summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
