#!/usr/bin/env python
"""Analyze lookup_bench JSONL without torch or model dependencies.

Repeats are first reduced to a median within each independent request. The
headline ratio is sum(AR request times)/sum(method request times), not an
average of speedup ratios. Bootstrap resamples paired requests within profile.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics


def load_records(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def _paired_summary(pairs, bootstrap_samples, seed):
    if not pairs:
        return dict(n_requests=0, ar_seconds=None, method_seconds=None, speedup=None,
                    saved_seconds=None, speedup_ci95=None, faster_requests=0)
    ar = sum(pair["ar"] for pair in pairs)
    candidate = sum(pair["candidate"] for pair in pairs)
    interval = None
    if bootstrap_samples > 0 and len(pairs) > 1:
        rng = random.Random(seed)
        groups = {}
        for pair in pairs:
            groups.setdefault(pair["profile"], []).append(pair)
        ratios = []
        for _ in range(bootstrap_samples):
            draw = [group[rng.randrange(len(group))] for group in groups.values() for _ in group]
            ratios.append(sum(pair["ar"] for pair in draw) / sum(pair["candidate"] for pair in draw))
        interval = [_percentile(ratios, 0.025), _percentile(ratios, 0.975)]
    return dict(n_requests=len(pairs), ar_seconds=ar, method_seconds=candidate,
                speedup=ar / candidate, saved_seconds=ar - candidate, speedup_ci95=interval,
                faster_requests=sum(pair["candidate"] < pair["ar"] for pair in pairs))


def summarize(records, scope="decode", baseline="ar", bootstrap_samples=1000, seed=42):
    if scope not in ("decode", "total"):
        raise ValueError("scope must be decode or total")
    manifest = next((row for row in records if row.get("record_type") == "manifest"), {})
    finished = next((row for row in reversed(records) if row.get("record_type") == "complete"), None)
    if finished is not None:
        expected_methods = finished["methods"]
        expected_repeats = set(range(finished["repeats"]))
    else:
        arguments = manifest.get("args", {})
        expected_methods = arguments.get("methods", "ar").split(",")
        if arguments.get("hf_anchor"):
            expected_methods += ["hf_ar", "hf_lookup"]
        expected_repeats = set(range(arguments.get("repeats", 1)))
    rows = [row for row in records if row.get("record_type") == "request"]
    errors = [row for row in rows if row.get("status", "ok") != "ok"]
    groups, observed_keys = {}, set()
    for row in rows:
        key = (row["profile"], str(row["request_id"]), row["method"], row["repeat"])
        if key in observed_keys:
            raise ValueError(f"Duplicate request/repeat/method record: {key}")
        observed_keys.add(key)
        groups.setdefault(key[:2], {}).setdefault(row["method"], {})[row["repeat"]] = row
    if baseline not in {row["method"] for row in rows}:
        raise ValueError(f"No records for baseline {baseline}")
    methods = sorted(set(expected_methods) | {row["method"] for row in rows})
    time_key = f"{scope}_seconds"
    output = dict(schema="safespec.lookup.analysis.v1", scope=scope, baseline=baseline,
                  run_finished=finished is not None, n_observed_requests=len(groups),
                  expected_repeats=sorted(expected_repeats), errors=errors,
                  aggregation="paired per-request repeat median; ratio of sums; stratified request bootstrap",
                  methods={}, profiles={})
    for method in methods:
        pairs, missing, failed, unavailable = [], [], [], []
        for (profile, request_id), by_method in sorted(groups.items()):
            reference = by_method.get(baseline, {})
            candidate = by_method.get(method, {})
            identity = dict(profile=profile, request_id=request_id)
            if set(reference) != expected_repeats or set(candidate) != expected_repeats:
                missing.append(dict(identity, baseline_repeats=sorted(reference), method_repeats=sorted(candidate)))
                continue
            if any(row.get("status", "ok") != "ok" for row in list(reference.values()) + list(candidate.values())):
                failed.append(identity)
                continue
            if any(row.get(time_key) is None for row in list(reference.values()) + list(candidate.values())):
                unavailable.append(identity)
                continue
            if any(row[time_key] <= 0 for row in list(reference.values()) + list(candidate.values())):
                raise ValueError(f"Nonpositive measured time in {profile}/{request_id}/{method}")
            reference_outputs = [reference[repeat]["tokens"] for repeat in sorted(expected_repeats)]
            candidate_outputs = [candidate[repeat]["tokens"] for repeat in sorted(expected_repeats)]
            pairs.append(dict(identity,
                              ar=statistics.median(row[time_key] for row in reference.values()),
                              candidate=statistics.median(row[time_key] for row in candidate.values()),
                              token_identical=all(a == b for a, b in zip(reference_outputs, candidate_outputs)),
                              same_token_count=all(len(a) == len(b) for a, b in zip(reference_outputs, candidate_outputs)),
                              ar_repeat_stable=all(tokens == reference_outputs[0] for tokens in reference_outputs),
                              method_repeat_stable=all(tokens == candidate_outputs[0] for tokens in candidate_outputs),
                              ar_tokens_median=statistics.median(len(tokens) for tokens in reference_outputs),
                              method_tokens_median=statistics.median(len(tokens) for tokens in candidate_outputs)))
        identical = [pair for pair in pairs if pair["token_identical"]]
        selected = _paired_summary(pairs, bootstrap_samples, seed)
        selected.update(missing_pairs=missing, failed_pairs=failed, scope_unavailable=unavailable,
                        identical_requests=len(identical), same_token_count_requests=sum(pair["same_token_count"] for pair in pairs),
                        ar_repeat_unstable=sum(not pair["ar_repeat_stable"] for pair in pairs),
                        method_repeat_unstable=sum(not pair["method_repeat_stable"] for pair in pairs),
                        identical_only=_paired_summary(identical, bootstrap_samples, seed),
                        request_pairs=pairs)
        output["methods"][method] = selected
        for profile in sorted({pair["profile"] for pair in pairs}):
            profile_pairs = [pair for pair in pairs if pair["profile"] == profile]
            profile_summary = _paired_summary(profile_pairs, bootstrap_samples, seed)
            profile_summary["identical_only"] = _paired_summary(
                [pair for pair in profile_pairs if pair["token_identical"]], bootstrap_samples, seed)
            output["profiles"].setdefault(profile, {})[method] = profile_summary
    calibration = next((row for row in records if row.get("record_type") == "calibration_state"), {})
    output["calibration_wall_seconds"] = calibration.get("wall_seconds")
    output["calibration_cost_note"] = (
        "Calibration cost belongs to this benchmark's shared experiment collection. It is not "
        "charged to one method as a measured deployment lifecycle result. Report it separately."
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="One lookup_bench JSONL run; analyze different deployments separately")
    parser.add_argument("--scope", choices=("decode", "total"), default="decode")
    parser.add_argument("--baseline", default="ar")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="Optional complete analysis JSON")
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be nonnegative")
    result = summarize(load_records(args.input), args.scope, args.baseline, args.bootstrap_samples, args.seed)
    print(f"scope={args.scope} baseline={args.baseline} finished={result['run_finished']} "
          f"requests={result['n_observed_requests']} errors={len(result['errors'])}")
    print(f"{'method':16s} {'paired':>7s} {'speedup':>9s} {'CI95':>20s} {'equal':>8s} {'missing/error/scope':>20s}")
    for method, summary in result["methods"].items():
        speedup = "n/a" if summary["speedup"] is None else f"{summary['speedup']:.4f}x"
        interval = summary["speedup_ci95"]
        ci = "n/a" if interval is None else f"[{interval[0]:.3f},{interval[1]:.3f}]"
        issue_counts = "/".join(str(len(summary[key])) for key in ("missing_pairs", "failed_pairs", "scope_unavailable"))
        print(f"{method:16s} {summary['n_requests']:7d} {speedup:>9s} {ci:>20s} "
              f"{summary['identical_requests']:8d} {issue_counts:>20s}")
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
