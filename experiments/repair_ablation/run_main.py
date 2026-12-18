"""Run the predeclared Qwen K=8 paired GPU ablation, or verify a completed run."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_ablation import (METHODS, audit, order, read_archive, reduce_pair,
                          require, sha, summarize)

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "results" / "main_clean.jsonl.gz"
DIGEST = "356e80376dacc3676b9d9477c95d9d099f501961c740e7beaf0f4270d874e11d"
TASKS = ("lcc", "repobench-p", "multi_news", "qasper")
SEED = 42
REPEATS = 3


def load_main(archive):
    require(sha(archive.read_bytes()) == DIGEST, "expected the original main_clean.jsonl.gz")
    _, reqs = read_archive(archive)
    require(Counter(r["profile"] for r in reqs) == Counter({t: 20 for t in TASKS}),
            "expected 20 held-out requests per task")
    require(len({r["rid"] for r in reqs}) == 80, "non-unique evaluation ids")
    calls = extra = 0
    for r in reqs:
        steps = r["old"]["rounds"]
        calls += sum(t["target_forward"] for t in steps)
        extra += sum(a["matched"] < a["chosen_k"] and b["target_forward"] and b["chosen_k"] > 0
                     for a, b in zip(steps, steps[1:]))
    require((calls, extra) == (5966, 1231), "archived call reconstruction changed")
    print(f"Archived fixed-trace counts ONLY: merged {calls}, hypothetical split {calls + extra}.",
          flush=True)
    return reqs


def smoke_sample(reqs):
    first = {}
    for r in reqs:
        first.setdefault(r["profile"], r)
    return list(first.values())


def verify_pair(item, ref, rep, idx, eos):
    """Check each full trace and derive the paired observation afresh."""
    raw = item["raw"]
    sequence = order(SEED, idx, rep)
    require(list(raw) == sequence, "unexpected execution order")
    for method in METHODS:
        row = raw[method]
        counts = audit(row, method, ref["old"]["context_length"], 128, eos)
        require(row["counts"] == counts, "recorded counts differ from trace")
        if method == "ar":
            require(not counts["proposals"], "AR must not propose tokens")
    actual = reduce_pair(raw, ref, rep, sequence)
    require(actual == item["pair"], "pair fields disagree with raw traces or request order")
    return actual


def verify(directory, reqs, smoke):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    meta = read("manifest.json")
    args = meta["cli"]
    repeats = 1 if smoke else REPEATS
    chosen = smoke_sample(reqs) if smoke else reqs
    require(meta["archive_sha256"] == DIGEST and meta["checkpoint_type"] == "qwen2"
            and meta["dtype"] == "torch.float16" and args["seed"] == SEED
            and args["selector"] == "enumerate" and args["repeats"] == repeats
            and args["limit_per_task"] == int(smoke), "unexpected experiment settings")
    require(set(meta["input_ids_sha256"]) == {r["rid"] for r in chosen}, "wrong request set")
    pairs = []
    with (directory / "paired.jsonl").open(encoding="utf-8") as stream:
        for rep in range(repeats):
            for idx, ref in enumerate(chosen):
                line = stream.readline()
                require(line, "incomplete run: missing paired rows")
                pairs.append(verify_pair(json.loads(line), ref, rep, idx, meta["eos"]))
        require(not stream.readline(), "extra rows after last repeat")
    derived = summarize(pairs, len(chosen), repeats, SEED)
    derived["smoke_subset"] = smoke
    require(derived == read("summary.json"), "summary differs from recomputed statistics")
    print(f"Verified {len(pairs)} paired rows, {len(chosen)} requests, {repeats} pass(es).",
          flush=True)
    return meta, derived


def format_report(meta, summary):
    require(not summary["smoke_subset"], "cannot use smoke data as the formal report")
    n = summary["n_requests"]
    lines = [
        "# 回退调度配对实测",
        "",
        f"Qwen2.5-7B-Instruct ｜ {meta['gpu']} ｜ {meta['dtype']} ｜ K=8 ｜ "
        f"{n} 条请求 × {summary['repeats']} 遍",
        f"PyTorch {meta['torch']} ｜ Transformers {meta['transformers']} ｜ CUDA {meta['cuda']}",
        "",
        "每个请求先取重复耗时中位数，再对请求求和。比值和省时比例均以分子方法为基准。",
        "区间由任务内配对自助重采样 1,000 次得到。省时比例为 1 − 分母耗时 / 分子耗时。",
        "",
        "|计时|耗时比|分子 (s)|分母 (s)|比值|95% 区间|省时比例|分母更快的请求|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for field, label in (("decode_seconds", "解码"), ("total_seconds", "含预填充")):
        for key, stats in summary["time_ratios"][field].items():
            a, b = stats["numerator_seconds"], stats["denominator_seconds"]
            lo, hi = stats["speedup_ci95"]
            lines.append(f"|{label}|{key.replace('_over_', '/')}|{a:.4f}|{b:.4f}|"
                         f"{a/b:.5f}|[{lo:.5f}, {hi:.5f}]|{1-b/a:+.2%}|"
                         f"{stats['faster_requests']}/{n}|")
    lines.extend(["", "主比较为解码时间 split/merged。比值大于 1 表示合并更快。"
                  "含预填充的时间包含建索引，不含模型加载、分词和离线标定。",
                  "", "## 实测调用次数与生成量", "",
                  "|遍次|AR|merged|split|split − merged|可合并次数 (merged)|轨迹不同的请求|"
                  "输出词元数 (AR / merged / split)|",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in summary["call_counts_by_pass"]:
        a, m, s = (row["methods"][k] for k in METHODS)
        lines.append(f"|{row['repeat']+1}|{a['calls']}|{m['calls']}|{s['calls']}|"
                     f"{row['actual_extra_calls']}|{m['mergeable']}|{row['changed_traces']}|"
                     f"{a['tokens']} / {m['tokens']} / {s['tokens']}|")
    lines.extend(["", "## 全部重复均满足条件的请求数", ""])
    for key, count in summary["request_counts_all_repeats"].items():
        lines.append(f"- {key}　{count}/{n}")
    lines.extend(["", "计入全部请求。轨迹或输出有变化时，耗时差也可能受生成路径变化影响。"
                  "调用数不含预填充。输出相同仅指词元序列相同。"])
    return "\n".join(lines) + "\n"


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(HERE / script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--target", type=Path, default=os.getenv("TARGET"))
    parser.add_argument("--data-dir", type=Path, default=os.getenv("DATA"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="CPU tests and archive checks only")
    modes.add_argument("--verify-only", type=Path, metavar="RUN_DIR",
                       help="recompute from an existing run and print report, no GPU or writes")
    parser.add_argument("--out", type=Path, help="fresh output directory for the live experiment")
    args = parser.parse_args()
    reqs = load_main(args.archive)
    if args.verify_only:
        meta, stats = verify(args.verify_only / "formal", reqs, False)
        print(format_report(meta, stats))
        return
    read_archive(args.archive, "bounded")
    print("Both selectors reproduced the archived decisions.", flush=True)
    run("gpu_ablation_tests.py")
    if args.check_only:
        print("Preflight passed. No GPU inference or timing was run.")
        return
    if not args.target or not args.data_dir:
        parser.error("supply --target and --data-dir or set TARGET and DATA")
    for path in [args.target / "config.json", *(args.data_dir / (t + ".jsonl") for t in TASKS)]:
        require(path.is_file(), f"missing local input: {path}")
    out = args.out or HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print("Run directory:", out.resolve(), flush=True)
    common = ("--archive", args.archive, "--target", args.target, "--data-dir", args.data_dir,
              "--seed", SEED, "--selector", "enumerate")
    run("gpu_ablation.py", *common, "--out", out / "smoke", "--repeats", 1, "--limit-per-task", 1)
    warm, _ = verify(out / "smoke", reqs, True)
    run("gpu_ablation.py", *common, "--out", out / "formal", "--repeats", REPEATS)
    meta, stats = verify(out / "formal", reqs, False)
    for key in ("source_sha256", "gpu", "model_config_sha256", "torch", "transformers", "cuda"):
        require(warm[key] == meta[key], f"{key} changed after smoke test")
    report = format_report(meta, stats)
    with (out / "report.md").open("x", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print("Verified report:", (out / "report.md").resolve())


if __name__ == "__main__":
    main()
