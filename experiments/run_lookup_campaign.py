#!/usr/bin/env python
"""Run the two-day lookup experiment matrix with the active Python environment.

Prints commands by default. Add --execute to run them serially on one GPU.
Model and data paths are provided by the caller; no server paths are embedded.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def build_jobs(args):
    jobs = []
    profiles = args.profiles or ("lcc,repobench-p" if args.stage == "pilot"
                                 else "lcc,repobench-p,multi_news,qasper")
    cells = [(8192, 128)]
    if args.stage == "sweep":
        # One factor at a time; the 8192/128 reference is present once.
        cells = [(8192, 32), (8192, 128), (8192, 512), (2048, 128), (16384, 128)]
    for target in args.target:
        name = target.replace("\\", "/").rstrip("/").split("/")[-1]
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        name += "-" + hashlib.sha256(target.encode()).hexdigest()[:6]
        for max_input, max_output in cells:
            filename = f"{name}-L{max_input}-N{max_output}.jsonl"
            destination = Path(args.out_dir).resolve() / filename
            command = [sys.executable, str(ROOT / "experiments/lookup_bench.py"),
                       "--target", target, "--data-dir", args.data_dir,
                       "--profiles", profiles, "--out", str(destination),
                       "--max-input", str(max_input), "--max-new-tokens", str(max_output),
                       "--dtype", args.dtype, "--device", args.device,
                       "--eval-limit", str(args.eval_limit), "--repeats", str(args.repeats),
                       "--seed", str(args.seed)]
            if args.stage == "pilot":
                command.append("--quick")
            if args.hf_anchor:
                command.append("--hf-anchor")
            jobs.append(command)
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", required=True,
                        help="Target model path or HF ID; repeat for a second model")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--stage", choices=("pilot", "main", "sweep"), default="pilot")
    parser.add_argument("--out-dir", default="experiments/results_lookup/" +
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--profiles")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-limit", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-anchor", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    for command in build_jobs(args):
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
