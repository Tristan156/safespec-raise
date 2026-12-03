#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calib_multi.py —— 跨模型对的 γ、β 标定（只测时间，不做准入）

协议与论文 3.3 节一致：
  prefill 到该剖面上下文长度 L → 测 t1（单 token 目标）、t_d（单 token 草稿）、
  t_b（k+1 个 token 的目标块），每项重复 N 次取中位；γ=t_d/t1，β=t_b/t1。
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import sys
import json
import time
import argparse
import statistics

import torch

sys.path.insert(0, "/home/user/code/safespec-cert")
from spec_engine import load_model, _fwd, _crop_to          # noqa: E402
from data_loader import load_longbench_from_dir, build_prompt, SPLIT   # noqa: E402

try:
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()
except Exception:
    pass


def measure(fwd_fn, arg, past, keep_len, repeats):
    """在已建好的 KV 上重复同一前向，返回 (中位, 最小, 最大) 毫秒。"""
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, p = fwd_fn(arg, past)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
        past = p
        _crop_to(past, keep_len)          # 复位到 prefill 长度，供下一次测量
    return statistics.median(ts), min(ts), max(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="pair")
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max_input", type=int, default=8192)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"[env] torch {torch.__version__} | cuda {torch.version.cuda}", flush=True)
    print(f"[load] {args.target}  +  {args.draft}", flush=True)

    model, tok = load_model(args.target)
    draft, _ = load_model(args.draft)
    device = next(model.parameters()).device

    tasks = load_longbench_from_dir(args.data_dir)
    rows = []

    for prof, samples in tasks.items():
        n_cal, _ = SPLIT[prof]
        if len(samples) <= n_cal:
            print(f"[skip] {prof}", flush=True)
            continue
        ids = tok(build_prompt(prof, samples[n_cal]), truncation=True,
                  max_length=args.max_input)["input_ids"]
        L = len(ids)
        prompt = torch.tensor([ids], device=device, dtype=torch.long)

        logits, past = _fwd(model, prompt, None)          # prefill，不计时
        _, d_past = _fwd(draft, prompt, None)
        nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        block = nxt.repeat(1, args.k + 1)

        t1, t1lo, t1hi = measure(lambda a, p: _fwd(model, a, p), nxt, past, L, args.repeats)
        tb, tblo, tbhi = measure(lambda a, p: _fwd(model, a, p), block, past, L, args.repeats)
        td, tdlo, tdhi = measure(lambda a, p: _fwd(draft, a, p), nxt, d_past, L, args.repeats)

        g, b = td / t1, tb / t1
        rows.append(dict(profile=prof, ctx=L, t1=t1, td=td, tb=tb, gamma=g, beta=b,
                         t1_span=t1hi - t1lo, tb_span=tbhi - tblo))
        print(f"[{prof:14s}] L={L:5d} t1={t1:6.2f} td={td:6.2f} tb={tb:6.2f} "
              f"γ={g:.4f} β={b:.4f}", flush=True)

        del past, d_past
        torch.cuda.empty_cache()

    K = args.k
    print(f"\n=== {args.tag}  汇总 (k_max={K}) ===", flush=True)
    print(f"{'剖面':14s}{'γ':>8s}{'β':>8s}{'γcrit_RAISE':>13s}{'RAISE':>7s}"
          f"{'γcrit_ref':>11s}{'ref':>6s}", flush=True)
    n_r = n_f = 0
    for r in rows:
        gc_r = (1 + K - r["beta"]) / K
        gc_f = (1 + K - r["beta"] - 0.6) / (K + 0.6)
        e_r, e_f = r["gamma"] >= gc_r, r["gamma"] >= gc_f
        n_r += e_r; n_f += e_f
        r.update(gc_raise=gc_r, gc_ref=gc_f, empty_raise=bool(e_r), empty_ref=bool(e_f))
        print(f"{r['profile']:14s}{r['gamma']:8.4f}{r['beta']:8.4f}{gc_r:13.4f}"
              f"{'空' if e_r else '非空':>7s}{gc_f:11.4f}{'空' if e_f else '非空':>6s}", flush=True)

    gs = [r["gamma"] for r in rows]
    bs = [r["beta"] for r in rows]
    summary = dict(tag=args.tag, target=args.target, draft=args.draft, k=K, n=len(rows),
                   gamma_median=statistics.median(gs), gamma_min=min(gs), gamma_max=max(gs),
                   beta_median=statistics.median(bs), beta_min=min(bs), beta_max=max(bs),
                   n_empty_raise=n_r, n_empty_ref=n_f, rows=rows)
    json.dump(summary, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[summary] γ 中位 {summary['gamma_median']:.4f} "
          f"[{summary['gamma_min']:.4f}, {summary['gamma_max']:.4f}] | "
          f"可行域为空: RAISE {n_r}/{len(rows)}, ref {n_f}/{len(rows)}", flush=True)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
