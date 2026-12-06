#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""hf_calib.py —— 在 HF generate 执行器路径上标定 t1/t_d/t_block（含执行器级常数）

目的：判据用自定义引擎常数预言 1.13x，HF 实测 0.94x。
假设差距 = 执行器级每轮固定开销。本脚本用 HF generate(max_new_tokens=N)
直接测量"执行器路径"的常数（含 Python 开销），若用这组常数
μ*_HF = k·γ_HF + β_HF 重新预言，应与实测 0.94x 一致 —— 闭环。
"""
import os, sys, json, time, statistics, argparse
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()


def timed_generate(model, inputs, n, reps=15):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        model.generate(**inputs, max_new_tokens=n, do_sample=False)
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Llama-3.1-8B-Instruct")
    ap.add_argument("--draft", default="/home/user/models/LLM/Llama-3.2-1B-Instruct")
    ap.add_argument("--L", type=int, default=2400)
    ap.add_argument("--out", default="/home/user/code/safespec-cert/hf_calib.json")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.float16, device_map="cuda").eval()
    draft = AutoModelForCausalLM.from_pretrained(args.draft, dtype=torch.float16, device_map="cuda").eval()
    tok = AutoTokenizer.from_pretrained(args.target)

    prompt = tok("Summarize the following text. The quick brown fox jumps over the lazy dog. " * 500,
                 return_tensors="pt", truncation=True, max_length=args.L).to("cuda")
    L = prompt["input_ids"].shape[1]
    print(f"[calib] HF path | L={L} | reps=15", flush=True)

    # 目标：单 token 与 5-token（含块效应）
    t1 = timed_generate(target, prompt, 1)
    t5 = timed_generate(target, prompt, 5)
    step_t = (t5 - t1) / 4                     # 目标每步（含执行器开销）
    # 草稿：单 token 与 5-token
    td1 = timed_generate(draft, prompt, 1)
    td5 = timed_generate(draft, prompt, 5)
    step_d = (td5 - td1) / 4                   # 草稿每步

    g_hf = step_d / t1
    b_hf = step_t / t1
    mu_star = 4 * g_hf + b_hf

    print(f"t1_HF={t1*1000:.2f}ms  step_t={step_t*1000:.2f}ms  step_d={step_d*1000:.2f}ms")
    print(f"γ_HF={g_hf:.4f}  β_HF={b_hf:.4f}  μ*_HF(k=4)={mu_star:.3f}")
    print(f"（自定义引擎常数同口径：γ≈0.51，β(2400)≈1.4 → μ*≈3.4）")

    # 用实测 μ（lcc 3.689）预言 HF 执行器下的加速
    mu = 3.689
    pred_speedup = (mu / (mu + mu_star - mu)) if False else (mu * t1) / (mu_star * t1) if False else mu / mu_star
    print(f"预言 HF 执行器加速（μ/μ*_HF）: {mu/mu_star:.3f}x  vs 实测 0.94x")

    out = dict(tag="hf_calib", L=L, t1_ms=t1*1000, step_t_ms=step_t*1000, step_d_ms=step_d*1000,
               td1_ms=td1*1000, td5_ms=td5*1000, gamma_hf=g_hf, beta_hf=b_hf,
               mu_star_hf=mu_star, mu_lcc=mu, predicted_speedup_hf=mu/mu_star,
               measured_speedup_hf=0.9387)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
