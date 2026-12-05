#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""gamma_beta_sweep.py —— γ(L)、β(L) 上下文长度扫描（两个模型对）

对每个模型对，在固定 KV 长度 L ∈ {1024,2048,4096,6144,8192,12288} 下测
t1（目标单 token）、t_d（草稿单 token）、t_b（k+1=5 块前向），15 次取中位。
输出 γ(L)=t_d/t1、β(L)=t_b/t1，并给出 μ*(k_max=4, L) 曲线与容量线交点。
"""
import os, sys, json, time, statistics, argparse
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from spec_engine import load_model, _fwd, _crop_to

PAIRS = [
    ("qwen", "/home/user/models/LLM/Qwen2.5-7B-Instruct", "/home/user/models/LLM/Qwen2.5-0.5B-Instruct"),
    ("llama", "/home/user/models/LLM/Llama-3.1-8B-Instruct", "/home/user/models/LLM/Llama-3.2-1B-Instruct"),
]
LENGTHS = [1024, 2048, 4096, 6144, 8192, 12288]
KMAX = 4
REPEATS = 15


def measure(model, draft, L, k, repeats):
    device = next(model.parameters()).device
    prompt = torch.randint(1000, 50000, (1, L), device=device)
    logits, past = _fwd(model, prompt, None)
    _, d_past = _fwd(draft, prompt, None)
    nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    block = nxt.repeat(1, k + 1)

    def t(fn, arg, p, keep):
        ts = []
        for _ in range(repeats):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _, pp = fn(arg, p)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
            p = pp; _crop_to(p, keep)
        return statistics.median(ts)

    t1 = t(lambda a, p: _fwd(model, a, p), nxt, past, L)
    tb = t(lambda a, p: _fwd(model, a, p), block, past, L)
    td = t(lambda a, p: _fwd(draft, a, p), nxt, d_past, L)
    return t1, td, tb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/user/code/safespec-cert/gamma_beta_sweep.json")
    args = ap.parse_args()
    out = {}
    for tag, tgt, drf in PAIRS:
        print(f"=== {tag} ===", flush=True)
        model, tok = load_model(tgt)
        draft, _ = load_model(drf)
        rows = []
        for L in LENGTHS:
            try:
                t1, td, tb = measure(model, draft, L, KMAX, REPEATS)
            except RuntimeError as e:
                print(f"  L={L}: OOM/失败 {str(e)[:60]}", flush=True)
                continue
            g, b = td / t1, tb / t1
            mu = KMAX * g + b
            gc = (5 - b) / KMAX if b < 5 else float("nan")
            rows.append(dict(L=L, t1=t1, td=td, tb=tb, gamma=g, beta=b,
                             mu_star=mu, gamma_crit_raise=gc,
                             feasible=bool(mu < KMAX + 1)))
            print(f"  L={L:5d} t1={t1:6.2f} td={td:6.2f} tb={tb:6.2f} "
                  f"γ={g:.4f} β={b:.4f} μ*={mu:.3f} {'可行' if mu < KMAX+1 else '超容量'}", flush=True)
        out[tag] = rows
        del model, draft
        torch.cuda.empty_cache()

    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
