#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""mu_eval.py —— 测量指定草稿的接受长度 μ（10 剖面 × 评估集，k=4 钳位推测）"""
import os, sys, json, time, argparse
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from spec_engine import load_model, _fwd, _crop_to
from data_loader import load_longbench_from_dir, build_prompt, SPLIT


@torch.no_grad()
def spec_rounds(model, draft, tok, prompt_ids, k, max_new=128):
    device = next(model.parameters()).device
    prompt = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    logits, past = _fwd(model, prompt, None)
    _, d_past = _fwd(draft, prompt, None)
    generated, rounds = [], 0
    while len(generated) < max_new:
        k_eff = min(k, max_new - len(generated))
        if k_eff <= 0: break
        dts, dlog = [], logits
        for _ in range(k_eff):
            dn = torch.argmax(dlog[:, -1, :], dim=-1)
            dts.append(dn.item())
            dlog, d_past = _fwd(draft, dn.unsqueeze(1), d_past)
        base_len = past.get_seq_length()
        cand = torch.tensor([dts], device=device, dtype=torch.long)
        t_new, past = _fwd(model, cand, past)
        accepted, stop = [], False
        first = torch.argmax(logits[:, -1, :], dim=-1).item()
        if first == dts[0]:
            accepted.append(dts[0])
            for i in range(k_eff - 1):
                pred = torch.argmax(t_new[0, i, :]).item()
                if pred == dts[i + 1]: accepted.append(dts[i + 1])
                else: accepted.append(pred); stop = True; break
        else:
            accepted.append(first); stop = True
        rounds += 1
        generated.extend(accepted)
        if generated[-1] == tok.eos_token_id: break
        if stop:
            m = len(accepted) - 1
            _crop_to(past, base_len + m); _crop_to(d_past, base_len + m)
            fix = torch.tensor([[accepted[-1]]], device=device, dtype=torch.long)
            logits, past = _fwd(model, fix, past)
            _, d_past = _fwd(draft, fix, d_past)
        else:
            logits = t_new[:, -1:, :]
    return generated[:max_new], rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", required=True)
    ap.add_argument("--tag", default="draft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    model, tok = load_model(args.target)
    draft, _ = load_model(args.draft)
    tasks = load_longbench_from_dir(args.data_dir)

    rows, all_mu = [], []
    for prof, samples in tasks.items():
        _, n_eval = SPLIT[prof]
        ev = samples[:0] or []
        s_all = samples
        n_cal, n_eval = SPLIT[prof]
        evals = s_all[n_cal:n_cal + n_eval][:args.limit]
        acc_sum = rnd_sum = 0
        for i, s in enumerate(evals):
            ids = tok(build_prompt(prof, s), truncation=True, max_length=8192)["input_ids"]
            seq, rounds = spec_rounds(model, draft, tok, ids, args.k, args.max_new)
            acc_sum += sum(1 for _ in seq)          # 产出 token 数
            rnd_sum += rounds
        mu = acc_sum / max(rnd_sum, 1)
        rows.append(dict(profile=prof, mu=mu, rounds=rnd_sum, tokens=acc_sum))
        all_mu.append(mu)
        print(f"[{prof:14s}] μ={mu:.3f} ({rnd_sum} 轮 / {acc_sum} token)", flush=True)

    import statistics
    print(f"\n[{args.tag}] μ 中位 {statistics.median(all_mu):.3f} | 均值 "
          f"{sum(all_mu)/len(all_mu):.3f} | 范围 [{min(all_mu):.3f}, {max(all_mu):.3f}]", flush=True)
    json.dump(dict(tag=args.tag, draft=args.draft, k=args.k, rows=rows,
                   mu_median=statistics.median(all_mu), mu_mean=sum(all_mu)/len(all_mu)),
              open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
