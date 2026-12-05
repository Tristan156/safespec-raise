#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""e2e_speedup.py —— 在判据判定可行的剖面上实测端到端加速（AR vs 钳位推测，墙钟）"""
import os, sys, json, time, argparse
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from spec_engine import load_model, greedy_decode, _fwd, _crop_to
from data_loader import load_longbench_from_dir, build_prompt, SPLIT

@torch.no_grad()
def clamped_spec(model, draft, tok, prompt_ids, k, max_new=128):
    device = next(model.parameters()).device
    prompt = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    logits, past = _fwd(model, prompt, None)
    _, d_past = _fwd(draft, prompt, None)
    generated, t0 = [], time.perf_counter()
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
    return generated[:max_new], time.perf_counter() - t0

K={"lcc":4,"multi_news":2,"qasper":2}
ap = argparse.ArgumentParser()
ap.add_argument("--target", default="/home/user/models/LLM/Llama-3.1-8B-Instruct")
ap.add_argument("--draft", default="/home/user/models/LLM/Llama-3.2-1B-Instruct")
ap.add_argument("--profiles", default="lcc,multi_news,qasper")
ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
ap.add_argument("--out", default="/home/user/code/safespec-cert/e2e_llama.json")
ap.add_argument("--limit", type=int, default=20)
args = ap.parse_args()

model, tok = load_model(args.target)
draft, _ = load_model(args.draft)
tasks = load_longbench_from_dir(args.data_dir)
res = {}
for prof in args.profiles.split(","):
    prof = prof.strip()
    n_cal, n_eval = SPLIT[prof]
    samples = tasks[prof][n_cal:n_cal + n_eval][:args.limit]
    ta, tc = [], []
    for i, s in enumerate(samples):
        ids = tok(build_prompt(prof, s), truncation=True, max_length=8192)["input_ids"]
        _, t0 = greedy_decode(model, tok, ids, 128)
        _, t1 = clamped_spec(model, draft, tok, ids, K.get(prof, 4), 128)
        ta.append(t0); tc.append(t1)
    import statistics as st
    sp = st.median(ta) / st.median(tc)
    res[prof] = dict(k=K.get(prof, 4), ar_med=round(st.median(ta),3),
                     cand_med=round(st.median(tc),3), speedup=round(sp,4),
                     ar_minmax=[round(min(ta),2), round(max(ta),2)],
                     cand_minmax=[round(min(tc),2), round(max(tc),2)])
    print(f"[{prof:12s}] k={res[prof]['k']} AR={st.median(ta):.2f}s cand={st.median(tc):.2f}s "
          f"⇒ 端到端加速 {sp:.3f}×", flush=True)
json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
print("[done]", args.out, flush=True)
