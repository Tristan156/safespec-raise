#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""int4_draft_test.py —— γ 杠杆实测：INT4 量化草稿的 t_d 与 μ"""
import os, sys, json, time, statistics, argparse
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from spec_engine import _fwd, _crop_to
from transformers import AutoModelForCausalLM, AutoTokenizer
from data_loader import load_longbench_from_dir, build_prompt, SPLIT


def measure(fn, arg, p, keep, n=15):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _, pp = fn(arg, p)
        torch.cuda.synchronize(); ts.append((time.perf_counter()-t0)*1000)
        p = pp; _crop_to(p, keep)
    return statistics.median(ts)


@torch.no_grad()
def mu_probe(model, draft, tok, ids, k=4, max_new=128):
    device = next(model.parameters()).device
    prompt = torch.tensor([ids], device=device, dtype=torch.long)
    logits, past = _fwd(model, prompt, None)
    _, d_past = _fwd(draft, prompt, None)
    gen, rounds = [], 0
    while len(gen) < max_new:
        k_eff = min(k, max_new - len(gen))
        if k_eff <= 0: break
        dts, dlog = [], logits
        for _ in range(k_eff):
            dn = torch.argmax(dlog[:, -1, :], dim=-1)
            dts.append(dn.item())
            dlog, d_past = _fwd(draft, dn.unsqueeze(1), d_past)
        base = past.get_seq_length()
        cand = torch.tensor([dts], device=device, dtype=torch.long)
        t_new, past = _fwd(model, cand, past)
        acc, stop = [], False
        first = torch.argmax(logits[:, -1, :], dim=-1).item()
        if first == dts[0]:
            acc.append(dts[0])
            for i in range(k_eff - 1):
                pr = torch.argmax(t_new[0, i, :]).item()
                if pr == dts[i + 1]: acc.append(dts[i + 1])
                else: acc.append(pr); stop = True; break
        else:
            acc.append(first); stop = True
        rounds += 1; gen.extend(acc)
        if gen[-1] == tok.eos_token_id: break
        if stop:
            m = len(acc) - 1
            _crop_to(past, base + m); _crop_to(d_past, base + m)
            fix = torch.tensor([[acc[-1]]], device=device, dtype=torch.long)
            logits, past = _fwd(model, fix, past)
            _, d_past = _fwd(draft, fix, d_past)
        else:
            logits = t_new[:, -1:, :]
    return len(gen[:max_new]), rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft_fp16", default="/home/user/models/LLM/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="/home/user/code/safespec-cert/int4_lever.json")
    args = ap.parse_args()

    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()

    tok = AutoTokenizer.from_pretrained(args.draft_fp16)
    model = AutoModelForCausalLM.from_pretrained(
        args.target, dtype=torch.bfloat16, device_map="cuda").eval()
    draft4 = AutoModelForCausalLM.from_pretrained(
        args.draft_fp16, device_map="cuda",
        quantization_config=None if False else __import__("transformers").BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)).eval()

    device = next(model.parameters()).device
    tasks = load_longbench_from_dir(dd) if os.path.isdir(
        (dd := "/home/user/code/safespec-cert/data/longbench/data")) else None
    assert tasks is not None

    probe = ["repobench-p", "multifieldqa"]
    out = dict(tag="int4_lever", lengths=[1024, 8192], profiles={}, td_by_L={})
    for L in (1024, 8192):
        prompt = torch.randint(1000, 50000, (1, L), device=device)
        _, past = _fwd(model, prompt, None)
        _, dp = _fwd(draft4, prompt, None)
        nxt = torch.randint(1000, 50000, (1, 1), device=device)
        blk = nxt.repeat(1, 5)
        t1 = measure(lambda a, p: _fwd(model, a, p), nxt, past, L)
        tb = measure(lambda a, p: _fwd(model, a, p), blk, past, L)
        td4 = measure(lambda a, p: _fwd(draft4, a, p), nxt, dp, L)
        out["td_by_L"][str(L)] = dict(t1=t1, td_int4=td4, tb=tb,
                                      gamma_int4=td4 / t1, beta=tb / t1)
        print(f"L={L}: t1={t1:.2f} td_int4={td4:.2f} tb={tb:.2f} "
              f"γ_int4={td4/t1:.4f} β={tb/t1:.4f}", flush=True)
        del past, dp; torch.cuda.empty_cache()

    for prof in probe:
        n_cal, n_eval = SPLIT[prof]
        samples = tasks[prof][n_cal:n_cal + n_eval][:15]
        acc = rnd = 0
        for s in samples:
            ids = tok(build_prompt(prof, s), truncation=True, max_length=8192)["input_ids"]
            tk, rd = mu_probe(model, draft4, tok, ids)
            acc += tk; rnd += rd
        mu = acc / max(rnd, 1)
        out["profiles"][prof] = dict(mu_int4=mu, rounds=rnd)
        g4 = out["td_by_L"]["8192"]["gamma_int4"]
        b4 = out["td_by_L"]["8192"]["beta"]
        print(f"[{prof}] μ_int4={mu:.3f} | μ*(int4,k=4)={4*g4+b4:.3f} "
              f"⇒ {'可行' if mu > 4*g4+b4 else '不可行'}", flush=True)

    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1, default=str)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
