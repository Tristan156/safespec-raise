#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
online_gate_demo.py —— 把 anytime-valid 风险门控接到真实推测解码上

对三个代表性剖面运行门控协议（校准+评估合并，逐请求配对）：
  每个请求：AR 参考解码 + 钳位推测解码 → 逐 token 比对 → 失配 bool
  → ZeroFailureCertificate.record_outcome()
判定协议（ε=0.10, α=0.05 ⇒ nmin=29 次连续零失配）：
  * 出现任一失配 → abandon（本 cell/epoch 永久淘汰）
  * 连续零失配 ≥ nmin → 风险门通过（95% 置信排除失配率 ≥ 10%）
  * 收益门另行判定（U95(Δ)<0），演示"风险过但收益不过"的路径
"""
import os
import sys
import json
import math
import time
import argparse

sys.path.insert(0, "/home/user/code/safespec-cert")
sys.path.insert(0, "/home/user/code/safespec-cert/research/online_admission")

import torch
from spec_engine import load_model, greedy_decode, _fwd, _crop_to
from data_loader import load_longbench_from_dir, build_prompt, SPLIT

from certification_economics import (
    ZeroFailureCertificate, nmin as nmin_gate, EconomicBounds, assess_economics,
)

# 论文表1/表2 的判定（评估集口径），用于对照
PAPER = {
    "repobench-p": {"k": 2, "risk": "pass", "gain": "pass", "cons": "30/30"},
    "narrativeqa": {"k": 2, "risk": "pass", "gain": "fail", "cons": "20/20"},
    "gov_report":  {"k": 4, "risk": "fail", "gain": None,  "cons": "18/20"},
}
EPS, ALPHA = 0.10, 0.05


@torch.no_grad()
def clamped_spec(model, draft, tok, prompt_ids, k, max_new=128):
    device = next(model.parameters()).device
    prompt = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    logits, past = _fwd(model, prompt, None)
    _, d_past = _fwd(draft, prompt, None)
    generated, t0 = [], time.perf_counter()
    while len(generated) < max_new:
        k_eff = min(k, max_new - len(generated))
        if k_eff <= 0:
            break
        dts = []
        dlog = logits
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
                if pred == dts[i + 1]:
                    accepted.append(dts[i + 1])
                else:
                    accepted.append(pred); stop = True; break
        else:
            accepted.append(first); stop = True
        generated.extend(accepted)
        if generated[-1] == tok.eos_token_id:
            break
        if stop:
            m = len(accepted) - 1
            _crop_to(past, base_len + m); _crop_to(d_past, base_len + m)
            fix = torch.tensor([[accepted[-1]]], device=device, dtype=torch.long)
            logits, past = _fwd(model, fix, past)
            _, d_past = _fwd(draft, fix, d_past)
        else:
            logits = t_new[:, -1:, :]
    return generated[:max_new], time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="demo")
    ap.add_argument("--repeats_ci", type=int, default=10)
    ap.add_argument("--max_new", type=int, default=128)
    args = ap.parse_args()

    eps, alpha = EPS, ALPHA
    nmin_req = nmin_gate(eps, alpha)
    print(f"[gate] ε={eps} α={alpha} ⇒ nmin={nmin_req} 次连续零失配", flush=True)

    model, tok = load_model(args.target)
    draft, _ = load_model(args.draft)
    device = next(model.parameters()).device
    tasks = load_longbench_from_dir(args.data_dir)

    results = {}
    for prof, spec in PAPER.items():
        k = spec["k"]
        n_cal, n_eval = SPLIT[prof]
        samples = tasks[prof][:n_cal + n_eval]   # 校准+评估合并：nmin=29 需 ≥29 请求
        cert = ZeroFailureCertificate(
            cell_id=f"{prof}|k={k}", epoch_id="demo-2026-12",
            epsilon=eps, alpha=alpha)
        traj, deltas, stop_reason, stop_at = [], [], "", None

        for i, s in enumerate(samples):
            ids = tok(build_prompt(prof, s), truncation=True, max_length=8192)["input_ids"]
            seq0, t0 = greedy_decode(model, tok, ids, args.max_new)
            seqk, tk = clamped_spec(model, draft, tok, ids, k, args.max_new)
            mismatch = (seq0 != seqk)
            cert = cert.record_outcome(mismatch)
            n0, nk = max(len(seq0), 1), max(len(seqk), 1)
            d = (tk / nk) / (t0 / n0) - 1.0
            deltas.append(d * 100.0)
            traj.append(dict(req=i, mismatch=mismatch, audits=cert.audits,
                             log_e=cert.log_e_value if math.isfinite(cert.log_e_value) else None))
            if cert.mismatches:
                stop_reason, stop_at = "risk_fail: 首个失配，永久淘汰", i
                break
            if cert.audits >= nmin_req:
                stop_reason = "risk_pass: 连续零失配达标，95% 置信排除失配率≥10%"
                stop_at = i
                break
        if stop_reason == "":
            stop_reason = "eval 用尽仍未达标"

        # 收益门：若风险门通过，用已积累的 Δ 做 t 检验上界
        import numpy as np
        from scipy import stats as st
        gain = None
        if not cert.mismatches and len(deltas) >= 5:
            d = np.asarray(deltas)
            mean = float(d.mean())
            se = float(d.std(ddof=1)) / np.sqrt(len(d))
            hi = mean + float(st.t.ppf(0.975, len(d) - 1)) * se
            gain = dict(mean=mean, u95=hi, pass_=hi < 0)

        final = assess_economics(cert, remaining_requests=30, bounds=None)
        results[prof] = dict(k=k, paper=spec, stop_reason=stop_reason, stop_at=stop_at,
                             audits=cert.audits, mismatches=cert.mismatches,
                             nmin=nmin_req, trajectory=traj, gain=gain,
                             protocol_state=final.state, protocol_reason=final.reason)
        print(f"[{prof:14s}] k={k} audits={cert.audits} mismatches={cert.mismatches} "
              f"| {stop_reason} @req{stop_at} | 论文判定: risk={spec['risk']} gain={spec['gain']}",
              flush=True)

    json.dump(dict(tag=args.tag, eps=eps, alpha=alpha, nmin=nmin_req, results=results),
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
