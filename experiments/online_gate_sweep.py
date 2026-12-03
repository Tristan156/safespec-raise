#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""online_gate_sweep.py —— 全 10 剖面的 A100 门控扫描（迁移部署实验）

对每个剖面用论文标定的动作 k，在校准+评估合并请求流上运行 anytime-valid 门控：
  逐请求 AR + 钳位推测 → 逐 token 比对 → 失配即永久淘汰；连续零失配 ≥ nmin 记为通过。
输出：每个剖面的淘汰/通过位置，与 4090 论文判定对照。
"""
import os, sys, json, time, argparse
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from spec_engine import load_model, greedy_decode, _fwd, _crop_to
from data_loader import load_longbench_from_dir, build_prompt, SPLIT
from certification_economics import ZeroFailureCertificate, nmin as nmin_gate

# 论文表1（4090）的动作与判定
PAPER = {
 "repobench-p":  (2, "准入"), "lcc": (4, "准入"), "multi_news": (2, "准入"),
 "qmsum": (2, "准入"), "samsum-long": (4, "准入"),
 "multifieldqa": (2, "拒绝:性能退化"), "hotpotqa-long": (2, "拒绝:性能退化"),
 "gov_report": (4, "拒绝:一致性受限"), "qasper": (2, "拒绝:一致性受限"),
 "narrativeqa": (2, "拒绝:收益跨零"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Qwen2.5-7B-Instruct")
    ap.add_argument("--draft", default="/home/user/models/LLM/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--out", default="/home/user/code/safespec-cert/gate_sweep_a100.json")
    ap.add_argument("--max_new", type=int, default=128)
    args = ap.parse_args()

    eps, alpha = EPS, ALPHA
    nmin_req = nmin_gate(eps, alpha)
    print(f"[gate] ε={eps} α={alpha} ⇒ nmin={nmin_req}", flush=True)

    model, tok = load_model(args.target)
    draft, _ = load_model(args.draft)
    device = next(model.parameters()).device
    tasks = load_longbench_from_dir(args.data_dir)

    results = {}
    for prof, (k, paper_dec) in PAPER.items():
        n_cal, n_eval = SPLIT[prof]
        samples = tasks[prof][:n_cal + n_eval]
        cert = ZeroFailureCertificate(cell_id=f"{prof}|k={k}", epoch_id="sweep-a100",
                                      epsilon=eps, alpha=alpha)
        stop_reason, stop_at, deltas = "", None, []
        t0 = time.perf_counter()
        for i, s in enumerate(samples):
            ids = tok(build_prompt(prof, s), truncation=True, max_length=8192)["input_ids"]
            seq0, ta = greedy_decode(model, tok, ids, args.max_new)
            seqk, tk = clamped_spec(model, draft, tok, ids, k, args.max_new)
            mismatch = (seq0 != seqk)
            cert = cert.record_outcome(mismatch)
            n0, nk = max(len(seq0), 1), max(len(seqk), 1)
            deltas.append(((tk / nk) / (ta / n0) - 1.0) * 100.0)
            if cert.mismatches:
                stop_reason, stop_at = "risk_fail", i
                break
            if cert.audits >= nmin_req:
                stop_reason, stop_at = "risk_pass", i
                break
        if not stop_reason:
            stop_reason, stop_at = "exhausted", len(samples) - 1
        el = time.perf_counter() - t0
        results[prof] = dict(k=k, paper=paper_dec, stop=stop_reason, stop_at=stop_at,
                             audits=cert.audits, mismatches=cert.mismatches,
                             elapsed_s=round(el, 1), deltas=round(sum(deltas)/max(len(deltas),1), 2))
        print(f"[{prof:14s}] k={k} | 4090判定: {paper_dec:12s} | A100: {stop_reason}@{stop_at} "
              f"(audits={cert.audits}, mism={cert.mismatches}, {el:.0f}s)", flush=True)

    n_fail = sum(1 for v in results.values() if v["stop"] == "risk_fail")
    n_pass = sum(1 for v in results.values() if v["stop"] == "risk_pass")
    json.dump(dict(eps=eps, alpha=alpha, nmin=nmin_req, results=results), open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\n=== 汇总: risk_fail {n_fail}/10, risk_pass {n_pass}/10 ===", flush=True)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
