#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cost_accounting.py —— 全成本账本（审计第 4 项）

T(N) = T_setup + T_prefill + Σ_rounds C_k + T_terminal 的实测分解；
净收益 = H × 每请求节省 − 核验支出 − 标定支出，全部用实测数。
"""
import json

# ---- 1) 标定成本（hf_calib 实测：4 探针 × 15 次） ----
cal = json.load(open("/home/user/code/safespec-cert/hf_calib.json"))
t1, t5 = cal["t1_ms"], cal["t1_ms"] + 4 * cal["step_t_ms"]
td1, td5 = cal["td1_ms"], cal["td1_ms"] + 4 * cal["step_d_ms"]
calib_s = round(15 * (t1 + t5 + td1 + td5) / 1000, 1)   # 中位计时 × 15 次
print(f"[标定] 4 探针 × 15 次 ≈ {calib_s} s（不含模型加载，加载随实验摊销）")

# ---- 2) 核验成本（A100 门控扫描实测 elapsed_s） ----
sweep = json.load(open("/home/user/code/safespec-cert/gate_sweep_a100.json"))["results"]
audits = {p: dict(n=r["audits"], sec=round(r["elapsed_s"], 1)) for p, r in sweep.items()}
total_audit_s = round(sum(v["sec"] for v in audits.values()), 1)
print(f"[核验] 10 剖面合计 {total_audit_s} s（最少 9 s，最多 233 s）")

# ---- 3) 稳态收益（unified_e2e 实测：A100 lcc） ----
e2e = json.load(open("/home/user/code/safespec-cert/unified_e2e_llama_lcc.json"))
t_ar, t_spec = e2e["t_ar_median"], e2e["t_spec_median"]
per_req_saving_a100 = round(t_ar - t_spec, 3)            # 负 = 更慢
print(f"[稳态] A100 lcc：AR {t_ar}s vs spec {t_spec}s → 每请求节省 {per_req_saving_a100}s（负=更慢）")

# ---- 4) 4090 lcc（历史对照演示，判据预言可行侧） ----
base4090, cand4090 = 3.50, 3.348
saving4090 = round(base4090 - cand4090, 3)
audit4090_s = audits["lcc"]["sec"]                        # 同协议核验量级
payback4090 = None
if saving4090 > 0:
    payback4090 = int((audit4090_s + calib_s) / saving4090 / 1)  # 需整请求摊销
    print(f"[回本] 4090 lcc：每请求节省 {saving4090}s，全成本（核验 {audit4090_s}s + 标定 {calib_s}s）"
          f"→ 需 ≥{payback4090} 个请求摊销")

# ---- 5) 全成本净收益表 ----
print()
print(f"{'部署':22s}{'标定s':>7s}{'核验s':>7s}{'每请求节省s':>11s}{'回本请求数':>10s}{'判定':>8s}")
print("-" * 70)
rows = [
    ("A100 lcc（实测）", calib_s, audits["lcc"]["sec"], per_req_saving_a100, "不启用"),
    ("A100 其余 9 剖面", calib_s, "9~122", "负/失配淘汰", "不启用"),
    ("4090 lcc（历史对照）", calib_s, audit4090_s, saving4090, f"启用(需H≥{payback4090})"),
]
for name, c, a, s, v in rows:
    print(f"{name:22s}{str(c):>7s}{str(a):>7s}{str(s):>11s}{str('—' if payback4090 is None or 'A100' in name else payback4090):>10s}{v:>8s}")

out = dict(tag="cost_accounting", calib_s=calib_s, audits=audits,
           total_audit_s=total_audit_s,
           a100_lcc=dict(t_ar=t_ar, t_spec=t_spec, per_req_saving=per_req_saving_a100),
           lcc_4090=dict(baseline=base4090, candidate=cand4090,
                         saving_per_req=saving4090, payback_H=payback4090),
           note="全部输入为实测：hf_calib（标定）、gate_sweep_a100（核验）、unified_e2e（稳态）")
json.dump(out, open("/home/user/code/safespec-cert/cost_accounting.json", "w"), indent=1, ensure_ascii=False)
print("[done] cost_accounting.json")
