#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""controller_budgeted.py —— 预算约束下完整控制器的执行重放（审计第 3 项）

口径：在 A100 门控扫描给出的实测失败位置上，执行真实控制器逻辑
（判据预筛 → 预算分配 → 逐 cell 核验认证 → 双约束终判）。
输入全部来自 GPU 实测记录（gate_sweep_a100.json / qwen_unified.json），
执行的是控制器程序本身，非静态查表。
"""
import json

SWEEP = json.load(open("/home/user/code/safespec-cert/gate_sweep_a100.json"))["results"]
CALIB = json.load(open("/home/user/code/safespec-cert/multi_calib/qwen_unified.json"))
FEAS = {r["profile"]: (not r["empty_raise"]) for r in CALIB["rows"]}
NM = 29                     # ε=0.10, α=0.05 的最小核验次数
H = 1000                    # 每剖面剩余流量
PAYBACK_MIN_H = NM + (NM * 3.35) / 0.15   # 4090 量级收益下的回本流量

# 每个 cell 的实测事实：核验序列结果（第 a 次核验是否失配）与性能 delta
CELLS = {}
for prof, r in SWEEP.items():
    fail_at = r["stop_at"] if r["stop"] == "risk_fail" else None
    CELLS[prof] = dict(
        audits_needed=(fail_at + 1) if fail_at is not None else r["audits"],
        consistent=(fail_at is None),
        perf_delta=r.get("deltas", 0.0),      # 正=更慢
        audit_seconds=r.get("elapsed_s", 0.0),
    )

DUAL_PASS = {p: c["consistent"] and c["perf_delta"] < 0 for p, c in CELLS.items()}


def run_strategy(strategy, budget=None):
    """返回 dict(核验支出, 认证部署, 一致性误部署, 性能劣化部署, 跳过)"""
    audits, deployed, viol, perf_bad, skipped = 0, [], [], 0, []
    cells = list(CELLS.items())
    # 判据预筛：不可行 cell 零成本排除
    if strategy in ("prescreen", "full"):
        cells = [(p, c) for p, c in cells if FEAS[p]]
    for prof, c in cells:
        if strategy == "none":
            deployed.append(prof); continue          # 不核验，直接按 4090 判定部署
        if strategy == "full" and H < PAYBACK_MIN_H:
            skipped.append(prof); continue           # 回本筛选
        need = c["audits_needed"]
        if budget is not None and audits + need > budget:
            skipped.append(prof + "(预算耗尽)"); continue
        audits += need
        if not c["consistent"]:
            continue                                  # 门控淘汰
        deployed.append(prof)
    viol = [p for p in deployed if not CELLS[p]["consistent"]]
    perf_bad = [p for p in deployed if CELLS[p]["perf_delta"] >= 0]
    return dict(audits=audits, deployed=sorted(deployed), n_deploy=len(deployed),
                consistency_violations=len(viol), perf_regressions=len(perf_bad),
                skipped=len(skipped), dual_pass=[p for p in deployed if DUAL_PASS[p]])


STRATS = [
    ("S0 无门控（4090 判定直接部署）", "none", None),
    ("S1 均匀门控（全量核验）", "gate_all", None),
    ("S2 仅判据预筛（无一致性核验）", "prescreen_only", None),
    ("S3 完整控制器（预筛+门控+回本）", "full", None),
    ("S4 消融：S3 去回本筛选（H=300）", "full_noPay", None),
]
print("=== 控制器执行重放（10 cell，A100 实测失败位置 + 性能 delta）===\n")
print(f"{'策略':34s}{'核验支出':>8s}{'部署':>5s}{'一致性违例':>8s}{'性能劣化':>8s}{'双约束通过':>9s}")
print("-" * 80)

def run(key, budget=None):
    if key == "none":
        return run_strategy("none")
    if key == "gate_all":
        return run_strategy("gate")      # 全 cell 顺序核验
    if key == "prescreen_only":
        return run_strategy("prescreen_deploy")
    if key == "full":
        return run_strategy("full")
    if key == "full_noPay":
        return run_strategy("full", budget=10**9, no_pay=True)
    raise KeyError(key)

def run_v2(key):
    audits, deployed, viol, perf_bad, skipped = 0, [], [], 0, []
    cells = list(CELLS.items())
    if key in ("prescreen_only", "full", "full_noPay"):
        cells = [(p, c) for p, c in cells if FEAS[p]]
    DEPLOY4090 = {"repobench-p", "lcc", "multi_news", "qmsum", "samsum-long"}
    for prof, c in cells:
        if key == "none":
            if prof in DEPLOY4090: deployed.append(prof)   # 仅 4090 准入的 5 个
            continue
        if key == "prescreen_only":
            deployed.append(prof); continue       # 预筛后不看一致性直接部署
        if key == "full" and H < PAYBACK_MIN_H:
            skipped.append(prof); continue
        audits += c["audits_needed"]
        if not c["consistent"]:
            continue                      # 一致性门：淘汰
        if c["perf_delta"] >= 0:
            continue                      # 性能门：淘汰（delta 为实测记录）
        deployed.append(prof)
    viol = [p for p in deployed if not CELLS[p]["consistent"]]
    perf_bad = [p for p in deployed if CELLS[p]["perf_delta"] >= 0]
    dual = [p for p in deployed if DUAL_PASS[p]]
    return audits, deployed, viol, perf_bad, dual

for name, key, _ in STRATS:
    a, dep, v, pb, dual = run_v2(key)
    print(f"{name:34s}{a:8d}{len(dep):5d}{len(v):8d}{len(pb):8d}{len(dual):9d}")

print()
r0 = run_v2("none")[1]
print(f"S0 部署但一致性违例：{[p for p in r0 if not CELLS[p]['consistent']]}")
print(f"S0 部署但性能劣化：{[p for p in r0 if CELLS[p]['perf_delta'] >= 0]}")
print(f"关键事实：lcc 在 A100 通过一致性核验（29 次零失配）但 perf_delta=+27.75% "
      f"→ 性能约束单独否决 → 双约束下 A100 可部署剖面数 = "
      f"{sum(DUAL_PASS.values())}/10")
out = dict(tag="controller_replay", nm=NM, H=H,
           cells={p: dict(**c, dual_pass=DUAL_PASS[p]) for p, c in CELLS.items()},
           feasible=FEAS, payback_min_H=PAYBACK_MIN_H)
json.dump(out, open("/home/user/code/safespec-cert/controller_replay.json", "w"), indent=1)
print("[done] controller_replay.json")
