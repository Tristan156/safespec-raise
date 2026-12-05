#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核验策略对照与消融（A100 实测失败位置 + 统一协议标定）"""
import json

SWEEP = json.load(open("/home/user/code/safespec-cert/gate_sweep_a100.json"))["results"]
CELLS = {}
for prof, r in SWEEP.items():
    fail_at = r["stop_at"] if r["stop"] == "risk_fail" else None
    CELLS[prof] = dict(k=r["k"], fail_at=fail_at,
                       audits=(fail_at + 1) if fail_at is not None else 29,
                       consistent=(fail_at is None))

CALIB = json.load(open("/home/user/code/safespec-cert/multi_calib/qwen_unified.json"))
FEAS = {r["profile"]: (not r["empty_raise"]) for r in CALIB["rows"]}
NM, H_MAIN = 29, 1000
DEPLOY4090 = ["repobench-p", "lcc", "multi_news", "qmsum", "samsum-long"]


def run(strategy, H):
    audits, deployed, violated, skipped = 0, [], [], []
    for prof, cell in CELLS.items():
        feas = FEAS[prof]
        if strategy == "S0":
            if prof in DEPLOY4090: deployed.append(prof)
            continue
        if strategy in ("S2", "S3", "S4") and not feas:
            skipped.append(prof); continue          # 判据预筛：不核验、不部署
        if strategy == "S2":
            deployed.append(prof); continue         # 仅预筛：可行即部署，不查一致性
        # S1/S3/S4：门控核验
        audits += cell["audits"]
        if not cell["consistent"]:
            continue                                # 门控淘汰：不部署、不计误部署
        if strategy == "S4":
            deployed.append(prof)                   # 消融：无回本筛选
        else:
            pay = H > NM + (NM * 3.35) / 0.15
            if pay: deployed.append(prof)
            else: skipped.append(prof + "(不回本)")
    violated = [p for p in deployed if not CELLS[p]["consistent"]]
    return dict(audits=audits, n_deploy=len(deployed), violated=violated,
                skipped=len(skipped), deployed=sorted(deployed))


ROWS = [
    ("S0 无门控（4090 判定直接部署）", "S0", H_MAIN),
    ("S1 均匀门控（全 cell 核验）", "S1", H_MAIN),
    ("S2 仅判据预筛（无一致性门控）", "S2", H_MAIN),
    ("S3 判据预筛+门控+回本（完整）", "S3", H_MAIN),
    ("S4 消融：S3 去回本筛选（H=300）", "S4", 300),
]
print("=== 核验策略对照（10 cell，A100 实测失败位置）===\n")
print(f"{'策略':30s}{'核验支出':>8s}{'部署':>5s}{'误部署':>7s}{'跳过':>5s}")
print("-" * 62)
for name, key, h in ROWS:
    r = run(key, h)
    print(f"{name:30s}{r['audits']:8d}{r['n_deploy']:5d}{len(r['violated']):7d}{r['skipped']:5d}")
print()
r0, r3 = run("S0", H_MAIN), run("S3", H_MAIN)
print(f"S0 误部署 cell：{r0['violated']}")
print(f"S3 部署 cell：{r3['deployed']}（{r3['audits']} 次核验；均匀门控 83 次，省 {83-r3['audits']} 次）")
r4 = run("S4", 300)
print(f"S4（H=300 去回本筛选）部署 {r4['deployed']} —— 回本筛选避免不经济启用")
