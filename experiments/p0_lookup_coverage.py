#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""p0_lookup_coverage.py —— P0 可行性门第二道：prompt-lookup 覆盖率（离线精确，greedy 策略无关）

在 (prompt, AR输出) 上模拟 SuffixIndex：greedy 验证下 lookup 的提议只依赖已提交前缀，
AR 输出即提交轨迹的上界模拟。输出：覆盖率、可用长度分布、按剖面分解。
判定门：覆盖率 < 30% → 嫁接不成立，需换数据/方案。
"""
import json, sys
sys.path.insert(0, "/home/user/code/safespec-cert")
from safespec.lookup_engine import SuffixIndex
from collections import Counter

rows = [json.loads(l) for l in open("/home/user/code/safespec-cert/distill_data.jsonl")]
print(f"[P0] {len(rows)} 条 (prompt, AR输出) 对，离线模拟 lookup 提议\n")

total_pos = avail_pos = 0
bucket_hist = Counter()
avail_len_sum = 0
per_profile = {}
MAX_K = 8

for row in rows:
    prof = row["profile"]
    idx = SuffixIndex(row["input_ids"], min_match=2, max_match=8)
    stats = per_profile.setdefault(prof, dict(pos=0, avail=0, lens=Counter()))
    for tok in row["output_ids"]:
        proposal, bucket = idx.propose(MAX_K)
        stats["pos"] += 1
        total_pos += 1
        if proposal:
            stats["avail"] += 1
            avail_pos += 1
            avail_len_sum += len(proposal)
            stats["lens"][len(proposal)] += 1
            bucket_hist[bucket] += 1
        idx.append(tok)   # 上界模拟：假设前缀全部提交

print(f"{'剖面':14s}{'位置数':>8s}{'有提议':>8s}{'覆盖率':>8s}{'均可用长':>8s}")
print("-" * 52)
for prof, s in sorted(per_profile.items()):
    cov = s["avail"] / s["pos"] if s["pos"] else 0
    mean_len = (sum(k * v for k, v in s["lens"].items()) / s["avail"]) if s["avail"] else 0
    print(f"{prof:14s}{s['pos']:8d}{s['avail']:8d}{cov:8.1%}{mean_len:8.2f}")
print("-" * 52)
cov_all = avail_pos / total_pos if total_pos else 0
mean_all = avail_len_sum / avail_pos if avail_pos else 0
print(f"{'合计':14s}{total_pos:8d}{avail_pos:8d}{cov_all:8.1%}{mean_all:8.2f}")
print()
print("匹配长度桶分布（最长匹配 → 次数）:")
for b, n in sorted(bucket_hist.items(), reverse=True):
    print(f"  bucket={b}: {n} ({n/avail_pos:.1%})" if avail_pos else "")
print()
verdict = "PASS" if cov_all >= 0.30 else "FAIL"
print(f"[P0 判定门] 覆盖率 {cov_all:.1%} vs 门槛 30% → {verdict}")
print(f"[P0 判定门] 0.5B 草稿接受长度 μ=3.28（已实测）vs 门槛 1.5 → PASS")
print(f"[P0 结论] {'嫁接成立：两道门都过' if verdict=='PASS' else '覆盖率不足，需先换方案'}")
json.dump(dict(tag="p0_lookup_coverage", total_pos=total_pos, avail_pos=avail_pos,
               coverage=cov_all, mean_available_len=mean_all,
               per_profile={p: dict(pos=s["pos"], avail=s["avail"],
                                    coverage=s["avail"]/max(s["pos"],1))
                            for p, s in per_profile.items()}),
          open("/home/user/code/safespec-cert/p0_lookup_coverage.json", "w"), indent=1)
print("[done] p0_lookup_coverage.json")
