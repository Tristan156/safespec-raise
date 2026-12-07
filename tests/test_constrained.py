# -*- coding: utf-8 -*-
import sys, io, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
from constrained_policy import ConstrainedPolicy, TVLedger, conformal_quantile, exact_tv_topk

# ---- exact_tv_topk 正确性 ----
p = [0.5, 0.3, 0.15, 0.05]
assert abs(exact_tv_topk(p, 4)) < 1e-12, "K>=len 应为 0"
tv3 = exact_tv_topk(p, 3)   # 去掉 0.05，其余重归一
exp3 = 0.5 * (abs(0.5/0.95-0.5) + abs(0.3/0.95-0.3) + abs(0.15/0.95-0.15) + abs(0 - 0.05))
assert abs(tv3 - exp3) < 1e-9, f"tv3={tv3} exp={exp3}"
assert exact_tv_topk(p, 1) > exact_tv_topk(p, 2) > exact_tv_topk(p, 3) >= 0
print("exact_tv_topk ✓（单调递减、K 全开为 0、闭式值吻合）")

# ---- conformal_quantile ----
resid = [10, -20, 30, 5, 100]
q90 = conformal_quantile(resid, 0.1)
assert q90 == 100, f"q90={q90}"    # n=5, ceil(6*0.9)=6 → clamp 到最大
print("conformal_quantile ✓")

# ---- ConstrainedPolicy：TV 门 + 预算降级 ----
class FakeCosts:
    depths = (0, 2, 4, 8)
    def cost(self, k): return {0: 20.0, 2: 55.0, 4: 95.0, 8: 170.0}[k]
class FakeEst:
    def survival(self, k, bucket=0):
        return tuple(0.9 for _ in range(k))   # 乐观：每位置 90%

tvl = TVLedger()
tvl.record(3, 0.4); tvl.record(3, 0.45)          # bucket 3：95% 分位 ≈ 0.45
tvl.record(9, 0.9)                                # bucket 9：超标桶
pol = ConstrainedPolicy(FakeCosts(), FakeEst(), tvl, tv_cap=0.5,
                        ar_prediction_ms=128*20.0, budget_allowance=1.5,
                        conformal_q_ms=200.0, tau_ratio=1.5)
# bucket=3：TV 上界 0.45*limit；limit=8 → 3.6 > 0.5 → 整体排除 → k=0
k = pol.choose(8, 128, bucket=3)
assert k == 0, f"TV 门应排除 lookup, got {k}"
print("TV 质量门 ✓（桶上界超标整体降级）")

# bucket=0：无观测 → 保守排除
k = pol.choose(8, 128, bucket=0)
assert k == 0, f"无观测应排除, got {k}"
print("TV 无观测保守排除 ✓")

# 无 TV 约束（桶上界足够小）+ 宽松预算：应选 ms/token 最小深度
for b in (3,):
    for _ in range(60): tvl.record(b, 0.01)      # 62 个值中 60 个 0.01，95 分位≈0.01 → 上界 0.08 < 0.5
pol2 = ConstrainedPolicy(FakeCosts(), FakeEst(), tvl, tv_cap=0.5,
                         ar_prediction_ms=128*20.0, budget_allowance=10.0,
                         conformal_q_ms=0.0, tau_ratio=10.0)
k = pol2.choose(8, 128, bucket=3)
rates = {kk: FakeCosts().cost(kk)/(1+0.9*kk) for kk in (2,4,8)}
best = min(rates, key=rates.get)
assert k == best, f"宽松预算下应选最优深度 {best}, got {k}"
print(f"正常选择 ✓（最优深度 k={best}，ms/token={rates[best]:.1f}）")

# 预算收紧：allowance→1.05，昂贵深度应被排除
pol3 = ConstrainedPolicy(FakeCosts(), FakeEst(), tvl, tv_cap=0.5,
                         ar_prediction_ms=128*20.0, budget_allowance=1.05,
                         conformal_q_ms=0.0, tau_ratio=1.05)
pol3.spent_ms = 2000.0   # 已花 2 秒
k = pol3.choose(8, 100, bucket=3)
print(f"预算收紧下选择 k={k}（spent=2000ms 后）")
assert k == 0 or k == 2, "预算收紧应降级"
print("预算路径依赖 ✓")
print("\n全部通过")
