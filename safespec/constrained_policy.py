#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""constrained_policy.py —— 第三层：风险约束的块级动作选择（嫁接的三个 delta）

在 cost_aware_policy 的无约束选择器上加三重约束，全部免训练：
  (a) 预算项：路径依赖——已消耗时间进入决策，超预算预测即降级 k=0
  (b) 尾风险：请求级 split conformal——预测完成时间 + 合保分位数 ≤ 预算才允许扩展
  (c) 质量风险：放宽验证的逐步 TV 精确可算；桶 TV 上界超标的动作被排除

本模块不 claim 学习型预测器（那是 SpecRouter）；我们的贡献是约束层本身。
"""
import math
from typing import Dict, Optional


class TVLedger:
    """放宽验证 top-K 的逐步 TV 精确账本（打标侧计算，运行时只查上限）。

    给定目标分布 p_T 与 top-K 限制分布 q_t = p_T|topK（重归一），
    TV_t = 0.5·Σ|p_T − q_t|；序列级上界 = Σ_t TV_t（标准耦合论证）。
    打标时对每个 (bucket, position) 记录 TV，运行时按桶查上界。
    """

    def __init__(self):
        self.tvs: Dict[int, list] = {}     # bucket -> [TV per observed position]

    def record(self, bucket: int, tv: float):
        self.tvs.setdefault(int(bucket), []).append(float(tv))

    def bound(self, bucket: int, steps: int, q: float = 0.95) -> Optional[float]:
        """桶内分位数 TV × 步数上界；无观测返回 None（保守排除）。"""
        vals = self.tvs.get(int(bucket))
        if not vals:
            return None
        vals = sorted(vals)
        idx = min(len(vals) - 1, max(0, int(math.ceil(q * len(vals))) - 1))
        return vals[idx] * steps

    def mean(self, bucket: int) -> Optional[float]:
        vals = self.tvs.get(int(bucket))
        return sum(vals) / len(vals) if vals else None

    def to_dict(self):
        return {str(b): sorted(v) for b, v in self.tvs.items()}

    @classmethod
    def from_dict(cls, payload):
        obj = cls()
        for b, vals in payload.items():
            obj.tvs[int(b)] = list(vals)
        return obj


class ConstrainedPolicy:
    """预算 + 尾风险 + 质量 TV 三重约束下的逐轮深度选择。

    决策（每轮）：在 cost_aware 的 ms/token 最小化之上，
      1. 质量：候选桶的 TV 上界 > tv_cap → 该轮排除 lookup（k=0）
      2. 预算：预测完成时间 = 已耗 + 剩余token×当前速率 + 本轮增量；
         若超过 allowance×AR 预测 → 降级 k=0 让请求恢复
      3. 尾风险：请求级 conformal——预测完成时间 + q̂ > τ×AR预测 → 降级 k=0
    q̂ 由校准请求的（预测完成时间 − 实际完成时间）残差分位数给出，
    调用方在构造时传入（split conformal，分布自由）。
    """

    def __init__(self, costs, estimator, tv: TVLedger,
                 tv_cap: float = 0.5,
                 ar_prediction_ms: float = 0.0,
                 budget_allowance: float = 1.5,
                 conformal_q_ms: float = 0.0,
                 tau_ratio: float = 1.5):
        self.costs = costs
        self.estimator = estimator
        self.tv = tv
        self.tv_cap = float(tv_cap)
        self.ar_prediction_ms = float(ar_prediction_ms)   # N × t1（AR 全程预测）
        self.budget_allowance = float(budget_allowance)
        self.conformal_q_ms = float(conformal_q_ms)
        self.tau_ratio = float(tau_ratio)
        self.spent_ms = 0.0
        self.committed = 0

    def _remaining_tokens(self, remaining: int) -> int:
        return max(remaining, 0)

    def choose(self, available: int, remaining: int, bucket: int = 0) -> int:
        if available <= 0 or remaining <= 1:
            return 0
        limit = min(available, remaining - 1)
        curve = self.estimator.survival(limit, bucket)
        prefix_yields = [1.0]
        for p in curve:
            prefix_yields.append(prefix_yields[-1] + p)

        # (c) 质量门：桶 TV 上界超标 → 本轮整体排除 lookup
        tv_b = self.tv.bound(bucket, steps=limit)
        if tv_b is None or tv_b > self.tv_cap:
            return 0

        best_k, best_rate = 0, None
        for k in self.costs.depths:
            if k > limit or k == 0:
                continue
            cost_k = self.costs.cost(k)
            yield_k = prefix_yields[k]
            if yield_k <= 0:
                continue
            rate = cost_k / yield_k
            # (b)+(a) 联合门：预测完成时间（含 conformal 余量）超预算 → 此深度不可用
            remaining_tokens = self._remaining_tokens(remaining) - yield_k
            projected = (self.spent_ms + cost_k
                         + remaining_tokens * rate + self.conformal_q_ms)
            ar_budget = (self.ar_prediction_ms * self.budget_allowance
                         if self.ar_prediction_ms > 0 else float("inf"))
            tau_budget = self.ar_prediction_ms * self.tau_ratio if self.ar_prediction_ms > 0 else float("inf")
            if projected > min(ar_budget, tau_budget) and k > 0:
                continue
            if best_rate is None or rate < best_rate:
                best_k, best_rate = k, rate
        return best_k

    def observe(self, chosen: int, matched: int, bucket: int = 0):
        """decode_lookup 每轮回调：用标定成本记账路径依赖状态。"""
        if chosen:
            self.spent_ms += self.costs.cost(chosen)
            self.committed += 1 + matched

    def reset(self):
        self.spent_ms = 0.0
        self.committed = 0

    def to_dict(self):
        return dict(spent_ms=round(self.spent_ms, 1), committed=self.committed,
                    tv_cap=self.tv_cap, budget_allowance=self.budget_allowance,
                    conformal_q_ms=round(self.conformal_q_ms, 1),
                    tau_ratio=self.tau_ratio)


def conformal_quantile(residuals, alpha: float = 0.1) -> float:
    """split conformal 分位数：残差第 ⌈(n+1)(1−α)⌉ 小值（分布自由）。

    residuals：校准请求的（预测完成时间 − 实际完成时间），单位 ms。
    """
    if not residuals:
        return 0.0
    s = sorted(abs(r) for r in residuals)
    n = len(s)
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1 - alpha))) - 1))
    return s[idx]


def exact_tv_topk(p_t, k: int) -> float:
    """top-K 放宽的逐步 TV：p_T 为目标分布（list of prob），
    q 为 top-K 截断后重归一的分布。TV(q, p) = 0.5·Σ|q − p|；
    完全放宽（K≥|p|）时 TV=0；K 越小 TV 单调不减。
    """
    if k >= len(p_t):
        return 0.0
    order = sorted(range(len(p_t)), key=lambda i: -p_t[i])
    top = set(order[:k])
    z = sum(p_t[i] for i in top)
    if z <= 0:
        return 0.0
    tv = 0.0
    for i in range(len(p_t)):
        q_i = p_t[i] / z if i in top else 0.0
        tv += abs(q_i - p_t[i])
    return 0.5 * tv
