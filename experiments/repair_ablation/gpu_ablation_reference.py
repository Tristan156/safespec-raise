# Adapted from Tristan156/safespec-raise@68e10494867d20909fde1e33e62e38f1f6b9a2f7 safespec/cost_aware_policy.py, safespec/data_loader.py, experiments/lookup_analyze.py
# MIT License
#
# Copyright (c) 2026 Wentao Yin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Cost-aware lookahead selection for the draft-free experiments.

This module adapts the established speculative-decoding cost/yield model and
online acceptance estimation; neither dynamic lookahead nor the ratio objective
is claimed as new. See Leviathan et al. (ICML 2023), dynamic speculation lookahead
(Mamou et al., 2024), and SpecRouter (arXiv:2612.00644).

Here ``k`` is the number of *proposed* tokens after a known pending target token.
The target verifies a block of width ``k + 1``. A round commits the pending token
and the accepted proposal prefix, giving E[Y_k] = 1 + sum_j P(A >= j).

No torch, model execution, or future target tokens are used by this module.
"""

import math
from typing import Mapping, Optional


class CostTable:
    """Measured target-block costs for one context-length calibration bucket.

    ``target_ms[k]`` prices a target block of width k+1; k=0 prices one target
    token. ``lookup_ms`` is a common per-round lookup cost, including
    k=0: the executor has already looked up candidates before choosing a depth.
    It therefore cannot disappear when the controller chooses zero proposals.

    Pure AR avoids that lookup and must be measured separately. The caller owns
    context-length bucketing; this table does not interpolate unmeasured shapes.
    """

    def __init__(self, target_ms: Mapping, lookup_ms: float = 0.0):
        self.target_ms = {int(k): float(v) for k, v in target_ms.items()}
        self.lookup_ms = float(lookup_ms)
        if 0 not in self.target_ms:
            raise ValueError("target_ms must include the k=0 target-only anchor")
        if any(k < 0 for k in self.target_ms):
            raise ValueError("candidate depths must be nonnegative")
        if any(not math.isfinite(v) or v <= 0 for v in self.target_ms.values()):
            raise ValueError("target costs must be finite positive milliseconds")
        if not math.isfinite(self.lookup_ms) or self.lookup_ms < 0:
            raise ValueError("lookup_ms must be finite and nonnegative")

    @property
    def depths(self):
        return tuple(sorted(self.target_ms))

    def cost(self, k: int, context_length: Optional[int] = None) -> float:
        """Return milliseconds; context_length is chosen by the caller's bucket."""
        return self.target_ms[k] + self.lookup_ms

    def to_dict(self):
        return {
            "target_ms": {str(k): self.target_ms[k] for k in self.depths},
            "lookup_ms": self.lookup_ms,
        }

    @classmethod
    def from_dict(cls, payload):
        return cls(payload["target_ms"], payload.get("lookup_ms", 0.0))


class SurvivalEstimator:
    """Position-conditional acceptance estimates with right-censored feedback.

    At position j, a proposal is observable only when all previous proposals
    matched. If a round proposes 8 tokens and first rejects at position 3,
    positions 1/2 get successes, position 3 gets one failure, and positions 4..8
    get no observation. Counting that untested suffix as failures biases depth
    selection toward short blocks.

    Each observable position uses a Beta(alpha, beta) conditional probability
    estimate within the caller's match-length bucket. The benchmark keeps a
    separate estimator per profile, pooling its context lengths; only the cost
    tables are stratified by context length. Multiplying the conditional
    probabilities gives the prefix survival curve.
    This is a plug-in performance estimate, not a confidence bound or a claim
    that the positions are independent. ``pooled=True`` removes match-length
    conditioning for the corresponding ablation.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, pooled: bool = False):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.pooled = bool(pooled)
        if any(not math.isfinite(v) or v <= 0 for v in (self.alpha, self.beta)):
            raise ValueError("Beta prior parameters must be finite and positive")
        # bucket -> one-based position -> [successes, failures]
        self.counts = {}

    def _bucket(self, bucket):
        return 0 if self.pooled else int(bucket)

    def update(self, proposed: int, matched: int, bucket: int = 0):
        if int(proposed) != proposed or int(matched) != matched:
            raise ValueError("proposed and matched must be integer token counts")
        proposed, matched = int(proposed), int(matched)
        if not 0 <= matched <= proposed:
            raise ValueError("require 0 <= matched <= proposed")
        if proposed == 0:
            return
        positions = self.counts.setdefault(self._bucket(bucket), {})
        for j in range(1, min(matched + 1, proposed) + 1):
            successes, failures = positions.setdefault(j, [0, 0])
            positions[j] = [successes + int(j <= matched),
                            failures + int(j > matched)]

    def survival(self, k: int, bucket: int = 0):
        """Return (P(A>=1), ..., P(A>=k)) using only accumulated observations."""
        if int(k) != k or k < 0:
            raise ValueError("k must be a nonnegative integer")
        k = int(k)
        positions = self.counts.get(self._bucket(bucket), {})
        prefix_probability = 1.0
        result = []
        for j in range(1, k + 1):
            successes, failures = positions.get(j, (0, 0))
            conditional = ((self.alpha + successes) /
                           (self.alpha + self.beta + successes + failures))
            prefix_probability *= conditional
            result.append(prefix_probability)
        return tuple(result)

    def expected_yield(self, k: int, bucket: int = 0) -> float:
        return 1.0 + sum(self.survival(k, bucket))

    def to_dict(self):
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "pooled": self.pooled,
            "counts": {
                str(bucket): {
                    str(j): {"successes": counts[0], "failures": counts[1]}
                    for j, counts in sorted(positions.items())
                }
                for bucket, positions in sorted(self.counts.items())
            },
        }

    @classmethod
    def from_dict(cls, payload, pooled=None):
        """Load counts, optionally pooling the *same* evidence for an ablation.

        Pooling merges bucket counts. An already pooled archive cannot recover
        the original match-length conditioning.
        """
        obj = cls(payload.get("alpha", 1.0), payload.get("beta", 1.0),
                  payload.get("pooled", False) if pooled is None else pooled)
        for bucket, positions in payload.get("counts", {}).items():
            destination = obj.counts.setdefault(obj._bucket(bucket), {})
            for j, counts in positions.items():
                old = destination.setdefault(int(j), [0, 0])
                old[0] += int(counts["successes"])
                old[1] += int(counts["failures"])
        return obj


class CostAwarePolicy:
    """Choose calibrated depth with minimum predicted milliseconds per token.

    The known pending token counts toward ``remaining``. Thus at most
    ``remaining - 1`` additional proposals can be useful. Ties choose the shorter
    depth. ``ignore_cost`` assigns every depth the same one-token cost, isolating
    the contribution of pricing verification shapes.

    This is a local decision rule. It is not claimed to optimize the full future
    generation, and expected yield assumes continuation rather than early EOS.
    """

    def __init__(self, costs: CostTable, estimator: SurvivalEstimator,
                 ignore_cost: bool = False):
        self.costs = costs
        self.estimator = estimator
        self.ignore_cost = bool(ignore_cost)

    def scores(self, available: int, remaining: int, bucket: int = 0):
        if int(available) != available or int(remaining) != remaining:
            raise ValueError("available and remaining must be integer token counts")
        available, remaining = int(available), int(remaining)
        if available < 0 or remaining < 0:
            raise ValueError("available and remaining must be nonnegative")
        if remaining == 0:
            return []
        limit = min(available, remaining - 1)
        curve = self.estimator.survival(limit, bucket)
        prefix_yields = [1.0]
        for probability in curve:
            prefix_yields.append(prefix_yields[-1] + probability)
        result = []
        for k in self.costs.depths:
            if k > limit:
                break
            measured_cost = self.costs.cost(k)
            cost = self.costs.cost(0) if self.ignore_cost else measured_cost
            expected_yield = prefix_yields[k]
            result.append({"depth": k, "expected_yield": expected_yield,
                           "cost_ms": cost, "measured_cost_ms": measured_cost,
                           "ms_per_token": cost / expected_yield})
        return result

    def choose(self, available: int, remaining: int, bucket: int = 0) -> int:
        rows = self.scores(available, remaining, bucket)
        if not rows:
            return 0
        return min(rows, key=lambda row: (row["ms_per_token"], row["depth"]))["depth"]


import random

_SUMM = ("multi_news", "qmsum", "samsum-long", "gov_report")
# 代码类任务
_CODE = ("repobench-p", "lcc")


def build_prompt(task, sample):
    ctx = sample.get("context", "") or ""
    inp = sample.get("input", "") or ""
    if task in _CODE:
        # 代码续写：context=代码（repobench 含文件路径+代码），input=签名（repobench）或空（lcc）
        body = f"{ctx}\n{inp}".strip() if inp else ctx
        return f"Please complete the following code.\n\n{body}"
    if task in _SUMM:
        return f"Summarize the following text.\n\n{ctx}\n\nSummary:"
    # 问答类
    return f"Answer the question based on the following document.\n\n{ctx}\n\nQuestion: {inp}\nAnswer:"


def _percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def _paired_summary(pairs, bootstrap_samples, seed):
    if not pairs:
        return dict(n_requests=0, ar_seconds=None, method_seconds=None, speedup=None,
                    saved_seconds=None, speedup_ci95=None, faster_requests=0)
    ar = sum(pair["ar"] for pair in pairs)
    candidate = sum(pair["candidate"] for pair in pairs)
    interval = None
    if bootstrap_samples > 0 and len(pairs) > 1:
        rng = random.Random(seed)
        groups = {}
        for pair in pairs:
            groups.setdefault(pair["profile"], []).append(pair)
        ratios = []
        for _ in range(bootstrap_samples):
            draw = [group[rng.randrange(len(group))] for group in groups.values() for _ in group]
            ratios.append(sum(pair["ar"] for pair in draw) / sum(pair["candidate"] for pair in draw))
        interval = [_percentile(ratios, 0.025), _percentile(ratios, 0.975)]
    return dict(n_requests=len(pairs), ar_seconds=ar, method_seconds=candidate,
                speedup=ar / candidate, saved_seconds=ar - candidate, speedup_ci95=interval,
                faster_requests=sum(pair["candidate"] < pair["ar"] for pair in pairs))
