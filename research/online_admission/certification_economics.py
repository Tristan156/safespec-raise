"""Research prototype for one explicitly defined certification protocol.

This module implements a zero-observed-failure risk gate and an optimistic
economic pruning rule.  It is not a complete online scheduler or a new bandit
algorithm.  It performs no inference, audit selection, gain estimation, traffic
forecasting, drift detection, or GPU work.

Assumptions for the risk statement
----------------------------------
Within one fixed cell and epoch, paired request mismatch observations are iid
Bernoulli with a fixed unknown probability p.  A cell fixes the model pair,
request population, decoding/stopping rules, precision, kernel/execution path,
and hardware/software configuration.  Each audit compares a candidate against
the fixed autoregressive (AR) reference on the same request and returns AR.
The candidate is selected before its audit outcome is observed.  The caller
explicitly supplies this cell/epoch's alpha, and must budget alpha across all
cells and all epochs to obtain a global error guarantee.  Certificate evidence
must not be reused after a distribution/configuration change.

The protocol permanently disqualifies a cell for its current epoch after its
first observed mismatch.  It therefore need not identify all actions with
p < epsilon.  Its log e-value is -n*log(1-epsilon) while all n outcomes are zero,
and minus infinity after any mismatch.  Under p >= epsilon its exponent is a
nonnegative supermartingale.  Ville's inequality bounds the probability of
ever incorrectly passing this risk gate by alpha.  No additional correction
across inspection times is required for this particular all-zero protocol.
This does not justify repeatedly inspecting ordinary fixed-n intervals.

Finite samples cannot certify strict p == 0 under this observation model.
Risk certification also does not establish positive latency gain or a zero
realized mismatch count among future served requests.

Assumptions for the economics statement
----------------------------------------
H is the remaining number of requests for this same cell, INCLUDING future
audit requests.  One audit consumes one such opportunity, returns AR, and adds
an extra nonnegative cost relative to serving AR.  At most H-r requests remain
for deployment after r further audits.  Bounds must use the same additive cost
unit, for example GPU-seconds per fixed-budget request.  There is no batching,
cross-cell information transfer, shared audit cost, or speculative overlap.

The external bounds gmax, cmin, and switchlower are respectively an upper bound
on savings per deployed request, a lower bound on extra cost per audit, and a
lower bound on switching cost.  They must be valid on the claimed domain and
horizon.  Sample means alone are not such bounds.  With deterministic bounds,
the pruning statement is pathwise.  With simultaneous confidence bounds on
stationary means, it instead bounds expected net gain on their coverage event;
the caller must also allocate their error probability.  This module neither
derives nor verifies those external bounds.

The expression (H-r)_+*gmax-r*cmin-switchlower is an optimistic upper bound for
the plan that finishes certification and then deploys.  It is not an upper bound
on all policies: abandoning the plan and serving AR has incremental gain zero.
Past audit costs are sunk for this forward decision, but must still be counted
when evaluating whole-lifecycle performance.  H must be known or a valid upper
bound for a guaranteed no-payback conclusion, not an unqualified point forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import math
from typing import Literal


Decision = Literal[
    "continue_audit", "eligible_if_gain_certified", "abandon"
]


def _nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _risk_arguments(epsilon: float, alpha: float) -> None:
    if not math.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError("epsilon must be finite and in [0, 1)")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and in (0, 1)")


def nmin(epsilon: float, alpha: float) -> int | float:
    """Minimum all-zero audit count for this cell/epoch's risk test.

    Returns infinity for epsilon == 0.  For 0 < epsilon < 1, this implements
    ceil(log(alpha)/log(1-epsilon)), using log1p for numerical stability.
    The Fraction division prevents overflow of an intermediate float ratio.
    Near integer boundaries up to one million audits, an exact rational
    probability comparison corrects rounded logarithms (e.g. alpha=2**-20).
    Larger, operationally impractical thresholds retain log-rounding error.
    Alpha is a per-cell/epoch error allowance supplied by the caller.
    """
    _risk_arguments(epsilon, alpha)
    if epsilon == 0:
        return math.inf
    ratio = Fraction.from_float(-math.log(alpha)) / Fraction.from_float(
        -math.log1p(-epsilon)
    )
    result = (ratio.numerator + ratio.denominator - 1) // ratio.denominator
    nearest = round(ratio)
    if (
        1 <= nearest <= 1_000_000
        and abs(float(ratio - nearest)) <= 8 * math.ulp(float(nearest))
    ):
        base = 1 - Fraction.from_float(epsilon)
        threshold = Fraction.from_float(alpha)
        # Compare the original probabilities exactly at a rounded boundary.
        result = nearest if base ** nearest <= threshold else nearest + 1
    return result


@dataclass(frozen=True)
class ZeroFailureCertificate:
    """Immutable sufficient statistics for exactly one cell and epoch.

    Creating a new epoch is a caller action requiring a new alpha allocation;
    a new identifier does not, by itself, justify resetting the error budget.
    """

    cell_id: str
    epoch_id: str
    epsilon: float
    alpha: float
    audits: int = 0
    mismatches: int = 0

    def __post_init__(self) -> None:
        _risk_arguments(self.epsilon, self.alpha)
        if not self.cell_id or not self.epoch_id:
            raise ValueError("cell_id and epoch_id must be explicit nonempty IDs")
        _nonnegative_int(self.audits, "audits")
        _nonnegative_int(self.mismatches, "mismatches")
        if self.mismatches > self.audits:
            raise ValueError("mismatches cannot exceed audits")

    def record_outcome(self, mismatch: bool) -> ZeroFailureCertificate:
        """Append an actual paired-audit outcome without resetting failures."""
        if not isinstance(mismatch, bool):
            raise ValueError("mismatch must be a bool")
        return replace(
            self,
            audits=self.audits + 1,
            mismatches=self.mismatches + int(mismatch),
        )

    @property
    def log_e_value(self) -> float:
        """Log e-value, avoiding exponentiation and overflow of the e-value."""
        if self.mismatches:
            return -math.inf
        if self.epsilon == 0 or self.audits == 0:
            return 0.0
        try:
            return self.audits * -math.log1p(-self.epsilon)
        except OverflowError:
            return math.inf

    @property
    def risk_certified(self) -> bool:
        """Risk gate only; no gain or deployment certificate is implied."""
        return self.mismatches == 0 and self.audits >= nmin(
            self.epsilon, self.alpha
        )

    @property
    def additional_audits_needed(self) -> int | float:
        """Optimistic remaining count, assuming every future audit is zero."""
        if self.mismatches or self.epsilon == 0:
            return math.inf
        return max(0, nmin(self.epsilon, self.alpha) - self.audits)


@dataclass(frozen=True)
class EconomicBounds:
    """External bounds, not estimates produced by this prototype.

    Set assumptions_confirmed only after establishing that the values are
    valid bounds with the domain, cost unit, horizon, and coverage described
    in the module docstring.  The flag is a caller attestation, not a proof.
    Missing or unconfirmed bounds cannot support guaranteed economic pruning.
    Nonnegative gmax includes the option of no positive saving.
    """

    gmax: float | None = None
    cmin: float | None = None
    switchlower: float | None = None
    assumptions_confirmed: bool = False

    def __post_init__(self) -> None:
        for name in ("gmax", "cmin", "switchlower"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.assumptions_confirmed, bool):
            raise ValueError("assumptions_confirmed must be a bool")

    @property
    def available(self) -> bool:
        return self.assumptions_confirmed and all(
            value is not None
            for value in (self.gmax, self.cmin, self.switchlower)
        )


@dataclass(frozen=True)
class Assessment:
    """A protocol/pruning result, never an instruction to deploy a model."""

    state: Decision
    additional_audits_needed: int | float
    risk_certified: bool
    optimistic_net_gain_upper: float | None
    economic_bound_available: bool
    reason: str


def assess_economics(
    certificate: ZeroFailureCertificate,
    remaining_requests: int,
    bounds: EconomicBounds | None = None,
) -> Assessment:
    """Evaluate the risk protocol and the no-payback necessary condition.

    `continue_audit` means the protocol is not yet statistically eligible and
    has not been pruned.  It is NOT an audit-selection or spending decision.
    `eligible_if_gain_certified` means only that the risk gate passed and no
    supplied economic upper bound ruled the plan out.  A separately valid
    positive-gain certificate is still required before serving the candidate.
    `abandon` prevents deployment for this cell/epoch under this protocol.

    H includes audit requests.  If r > H, evidence cannot be completed within
    the remaining horizon; if r == H > 0, no deployment opportunity remains.
    Both cases are pruned even without numerical cost bounds.  If externally
    valid bounds exist, the optimistic
    completion-plan value is max(H-r, 0)*gmax-r*cmin-switchlower.  A value <= 0
    rules out strictly positive forward net gain for that plan.  A positive
    upper bound is not evidence that the plan will actually repay its costs.
    """
    _nonnegative_int(remaining_requests, "remaining_requests")
    r = certificate.additional_audits_needed
    risk_passed = certificate.risk_certified
    external = bounds if bounds is not None else EconomicBounds()
    have_bounds = external.available

    if certificate.mismatches:
        return Assessment(
            "abandon", r, False, None, have_bounds,
            "An observed mismatch permanently disqualifies this cell in this epoch.",
        )
    if certificate.epsilon == 0:
        return Assessment(
            "abandon", r, False, None, have_bounds,
            "Strict zero mismatch probability cannot be certified by finite audits.",
        )

    upper = None
    if have_bounds:
        # The availability predicate checked that these three values exist.
        assert external.gmax is not None
        assert external.cmin is not None
        assert external.switchlower is not None
        upper = (
            max(remaining_requests - r, 0) * external.gmax
            - r * external.cmin
            - external.switchlower
        )

    if r > remaining_requests:
        return Assessment(
            "abandon", r, risk_passed, upper, have_bounds,
            "The remaining horizon cannot contain the minimum required audits.",
        )
    if r == remaining_requests and r > 0:
        return Assessment(
            "abandon", r, risk_passed, upper, have_bounds,
            "All remaining requests are needed for audits; no deployment opportunity remains.",
        )
    if remaining_requests == 0:
        return Assessment(
            "abandon", r, risk_passed, upper, have_bounds,
            "There are no remaining requests on which to deploy the candidate.",
        )
    if upper is not None and upper <= 0:
        return Assessment(
            "abandon", r, risk_passed, upper, True,
            "Even the optimistic completion plan cannot yield positive net gain.",
        )

    note = (
        "A positive economic upper bound is not a gain certificate."
        if have_bounds
        else "Valid external economic bounds are missing; no payback guarantee is made."
    )
    if risk_passed:
        return Assessment(
            "eligible_if_gain_certified", r, True, upper, have_bounds,
            "Only the risk gate passed. A separate gain certificate is required. " + note,
        )
    return Assessment(
        "continue_audit", r, False, upper, have_bounds,
        "The risk gate needs additional zero-mismatch audits. " + note,
    )
