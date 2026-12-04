"""Conditional payback accounting, not inference results or admission evidence.

H includes the r future shadow-audit requests.  Each audit returns AR and
costs baseline_seconds + audit_extra_seconds.  Only after all r audits pass
their frozen checkpoint may the assumed completion plan serve the remaining
H-r requests with the candidate.  This module evaluates that plan conditional
on it being allowed; it does not estimate its probability or check either
deployment gate.

Inputs must use the same time scope and seconds.  Baseline/candidate time is
per served request, audit extra time is per audit relative to AR, and switching
and fixed time are incremental totals relative to the AR-only baseline.
fixed_seconds is a future, not-yet-incurred fixed cost.  past_extra_seconds
contains only additional cost already incurred relative to the past AR
baseline.  Future savings and savings after deducting this sunk expenditure
are reported separately.  Speedup and reduction describe FUTURE H requests
only; no whole-lifecycle speedup can be inferred without past baseline times.
Do not count the same overhead in both switching and fixed costs.

G_remaining = (H-r)*(t_AR-t_candidate) - r*c_extra - S - F
G_including_past = G_remaining - C_past
C_AR_remaining = H*t_AR; C_plan_remaining = C_AR_remaining-G_remaining.

There is no deployable completion plan when H <= r.  In that case the result
contains no policy cost, savings, reduction or speedup, rather than treating
an incomplete certification plan as a positive outcome.

Finite numeric inputs are interpreted through their decimal string
representations.  Accounting and the strict integer break-even calculation
use exact rational arithmetic before converting display outputs to floats.
This avoids a floating subtraction such as 1.0-0.96 moving the boundary.

The optional lower-bound calculation requires externally established
simultaneous bounds with their domain, time scope and coverage.  The supplied
confirmation flag is an attestation, not a verification of those bounds.
It still assumes all audits pass and deployment is allowed, so it is neither
an unconditional expected gain nor a risk/latency guarantee.

CLI: --input PATH (or '-' for stdin) reads a JSON object and prints one JSON
result.  No models, GPU libraries, result files or default positive example
are used.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from typing import Literal


CONDITION = (
    "Conditional on all remaining audits passing and deployment at the frozen "
    "checkpoint; this module performs no risk or gain certification."
)


def _count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _seconds(value: float, name: str, *, positive: bool = False,
             allow_negative: bool = False) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number of seconds")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite number of seconds")
    if (positive and value <= 0) or (not allow_negative and value < 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be {qualifier}")
    return Fraction(str(value))


def _display(value: Fraction, name: str) -> float:
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed; rescale inputs") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} overflowed; rescale inputs")
    return result


def _minimum_horizon(r: int, gain: Fraction, extra: Fraction,
                     switch: Fraction, fixed: Fraction) -> int | None:
    if gain <= 0:
        return None
    boundary = Fraction(r) + (r * extra + switch + fixed) / gain
    # Strictly positive savings requires H > boundary, not H >= boundary.
    return boundary.numerator // boundary.denominator + 1


@dataclass(frozen=True)
class PaybackPrediction:
    evidence_kind: Literal["conditional_point_prediction"]
    status: Literal["conditional_prediction", "insufficient_horizon"]
    remaining_requests: int
    additional_audits: int
    deployment_requests: int
    baseline_remaining_seconds: float
    policy_remaining_seconds: float | None
    net_saving_remaining_seconds: float | None
    net_saving_including_past_seconds: float | None
    remaining_time_reduction_fraction: float | None
    remaining_speedup: float | None
    past_extra_seconds: float
    per_request_gain_seconds: float
    minimum_strict_break_even_requests_remaining: int | None
    minimum_strict_break_even_requests_including_past: int | None
    condition: str
    reason: str


def predict_payback(
    *, remaining_requests: int, additional_audits: int,
    baseline_seconds: float, candidate_seconds: float,
    audit_extra_seconds: float, switch_seconds: float = 0.0,
    fixed_seconds: float = 0.0, past_extra_seconds: float = 0.0,
) -> PaybackPrediction:
    """Evaluate the all-audits-pass completion plan using supplied point inputs.

    Savings and remaining_time_reduction_fraction can be negative, and
    remaining_speedup can be below one.  The minimum break-even request
    counts are None when the candidate is no faster than AR.  They describe
    future request counts, respectively ignoring and recovering sunk costs.
    A positive forecast does not authorize deployment.
    """
    _count(remaining_requests, "remaining_requests")
    _count(additional_audits, "additional_audits")
    base = _seconds(baseline_seconds, "baseline_seconds", positive=True)
    candidate = _seconds(candidate_seconds, "candidate_seconds", positive=True)
    extra = _seconds(audit_extra_seconds, "audit_extra_seconds")
    switch = _seconds(switch_seconds, "switch_seconds")
    fixed = _seconds(fixed_seconds, "fixed_seconds")
    past = _seconds(past_extra_seconds, "past_extra_seconds")
    gain = base - candidate
    minimum = _minimum_horizon(additional_audits, gain, extra, switch, fixed)
    baseline_total = remaining_requests * base
    common = dict(
        evidence_kind="conditional_point_prediction",
        remaining_requests=remaining_requests,
        additional_audits=additional_audits,
        baseline_remaining_seconds=_display(baseline_total, "remaining baseline"),
        past_extra_seconds=_display(past, "past extra cost"),
        per_request_gain_seconds=_display(gain, "per-request gain"),
        minimum_strict_break_even_requests_remaining=minimum,
        minimum_strict_break_even_requests_including_past=_minimum_horizon(
            additional_audits, gain, extra, switch, fixed + past),
        condition=CONDITION,
    )
    if remaining_requests <= additional_audits:
        return PaybackPrediction(
            status="insufficient_horizon", deployment_requests=0,
            policy_remaining_seconds=None, net_saving_remaining_seconds=None,
            net_saving_including_past_seconds=None,
            remaining_time_reduction_fraction=None, remaining_speedup=None,
            reason="Remaining requests do not leave a deployment opportunity after audits.",
            **common,
        )
    deployments = remaining_requests - additional_audits
    savings = deployments * gain - additional_audits * extra - switch - fixed
    total = baseline_total - savings
    return PaybackPrediction(
        status="conditional_prediction", deployment_requests=deployments,
        policy_remaining_seconds=_display(total, "remaining policy cost"),
        net_saving_remaining_seconds=_display(savings, "remaining net saving"),
        net_saving_including_past_seconds=_display(savings - past, "net saving including past cost"),
        remaining_time_reduction_fraction=_display(savings / baseline_total, "remaining time reduction"),
        remaining_speedup=_display(baseline_total / total, "remaining speedup"),
        reason=("Future completion plan has strictly positive remaining-horizon savings; past costs are separate."
                if savings > 0 else
                "Future completion plan has zero or negative remaining-horizon savings; past costs are separate."),
        **common,
    )


@dataclass(frozen=True)
class ConditionalLowerBound:
    evidence_kind: Literal["conditional_bound_from_external_inputs"]
    status: Literal["conditional_bound", "external_bounds_required", "insufficient_horizon"]
    remaining_requests: int
    additional_audits: int
    deployment_requests: int
    bounds_confirmed: bool
    net_saving_remaining_lower_seconds: float | None
    net_saving_including_past_lower_seconds: float | None
    remaining_positive_on_stated_conditions: bool | None
    including_past_positive_on_stated_conditions: bool | None
    condition: str
    reason: str


def conditional_lower_bound(
    *, remaining_requests: int, additional_audits: int,
    gain_lower_seconds: float, audit_extra_upper_seconds: float,
    switch_upper_seconds: float = 0.0, fixed_upper_seconds: float = 0.0,
    past_extra_upper_seconds: float = 0.0,
    bounds_confirmed: bool = False,
) -> ConditionalLowerBound:
    """Propagate external bounds for the assumed successful completion plan.

    A false confirmation flag suppresses the numeric bound.  Setting it true
    does not establish statistical validity: coverage, selection and reuse
    across cells/epochs remain the caller's responsibility.  Negative gain
    lower bounds are allowed and are preserved.
    """
    _count(remaining_requests, "remaining_requests")
    _count(additional_audits, "additional_audits")
    gain = _seconds(gain_lower_seconds, "gain_lower_seconds", allow_negative=True)
    extra = _seconds(audit_extra_upper_seconds, "audit_extra_upper_seconds")
    switch = _seconds(switch_upper_seconds, "switch_upper_seconds")
    fixed = _seconds(fixed_upper_seconds, "fixed_upper_seconds")
    past = _seconds(past_extra_upper_seconds, "past_extra_upper_seconds")
    if not isinstance(bounds_confirmed, bool):
        raise ValueError("bounds_confirmed must be an explicit bool")
    deployments = max(0, remaining_requests - additional_audits)
    common = dict(
        evidence_kind="conditional_bound_from_external_inputs",
        remaining_requests=remaining_requests,
        additional_audits=additional_audits,
        deployment_requests=deployments,
        bounds_confirmed=bounds_confirmed,
        condition=CONDITION,
    )
    if remaining_requests <= additional_audits:
        return ConditionalLowerBound(
            status="insufficient_horizon", net_saving_remaining_lower_seconds=None,
            net_saving_including_past_lower_seconds=None,
            remaining_positive_on_stated_conditions=None,
            including_past_positive_on_stated_conditions=None,
            reason="Remaining requests do not leave a deployment opportunity after audits.",
            **common,
        )
    if not bounds_confirmed:
        return ConditionalLowerBound(
            status="external_bounds_required", net_saving_remaining_lower_seconds=None,
            net_saving_including_past_lower_seconds=None,
            remaining_positive_on_stated_conditions=None,
            including_past_positive_on_stated_conditions=None,
            reason="External bound validity has not been explicitly confirmed.",
            **common,
        )
    lower = deployments * gain - additional_audits * extra - switch - fixed
    return ConditionalLowerBound(
        status="conditional_bound",
        net_saving_remaining_lower_seconds=_display(lower, "conditional remaining net lower bound"),
        net_saving_including_past_lower_seconds=_display(lower - past, "conditional net lower bound including past"),
        remaining_positive_on_stated_conditions=lower > 0,
        including_past_positive_on_stated_conditions=lower - past > 0,
        reason="Bound propagation only, conditional on valid external bounds and a passed checkpoint.",
        **common,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--input", required=True,
                        help="JSON input object path, or '-' for stdin; no default estimates")
    parser.add_argument("--mode", choices=("point", "lower-bound"), default="point")
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            values = json.load(sys.stdin)
        else:
            values = json.loads(Path(args.input).read_text(encoding="utf8"))
        if not isinstance(values, dict):
            raise ValueError("Input must be a JSON object of named parameters")
        function = predict_payback if args.mode == "point" else conditional_lower_bound
        result = function(**values)
        print(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
