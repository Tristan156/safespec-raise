"""CPU research components for audit-cost-aware speculative admission.

This module ranks shadow audits and checks an externally supplied dual gate.
It does not run inference, compute a risk certificate or a gain interval, infer
the remaining service horizon, or implement a complete serving scheduler.

Protocol: one fixed cell/epoch, first observed mismatch disqualifies the arm,
and one joint checkpoint N is frozen after the pilot.  N must cover BOTH the
risk evidence requirement and independent gain-confirmation samples.  The
caller owns that design, error-budget allocation, and all evidence validity.

For p ~ Beta(a,b), the posterior is used only for audit priority:
Q(j) = E[(1-p)**j] and A(r) = sum(Q(j), j=0,...,r-1).
The priority is
    Q(r)*max(0, (H-r)*(g_candidate-g_incumbent)-S)
    - A(r)*(c_audit+g_incumbent).
H includes future audits; c_audit is extra AR+candidate shadow-audit cost
relative to AR.  The incumbent has already passed its two gates.  All costs
and savings use the same time unit per request.  A shadow audit returns AR,
so it also forgoes the incumbent's savings while it executes.

This is a HEURISTIC priority, not a calibrated expected value or an optimal/
approximation-guaranteed allocation.  In particular it does not model the
probability of eventually passing the gain gate, posterior dependence between
cost, failure, and gain, or variable audit costs.  A budget check against an
estimated c_audit is not a hard runtime budget guarantee.  The Bayesian Q
never substitutes for a frequentist risk gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal


RiskMode = Literal["empirical_zero", "population_bound"]
RISK_MODES = ("empirical_zero", "population_bound")
MAX_RECURRENCE_STEPS = 1_000_000


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value: float, name: str, minimum: float | None = None,
            positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"{name} is outside its allowed range")


def _label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an explicit nonempty string")


def _risk_mode(value: str) -> None:
    if value not in RISK_MODES:
        raise ValueError("risk_mode must be empirical_zero or population_bound")


@dataclass(frozen=True)
class AuditCandidate:
    """A fixed action's current sufficient state and point estimates.

    posterior_a/posterior_b are Beta parameters for MISMATCH probability,
    already updated with the pilot/observations.  They are not certificates.
    No reset operation is provided for mismatches in the current epoch.
    """

    deployment_id: str
    cell_id: str
    epoch_id: str
    profile_id: str
    action_id: str
    risk_mode: RiskMode
    audits_done: int
    joint_checkpoint: int
    mismatches: int
    posterior_a: float
    posterior_b: float
    candidate_gain_seconds: float
    extra_audit_cost_seconds: float
    switch_cost_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name in ("deployment_id", "cell_id", "epoch_id", "profile_id", "action_id"):
            _label(getattr(self, name), name)
        _risk_mode(self.risk_mode)
        _integer(self.audits_done, "audits_done")
        _integer(self.joint_checkpoint, "joint_checkpoint", 1)
        _integer(self.mismatches, "mismatches")
        if self.mismatches > self.audits_done:
            raise ValueError("mismatches cannot exceed audits_done")
        _number(self.posterior_a, "posterior_a", positive=True)
        _number(self.posterior_b, "posterior_b", positive=True)
        _number(self.candidate_gain_seconds, "candidate_gain_seconds")
        _number(self.extra_audit_cost_seconds, "extra_audit_cost_seconds", positive=True)
        _number(self.switch_cost_seconds, "switch_cost_seconds", minimum=0)


@dataclass(frozen=True)
class SurvivalMoments:
    probability_all_remaining_zero: float
    expected_additional_audits: float


def survival_moments(remaining_audits: int, posterior_a: float,
                     posterior_b: float) -> SurvivalMoments:
    """Stable Beta survival recurrence, O(r) time and O(1) storage.

    A(r) assumes first-failure stopping and a homogeneous cost estimate per
    audit.  The operational recurrence is capped to avoid accidentally using
    this small research routine for an unbounded/hugely uncertain horizon.
    """
    _integer(remaining_audits, "remaining_audits")
    _number(posterior_a, "posterior_a", positive=True)
    _number(posterior_b, "posterior_b", positive=True)
    if remaining_audits > MAX_RECURRENCE_STEPS:
        raise ValueError("remaining_audits exceeds the documented recurrence limit")
    probability, total, compensation = 1.0, 0.0, 0.0
    for j in range(remaining_audits):
        # Kahan sum of Q(j), before updating to Q(j+1).
        term = probability - compensation
        updated = total + term
        compensation = (updated - total) - term
        total = updated
        # Equivalent to (b+j)/(a+b+j), avoiding overflow in a+b.
        probability *= 1.0 / (1.0 + posterior_a / (posterior_b + j))
        if probability == 0.0:
            break
    return SurvivalMoments(probability, total)


@dataclass(frozen=True)
class AuditScore:
    cell_id: str
    action_id: str
    risk_mode: RiskMode
    status: Literal["scored", "retired", "checkpoint_reached", "horizon_blocked", "budget_blocked"]
    remaining_audits: int
    priority: float | None
    probability_all_remaining_zero: float | None
    expected_additional_audits: float | None
    reason: str


def score_audit(candidate: AuditCandidate, *, remaining_requests: int,
                remaining_audit_budget_seconds: float,
                incumbent_gain_seconds: float = 0.0) -> AuditScore:
    """Rank an unfinished action; a nonnegative score never authorizes service.

    H <= r leaves no opportunity to deploy after the checkpoint.  r == 0 is
    sent to dual_gate, including when only the risk evidence is ready.
    """
    _integer(remaining_requests, "remaining_requests")
    _number(remaining_audit_budget_seconds, "remaining_audit_budget_seconds", minimum=0)
    _number(incumbent_gain_seconds, "incumbent_gain_seconds", minimum=0)
    r = max(0, candidate.joint_checkpoint - candidate.audits_done)

    def blocked(status: str, reason: str) -> AuditScore:
        return AuditScore(candidate.cell_id, candidate.action_id, candidate.risk_mode,
                          status, r, None, None, None, reason)

    if candidate.mismatches:
        return blocked("retired", "First mismatch disqualifies the action in this epoch.")
    if r == 0:
        return blocked("checkpoint_reached", "Use dual_gate; the score cannot authorize deployment.")
    if remaining_requests <= r:
        return blocked("horizon_blocked", "No deployment opportunity remains after certification.")
    if remaining_audit_budget_seconds < candidate.extra_audit_cost_seconds:
        return blocked("budget_blocked", "Budget is below the estimated next shadow-audit cost.")
    moments = survival_moments(r, candidate.posterior_a, candidate.posterior_b)
    success_gain = max(0.0, (remaining_requests-r) *
                       (candidate.candidate_gain_seconds-incumbent_gain_seconds) -
                       candidate.switch_cost_seconds)
    priority = (moments.probability_all_remaining_zero * success_gain -
                moments.expected_additional_audits *
                (candidate.extra_audit_cost_seconds+incumbent_gain_seconds))
    if not math.isfinite(priority):
        raise ValueError("priority overflowed; rescale cost units or the service horizon")
    return AuditScore(candidate.cell_id, candidate.action_id, candidate.risk_mode,
                      "scored", r, priority, moments.probability_all_remaining_zero,
                      moments.expected_additional_audits,
                      "Heuristic acquisition priority only; both deployment gates remain independent.")


@dataclass(frozen=True)
class GateEvidence:
    deployment_id: str
    cell_id: str
    epoch_id: str
    joint_checkpoint: int
    risk_mode: RiskMode
    risk_passed: bool
    gain_lcb_seconds: float | None

    def __post_init__(self) -> None:
        _label(self.deployment_id, "deployment_id")
        _label(self.cell_id, "cell_id")
        _label(self.epoch_id, "epoch_id")
        _integer(self.joint_checkpoint, "joint_checkpoint", 1)
        _risk_mode(self.risk_mode)
        if not isinstance(self.risk_passed, bool):
            raise ValueError("risk_passed must be a bool supplied by the risk evaluator")
        if self.gain_lcb_seconds is not None:
            _number(self.gain_lcb_seconds, "gain_lcb_seconds")


@dataclass(frozen=True)
class GateDecision:
    state: Literal["checkpoint_pending", "retire", "deploy_eligible"]
    risk_mode: RiskMode
    risk_semantics: str
    reason: str


def dual_gate(candidate: AuditCandidate, evidence: GateEvidence) -> GateDecision:
    """Require checkpoint, no mismatch, risk gate, and strictly positive gain LCB.

    Evidence validity is the caller's responsibility.  empirical_zero certifies
    only the declared sample gate, not a population mismatch bound.  A
    population_bound label means the caller supplied a valid risk result;
    this function does not derive that result from Q or the observations.
    """
    if (evidence.deployment_id, evidence.cell_id, evidence.epoch_id, evidence.joint_checkpoint, evidence.risk_mode) != (
            candidate.deployment_id, candidate.cell_id, candidate.epoch_id, candidate.joint_checkpoint, candidate.risk_mode):
        raise ValueError("Evidence belongs to a different cell, epoch, checkpoint or risk protocol")
    semantics = ("Sample-only zero-observed-mismatch gate; no population guarantee."
                 if evidence.risk_mode == "empirical_zero"
                 else "Population risk result supplied externally; not inferred by this module.")
    if candidate.mismatches:
        return GateDecision("retire", evidence.risk_mode, semantics, "Observed mismatch in this epoch.")
    if candidate.audits_done < candidate.joint_checkpoint:
        return GateDecision("checkpoint_pending", evidence.risk_mode, semantics,
                            "The frozen joint checkpoint has not been reached.")
    if not evidence.risk_passed:
        return GateDecision("retire", evidence.risk_mode, semantics, "Risk gate did not pass.")
    if evidence.gain_lcb_seconds is None or evidence.gain_lcb_seconds <= 0:
        return GateDecision("retire", evidence.risk_mode, semantics,
                            "Independent gain confirmation did not give a strictly positive lower bound.")
    return GateDecision("deploy_eligible", evidence.risk_mode, semantics,
                        "Both externally evaluated gates passed at the joint checkpoint.")


@dataclass(frozen=True)
class AuditSelection:
    deployment_id: str
    profile_id: str
    epoch_id: str
    risk_mode: RiskMode
    selected: AuditScore | None
    considered: tuple[AuditScore, ...]


def select_next_audit(candidates: Iterable[AuditCandidate], *, deployment_id: str, profile_id: str,
                      epoch_id: str, risk_mode: RiskMode, remaining_requests: int,
                      remaining_audit_budget_seconds: float,
                      incumbent_gain_seconds: float = 0.0) -> AuditSelection:
    """Select the strictly positive maximum for one deployment/profile/epoch.

    Ties use action_id then cell_id so input order cannot change the choice.
    No positive eligible score returns None; the serving layer then retains
    its incumbent/AR policy.  The selection itself never deploys a candidate.
    """
    _label(deployment_id, "deployment_id")
    _label(profile_id, "profile_id")
    _label(epoch_id, "epoch_id")
    _risk_mode(risk_mode)
    _integer(remaining_requests, "remaining_requests")
    _number(remaining_audit_budget_seconds, "remaining_audit_budget_seconds", minimum=0)
    _number(incumbent_gain_seconds, "incumbent_gain_seconds", minimum=0)
    current = sorted((c for c in candidates if c.deployment_id == deployment_id and
                      c.profile_id == profile_id and c.epoch_id == epoch_id),
                     key=lambda c: (c.action_id, c.cell_id))
    if any(c.risk_mode != risk_mode for c in current):
        raise ValueError("Current profile/epoch mixes incompatible risk protocols")
    if len({c.cell_id for c in current}) != len(current):
        raise ValueError("Duplicate cell in current profile/epoch")
    scores = tuple(score_audit(c, remaining_requests=remaining_requests,
                               remaining_audit_budget_seconds=remaining_audit_budget_seconds,
                               incumbent_gain_seconds=incumbent_gain_seconds) for c in current)
    positive = [s for s in scores if s.status == "scored" and s.priority is not None and s.priority > 0]
    chosen = min(positive, key=lambda s: (-s.priority, s.action_id, s.cell_id)) if positive else None
    return AuditSelection(deployment_id, profile_id, epoch_id, risk_mode, chosen, scores)
