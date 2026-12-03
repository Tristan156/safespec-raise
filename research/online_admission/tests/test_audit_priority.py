from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_priority import (
    AuditCandidate, GateEvidence, dual_gate, score_audit,
    select_next_audit, survival_moments,
)


def arm(**kwargs):
    values = dict(deployment_id="llama8b1b/fp16", cell_id="llama/lcc/k4", epoch_id="v1", profile_id="lcc", action_id="k4",
                  risk_mode="empirical_zero", audits_done=2, joint_checkpoint=5, mismatches=0,
                  posterior_a=1.0, posterior_b=3.0, candidate_gain_seconds=2.0,
                  extra_audit_cost_seconds=0.2, switch_cost_seconds=0.0)
    values.update(kwargs)
    return AuditCandidate(**values)


def evidence(candidate, **kwargs):
    values = dict(deployment_id=candidate.deployment_id, cell_id=candidate.cell_id, epoch_id=candidate.epoch_id,
                  joint_checkpoint=candidate.joint_checkpoint, risk_mode=candidate.risk_mode,
                  risk_passed=True, gain_lcb_seconds=0.1)
    values.update(kwargs)
    return GateEvidence(**values)


class SurvivalTests(unittest.TestCase):
    def test_uniform_prior_closed_form_and_harmonic_sum(self):
        for r in (0, 1, 2, 10, 1000):
            result = survival_moments(r, 1.0, 1.0)
            self.assertAlmostEqual(result.probability_all_remaining_zero, 1.0/(r+1), places=14)
            self.assertAlmostEqual(result.expected_additional_audits,
                                   math.fsum(1.0/(j+1) for j in range(r)), places=13)

    def test_nonuniform_beta_matches_direct_small_products(self):
        a, b, r = 2.5, 4.25, 8
        q = [math.prod((b+i)/(a+b+i) for i in range(j)) for j in range(r+1)]
        actual = survival_moments(r, a, b)
        self.assertAlmostEqual(actual.probability_all_remaining_zero, q[-1])
        self.assertAlmostEqual(actual.expected_additional_audits, sum(q[:-1]))

    def test_large_finite_beta_parameters_do_not_overflow_their_sum(self):
        result = survival_moments(2, 1e308, 1e308)
        self.assertEqual(result.probability_all_remaining_zero, 0.25)
        self.assertEqual(result.expected_additional_audits, 1.5)

    def test_invalid_parameters_and_operational_limit_fail(self):
        for args in [(-1, 1., 1.), (True, 1., 1.), (1, 0., 1.), (1, 1., -1.),
                     (1, float("nan"), 1.), (1_000_001, 1., 1.)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                survival_moments(*args)


class PriorityTests(unittest.TestCase):
    def test_priority_includes_incumbent_opportunity_cost(self):
        candidate = arm()
        actual = score_audit(candidate, remaining_requests=20,
                             remaining_audit_budget_seconds=2., incumbent_gain_seconds=.5)
        moments = survival_moments(3, 1., 3.)
        expected = moments.probability_all_remaining_zero*(17*1.5) - moments.expected_additional_audits*.7
        self.assertAlmostEqual(actual.priority, expected)
        baseline = score_audit(candidate, remaining_requests=20, remaining_audit_budget_seconds=2.)
        self.assertLess(actual.priority, baseline.priority)

    def test_first_mismatch_and_horizon_boundaries(self):
        for h in (0, 2, 3):
            self.assertEqual(score_audit(arm(), remaining_requests=h,
                             remaining_audit_budget_seconds=1.).status, "horizon_blocked")
        failed = arm(mismatches=1)
        self.assertEqual(score_audit(failed, remaining_requests=1000,
                         remaining_audit_budget_seconds=100.).status, "retired")

    def test_joint_checkpoint_not_risk_count_controls_remaining_audits(self):
        at_risk_count = arm(audits_done=4, joint_checkpoint=8)
        result = score_audit(at_risk_count, remaining_requests=30, remaining_audit_budget_seconds=2.)
        self.assertEqual(result.remaining_audits, 4)
        finished = replace(at_risk_count, audits_done=8)
        self.assertEqual(score_audit(finished, remaining_requests=30,
                         remaining_audit_budget_seconds=2.).status, "checkpoint_reached")

    def test_budget_below_one_audit_and_exact_budget(self):
        for budget in (0., .199):
            self.assertEqual(score_audit(arm(), remaining_requests=100,
                             remaining_audit_budget_seconds=budget).status, "budget_blocked")
        self.assertEqual(score_audit(arm(), remaining_requests=100,
                         remaining_audit_budget_seconds=.2).status, "scored")

    def test_negative_gain_is_scored_but_never_selected(self):
        candidate = arm(candidate_gain_seconds=-2.)
        result = score_audit(candidate, remaining_requests=100, remaining_audit_budget_seconds=2.)
        self.assertLess(result.priority, 0.)
        selection = select_next_audit([candidate], deployment_id="llama8b1b/fp16", profile_id="lcc", epoch_id="v1",
                                     risk_mode="empirical_zero", remaining_requests=100,
                                     remaining_audit_budget_seconds=2.)
        self.assertIsNone(selection.selected)

    def test_selection_filters_current_epoch_and_breaks_ties_stably(self):
        a = arm(action_id="k2", cell_id="llama/lcc/k2")
        b = arm()
        irrelevant = arm(cell_id="old", epoch_id="old", candidate_gain_seconds=1000.)
        wrong_profile = arm(cell_id="other", profile_id="qmsum", candidate_gain_seconds=1000.)
        results = []
        for values in ([a, b, irrelevant, wrong_profile], [wrong_profile, b, irrelevant, a]):
            decision = select_next_audit(values, deployment_id="llama8b1b/fp16", profile_id="lcc", epoch_id="v1",
                                        risk_mode="empirical_zero", remaining_requests=100,
                                        remaining_audit_budget_seconds=1.)
            results.append(decision.selected.action_id)
            self.assertEqual(len(decision.considered), 2)
        self.assertEqual(results, ["k2", "k2"])

    def test_duplicate_cells_and_mixed_protocols_are_rejected(self):
        for values in ([arm(), arm()], [arm(), arm(cell_id="another", risk_mode="population_bound")]):
            with self.assertRaises(ValueError):
                select_next_audit(values, deployment_id="llama8b1b/fp16", profile_id="lcc", epoch_id="v1",
                                  risk_mode="empirical_zero", remaining_requests=20,
                                  remaining_audit_budget_seconds=1.)

    def test_other_model_pair_cannot_enter_same_profile_epoch_selection(self):
        current = arm()
        wrong_model = arm(deployment_id="qwen7b05b/fp16", cell_id="qwen/lcc/k4",
                          candidate_gain_seconds=10000.)
        result = select_next_audit([wrong_model, current], deployment_id="llama8b1b/fp16",
                                  profile_id="lcc", epoch_id="v1", risk_mode="empirical_zero",
                                  remaining_requests=100, remaining_audit_budget_seconds=1.)
        self.assertEqual(result.selected.cell_id, current.cell_id)
        self.assertEqual(len(result.considered), 1)


class GateTests(unittest.TestCase):
    def test_positive_priority_does_not_deploy_before_checkpoint(self):
        candidate = arm()
        self.assertEqual(dual_gate(candidate, evidence(candidate)).state, "checkpoint_pending")

    def test_joint_checkpoint_requires_both_gates_and_positive_lcb(self):
        candidate = arm(audits_done=5)
        self.assertEqual(dual_gate(candidate, evidence(candidate)).state, "deploy_eligible")
        for values in (dict(risk_passed=False), dict(gain_lcb_seconds=None),
                       dict(gain_lcb_seconds=0.), dict(gain_lcb_seconds=-.1)):
            with self.subTest(values=values):
                self.assertEqual(dual_gate(candidate, evidence(candidate, **values)).state, "retire")

    def test_mismatch_cannot_be_overridden_by_positive_external_flags(self):
        candidate = arm(audits_done=5, mismatches=1)
        self.assertEqual(dual_gate(candidate, evidence(candidate)).state, "retire")

    def test_population_and_sample_only_risk_labels_are_explicit(self):
        for mode in ("empirical_zero", "population_bound"):
            candidate = arm(audits_done=5, risk_mode=mode)
            result = dual_gate(candidate, evidence(candidate))
            self.assertEqual(result.risk_mode, mode)
            self.assertIn("population", result.risk_semantics.lower())
        candidate = arm(audits_done=5)
        for values in (dict(deployment_id="different"), dict(cell_id="different"), dict(epoch_id="different"),
                       dict(joint_checkpoint=6), dict(risk_mode="population_bound")):
            with self.subTest(values=values), self.assertRaises(ValueError):
                dual_gate(candidate, evidence(candidate, **values))

    def test_invalid_input_fields_are_rejected(self):
        for values in (dict(risk_mode="zero_risk"), dict(posterior_a=0.),
                       dict(extra_audit_cost_seconds=0.), dict(mismatches=3),
                       dict(audits_done=True), dict(candidate_gain_seconds=float("inf")),
                       dict(switch_cost_seconds=-1.), dict(cell_id="")):
            with self.subTest(values=values), self.assertRaises(ValueError):
                arm(**values)
        with self.assertRaises(ValueError):
            evidence(arm(), risk_passed=1)
        with self.assertRaises(ValueError):
            score_audit(arm(), remaining_requests=10, remaining_audit_budget_seconds=-1.)


if __name__ == "__main__":
    unittest.main()
