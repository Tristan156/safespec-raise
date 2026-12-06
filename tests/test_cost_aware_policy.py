"""Scientific semantics of the cost/yield controller (no torch or GPU needed)."""

import json
import unittest

from safespec.cost_aware_policy import CostAwarePolicy, CostTable, SurvivalEstimator


class SurvivalTests(unittest.TestCase):
    def test_first_rejection_censors_the_untested_suffix(self):
        model = SurvivalEstimator()
        model.update(proposed=8, matched=2, bucket=4)
        self.assertEqual(model.counts[4], {1: [1, 0], 2: [1, 0], 3: [0, 1]})
        self.assertNotIn(4, model.counts[4])

    def test_all_matches_add_successes_without_an_invented_failure(self):
        model = SurvivalEstimator()
        model.update(proposed=3, matched=3)
        self.assertEqual(model.counts[0], {1: [1, 0], 2: [1, 0], 3: [1, 0]})
        self.assertAlmostEqual(model.expected_yield(3), 1 + 2/3 + 4/9 + 8/27)

    def test_survival_is_conditional_product_not_mean_acceptance(self):
        model = SurvivalEstimator()
        model.update(3, 2)
        model.update(3, 0)
        # Position 1: 1/2; position 2: 2/3; position 3: 1/3.
        s = model.survival(3)
        self.assertAlmostEqual(s[0], 1/2)
        self.assertAlmostEqual(s[1], 1/3)
        self.assertAlmostEqual(s[2], 1/9)

    def test_match_buckets_remain_separate(self):
        model = SurvivalEstimator()
        for _ in range(10):
            model.update(2, 2, bucket=8)
            model.update(2, 0, bucket=1)
        self.assertGreater(model.expected_yield(2, 8), model.expected_yield(2, 1))
        self.assertEqual(model.survival(2, 999), (0.5, 0.25))

    def test_pooling_reuses_same_evidence_not_a_second_calibration(self):
        model = SurvivalEstimator()
        model.update(3, 3, bucket=8)
        model.update(3, 0, bucket=1)
        pooled = SurvivalEstimator.from_dict(model.to_dict(), pooled=True)
        self.assertEqual(pooled.counts[0], {1: [1, 1], 2: [1, 0], 3: [1, 0]})
        self.assertEqual(pooled.survival(3, 1), pooled.survival(3, 8))
        self.assertEqual(set(model.counts), {1, 8})

    def test_json_roundtrip_preserves_the_estimate(self):
        model = SurvivalEstimator(alpha=2, beta=3)
        model.update(4, 2, bucket=8)
        copy = SurvivalEstimator.from_dict(json.loads(json.dumps(model.to_dict())))
        self.assertEqual(copy.to_dict(), model.to_dict())
        self.assertEqual(copy.survival(4, 8), model.survival(4, 8))

    def test_zero_proposal_does_not_create_a_risk_observation(self):
        model = SurvivalEstimator()
        model.update(0, 0)
        self.assertEqual(model.counts, {})

    def test_invalid_matched_count_is_rejected(self):
        with self.assertRaises(ValueError):
            SurvivalEstimator().update(2, 3)


class CostPolicyTests(unittest.TestCase):
    def test_measured_verification_cost_changes_the_selected_depth(self):
        model = SurvivalEstimator()
        for _ in range(40):
            model.update(4, 4)
        cheap = CostAwarePolicy(CostTable({0: 10, 1: 11, 2: 12, 4: 13}), model)
        expensive = CostAwarePolicy(CostTable({0: 10, 1: 11, 2: 12, 4: 100}), model)
        self.assertEqual(cheap.choose(4, 128), 4)
        self.assertEqual(expensive.choose(4, 128), 2)

    def test_zero_is_a_real_competing_action(self):
        model = SurvivalEstimator()
        for _ in range(40):
            model.update(4, 0)
        policy = CostAwarePolicy(CostTable({0: 10, 1: 12, 4: 20}), model)
        self.assertEqual(policy.choose(4, 128), 0)

    def test_common_lookup_overhead_cannot_cancel_from_a_ratio(self):
        model = SurvivalEstimator()  # E[Y1] = 1.5
        cheap_lookup = CostAwarePolicy(CostTable({0: 1, 1: 3}), model)
        expensive_lookup = CostAwarePolicy(CostTable({0: 1, 1: 3}, lookup_ms=4), model)
        self.assertEqual(cheap_lookup.choose(1, 128), 0)
        self.assertEqual(expensive_lookup.choose(1, 128), 1)
        self.assertEqual(expensive_lookup.costs.cost(0), 5)

    def test_remaining_budget_includes_the_pending_target_token(self):
        policy = CostAwarePolicy(CostTable({0: 10, 1: 10, 2: 10, 4: 10}),
                                 SurvivalEstimator())
        self.assertEqual(policy.choose(4, 1), 0)
        self.assertEqual(policy.choose(4, 2), 1)
        self.assertEqual(policy.choose(4, 3), 2)
        self.assertEqual(policy.choose(4, 0), 0)

    def test_only_observed_candidates_and_measured_shapes_are_available(self):
        policy = CostAwarePolicy(CostTable({0: 10, 2: 10, 4: 10}), SurvivalEstimator())
        self.assertEqual(policy.choose(1, 128), 0)
        self.assertEqual(policy.choose(3, 128), 2)

    def test_no_cost_ablation_keeps_the_same_acceptance_evidence(self):
        model = SurvivalEstimator()
        costs = CostTable({0: 10, 1: 10, 4: 100})
        before = model.to_dict()
        full = CostAwarePolicy(costs, model)
        ablated = CostAwarePolicy(costs, model, ignore_cost=True)
        self.assertEqual(full.choose(4, 128), 1)
        self.assertEqual(ablated.choose(4, 128), 4)
        self.assertEqual(before, model.to_dict())

    def test_no_fitting_occurs_during_frozen_selection(self):
        model = SurvivalEstimator()
        model.update(4, 1, bucket=2)
        before = model.to_dict()
        policy = CostAwarePolicy(CostTable({0: 1, 1: 1, 2: 1, 4: 1}), model)
        for _ in range(3):
            policy.scores(4, 128, 2)
            policy.choose(4, 128, 2)
        self.assertEqual(before, model.to_dict())

    def test_cost_table_json_roundtrip_and_units(self):
        costs = CostTable({"0": 10, "4": 15}, lookup_ms=2)
        copy = CostTable.from_dict(json.loads(json.dumps(costs.to_dict())))
        self.assertEqual(copy.depths, (0, 4))
        self.assertEqual(copy.cost(4), 17)
        self.assertEqual(copy.cost(0), 12)
        self.assertEqual(copy.to_dict(), costs.to_dict())

    def test_unphysical_cost_measurement_is_not_silently_used(self):
        for target in ({0: 0}, {0: float("nan")}, {0: 1, 2: -1}):
            with self.assertRaises(ValueError):
                CostTable(target)


if __name__ == "__main__":
    unittest.main()
