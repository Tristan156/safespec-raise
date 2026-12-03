"""CPU-only boundary checks for the defined protocol, not empirical results."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certification_economics import (  # noqa: E402
    EconomicBounds,
    ZeroFailureCertificate,
    assess_economics,
    nmin,
)


class RiskProtocolTests(unittest.TestCase):
    def test_known_zero_failure_thresholds(self):
        self.assertEqual(nmin(0.01, 0.05), 299)
        self.assertEqual(nmin(0.01, 0.025 / 80), 804)
        self.assertEqual(nmin(0.5, 0.25), 2)

    def test_boundary_preserves_the_exact_probability_inequality(self):
        for alpha in [2.0 ** -20, math.nextafter(2.0 ** -20, 0.0)]:
            with self.subTest(alpha=alpha):
                count = nmin(0.5, alpha)
                boundary = Fraction.from_float(alpha)
                self.assertLessEqual(Fraction(1, 2) ** count, boundary)
                self.assertGreater(Fraction(1, 2) ** (count - 1), boundary)

    def test_strict_zero_risk_is_not_finitely_certifiable(self):
        self.assertTrue(math.isinf(nmin(0.0, 0.05)))
        cert = ZeroFailureCertificate("qwen:k4", "epoch1", 0.0, 0.05, 1000000)
        self.assertFalse(cert.risk_certified)
        self.assertEqual(cert.log_e_value, 0.0)
        self.assertTrue(math.isinf(cert.additional_audits_needed))
        self.assertEqual(assess_economics(cert, 1000000).state, "abandon")

    def test_threshold_crossing_is_risk_only(self):
        before = ZeroFailureCertificate("llama:k2", "epoch1", 0.5, 0.25, 1)
        self.assertFalse(before.risk_certified)
        after = before.record_outcome(False)
        self.assertTrue(after.risk_certified)
        self.assertAlmostEqual(after.log_e_value, -math.log(0.25))
        decision = assess_economics(after, 100)
        self.assertEqual(decision.state, "eligible_if_gain_certified")
        self.assertIn("separate gain certificate", decision.reason)
        self.assertFalse(decision.economic_bound_available)

    def test_first_mismatch_permanently_revokes_current_epoch(self):
        cert = ZeroFailureCertificate("llama:k2", "epoch1", 0.5, 0.25, 2)
        self.assertTrue(cert.risk_certified)
        failed = cert.record_outcome(True)
        for _ in range(100):
            failed = failed.record_outcome(False)
        self.assertEqual(failed.mismatches, 1)
        self.assertFalse(failed.risk_certified)
        self.assertEqual(failed.log_e_value, -math.inf)
        self.assertEqual(assess_economics(failed, 10000).state, "abandon")
        self.assertEqual(cert.audits, 2)  # Updating did not alter the old state.
        with self.assertRaises(FrozenInstanceError):
            failed.mismatches = 0

    def test_large_log_e_value_does_not_exponentiate(self):
        cert = ZeroFailureCertificate("qwen:k2", "epoch1", 0.5, 0.05, 1000000)
        self.assertTrue(math.isfinite(cert.log_e_value))
        self.assertGreater(cert.log_e_value, 700)

    def test_invalid_protocol_inputs_are_rejected(self):
        for eps, alpha in [(-0.1, 0.05), (1, 0.05), (0.1, 0), (0.1, 1), (math.nan, 0.05)]:
            with self.subTest(epsilon=eps, alpha=alpha), self.assertRaises(ValueError):
                nmin(eps, alpha)
        with self.assertRaises(ValueError):
            ZeroFailureCertificate("x", "e", 0.1, 0.05, 1, 2)
        with self.assertRaises(ValueError):
            ZeroFailureCertificate("x", "e", 0.1, 0.05).record_outcome(0)


class EconomicPruningTests(unittest.TestCase):
    def test_audits_consume_horizon_and_change_the_decision(self):
        # eps=.5, alpha=2**-20 requires 20 all-zero audits. H counts those 20.
        cert = ZeroFailureCertificate("x", "e", 0.5, 2.0 ** -20)
        bounds = EconomicBounds(1.0, 4.0, 1.0, assumptions_confirmed=True)
        result = assess_economics(cert, 100, bounds)
        self.assertEqual(result.additional_audits_needed, 20)
        self.assertEqual(result.optimistic_net_gain_upper, -1.0)
        self.assertEqual(result.state, "abandon")
        self.assertGreater(100 * 1.0 - 20 * 4.0 - 1.0, 0)  # The incorrect H*g version.

    def test_zero_upper_bound_is_pruned(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25)
        bounds = EconomicBounds(1.0, 1.0, 0.0, True)
        result = assess_economics(cert, 4, bounds)
        self.assertEqual(result.optimistic_net_gain_upper, 0.0)
        self.assertEqual(result.state, "abandon")

    def test_positive_upper_is_only_permission_to_keep_considering_audits(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25, 1)
        result = assess_economics(cert, 10, EconomicBounds(2.0, 1.0, 0.5, True))
        self.assertEqual(result.additional_audits_needed, 1)
        self.assertEqual(result.optimistic_net_gain_upper, 16.5)
        self.assertEqual(result.state, "continue_audit")
        self.assertFalse(result.risk_certified)

    def test_horizon_shorter_than_required_audits_never_enables(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25)
        result = assess_economics(cert, 1, EconomicBounds(100.0, 0.0, 0.0, True))
        self.assertEqual(result.state, "abandon")
        self.assertFalse(result.risk_certified)
        self.assertIn("cannot contain", result.reason)

    def test_horizon_equal_to_audits_is_pruned_without_cost_bounds(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25)
        result = assess_economics(cert, 2)
        self.assertEqual(result.additional_audits_needed, 2)
        self.assertEqual(result.state, "abandon")
        self.assertFalse(result.economic_bound_available)
        self.assertIsNone(result.optimistic_net_gain_upper)
        self.assertIn("no deployment opportunity", result.reason)

    def test_missing_or_unconfirmed_bounds_do_not_claim_economic_pruning(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25)
        for bounds in [None, EconomicBounds(0.0, 100.0, 1.0), EconomicBounds(1.0, None, 0.0, True)]:
            with self.subTest(bounds=bounds):
                result = assess_economics(cert, 100, bounds)
                self.assertEqual(result.state, "continue_audit")
                self.assertIsNone(result.optimistic_net_gain_upper)
                self.assertFalse(result.economic_bound_available)
                self.assertIn("no payback guarantee", result.reason)

    def test_existing_risk_certificate_still_needs_gain_and_switch_economics(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25, 2)
        good_upper = assess_economics(cert, 3, EconomicBounds(1.0, 1.0, 1.0, True))
        self.assertEqual(good_upper.state, "eligible_if_gain_certified")
        self.assertEqual(good_upper.additional_audits_needed, 0)
        self.assertEqual(good_upper.optimistic_net_gain_upper, 2.0)
        pruned = assess_economics(cert, 3, EconomicBounds(1.0, 1.0, 3.0, True))
        self.assertEqual(pruned.state, "abandon")
        self.assertTrue(pruned.risk_certified)

    def test_no_remaining_requests_and_invalid_costs(self):
        cert = ZeroFailureCertificate("x", "e", 0.5, 0.25, 2)
        self.assertEqual(assess_economics(cert, 0).state, "abandon")
        with self.assertRaises(ValueError):
            assess_economics(cert, -1)
        with self.assertRaises(ValueError):
            EconomicBounds(-1.0, 0.0, 0.0, True)
        with self.assertRaises(ValueError):
            EconomicBounds(1.0, math.inf, 0.0, True)


if __name__ == "__main__":
    unittest.main()
