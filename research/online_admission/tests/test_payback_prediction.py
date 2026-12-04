"""Synthetic CPU accounting checks, not decoding measurements or forecasts."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from payback_prediction import conditional_lower_bound, predict_payback


def point(**kwargs):
    values = dict(remaining_requests=1000, additional_audits=20,
                  baseline_seconds=1.0, candidate_seconds=0.96,
                  audit_extra_seconds=0.96)
    values.update(kwargs)
    return predict_payback(**values)


class PointPredictionTests(unittest.TestCase):
    def test_matches_explicit_audit_and_deployment_ledger(self):
        result = point(switch_seconds=0.3, fixed_seconds=0.7)
        explicit = 20 * (1 + .96) + 980 * .96 + .3 + .7
        self.assertEqual(result.status, "conditional_prediction")
        self.assertAlmostEqual(result.policy_remaining_seconds, explicit)
        self.assertEqual(result.net_saving_remaining_seconds, 19)
        self.assertEqual(result.remaining_time_reduction_fraction, .019)
        self.assertAlmostEqual(result.remaining_speedup, 1000 / explicit)
        self.assertEqual(result.deployment_requests, 980)
        self.assertEqual(result.evidence_kind, "conditional_point_prediction")

    def test_horizon_includes_audits_and_can_yield_negative_gain(self):
        result = point(remaining_requests=100)
        self.assertEqual(result.deployment_requests, 80)
        self.assertEqual(result.net_saving_remaining_seconds, -16)
        self.assertEqual(result.policy_remaining_seconds, 116)
        self.assertEqual(result.remaining_time_reduction_fraction, -.16)
        self.assertLess(result.remaining_speedup, 1)

    def test_equal_short_and_empty_horizons_do_not_predict_deployment(self):
        for h, r in [(20, 20), (19, 20), (0, 0)]:
            with self.subTest(h=h, r=r):
                result = point(remaining_requests=h, additional_audits=r)
                self.assertEqual(result.status, "insufficient_horizon")
                self.assertEqual(result.deployment_requests, 0)
                self.assertIsNone(result.net_saving_remaining_seconds)
                self.assertIsNone(result.policy_remaining_seconds)
                self.assertIsNone(result.remaining_speedup)

    def test_no_remaining_audits_retains_switch_and_fixed_costs(self):
        result = point(remaining_requests=10, additional_audits=0,
                       candidate_seconds=.5, switch_seconds=2, fixed_seconds=1)
        self.assertEqual(result.policy_remaining_seconds, 8)
        self.assertEqual(result.net_saving_remaining_seconds, 2)
        self.assertEqual(result.minimum_strict_break_even_requests_remaining, 7)

    def test_sunk_audit_costs_are_separate_from_future_costs_and_ratios(self):
        future_only = point()
        with_past = point(past_extra_seconds=20)
        self.assertEqual(with_past.net_saving_remaining_seconds, 20)
        self.assertEqual(with_past.net_saving_including_past_seconds, 0)
        self.assertEqual(with_past.past_extra_seconds, 20)
        self.assertEqual(with_past.minimum_strict_break_even_requests_remaining, 501)
        self.assertEqual(with_past.minimum_strict_break_even_requests_including_past, 1001)
        self.assertEqual(with_past.policy_remaining_seconds, future_only.policy_remaining_seconds)
        self.assertEqual(with_past.remaining_speedup, future_only.remaining_speedup)
        self.assertEqual(with_past.remaining_time_reduction_fraction, .02)
        self.assertEqual(point(remaining_requests=1001, past_extra_seconds=20).net_saving_including_past_seconds, .04)

    def test_zero_and_negative_candidate_gain_have_no_finite_payback(self):
        for candidate in [1.0, 1.2]:
            result = point(candidate_seconds=candidate)
            self.assertIsNone(result.minimum_strict_break_even_requests_remaining)
            self.assertLess(result.net_saving_remaining_seconds, 0)
        result = point(additional_audits=0, candidate_seconds=1, audit_extra_seconds=0)
        self.assertEqual(result.net_saving_remaining_seconds, 0)
        self.assertEqual(result.remaining_speedup, 1)

    def test_strict_threshold_excludes_zero_savings_at_decimal_boundary(self):
        result = point(remaining_requests=7475, additional_audits=299)
        self.assertEqual(result.per_request_gain_seconds, .04)
        self.assertEqual(result.net_saving_remaining_seconds, 0)
        self.assertEqual(result.minimum_strict_break_even_requests_remaining, 7476)
        self.assertEqual(point(remaining_requests=7476, additional_audits=299).net_saving_remaining_seconds, .04)

    def test_strict_fractional_threshold_and_zero_overhead(self):
        result = point(remaining_requests=4, additional_audits=1,
                       candidate_seconds=.9, audit_extra_seconds=.3)
        self.assertEqual(result.net_saving_remaining_seconds, 0)
        self.assertEqual(result.minimum_strict_break_even_requests_remaining, 5)
        self.assertEqual(point(additional_audits=0, audit_extra_seconds=0).minimum_strict_break_even_requests_remaining, 1)

    def test_time_unit_scaling_preserves_ratios_and_payback_count(self):
        original = point(switch_seconds=2, fixed_seconds=1)
        scaled = point(baseline_seconds=1000, candidate_seconds=960,
                       audit_extra_seconds=960, switch_seconds=2000, fixed_seconds=1000)
        self.assertEqual(scaled.net_saving_remaining_seconds, 1000 * original.net_saving_remaining_seconds)
        self.assertEqual(scaled.remaining_speedup, original.remaining_speedup)
        self.assertEqual(scaled.remaining_time_reduction_fraction, original.remaining_time_reduction_fraction)
        self.assertEqual(scaled.minimum_strict_break_even_requests_remaining, original.minimum_strict_break_even_requests_remaining)

    def test_invalid_counts_and_time_inputs_are_rejected(self):
        for field, value in [
            ("remaining_requests", True), ("remaining_requests", -1),
            ("remaining_requests", 20.0), ("additional_audits", -1),
            ("baseline_seconds", 0), ("candidate_seconds", 0),
            ("candidate_seconds", math.nan), ("audit_extra_seconds", -1),
            ("switch_seconds", math.inf), ("fixed_seconds", -1),
            ("past_extra_seconds", -1),
            ("audit_extra_seconds", True), ("baseline_seconds", "1.0"),
        ]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    point(**{field: value})

    def test_overflow_is_reported_and_does_not_create_infinite_speedups(self):
        with self.assertRaises(ValueError):
            point(remaining_requests=10 ** 400)


class BoundPropagationTests(unittest.TestCase):
    def lower(self, **kwargs):
        values = dict(remaining_requests=1000, additional_audits=20,
                      gain_lower_seconds=.03, audit_extra_upper_seconds=1.0,
                      switch_upper_seconds=.2, fixed_upper_seconds=.5)
        values.update(kwargs)
        return conditional_lower_bound(**values)

    def test_unconfirmed_external_bounds_do_not_create_a_guarantee(self):
        result = self.lower()
        self.assertEqual(result.status, "external_bounds_required")
        self.assertIsNone(result.net_saving_remaining_lower_seconds)
        self.assertIsNone(result.remaining_positive_on_stated_conditions)

    def test_confirmed_bounds_use_cost_upper_and_gain_lower(self):
        result = self.lower(bounds_confirmed=True)
        self.assertEqual(result.net_saving_remaining_lower_seconds, 8.7)
        self.assertTrue(result.remaining_positive_on_stated_conditions)
        self.assertEqual(result.evidence_kind, "conditional_bound_from_external_inputs")
        self.assertLess(result.net_saving_remaining_lower_seconds,
                        point(switch_seconds=.2, fixed_seconds=.5).net_saving_remaining_seconds)

    def test_negative_gain_and_no_deployment_opportunity_are_preserved(self):
        result = self.lower(bounds_confirmed=True, gain_lower_seconds=-.01)
        self.assertLess(result.net_saving_remaining_lower_seconds, 0)
        self.assertFalse(result.remaining_positive_on_stated_conditions)
        for h in [19, 20]:
            result = self.lower(bounds_confirmed=True, remaining_requests=h)
            self.assertEqual(result.status, "insufficient_horizon")
            self.assertIsNone(result.net_saving_remaining_lower_seconds)

    def test_past_cost_upper_bound_reduces_only_the_including_past_bound(self):
        result = self.lower(bounds_confirmed=True, past_extra_upper_seconds=10)
        self.assertEqual(result.net_saving_remaining_lower_seconds, 8.7)
        self.assertEqual(result.net_saving_including_past_lower_seconds, -1.3)
        self.assertTrue(result.remaining_positive_on_stated_conditions)
        self.assertFalse(result.including_past_positive_on_stated_conditions)

    def test_invalid_external_bound_parameters_are_rejected(self):
        for changes in [dict(bounds_confirmed=1), dict(audit_extra_upper_seconds=-1),
                        dict(switch_upper_seconds=math.nan), dict(gain_lower_seconds=-math.inf),
                        dict(past_extra_upper_seconds=-1)]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.lower(**changes)


class CommandLineTests(unittest.TestCase):
    SCRIPT = Path(__file__).resolve().parents[1] / "payback_prediction.py"

    def run_cli(self, args, stdin=None):
        return subprocess.run([sys.executable, "-B", str(self.SCRIPT), *args],
                              input=stdin, capture_output=True, text=True, encoding="utf8", timeout=15)

    def test_help_needs_no_estimates_and_missing_inputs_do_not_predict(self):
        help_result = self.run_cli(["--help"])
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("no default estimates", " ".join(help_result.stdout.split()))
        no_input = self.run_cli([])
        self.assertEqual(no_input.returncode, 2)
        self.assertEqual(no_input.stdout, "")

    def test_stdin_point_prediction_is_labeled_and_no_file_is_written(self):
        values = dict(remaining_requests=100, additional_audits=20,
                      baseline_seconds=1, candidate_seconds=.96, audit_extra_seconds=.96)
        result = self.run_cli(["--input", "-"], json.dumps(values))
        self.assertEqual(result.returncode, 0, result.stderr)
        decoded = json.loads(result.stdout)
        self.assertEqual(decoded, asdict(predict_payback(**values)))
        self.assertEqual(decoded["evidence_kind"], "conditional_point_prediction")
        self.assertLess(decoded["net_saving_remaining_seconds"], 0)

    def test_bad_json_or_unknown_fields_are_errors_not_results(self):
        for text in ["[]", "not json", '{"made_up": 1}']:
            with self.subTest(text=text):
                result = self.run_cli(["--input", "-"], text)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("ERROR:", result.stderr)

    def test_cli_bound_mode_requires_explicit_confirmation(self):
        values = dict(remaining_requests=1000, additional_audits=20,
                      gain_lower_seconds=.03, audit_extra_upper_seconds=1)
        result = self.run_cli(["--input", "-", "--mode", "lower-bound"], json.dumps(values))
        self.assertEqual(result.returncode, 0, result.stderr)
        decoded = json.loads(result.stdout)
        self.assertEqual(decoded["status"], "external_bounds_required")
        self.assertIsNone(decoded["net_saving_remaining_lower_seconds"])


if __name__ == "__main__":
    unittest.main()
