import unittest

from experiments.runner.failure_domain import (
    FAILURE_DOMAINS,
    build_failure_summary,
    resolve_primary_failure_domain,
)


class FailureDomainTests(unittest.TestCase):
    def test_no_candidate_is_an_outcome_not_a_failure_domain(self):
        primary, contributing = resolve_primary_failure_domain(
            [("agent", "no_candidate"), ("qualification", None)], FAILURE_DOMAINS)
        self.assertIsNone(primary)
        self.assertEqual(contributing, ())
        summary = build_failure_summary({"agent": {"outcome_status": "no_candidate"}},
                                        precedence=FAILURE_DOMAINS)
        self.assertEqual(summary["outcome_status"], "no_candidate")

    def test_precedence_selects_primary_and_orders_contributors(self):
        precedence = ("infrastructure_failure", "public_verification_failure",
                      "qualification_failure", "archive_failure", "protocol_failure",
                      "precheck_failure", "independent_evaluation_failure", "budget_exhausted")
        primary, contributing = resolve_primary_failure_domain(
            [("agent", "qualification_failure"),
             ("candidate", "public_verification_failure"),
             ("evaluator", "qualification_failure")], precedence)
        self.assertEqual(primary, "public_verification_failure")
        self.assertEqual(contributing, ("qualification_failure",))

    def test_missing_precedence_domain_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "precedence_incomplete"):
            resolve_primary_failure_domain([], FAILURE_DOMAINS[:-1])


if __name__ == "__main__":
    unittest.main()
