"""Controlled settlement contracts; no simulator, native tasks or HF assets."""

import unittest

from scripts.success_audit.settlement_adapter import WEIGHTS, ProgressLedger, ViolationEvent


def partial_ledger():
    ledger = ProgressLedger("R-FOAM-01", "controlled-episode")
    ledger.observe(
        {
            "metered_dose_ml": 1.0,
            "metering_valid": True,
            "process_time_s": 60.0,
            "duration_s": 120.0,
            "first_safety_event_s": None,
        },
        source="controlled-native-facts",
        episode_id=ledger.episode_id,
    )
    return ledger


class LifecycleTests(unittest.TestCase):
    def test_confirmed_violation_is_episode_history_for_every_legacy_task(self):
        for task in WEIGHTS:
            with self.subTest(task=task):
                ledger = ProgressLedger(task, "controlled-guard")
                self.assertEqual(ledger.settle("success")["score"], 100)
                event = ViolationEvent(
                    "direct_state_injection",
                    "controlled-guard-log",
                    "explicit test certificate for forbidden pose write",
                    1.0,
                    True,
                )
                self.assertEqual(ledger.settle("success", violations=[event])["score"], 0)
                self.assertEqual(ledger.settle("success")["score"], 0)

    def test_reason_text_does_not_end_episode_but_trusted_timeout_does(self):
        ledger = partial_ledger()
        self.assertEqual(ledger.settle("running", reason="timeout")["outcome"], "RUNNING")
        result = ledger.settle("running", reason="original-native", runtime_outcome="timeout")
        self.assertEqual((result["outcome"], result["score"]), ("FAIL", 50))
        self.assertEqual(result["native_status"], "running")
        self.assertEqual(result["runtime_outcome"], "timeout")
        self.assertFalse(result["confirmed_violations"])

    def test_timeout_repeat_retains_termination_without_resubmitted_event(self):
        ledger = partial_ledger()
        ledger.settle("running", reason="original-native", runtime_outcome="timeout")
        result = ledger.settle("running", reason="ignored-later-text")
        self.assertEqual((result["outcome"], result["score"]), ("FAIL", 50))
        self.assertEqual(result["native_reason"], "original-native")
        self.assertEqual(result["runtime_outcome"], "timeout")
        with self.assertRaises(ValueError):
            ledger.observe({}, source="post-timeout", episode_id=ledger.episode_id)

    def test_ordinary_terminal_failure_freezes_partial_not_post_failure_progress(self):
        ledger = partial_ledger()
        self.assertEqual(ledger.settle("failure")["score"], 50)
        with self.assertRaises(ValueError):
            ledger.observe(
                {"score_total": 100}, source="after-failure", episode_id=ledger.episode_id
            )
        with self.assertRaises(ValueError):
            ledger.settle("success")
        self.assertEqual(ledger.settle("failure")["score"], 50)

    def test_last_native_success_and_later_expert_timeout_stay_100(self):
        ledger = partial_ledger()
        self.assertEqual(ledger.settle("success")["score"], 100)
        result = ledger.settle("success", runtime_outcome="timeout")
        self.assertEqual((result["outcome"], result["score"]), ("SUCCESS", 100))
        self.assertEqual(result["runtime_outcome"], "timeout")
        self.assertEqual(ledger.settle("success")["runtime_outcome"], "timeout")

    def test_unknown_runtime_outcome_is_not_guessed(self):
        ledger = partial_ledger()
        with self.assertRaises(ValueError):
            ledger.settle("running", runtime_outcome="expert_failed")
        self.assertEqual(ledger.settle("running")["outcome"], "RUNNING")


if __name__ == "__main__":
    unittest.main()
