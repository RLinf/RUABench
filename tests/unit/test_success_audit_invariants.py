"""Certificate isolation and confirmed-failure lifecycle for both audit adapters."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.success_audit.settlement_adapter import ProgressLedger, ViolationEvent
from scripts.success_audit.wu17_scoring import ViolationCertificate, WU17Scorer


def examples(confirmed):
    yield (
        "legacy",
        ProgressLedger("R-FOAM-01", "e"),
        ViolationEvent(
            "teleport_bypass",
            source="controlled-guard",
            detail="explicit controlled proof",
            confirmed=confirmed,
        ),
    )
    yield (
        "wu17",
        WU17Scorer("e"),
        ViolationCertificate(
            "teleport_bypass",
            source="controlled-guard",
            evidence="explicit controlled proof",
            confirmed=confirmed,
        ),
    )


def observe(ledger):
    if isinstance(ledger, ProgressLedger):
        ledger.observe(
            {
                "metered_dose_ml": 1.0,
                "metering_valid": True,
                "process_time_s": 60.0,
                "duration_s": 120.0,
                "first_safety_event_s": None,
            },
            source="controlled-progress",
            episode_id="e",
        )
    else:
        facts = {
            "revealed_target_carriers": ["c0"],
            "grasped_and_support_separated_rods": ["part0"],
            "current_stable_pairs": ["part0_slot0"],
        }
        with patch("rbench.task.tasks.w_u17.collect_native_progress", return_value=facts):
            ledger.observe_native(
                SimpleNamespace(episode_seed=0), {}, episode_id="e", source="controlled-progress"
            )


class InvariantTests(unittest.TestCase):
    def test_mutating_exported_certificate_records_cannot_remove_zero_or_change_evidence(self):
        for name, ledger, event in examples(True):
            with self.subTest(adapter=name):
                report = ledger.settle("running", violations=[event])
                report["confirmed_violations"][0]["source"] = "consumer-edited-copy"
                self.assertEqual(
                    ledger.settle("running")["confirmed_violations"][0]["source"],
                    "controlled-guard",
                )
                report["confirmed_violations"].clear()
                self.assertEqual(ledger.settle("success")["score"], 0)

    def test_confirmed_running_failure_blocks_progress_but_pending_does_not(self):
        for confirmed in [False, True]:
            for name, ledger, event in examples(confirmed):
                with self.subTest(adapter=name, confirmed=confirmed):
                    ledger.settle("running", violations=[event])
                    if confirmed:
                        with self.assertRaises(ValueError):
                            observe(ledger)
                        self.assertEqual(ledger.settle("success")["score"], 0)
                    else:
                        observe(ledger)
                        self.assertGreater(ledger.settle("running")["score"], 0)


if __name__ == "__main__":
    unittest.main()
