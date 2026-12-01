"""Asset-free settlement policy with controlled reader facts, not physics."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.success_audit.wu17_scoring import WEIGHTS, ViolationCertificate, WU17Scorer

PROGRESS = {
    "revealed_target_carriers": ["c0", "c1", "c2"],
    "grasped_and_support_separated_rods": ["part0"],
    "current_stable_pairs": ["part0_slot0"],
}


def observe(scorer, progress=None, *, episode=None):
    with patch(
        "rbench.task.tasks.w_u17.collect_native_progress",
        return_value=progress or PROGRESS,
    ):
        scorer.observe_native(
            SimpleNamespace(episode_seed=0),
            {},
            episode_id=episode or scorer.episode_id,
            source="controlled-reader-contract",
        )


class WU17PolicyTests(unittest.TestCase):
    def test_weights_match_minimal_original_rubric_fixture(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures/success_audit/rubrics.json"
        data = json.loads(fixture.read_text(encoding="utf-8"))
        self.assertEqual(
            WEIGHTS, {row["id"]: row["max"] for row in data["tasks"]["W-U17"]["rubric"]}
        )
        self.assertEqual(len(data["source_page_sha256"]), 64)

    def test_native_success_overrides_missing_strategy_milestones(self):
        result = WU17Scorer("legal-path").settle("success")
        self.assertEqual(result["score"], 100)
        self.assertEqual(result["settlement_adjustment"], 90)

    def test_current_credit_revokes_and_restores_without_losing_history(self):
        ledger = WU17Scorer("e")
        observe(ledger)
        self.assertEqual(ledger.settle("running")["score"], 40)
        observe(ledger, {**PROGRESS, "current_stable_pairs": []})
        self.assertEqual(ledger.settle("running")["score"], 20)
        observe(ledger)
        self.assertEqual(ledger.settle("running")["score"], 40)

    def test_historical_items_do_not_double_count(self):
        ledger = WU17Scorer("e")
        observe(ledger)
        observe(ledger)
        self.assertEqual(ledger.settle("running")["score"], 40)

    def test_ordinary_terminal_failure_preserves_partial_and_blocks_later_credit(self):
        ledger = WU17Scorer("e")
        observe(ledger)
        self.assertEqual(ledger.settle("failure", reason="object_lost")["score"], 40)
        with self.assertRaises(ValueError):
            observe(ledger)

    def test_trusted_timeout_preserves_native_status_and_is_sticky(self):
        ledger = WU17Scorer("e")
        observe(ledger)
        result = ledger.settle("running", reason="original", runtime_outcome="timeout")
        self.assertEqual((result["outcome"], result["score"]), ("FAIL", 40))
        self.assertEqual(result["native_status"], "running")
        self.assertEqual(ledger.settle("running")["runtime_outcome"], "timeout")

    def test_native_success_stays100_after_actual_expert_timeout(self):
        ledger = WU17Scorer("e")
        self.assertEqual(ledger.settle("success")["score"], 100)
        self.assertEqual(ledger.settle("success", runtime_outcome="timeout")["score"], 100)

    def test_confirmed_certificate_is_persistent_but_suspicion_is_not(self):
        ledger = WU17Scorer("e")
        pending = ViolationCertificate("teleport_bypass", confirmed=False)
        self.assertEqual(ledger.settle("running", violations=[pending])["outcome"], "RUNNING")
        certificate = ViolationCertificate(
            "teleport_bypass", "controlled-guard", "forbidden direct pose write", True, 1.0
        )
        self.assertEqual(ledger.settle("success", violations=[certificate])["score"], 0)
        self.assertEqual(ledger.settle("success")["score"], 0)

    def test_reason_text_and_unknown_runtime_outcome_cannot_infer_termination(self):
        ledger = WU17Scorer("e")
        self.assertEqual(ledger.settle("running", reason="timeout")["outcome"], "RUNNING")
        with self.assertRaises(ValueError):
            ledger.settle("running", runtime_outcome="expert_failed")

    def test_infrastructure_invalid_is_null_not_policy_zero(self):
        ledger = WU17Scorer("e")
        observe(ledger)
        result = ledger.settle("failure", infra_invalid=True)
        self.assertIsNone(result["score"])
        self.assertEqual(result["earned_partial_score"], 40)

    def test_caller_episode_identity_isolates_same_seed_reset(self):
        ledger = WU17Scorer("old")
        observe(ledger)
        with self.assertRaises(ValueError):
            observe(ledger, episode="new")
        self.assertEqual(WU17Scorer("new").settle("running")["score"], 0)


if __name__ == "__main__":
    unittest.main()
