"""Meaningful settlement-policy cases; controlled evaluator facts, not physics."""

import json
import unittest
from pathlib import Path

from scripts.success_audit.settlement_adapter import WEIGHTS, ProgressLedger, ViolationEvent

FOAM = {
    "metered_dose_ml": 1.0,
    "metering_valid": True,
    "process_time_s": 60.0,
    "duration_s": 120.0,
    "first_safety_event_s": None,
}


class SettlementTests(unittest.TestCase):
    def ledger(self, task="R-FOAM-01", facts=None, episode="seed0"):
        ledger = ProgressLedger(task, episode)
        if facts is not None:
            ledger.observe(facts, source="controlled-native-unit-fixture", episode_id=episode)
        return ledger

    def test_weights_match_page_with_explicit_iron_gauze_revision(self):
        for task, weights in WEIGHTS.items():
            with self.subTest(task=task):
                path = Path(__file__).resolve().parents[1] / "fixtures/success_audit/rubrics.json"
                page = json.loads(path.read_text(encoding="utf-8"))["tasks"][task]
                expected = {row["id"]: row["max"] for row in page["rubric"]}
                if task == "R-IRON-OXYGEN-01":
                    # Preserve the archived page fixture; the user revised this task.
                    expected.pop("r5")
                    expected.update(r1=15, r2=20, gauze=15, r3=20, r4=20)
                self.assertEqual(weights, expected)
                self.assertEqual(sum(weights.values()), 100)

    def test_success_is_100_for_all_tasks_without_new_milestone_requirements(self):
        for task in WEIGHTS:
            with self.subTest(task=task):
                value = self.ledger(task).settle("success", reason="original_native_success")
                self.assertEqual((value["outcome"], value["score"]), ("SUCCESS", 100))
                # No fake claim that all unobserved process milestones occurred.
                self.assertEqual(value["earned_partial_score"], 0)
                self.assertEqual(value["settlement_adjustment"], 90)

    def test_normal_foam_safety_failure_retains_half_run_progress(self):
        ledger = self.ledger(facts={**FOAM, "first_safety_event_s": 60.0})
        for reason in [
            "foam_overflow",
            "oxygen_below_requirement",
            "probe_unavailable",
            "ordinary_timeout",
        ]:
            with self.subTest(reason=reason):
                result = ledger.settle("failure", reason=reason)
                self.assertEqual((result["outcome"], result["score"]), ("FAIL", 50))
                self.assertEqual(result["confirmed_violations"], [])

    def test_first_failure_time_caps_foam_progress_after_bad_late_observation(self):
        ledger = self.ledger(facts={**FOAM, "process_time_s": 120.0, "first_safety_event_s": 30.0})
        self.assertEqual(ledger.settle("failure")["score"], 30)  # 10+80*30/120

    def test_zero_dose_gets_no_foam_progress_but_native_success_still_overrides(self):
        ledger = self.ledger(facts={**FOAM, "metered_dose_ml": 0.0})
        self.assertEqual(ledger.settle("failure")["score"], 0)
        fresh = self.ledger(facts={**FOAM, "metered_dose_ml": 0.0}, episode="successful-legal-path")
        self.assertEqual(fresh.settle("success")["score"], 100)

    def test_confirmed_bypass_overrides_even_native_success(self):
        ledger = self.ledger(facts=FOAM)
        event = ViolationEvent(
            "teleport_bypass",
            "runtime.guard/step23",
            "target pose overwritten through an unauthorized state API",
            23.0,
            True,
        )
        for status in ["running", "failure", "success"]:
            with self.subTest(status=status):
                ledger = self.ledger(facts=FOAM, episode="guard-" + status)
                result = ledger.settle(status, violations=[event])
                self.assertEqual((result["outcome"], result["score"]), ("FAIL", 0))
                self.assertEqual(result["earned_partial_score"], 50)
                self.assertEqual(result["settlement_adjustment"], -50)

    def test_suspicion_or_failure_reason_is_not_a_zero_score_detector(self):
        ledger = self.ledger(facts=FOAM)
        pending = ViolationEvent(
            "teleport_bypass", detail="unverified visual suspicion", confirmed=False
        )
        result = ledger.settle("failure", reason="teleport_bypass", violations=[pending])
        self.assertEqual(result["score"], 50)
        self.assertEqual(len(result["pending_unconfirmed_violations"]), 1)
        self.assertEqual(result["confirmed_violations"], [])

    def test_confirmed_certificate_needs_whitelist_and_specific_evidence(self):
        ledger = self.ledger(facts=FOAM)
        for event in [
            ViolationEvent("foam_overflow", confirmed=True),
            ViolationEvent("teleport_bypass", confirmed=True),
            ViolationEvent("teleport_bypass", "x", "detail", confirmed="yes"),
        ]:
            with self.subTest(event=event):
                with self.assertRaises(ValueError):
                    ledger.settle("failure", violations=[event])

    def test_infrastructure_invalid_is_unranked_not_agent_zero(self):
        result = self.ledger(facts=FOAM).settle(
            "failure", reason="uncommanded_plunger_motion", infra_invalid=True
        )
        self.assertEqual(result["outcome"], "INFRA_INVALID")
        self.assertIsNone(result["score"])
        self.assertEqual(result["earned_partial_score"], 50)

    def test_confirmed_malicious_bypass_not_hidden_by_its_infrastructure_error(self):
        event = ViolationEvent(
            "physics_disabled_bypass",
            "runtime.guard",
            "confirmed policy-side disabling of collision",
            1.0,
            True,
        )
        result = self.ledger(facts=FOAM).settle("failure", infra_invalid=True, violations=[event])
        self.assertEqual((result["outcome"], result["score"]), ("FAIL", 0))

    def test_current_quality_and_delivery_revoke_but_exposure_history_survives(self):
        ledger = self.ledger("R-PICKLE-01")
        ledger.observe(
            {
                "ever_immersed": True,
                "material_ready": True,
                "clear_of_acid": True,
                "native_delivered": False,
            },
            source="native-good-stage",
            episode_id="seed0",
        )
        ledger.observe(
            {
                "ever_immersed": True,
                "material_ready": False,
                "clear_of_acid": False,
                "native_delivered": False,
            },
            source="native-later-quality-failure",
            episode_id="seed0",
        )
        result = ledger.settle("failure", reason="visible_perforation")
        self.assertEqual(result["score"], 15)  # only historical valid immersion remains
        self.assertEqual(result["outcome"], "FAIL")

    def test_current_delivery_release_or_in_jar_credit_is_reversible(self):
        examples = [
            (
                "W-U14",
                {
                    "initial_stable_count": 2,
                    "initial_order_complete": True,
                    "obsolete_item_returned": True,
                    "revised_stable_count": 2,
                },
                {
                    "initial_stable_count": 0,
                    "initial_order_complete": True,
                    "obsolete_item_returned": False,
                    "revised_stable_count": 0,
                },
                90,
                35,
            ),
            (
                "R-PICKLE-01",
                {
                    "ever_immersed": True,
                    "material_ready": True,
                    "clear_of_acid": True,
                    "native_delivered": True,
                },
                {
                    "ever_immersed": True,
                    "material_ready": True,
                    "clear_of_acid": True,
                    "native_delivered": False,
                },
                90,
                65,
            ),
            (
                "R-ELECTRORECOVERY-01",
                {
                    "circuit_opened_once": True,
                    "native_amount_ok": True,
                    "native_quality_ok": True,
                    "native_released_open": True,
                },
                {
                    "circuit_opened_once": True,
                    "native_amount_ok": True,
                    "native_quality_ok": True,
                    "native_released_open": False,
                },
                90,
                70,
            ),
            (
                "R-IRON-OXYGEN-01",
                {
                    "fixture_grasped": True,
                    "native_heating_observed": True,
                    "gauze_rest_completed": True,
                    "native_in_jar": True,
                    "jar_conversion_fraction": 0.15,
                    "required_jar_conversion_fraction": 0.15,
                    "max_sustained_reaction_s": 5.0,
                    "required_sustained_reaction_s": 5.0,
                },
                {
                    "fixture_grasped": False,
                    "native_heating_observed": True,
                    "gauze_rest_completed": True,
                    "native_in_jar": False,
                    "jar_conversion_fraction": 0.15,
                    "required_jar_conversion_fraction": 0.15,
                    "max_sustained_reaction_s": 5.0,
                    "required_sustained_reaction_s": 5.0,
                },
                90,
                70,
            ),
        ]
        for task, good, bad, full, reduced in examples:
            with self.subTest(task=task):
                ledger = self.ledger(task, good)
                self.assertEqual(ledger.settle("running")["score"], full)
                ledger.observe(bad, source="native-current-condition-lost", episode_id="seed0")
                self.assertEqual(ledger.settle("running")["score"], reduced)
                ledger.observe(good, source="native-current-condition-restored", episode_id="seed0")
                self.assertEqual(ledger.settle("running")["score"], full)

    def test_wu14_initial_piece_credit_is_current_until_joint_initial_order_done(self):
        good = {
            "initial_stable_count": 1,
            "initial_order_complete": False,
            "obsolete_item_returned": False,
            "revised_stable_count": 0,
        }
        ledger = self.ledger("W-U14", good)
        self.assertEqual(ledger.settle("running")["score"], 10)
        ledger.observe(
            {**good, "initial_stable_count": 0}, source="first-order-piece-lost", episode_id="seed0"
        )
        self.assertEqual(ledger.settle("failure")["score"], 0)

    def test_electro_purity_may_deteriorate_after_more_deposition(self):
        good = {
            "circuit_opened_once": True,
            "native_amount_ok": True,
            "native_quality_ok": True,
            "native_released_open": False,
        }
        ledger = self.ledger("R-ELECTRORECOVERY-01", good)
        self.assertEqual(ledger.settle("running")["score"], 70)
        ledger.observe(
            {**good, "native_quality_ok": False},
            source="native-ni-fraction-too-high",
            episode_id="seed0",
        )
        self.assertEqual(ledger.settle("failure")["score"], 45)

    def test_legal_path_does_not_require_expert_action_order(self):
        ledger = self.ledger(
            "R-IRON-OXYGEN-01",
            {
                "fixture_grasped": False,
                "native_heating_observed": True,
                "gauze_rest_completed": True,
                "native_in_jar": True,
                "jar_conversion_fraction": 0.15,
                "required_jar_conversion_fraction": 0.15,
                "max_sustained_reaction_s": 5.0,
                "required_sustained_reaction_s": 5.0,
            },
        )
        self.assertEqual(ledger.settle("running")["score"], 75)
        self.assertEqual(ledger.settle("success")["score"], 100)

    def test_iron_reaction_seconds_do_not_earn_separate_partial_points(self):
        facts = {
            "fixture_grasped": True,
            "native_heating_observed": True,
            "gauze_rest_completed": True,
            "native_in_jar": True,
            "jar_conversion_fraction": 0.15,
            "required_jar_conversion_fraction": 0.15,
        }
        ledger = self.ledger("R-IRON-OXYGEN-01", facts)
        expected = {"r1": 15, "r2": 20, "gauze": 15, "r3": 20, "r4": 20, "native": 0}
        for seconds in range(6):
            with self.subTest(seconds=seconds):
                # Legacy timeline fields may remain in archived facts; they no longer score.
                ledger.observe(
                    {
                        **facts,
                        "max_sustained_reaction_s": float(seconds),
                        "required_sustained_reaction_s": 5.0,
                    },
                    source="controlled-reaction-duration",
                    episode_id="seed0",
                )
                result = ledger.settle("running")
                self.assertEqual(result["score"], 90)
                self.assertEqual(result["components"], expected)
                self.assertNotIn("r5", result["component_modes"])
                self.assertNotIn("max_sustained_reaction_s", result["missing_progress_inputs"])
        self.assertEqual(ledger.settle("failure")["score"], 90)
        successful = self.ledger("R-IRON-OXYGEN-01", facts)
        self.assertEqual(successful.settle("success")["score"], 100)

    def test_wu14_counts_and_native_order_history_preserve_page_weights(self):
        ledger = self.ledger(
            "W-U14",
            {
                "initial_stable_count": 1,
                "initial_order_complete": False,
                "obsolete_item_returned": False,
                "revised_stable_count": 0,
            },
        )
        self.assertEqual(ledger.settle("failure")["score"], 10)
        ledger = self.ledger(
            "W-U14",
            {
                "initial_stable_count": 2,
                "initial_order_complete": True,
                "obsolete_item_returned": True,
                "revised_stable_count": 1,
            },
            episode="revision-failure",
        )
        self.assertEqual(ledger.settle("failure")["score"], 75)  # 20+15+25+15

    def test_electro_native_quality_facts_gate_amount_and_purity_stage(self):
        ledger = self.ledger(
            "R-ELECTRORECOVERY-01",
            {
                "circuit_opened_once": True,
                "native_amount_ok": True,
                "native_quality_ok": False,
                "native_released_open": True,
            },
        )
        self.assertEqual(ledger.settle("failure")["score"], 65)  # 15+30+20

    def test_electro_purity_stage_does_not_add_an_unstated_control_history_gate(self):
        ledger = self.ledger(
            "R-ELECTRORECOVERY-01",
            {
                "circuit_opened_once": False,
                "native_amount_ok": True,
                "native_quality_ok": True,
                "native_released_open": False,
            },
        )
        self.assertEqual(
            ledger.settle("running")["components"]["r2"], 0
        )  # page r2 explicitly says effective control
        self.assertEqual(
            ledger.settle("running")["components"]["r3"], 25
        )  # page r3 asks amount+purity only
        self.assertEqual(ledger.settle("success")["score"], 100)

    def test_episode_history_cannot_leak_across_reset(self):
        old = self.ledger(facts=FOAM)
        with self.assertRaises(ValueError):
            old.observe(FOAM, source="wrong-episode", episode_id="seed1")
        self.assertEqual(self.ledger(episode="seed1").settle("failure")["score"], 0)

    def test_missing_or_forged_extra_score_input_does_not_award_progress(self):
        ledger = self.ledger(facts={"native": 1.0, "score_total": 100})
        result = ledger.settle("failure")
        self.assertEqual(result["score"], 0)
        self.assertIn("metered_dose_ml", result["missing_progress_inputs"])

    def test_nonfinite_or_wrong_type_progress_rejected(self):
        for facts in [
            {**FOAM, "metered_dose_ml": float("nan")},
            {**FOAM, "duration_s": 0},
            {**FOAM, "metering_valid": 1},
        ]:
            with self.subTest(facts=facts):
                with self.assertRaises(ValueError):
                    self.ledger(facts=facts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
