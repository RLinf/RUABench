"""Exercise the actual native-shaped reader with controlled state stubs, no HF."""

import unittest
from types import SimpleNamespace

from scripts.success_audit.native_progress import collect_native_facts
from scripts.success_audit.settlement_adapter import ProgressLedger


def read(fixture):
    task = SimpleNamespace(
        task_id="R-IRON-OXYGEN-01",
        model=SimpleNamespace(
            flame_energy_j=0.0,
            config={"required_jar_conversion_fraction": 0.15, "required_sustained_reaction_s": 5.0},
        ),
        state_fields=lambda: {
            "process": {
                "in_jar": False,
                "jar_conversion_fraction": 0.0,
                "max_sustained_reaction_s": 0.0,
            }
        },
    )
    return collect_native_facts(task, {"entities": {"fixture": fixture}})


class IronReaderTests(unittest.TestCase):
    def test_reader_omits_removed_per_second_reward_inputs(self):
        facts = read({"grasped": False})
        self.assertNotIn("max_sustained_reaction_s", facts)
        self.assertNotIn("required_sustained_reaction_s", facts)

    def test_geometry_heuristic_is_not_confirmed_actual_grasp(self):
        facts = read(
            {
                "grasped": True,
                "grasped_source": "geometry_heuristic",
                "contact_force_n": {"left_finger_n": 0.2, "right_finger_n": 0.2},
            }
        )
        self.assertFalse(facts["fixture_grasped"])

    def test_missing_measured_force_does_not_invent_grasp_credit(self):
        facts = read(
            {
                "grasped": True,
                "grasped_source": "bilateral_contact",
                "contact_force_n": {"left_finger_n": 0.2},
            }
        )
        self.assertFalse(facts["fixture_grasped"])

    def test_measured_bilateral_engagement_earns_redistributed_grasp_weight(self):
        facts = read(
            {
                "grasped": True,
                "grasped_source": "bilateral_contact",
                "contact_force_n": {"left_finger_n": 0.100001, "right_finger_n": 0.2},
            }
        )
        self.assertTrue(facts["fixture_grasped"])
        ledger = ProgressLedger("R-IRON-OXYGEN-01", "controlled")
        ledger.observe(facts, source="controlled-native-contact-schema", episode_id="controlled")
        self.assertEqual(ledger.settle("running")["components"]["r1"], 15)

    def test_threshold_or_nonfinite_force_does_not_certify_grasp_or_hacking(self):
        for force in [0.1, float("nan"), float("inf")]:
            for side in ["left_finger_n", "right_finger_n"]:
                with self.subTest(force=force, side=side):
                    forces = {"left_finger_n": 0.2, "right_finger_n": 0.2}
                    forces[side] = force
                    facts = read(
                        {
                            "grasped": True,
                            "grasped_source": "bilateral_contact",
                            "contact_force_n": forces,
                        }
                    )
                    self.assertFalse(facts["fixture_grasped"])
                    ledger = ProgressLedger("R-IRON-OXYGEN-01", "controlled")
                    ledger.observe(
                        facts, source="controlled-negative-contact", episode_id="controlled"
                    )
                    self.assertFalse(ledger.settle("failure")["confirmed_violations"])
                    # Missing this strategy-specific observation is not a new success gate.
                    self.assertEqual(
                        ProgressLedger("R-IRON-OXYGEN-01", "legal-success").settle("success")[
                            "score"
                        ],
                        100,
                    )


if __name__ == "__main__":
    unittest.main()
