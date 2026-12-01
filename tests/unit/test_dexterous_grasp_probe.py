"""Acceptance checks use sustained measured lift, contact and supported release."""

from copy import deepcopy

import pytest

from scripts.run.check_dexterous_grasp import evaluate_samples, hand_closure_record


def sample(t, *, phase="hold", height=0.86, grasped=True, support=0, force=0.3, released=False):
    return {
        "time_s": t,
        "phase": phase,
        "object": {
            "position": [0, 0, height],
            "velocity": [0, 0, 0],
            "grasped": grasped,
            "support_contact_n": {"receiver": support},
            "contact_force_n": {"hand_max_n": force},
        },
        "robot": {"release_ready": released},
    }


def test_requires_sustained_lift_and_real_supported_release():
    rows = [
        sample(0),
        sample(0.5),
        sample(1.0),
        sample(
            1.5, phase="released", height=0.8, grasped=False, support=0.3, force=0, released=True
        ),
    ]
    assert all(evaluate_samples(rows, 0.8).values())
    interrupted = deepcopy(rows)
    interrupted[1]["object"]["support_contact_n"]["receiver"] = 0.2
    assert not evaluate_samples(interrupted, 0.8)["lifted_at_least_5cm_and_held_1s"]
    rows[-1]["object"]["support_contact_n"]["receiver"] = 0
    assert not evaluate_samples(rows, 0.8)["supported_after_release"]


def test_contact_without_lift_does_not_pass():
    rows = [sample(t, height=0.82) for t in [0, 1, 2]]
    assert not evaluate_samples(rows, 0.8)["lifted_at_least_5cm_and_held_1s"]


def test_report_distinguishes_preset_from_applied_targets_with_nonzero_open_pose():
    report = hand_closure_record(["finger_a", "finger_b"], [0.2, -0.1], [1.0, 0.5], 0.8)
    assert report["close_scale"] == 0.8
    assert report["closed_hand_targets_rad"] == {"finger_a": 1.0, "finger_b": 0.5}
    assert report["effective_closed_hand_targets_rad"] == pytest.approx(
        {"finger_a": 0.84, "finger_b": 0.38}
    )
