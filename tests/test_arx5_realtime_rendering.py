"""Run with RUABENCH_TEST_ISAAC=1 in the Isaac environment with the assets installed."""

import os

import pytest


@pytest.mark.skipif(os.getenv("RUABENCH_TEST_ISAAC") != "1", reason="requires Isaac Sim and RTX")
def test_realtime_external_depth_tracks_left_arm(tmp_path):
    import numpy as np

    from ruabench.runner import RUABenchEnvironment
    from ruabench.runner.cli import parse_episode_args

    config, _ = parse_episode_args(
        [
            "--task",
            "B-CUP-SEARCH-01",
            "--seed",
            "2001",
            "--difficulty",
            "realtime",
            "--depth",
            "--output",
            str(tmp_path / "episode"),
        ]
    )

    def arm_depth(obs):
        # The left arm occupies the right side of this 640x480 view, above the moving cups.
        return obs["images"]["external"]["depth"][0, 145:275, 280:480, 0].copy()

    with RUABenchEnvironment(config, action_mode="joint_abs") as env:
        obs, _ = env.reset()
        before = arm_depth(obs)
        q = obs["proprio"]["left"]["joint_position"].copy()
        # Rotate toward the center, then hold so the camera can catch up.
        for step in range(1, 41):
            q[0, 0] = -0.8 * min(step / 20, 1)
            obs, _, terminated, truncated, info = env.step({"arms": {"left": {"values": q}}})
            assert not (terminated.any() or truncated.any()), info["reason"]

        assert obs["proprio"]["left"]["joint_position"][0, 0] == pytest.approx(-0.8, abs=0.02)
        after = arm_depth(obs)
        valid = (before > 0) & (after > 0)
        changed = valid & (np.abs(after - before) > 0.02)
        assert changed.sum() > 1000, "left arm moved but external depth did not follow"
