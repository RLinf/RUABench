import numpy as np
import pytest

from scripts.run.check_fr3_sharpa import depth_summary, displaced_target


def test_probe_failure_is_nonzero_even_when_kit_exits_during_close(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from rbench.env import session
    from rbench.task import registry
    from scripts.run.check_fr3_sharpa import run_probe

    class ExitingSession:
        exit_code = 0

        def launch(self, config):
            raise RuntimeError("probe launch failed")

        def close(self):
            raise SystemExit(self.exit_code)

    monkeypatch.setattr(session, "SimulationSession", ExitingSession)
    monkeypatch.setattr(
        registry, "create_task", lambda *args: SimpleNamespace(sample_episode=lambda seed: None)
    )
    config = SimpleNamespace(task_id="fixture", runtime_task={}, environment={})
    with pytest.raises(SystemExit) as error:
        run_probe(config, SimpleNamespace(seed=0), tmp_path)
    assert error.value.code == 1
    assert json.loads((tmp_path / "failure.json").read_text())["error"] == "probe launch failed"


def test_probe_reverses_before_joint_limit_and_leaves_other_joints_unchanged():
    initial = np.asarray([0.9, 0.2])
    target = displaced_target(initial, [(0, 1), (-1, 1)], 0, 0.2)
    np.testing.assert_allclose(target, [0.7, 0.2])
    np.testing.assert_allclose(initial, [0.9, 0.2])


@pytest.mark.parametrize("delta", [0, -0.1, float("nan"), float("inf"), 2])
def test_probe_does_not_clip_impossible_or_invalid_commands(delta):
    with pytest.raises(ValueError):
        displaced_target([0.5], [(0, 1)], 0, delta)


def test_depth_summary_keeps_metric_values_and_counts_no_hit_pixels():
    depth = np.asarray([[0.5, 1.5], [np.inf, 0]], dtype=np.float32)
    result = depth_summary(depth, (2, 2, 3))
    assert result["shape"] == [2, 2]
    assert result["units"] == "m"
    assert result["finite_positive_fraction"] == 0.5
    assert result["min_valid_m"] == 0.5
    assert result["max_valid_m"] == 1.5
    assert np.isinf(depth[1, 0])  # Evidence keeps raw missing-hit values.


@pytest.mark.parametrize(
    "depth",
    [
        np.ones((2, 2, 1), dtype=float),
        np.ones((1, 2), dtype=float),
        np.ones((2, 2), dtype=np.uint8),
        np.asarray([[1, -0.5], [1, 1]], dtype=float),
        np.full((2, 2), np.nan),
    ],
)
def test_probe_rejects_invalid_depth(depth):
    with pytest.raises(ValueError):
        depth_summary(depth, (2, 2, 3))
