import hashlib
import json

import numpy as np
import pytest

from scripts.run.check_dexterous_control import asset_identity, tracking_summary


def test_metrics_distinguish_command_tracking_from_uncommanded_motion():
    start = [0.0, 0.2, 0.3]
    target = [0.12, 0.2, 0.3]
    samples = [[0.06, 0.22, 0.3], [0.12, 0.21, 0.305]]
    result = tracking_summary(start, target, samples, 0)
    assert result["selected_motion_rad"] == pytest.approx(0.12)
    assert result["selected_final_error_rad"] == 0
    assert result["max_final_error_rad"] == pytest.approx(0.01)
    assert result["max_other_joint_motion_rad"] == pytest.approx(0.02)
    np.testing.assert_allclose(result["other_joint_motion_rad"], [0.02, 0.005])


def test_transient_response_does_not_hide_final_tracking_failure():
    result = tracking_summary([0, 0], [0.12, 0], [[0.12, 0], [0.01, 0]], 0)
    assert result["selected_motion_rad"] == pytest.approx(0.12)
    assert result["selected_final_error_rad"] == pytest.approx(0.11)


@pytest.mark.parametrize("samples", [[], [[0]], [0, 1]])
def test_incomplete_measurements_rejected(samples):
    with pytest.raises(ValueError, match="complete measured"):
        tracking_summary([0, 0], [0.12, 0], samples, 0)


def test_identity_preserves_actual_asset_revision(tmp_path):
    usd = tmp_path / "assembly.usd"
    usd.write_bytes(b"fixture-asset")
    provenance = {"revision": "actual-source", "files": {"arm.usd": {"sha256": "abc"}}}
    (tmp_path / "UPSTREAM.json").write_text(json.dumps(provenance))
    result = asset_identity(usd)
    assert result["usd_sha256"] == hashlib.sha256(b"fixture-asset").hexdigest()
    assert result["upstream"] == provenance
