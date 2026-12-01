"""Independent snuffer aperture checks; geometry only, not gas-flow simulation.

Native constants are final t=3 s poses/forces from
native-20261123/route-distill/run-v4-sweep/results.json, translated relative to
the lamp root. Initial case names do not prescribe the final geometry outcome.
The oracle samples the actual wick cylinder and clips it with each cap-height
plane, then checks polygon edges. It does not use an ellipse support formula.
"""

from copy import deepcopy
from math import cos, radians, sin
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.distillation_shutdown import DistillationShutdownTask, cap_seating
from tests.unit.test_distill_scoring_stress import episode, hold

OPENING = dict(aperture_radius_m=0.007, wick_radius_m=0.004, low_m=0.012, high_m=0.0126, sides=24)


def rotation_y(angle):
    a = radians(angle)
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


def rotation_z(angle):
    a = radians(angle)
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def pose(*, dx=0, dy=0, tilt=0, height=0, support=0.3):
    lamp = dict(position=[0, 0, 1], rotation=np.eye(3).tolist())
    frame = rotation_y(tilt)
    seat_center = np.array([dx, dy, 1.099 + height])
    cap = dict(
        position=(seat_center - frame @ [0, 0, 0.012]).tolist(),
        rotation=frame.tolist(),
        support_contact_n={"lamp": support},
    )
    return cap, lamp


def seating(cap, lamp, **kwargs):
    return cap_seating(
        cap,
        lamp,
        ledge_m=0.012,
        collar_top_m=0.099,
        xy_tolerance_m=0.0023,
        height_tolerance_m=0.003,
        opening=OPENING,
        **kwargs,
    )


def sampled_section_clearance(cap, lamp, z, *, samples=4096):
    """Intersect sampled cylinder generators with one cap-local XY plane."""
    cap_frame = np.asarray(cap["rotation"])
    lamp_frame = np.asarray(lamp.get("rotation", np.eye(3)))
    phi = np.arange(samples) * (2 * np.pi / samples)
    ring = np.column_stack((0.004 * np.cos(phi), 0.004 * np.sin(phi), np.zeros(samples)))
    origin = np.asarray(lamp["position"]) + lamp_frame @ [0, 0, 0.099]
    points = (origin + ring @ lamp_frame.T - cap["position"]) @ cap_frame
    direction = cap_frame.T @ lamp_frame[:, 2]
    points += ((z - points[:, 2]) / direction[2])[:, None] * direction
    # Opening vertices surround the hole with a 7 mm apothem, not circumradius.
    theta = (np.arange(24) + 0.5) * (2 * np.pi / 24)
    vertices = (0.007 / np.cos(np.pi / 24)) * np.column_stack((np.cos(theta), np.sin(theta)))
    next_vertices = np.roll(vertices, -1, axis=0)
    edges = next_vertices - vertices
    delta = points[:, None, :2] - vertices[None, :, :]
    signed = edges[None, :, 0] * delta[:, :, 1] - edges[None, :, 1] * delta[:, :, 0]
    return float(np.min(signed / np.linalg.norm(edges, axis=1)))


@pytest.mark.parametrize(
    "offset,accepted", [(0, True), (0.0025, True), (0.0028, True), (0.0032, False)]
)
@pytest.mark.parametrize("azimuth", [0, 15, 45, 90, 180, 270])
def test_upright_wick_fits_actual_polygon_not_legacy_center_threshold(offset, accepted, azimuth):
    a = radians(azimuth)
    cap, lamp = pose(dx=offset * cos(a), dy=offset * sin(a))
    result = seating(cap, lamp)
    assert result["covered"] is accepted
    expected_margin = min(sampled_section_clearance(cap, lamp, z) for z in (0.012, 0.0126))
    assert result["opening_margin_m"] == pytest.approx(expected_margin, abs=2e-9)


def test_tilted_wick_must_fit_both_faces_of_the_ledge():
    cap, lamp = pose(dx=0.00289, tilt=8)
    assert sampled_section_clearance(cap, lamp, 0.012) > 0.00003
    assert sampled_section_clearance(cap, lamp, 0.0126) < -0.00003
    result = seating(cap, lamp)
    assert result["upright_cosine"] > 0.985
    assert result["opening_margin_m"] < 0
    assert not result["covered"]


@pytest.mark.parametrize("offset,accepted", [(0.0028, True), (0.0032, False)])
@pytest.mark.parametrize("yaw", [0, 63, 180])
def test_common_cap_and_lamp_rotation_preserves_aperture_geometry(offset, accepted, yaw):
    cap, lamp = pose(dx=offset)
    frame = rotation_z(yaw) @ rotation_y(6)
    anchor = np.array([0.17, -0.21, 0.83])
    cap["position"] = (anchor + frame @ (np.asarray(cap["position"]) - lamp["position"])).tolist()
    cap["rotation"] = (frame @ cap["rotation"]).tolist()
    lamp["position"] = anchor.tolist()
    lamp["rotation"] = frame.tolist()
    assert seating(cap, lamp)["covered"] is accepted


@pytest.mark.parametrize("support", [0, 0.005, float("nan"), float("inf")])
def test_clear_aperture_does_not_replace_real_lamp_contact(support):
    cap, lamp = pose(dx=0.0028, support=support)
    assert not seating(cap, lamp)["covered"]


def test_missing_contact_is_not_covered():
    cap, lamp = pose(dx=0.0028)
    del cap["support_contact_n"]
    assert not seating(cap, lamp)["covered"]


@pytest.mark.parametrize(
    "height,accepted", [(-0.0031, False), (-0.0029, True), (0.0029, True), (0.0031, False)]
)
def test_existing_three_mm_height_gate_remains(height, accepted):
    cap, lamp = pose(height=height)
    assert seating(cap, lamp)["covered"] is accepted


@pytest.mark.parametrize("tilt,accepted", [(9, True), (11, False), (90, False)])
def test_existing_upright_gate_remains(tilt, accepted):
    cap, lamp = pose(tilt=tilt)
    assert seating(cap, lamp)["covered"] is accepted


def test_omitted_lamp_rotation_means_identity():
    cap, lamp = pose(dx=0.0028)
    expected = seating(cap, lamp)
    del lamp["rotation"]
    assert seating(cap, lamp) == expected


def test_no_opening_preserves_legacy_xy_rule():
    cap, lamp = pose(dx=0.0025)
    result = cap_seating(cap, lamp, ledge_m=0.012, collar_top_m=0.099, xy_tolerance_m=0.0023)
    assert not result["covered"]


@pytest.mark.parametrize("offset,accepted", [(0.0025, True), (0.0028, True), (0.0032, False)])
def test_task_evaluate_uses_aperture_after_process_is_ready(offset, accepted):
    task, state = episode(xy=offset)
    task.config.cap_opening = OPENING
    assert (hold(task, state) == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize("support_kind", ["missing_vector", "missing_scalar", "side_only"])
def test_task_aperture_fit_does_not_override_missing_or_side_support(support_kind):
    task, state = episode(xy=0.0028)
    task.config.cap_opening = OPENING
    cap = state["entities"]["snuffer"]
    if support_kind == "missing_vector":
        del cap["support_contact_force_w"]
    elif support_kind == "missing_scalar":
        del cap["support_contact_n"]
    else:
        cap["support_contact_force_w"] = {"lamp": [0.3, 0, 0]}
    assert hold(task, state) == TaskStatus.RUNNING


@pytest.mark.parametrize("body", ["cap", "lamp"])
@pytest.mark.parametrize("bad", ["scaled", "reflected", "nan"])
def test_invalid_rotation_cannot_establish_aperture_fit(body, bad):
    cap, lamp = pose(dx=0.0028)
    rotation = (cap if body == "cap" else lamp)["rotation"]
    rotation[0][0] = {"scaled": 0.1, "reflected": -1, "nan": float("nan")}[bad]
    assert not seating(cap, lamp)["covered"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("aperture_radius_m", True),
        ("wick_radius_m", False),
        ("low_m", False),
        ("high_m", True),
        ("sides", True),
        ("sides", 24.0),
        ("sides", 2),
        ("aperture_radius_m", float("nan")),
        ("wick_radius_m", 0.008),
        ("low_m", 0.013),
        ("high_m", float("inf")),
        ("aperture_radius_m", "0.007"),
    ],
)
def test_invalid_typed_aperture_configuration_is_rejected(field, value):
    task = object.__new__(DistillationShutdownTask)
    opening = {**OPENING, field: value}
    task.config = OmegaConf.create(
        dict(receiver_min_ml=1.8, receiver_max_ml=2.2, cap_opening=opening)
    )
    task.definitions = [
        SimpleNamespace(entity_id=name) for name in ("snuffer", "lamp", "apparatus", "cap_pad")
    ]
    with pytest.raises((ValueError, TypeError)):
        task.validate_config()


NATIVE_FINAL_POSES = {
    "center_control": {
        "position": [1.779e-07, -4.172e-07, 0.0869998455],
        "rotation": [
            [0.9999999997, -1.84962e-05, -1.79559e-05],
            [1.84961e-05, 0.9999999998, -3.9285e-06],
            [1.79559e-05, 3.9282e-06, 0.9999999998],
        ],
        "force": [0.0002686771, -2.02438e-05, 0.3452998698],
    },
    "offset_2.5mm_az0_tilt0": {
        "position": [0.0024987221, -1.192e-07, 0.0870013952],
        "rotation": [
            [0.9999999929, -5.4558e-06, 0.0001191944],
            [5.4568e-06, 0.9999999999, -8.8144e-06],
            [-0.0001191944, 8.815e-06, 0.9999999929],
        ],
        "force": [4.27804e-05, -6.862e-07, 0.3433562219],
    },
    "offset_2.5mm_az0_tilt5": {
        "position": [0.0028149605, -5.0962e-05, 0.0870000243],
        "rotation": [
            [0.9992479441, 0.0387755911, 2.6517e-06],
            [-0.0387755911, 0.9992479441, 2.4357e-06],
            [-2.5553e-06, -2.5367e-06, 1.0],
        ],
        "force": [6.8205e-06, 2.871e-06, 0.3442896903],
    },
    "offset_2.5mm_az90_tilt0": {
        "position": [1.669e-07, 0.0025008917, 0.0870000839],
        "rotation": [
            [0.9999999978, 6.46368e-05, -1.66926e-05],
            [-6.46366e-05, 0.9999999978, 1.32724e-05],
            [1.66935e-05, -1.32713e-05, 0.9999999998],
        ],
        "force": [0.0001048588, 3.0551e-06, 0.3458026648],
    },
    "offset_2.5mm_az90_tilt5": {
        "position": [0.0009879112, 0.0025107861, 0.0870018125],
        "rotation": [
            [0.9999997367, 0.0007125919, 0.000137376],
            [-0.0007125913, 0.9999997461, -4.2269e-06],
            [-0.000137379, 4.1291e-06, 0.9999999906],
        ],
        "force": [6.62339e-05, -5.86e-08, 0.3491972983],
    },
    "offset_2.5mm_az180_tilt0": {
        "position": [-0.0025029182, -2.9206e-06, 0.0870020509],
        "rotation": [
            [0.9999999927, -6.8527e-06, 0.0001205691],
            [6.8543e-06, 0.9999999999, -1.33917e-05],
            [-0.000120569, 1.33926e-05, 0.9999999926],
        ],
        "force": [3.47492e-05, -1.0527e-06, 0.3382770717],
    },
    "offset_2.5mm_az180_tilt5": {
        "position": [-0.0015267372, -6.0201e-06, 0.0870001435],
        "rotation": [
            [0.9999999068, -0.0004317121, -9.7119e-06],
            [0.0004317121, 0.9999999068, 4.264e-07],
            [9.7117e-06, -4.305e-07, 1.0],
        ],
        "force": [2.65841e-05, -4.3655e-06, 0.3418696225],
    },
    "offset_2.5mm_az270_tilt0": {
        "position": [-2.861e-07, -0.0024949908, 0.0870015144],
        "rotation": [
            [0.9999999291, 0.0003591563, 0.0001127522],
            [-0.0003591555, 0.9999999355, -6.4674e-06],
            [-0.0001127545, 6.4269e-06, 0.9999999936],
        ],
        "force": [3.0186e-05, -2.1778e-06, 0.3393500447],
    },
    "offset_2.5mm_az270_tilt5": {
        "position": [0.001004982, -0.0025025606, 0.0870001435],
        "rotation": [
            [0.9999998809, 0.0004880056, -9.3657e-06],
            [-0.0004880056, 0.9999998809, -1.4997e-06],
            [9.365e-06, 1.5043e-06, 1.0],
        ],
        "force": [6.7628e-06, 3.9594e-06, 0.3390220404],
    },
    "offset_2.8mm_az0_tilt0": {
        "position": [0.0028223038, -1.06096e-05, 0.0870030046],
        "rotation": [
            [0.9999988946, -0.0014644219, 0.000257612],
            [0.0014644209, 0.9999989277, 4.2622e-06],
            [-0.0002576179, -3.885e-06, 0.9999999668],
        ],
        "force": [1.12774e-05, 1.818e-07, 0.3435053229],
    },
    "offset_2.8mm_az0_tilt5": {
        "position": [0.0013136864, 0.0019994974, 0.0870000243],
        "rotation": [
            [0.685019556, -0.7285246496, 9.9016e-06],
            [0.7285246496, 0.685019556, 6.0952e-06],
            [-1.12233e-05, 3.0383e-06, 0.9999999999],
        ],
        "force": [2.1825e-06, -1.109e-06, 0.3368959129],
    },
    "offset_2.8mm_az90_tilt0": {
        "position": [-3.90053e-05, 0.0027908087, 0.0869998455],
        "rotation": [
            [0.9999994387, -0.0010595693, 9.913e-07],
            [0.0010595693, 0.9999994387, -7.536e-07],
            [-9.905e-07, 7.547e-07, 1.0],
        ],
        "force": [3.4953e-06, 3.423e-07, 0.3466917276],
    },
    "offset_2.8mm_az90_tilt5": {
        "position": [0.0009681702, 0.0027679205, 0.0870007396],
        "rotation": [
            [0.9999999221, -0.000390802, 5.49175e-05],
            [0.0003908018, 0.9999999236, 3.6388e-06],
            [-5.49189e-05, -3.6173e-06, 0.9999999985],
        ],
        "force": [1.937e-06, -1.79e-08, 0.3364082277],
    },
    "offset_2.8mm_az180_tilt0": {
        "position": [-0.0027687073, -4.4107e-06, 0.0870002031],
        "rotation": [
            [0.9999999108, -0.0004221815, -1.27409e-05],
            [0.0004221815, 0.9999999109, 1.8737e-06],
            [1.27401e-05, -1.8791e-06, 0.9999999999],
        ],
        "force": [-3.096e-07, 8.75e-08, 0.3449767232],
    },
    "offset_2.8mm_az180_tilt5": {
        "position": [-0.0018163681, -2.3246e-06, 0.0870000243],
        "rotation": [
            [0.9999999995, -3.22134e-05, -3.9674e-06],
            [3.22134e-05, 0.9999999995, -2.832e-06],
            [3.9675e-06, 2.8319e-06, 1.0],
        ],
        "force": [3.99531e-05, -9.88e-07, 0.3436481357],
    },
    "offset_2.8mm_az270_tilt0": {
        "position": [0.0001916885, -0.0027752519, 0.0870013952],
        "rotation": [
            [0.999996235, 0.0027418507, 0.0001104217],
            [-0.0027418481, 0.9999962408, -2.42586e-05],
            [-0.0001104878, 2.39558e-05, 0.9999999936],
        ],
        "force": [-1.0092e-06, -1.665e-07, 0.3354759812],
    },
    "offset_2.8mm_az270_tilt5": {
        "position": [0.0009714127, -0.0027567148, 0.087000978],
        "rotation": [
            [0.9999984154, 0.0017788347, 7.10227e-05],
            [-0.0017788347, 0.9999984179, -3.1e-08],
            [-7.10226e-05, -9.54e-08, 0.9999999975],
        ],
        "force": [9.0874e-06, -5.263e-07, 0.3464896083],
    },
    "offset_3.2mm_az0_tilt0": {
        "position": [0.0029212952, 6.5565e-06, 0.0870695829],
        "rotation": [
            [0.999980294, -0.0003080634, 0.006270299],
            [0.0003119491, 0.9999997599, -0.000618723],
            [-0.0062701068, 0.0006206668, 0.9999801501],
        ],
        "force": [-0.0982305184, -1.70816e-05, 0.3257946968],
    },
    "offset_3.2mm_az0_tilt5": {
        "position": [0.003001976, -0.0002653599, 0.0870027661],
        "rotation": [
            [0.9353067134, 0.3538379615, 0.0002469257],
            [-0.3538379571, 0.9353067455, -6.2496e-05],
            [-0.0002530648, -2.89187e-05, 0.9999999676],
        ],
        "force": [9.7739e-06, -2.237e-07, 0.3456004262],
    },
    "offset_3.2mm_az90_tilt0": {
        "position": [0.0002407074, 0.0029835701, 0.0870000243],
        "rotation": [
            [0.999999571, -0.0009261597, -1.38898e-05],
            [0.0009261599, 0.999999571, 1.21658e-05],
            [1.38785e-05, -1.21787e-05, 0.9999999998],
        ],
        "force": [2.8206e-06, 3.598e-07, 0.3461599648],
    },
    "offset_3.2mm_az90_tilt5": {
        "position": [0.0008878708, 0.0027838945, 0.0870006204],
        "rotation": [
            [0.9999935692, -0.003585953, 5.0212e-05],
            [0.0035859527, 0.9999935704, 4.8813e-06],
            [-5.02292e-05, -4.7012e-06, 0.9999999987],
        ],
        "force": [1.2192e-06, 4.733e-07, 0.3430067301],
    },
    "offset_3.2mm_az180_tilt0": {
        "position": [-0.0029663086, 5.4836e-06, 0.0870000839],
        "rotation": [
            [0.9999999983, 5.71617e-05, -1.00063e-05],
            [-5.71617e-05, 0.9999999984, -5.2535e-06],
            [1.0006e-05, 5.254e-06, 0.9999999999],
        ],
        "force": [-1.024e-07, -5.05e-08, 0.3462218344],
    },
    "offset_3.2mm_az180_tilt5": {
        "position": [-0.0022275925, -3.4571e-06, 0.0870003819],
        "rotation": [
            [0.9999999797, -0.0001999044, 2.50045e-05],
            [0.0001999045, 0.99999998, -3.5997e-06],
            [-2.50038e-05, 3.6047e-06, 0.9999999997],
        ],
        "force": [4.63e-06, -7.02e-08, 0.3413321674],
    },
    "offset_3.2mm_az270_tilt0": {
        "position": [0.0001552582, -0.0029793382, 0.0870000839],
        "rotation": [
            [0.9999985201, 0.0017203983, -8.4782e-06],
            [-0.0017203983, 0.9999985201, 6.197e-07],
            [8.4793e-06, -6.051e-07, 1.0],
        ],
        "force": [1.38259e-05, -6.6113e-06, 0.3480776548],
    },
    "offset_3.2mm_az270_tilt5": {
        "position": [0.0008634567, -0.0027999878, 0.0870010972],
        "rotation": [
            [0.9999988493, 0.0015153551, 7.10519e-05],
            [-0.0015153547, 0.9999988518, -5.731e-06],
            [-7.10605e-05, 5.6233e-06, 0.9999999975],
        ],
        "force": [3.33955e-05, -4.1536e-06, 0.347281307],
    },
}


@pytest.mark.parametrize("name", NATIVE_FINAL_POSES)
def test_native_sweep_final_pose_uses_actual_aperture_clearance(name):
    measured = NATIVE_FINAL_POSES[name]
    cap = deepcopy(measured)
    force = cap.pop("force")
    cap["support_contact_n"] = {"lamp": float(np.linalg.norm(force))}
    lamp = dict(position=[0, 0, 0], rotation=np.eye(3).tolist())
    clearances = [sampled_section_clearance(cap, lamp, z) for z in (0.012, 0.0126)]
    expected = min(clearances) >= 0
    # Each measured final pose is nearly level, vertically seated, and supported.
    # Therefore this replay isolates aperture containment, not process readiness.
    assert cap["rotation"][2][2] > 0.985
    center = np.asarray(cap["position"]) + np.asarray(cap["rotation"]) @ [0, 0, 0.012]
    assert abs(center[2] - 0.099) < 0.003
    assert force[2] > 0.05
    result = seating(cap, lamp)
    assert result["opening_margin_m"] == pytest.approx(min(clearances), abs=2e-9)
    assert result["covered"] is expected


@pytest.mark.parametrize("name", NATIVE_FINAL_POSES)
def test_native_final_pose_against_actual_32_sided_wick(name):
    # wick-polytope-audit.json confirms 32 vertices, phase zero, radius 4 mm.
    # Sampling exactly those vertices is exact for the polygonal cylinder:
    # affine plane cuts preserve straight edges, whose extrema are vertices.
    cap = deepcopy(NATIVE_FINAL_POSES[name])
    force = cap.pop("force")
    cap["support_contact_n"] = {"lamp": float(np.linalg.norm(force))}
    lamp = dict(position=[0, 0, 0], rotation=np.eye(3).tolist())
    margin = min(sampled_section_clearance(cap, lamp, z, samples=32) for z in (0.012, 0.0126))
    result = cap_seating(
        cap,
        lamp,
        ledge_m=0.012,
        collar_top_m=0.099,
        xy_tolerance_m=0.0023,
        height_tolerance_m=0.003,
        opening={**OPENING, "wick_sides": 32},
    )
    assert result["opening_margin_m"] == pytest.approx(margin, abs=1e-10)
    assert result["covered"] is (margin >= 0)
    if name == "offset_3.2mm_az0_tilt5":
        assert margin > 0.000001
        assert not seating(cap, lamp)["covered"]  # Circular envelope was overly conservative.


@pytest.mark.parametrize("value", [True, 32.0, 2])
def test_invalid_wick_polygon_side_count_is_rejected(value):
    task = object.__new__(DistillationShutdownTask)
    task.config = OmegaConf.create(
        dict(receiver_min_ml=1.8, receiver_max_ml=2.2, cap_opening={**OPENING, "wick_sides": value})
    )
    task.definitions = [
        SimpleNamespace(entity_id=name) for name in ("snuffer", "lamp", "apparatus", "cap_pad")
    ]
    with pytest.raises((ValueError, TypeError)):
        task.validate_config()
