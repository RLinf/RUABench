from collections.abc import Mapping, Sequence
from itertools import product
from math import isfinite, pi, sin, sqrt
from random import Random

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import PartCollisionCommand, VisualCommand, configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.family.reactive_control.derust_plate.shared import transform as transform
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.sampling import (
    entity_pose,
    episode_random,
    place_group,
    support_layout_fits,
)
from ruabench.task.shared.scoring import (
    LedgerRule,
    fact_boolean,
    reset_scoring,
    scored_evaluation,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

__all__ = [
    "DEFAULT_CONFIG",
    "RustPicklingModel",
    "RustPicklingTask",
    "box_corners",
    "build_patch_layout",
    "immersion_fractions",
    "transform",
]

# Local surface model for the deliberately simplified rust-pickling benchmark.
#
# These are benchmark rates, not measured electrochemical kinetics. A surface patch
# loses rust only while immersed; after its rust is exhausted, acid removes metal
# from that face. Opposing faces share one thickness cell. Leaving the bath stops
# both processes immediately, as explicitly requested for this task. No residual
# acid, washing requirement, timer-triggered holes, or healing is implemented.
#
# The target area is a 0.24 m by 0.16 m rectangle in the local x/z plane. A separate
# 4 mm frame lies *outside* this rectangle and is not a cleaning target. The frame
# and handle are an invariant rigid-body support approximation. Front is -y.
#


DEFAULT_CONFIG = {
    "nx": 12,
    "nz": 8,
    "panel_width_m": 0.24,
    "panel_height_m": 0.16,
    "panel_thickness_m": 0.002,
    "frame_width_m": 0.004,
    "initial_rust_coverage": 0.75,
    "initial_rust_thickness_m": 0.0012,
    "rust_clear_time_s": 24.0,
    "rust_time_variation": 0.04,
    "corrosion_rate_m_s": 0.00003,
    "pitting_strength": 0.5,
    "time_scale": 1.0,
    "max_rust_coverage": 0.05,
    "visible_hole_diameter_m": 0.008,
}


def _validated_config(config: Mapping | None) -> dict:
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("rust-pickling config must be a mapping")
    values = dict(DEFAULT_CONFIG)
    supplied = {} if config is None else dict(config)
    unknown = supplied.keys() - values.keys()
    if unknown:
        raise ValueError(f"unknown rust-pickling config keys: {sorted(unknown)}")
    values.update(supplied)
    for key in ("nx", "nz"):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 128:
            raise ValueError(f"{key} must be an integer in [1, 128]")
    for key in values.keys() - {"nx", "nz"}:
        value = values[key]
        if isinstance(value, bool):
            raise ValueError(f"{key} must be a finite number")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} must be a finite number") from exc
        values[key] = as_float(value, key)
    for key in (
        "panel_width_m",
        "panel_height_m",
        "panel_thickness_m",
        "initial_rust_thickness_m",
        "rust_clear_time_s",
        "corrosion_rate_m_s",
        "time_scale",
        "visible_hole_diameter_m",
    ):
        if values[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if values["frame_width_m"] < 0 or values["pitting_strength"] < 0:
        raise ValueError("frame_width_m and pitting_strength must be nonnegative")
    if not 0 <= values["rust_time_variation"] <= 0.1:
        raise ValueError("rust_time_variation must be in [0, 0.1] for near-uniform rust")
    if not 0 <= values["max_rust_coverage"] < values["initial_rust_coverage"] <= 1:
        raise ValueError("initial_rust_coverage must exceed max_rust_coverage, within [0, 1]")
    if values["initial_rust_coverage"] - values["max_rust_coverage"] < 0.2:
        raise ValueError("initial rust coverage must exceed the goal by at least 0.2")
    area = values["panel_width_m"] * values["panel_height_m"]
    if pi * (values["visible_hole_diameter_m"] / 2) ** 2 > area:
        raise ValueError("visible_hole_diameter_m exceeds the entire target area")
    return values


def build_patch_layout(config: Mapping | None = None) -> dict:
    """Return the shared immutable-coordinate contract for assets and adapters.

    Cell index is ``iz * nx + ix``; x increases first, z increases upwards.
    Surface index is ``face * cell_count + cell_index`` with face 0 at -y and
    face 1 at +y. Surface coordinates describe the initial face; the adapter
    transforms them using the actual rigid-body pose for bath intersection.
    ``patch_size_m`` is (width along x, height along z), not a half size.
    """
    return _patch_layout_from_config(_validated_config(config))


def _patch_layout_from_config(cfg):
    nx, nz = cfg["nx"], cfg["nz"]
    width, height, thickness = (
        cfg["panel_width_m"],
        cfg["panel_height_m"],
        cfg["panel_thickness_m"],
    )
    dx, dz = width / nx, height / nz
    cells = tuple(
        (-width / 2 + (ix + 0.5) * dx, 0.0, -height / 2 + (iz + 0.5) * dz)
        for iz in range(nz)
        for ix in range(nx)
    )
    count = len(cells)
    return {
        "nx": nx,
        "nz": nz,
        "cell_count": count,
        "patch_count": 2 * count,
        "cell_centers_m": cells,
        "patch_centers_m": tuple(
            (x, sign * thickness / 2, z) for sign in (-1, 1) for x, _, z in cells
        ),
        "patch_normals": tuple((0.0, sign, 0.0) for sign in (-1, 1) for _ in cells),
        "patch_cell_indices": tuple(range(count)) * 2,
        "patch_size_m": (dx, dz),
        "cell_half_size_m": (dx / 2, thickness / 2, dz / 2),
        "cell_area_m2": dx * dz,
        "target_area_m2": 2 * width * height,
        "target_size_m": (width, thickness, height),
        "outer_size_m": (
            width + 2 * cfg["frame_width_m"],
            thickness,
            height + 2 * cfg["frame_width_m"],
        ),
    }


class RustPicklingModel:
    """Deterministic, subdivision-invariant local wet-exposure model.

    ``advance`` takes one immersion fraction per face patch. A fractional value
    represents the patch's area-averaged exposure over that interval, not an
    independent whole-panel progress command. For geometry changing during a
    step, the caller must sample or integrate actual bath intersection.

    ``observe`` returns diagnostic truth for evaluation/rendering. It must not
    be added to the robot's visual observation as a hidden-state instrument.
    Delivery and complete clearance from the liquid are adapter responsibilities.
    """

    def __init__(self, config: Mapping | None = None, seed: int = 0, *, rng=None):
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.config = _validated_config(config)
        self.layout = _patch_layout_from_config(self.config)
        self.seed = seed
        self.cell_count = self.layout["cell_count"]
        self.patch_count = self.layout["patch_count"]
        self.patch_centers_m = self.layout["patch_centers_m"]
        self.cell_centers_m = self.layout["cell_centers_m"]
        self.patch_normals = self.layout["patch_normals"]
        self.patch_cell_indices = self.layout["patch_cell_indices"]
        self.patch_size_m = self.layout["patch_size_m"]
        self.time_s = 0.0
        self.failure = ""
        rng = episode_random(seed) if rng is None else rng
        variation = self.config["rust_time_variation"]
        self._clear_times = self.config["rust_clear_time_s"] * (
            1 + np.array([rng.uniform(-variation, variation) for _ in range(self.patch_count)])
        )
        # Two broad, seeded pitting-prone regions. Initial metal thickness is
        # uniform everywhere; these are rates, never hidden pre-existing holes.
        xz = np.asarray(self.cell_centers_m, dtype=float)[:, (0, 2)]
        width, _, height = self.layout["target_size_m"]
        fields = []
        for cx, cz in ((-0.18 * width, -0.12 * height), (0.22 * width, 0.16 * height)):
            center = np.array((cx, cz)) + np.array([rng.uniform(-0.02, 0.02) for _ in range(2)]) * (
                width,
                height,
            )
            delta = (xz - center) / (0.12 * width, 0.18 * height)
            fields.append(np.exp(-0.5 * np.sum(delta * delta, axis=1)))
        profile = np.maximum(fields[0], fields[1])
        multiplier = 1 + self.config["pitting_strength"] * profile
        self._corrosion_rates = self.config["corrosion_rate_m_s"] * np.tile(multiplier, 2)
        self._wet_time = np.zeros(self.patch_count)
        self._rust_remaining = np.ones(self.patch_count)
        self._coverage = np.full(self.patch_count, self.config["initial_rust_coverage"])
        self._loss = np.zeros(self.patch_count)
        self._thickness = np.full(self.cell_count, self.config["panel_thickness_m"])
        self._hole_mask = np.zeros(self.cell_count, dtype=bool)
        self._largest_through_area = 0.0
        self._body_connected = True
        self._chemistry_revision = 0
        self._observed_cache = None
        self._fast_zero = None

    def advance(self, dt: float, immersed: Sequence[bool | float]) -> None:
        """Advance wall time and local reactions; invalid input never mutates state."""
        if (
            immersed is self._fast_zero
            and (
                isinstance(dt, (int, float, np.integer, np.floating))
                and not isinstance(dt, (bool, np.bool_))
            )
            and isfinite(dt)
            and dt >= 0
            and isfinite(self.time_s + dt)
        ):
            if dt > 0:
                self.time_s += float(dt)
            return
        if isinstance(dt, bool):
            raise ValueError("dt must be a finite nonnegative number")
        try:
            dt = float(dt)
            wet = np.asarray(immersed, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid dt or immersion fractions") from exc
        if not isfinite(dt) or dt < 0:
            raise ValueError("dt must be a finite nonnegative number")
        if wet.shape != (self.patch_count,) or not np.all(np.isfinite(wet)):
            raise ValueError(f"immersed must contain {self.patch_count} finite fractions")
        if np.any(wet < 0) or np.any(wet > 1):
            raise ValueError("immersion fractions must lie in [0, 1]")
        h = dt * self.config["time_scale"]
        if not isfinite(h) or not isfinite(self.time_s + dt):
            raise ValueError("dt/time_scale overflows process time")
        if dt == 0:
            return
        if h == 0.0 or not np.any(wet > 0.0):
            self.time_s += dt
            return
        updated = self._wet_time + h * wet
        if not np.all(np.isfinite(updated)):
            raise ValueError("local wet exposure overflows")
        previous_wet = self._wet_time
        self.time_s += dt
        self._wet_time = updated
        # Analytic functions of integrated exposure avoid integration-step
        # dependence when a step crosses the rust-exhaustion boundary.
        self._rust_remaining = np.maximum(1 - self._wet_time / self._clear_times, 0)
        self._coverage = self.config["initial_rust_coverage"] * self._rust_remaining
        requested_loss = np.maximum(self._wet_time - self._clear_times, 0) * self._corrosion_rates
        pair_loss = requested_loss[: self.cell_count] + requested_loss[self.cell_count :]
        thickness = self.config["panel_thickness_m"]
        # Before perforation, cumulative exposure gives exact surface retreat.
        # At perforation, stop each face at the actual shared-thickness crossing
        # time. Reallocating total loss between faces after that event would
        # incorrectly move an already dissolved surface backwards.
        factor = np.minimum(1, thickness / np.maximum(pair_loss, np.finfo(float).tiny))
        loss = requested_loss * np.tile(factor, 2)
        holes = pair_loss >= thickness
        newly_through = np.flatnonzero(holes & ~self._hole_mask)
        if newly_through.size:
            indices = np.stack((newly_through, newly_through + self.cell_count))
            low = np.zeros(newly_through.size)
            high = np.full(newly_through.size, h)
            # Only new perforations need this event solve; all ordinary 500 Hz
            # updates remain a few vector operations. Fifty bisections resolve
            # the crossing well below geometric precision at benchmark steps.
            for _ in range(50):
                midpoint = (low + high) / 2
                at_midpoint = (
                    np.maximum(
                        previous_wet[indices]
                        + wet[indices] * midpoint
                        - self._clear_times[indices],
                        0,
                    )
                    * self._corrosion_rates[indices]
                )
                crossed = np.sum(at_midpoint, axis=0) >= thickness
                high = np.where(crossed, midpoint, high)
                low = np.where(crossed, low, midpoint)
            at_crossing = (
                np.maximum(
                    previous_wet[indices] + wet[indices] * high - self._clear_times[indices], 0
                )
                * self._corrosion_rates[indices]
            )
            at_crossing *= thickness / np.sum(at_crossing, axis=0)
            loss[indices] = at_crossing
        old_holes = np.tile(self._hole_mask, 2)
        loss[old_holes] = self._loss[old_holes]
        self._loss = loss
        self._thickness = np.maximum(thickness - pair_loss, 0)
        if not np.array_equal(holes, self._hole_mask):
            self._hole_mask = holes
            self._update_topology()
        self._chemistry_revision += 1

    def _neighbors(self, index: int):
        nx, nz = self.config["nx"], self.config["nz"]
        iz, ix = divmod(index, nx)
        if ix:
            yield index - 1
        if ix + 1 < nx:
            yield index + 1
        if iz:
            yield index - nx
        if iz + 1 < nz:
            yield index + nx

    def _update_topology(self) -> None:
        remaining = set(np.flatnonzero(self._hole_mask).tolist())
        largest = 0
        while remaining:
            pending = [remaining.pop()]
            size = 0
            while pending:
                index = pending.pop()
                size += 1
                for neighbor in self._neighbors(index):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        pending.append(neighbor)
            largest = max(largest, size)
        self._largest_through_area = largest * self.layout["cell_area_m2"]
        alive = set(np.flatnonzero(~self._hole_mask).tolist())
        nx, nz = self.config["nx"], self.config["nz"]
        # The invariant surrounding frame connects all surviving edge cells.
        connected = {i for i in alive if i % nx in (0, nx - 1) or i // nx in (0, nz - 1)}
        pending = list(connected)
        while pending:
            for neighbor in self._neighbors(pending.pop()):
                if neighbor in alive and neighbor not in connected:
                    connected.add(neighbor)
                    pending.append(neighbor)
        self._body_connected = bool(alive) and connected == alive
        if not alive:
            self.failure = "body_dissolved"
        elif self._largest_through_area >= pi * (self.config["visible_hole_diameter_m"] / 2) ** 2:
            self.failure = "visible_perforation"
        elif not self._body_connected:
            self.failure = "body_disconnected"

    _OBSERVED_LIST_KEYS = (
        "face_rust_coverage_fraction",
        "patch_wet_time_s",
        "patch_rust_remaining",
        "patch_rust_coverage",
        "patch_metal_loss_m",
        "cell_thickness_m",
        "cell_center_y_m",
        "cell_front_y_m",
        "cell_back_y_m",
        "hole_mask",
    )

    def observe_readonly(self) -> dict:
        """Return an immutable-sequence snapshot for internal hot-path task consumers."""
        cached = self._observed_cache
        if cached is not None and cached[0] == self._chemistry_revision:
            return {**cached[1], "time_s": self.time_s}
        self.observe()
        return {**self._observed_cache[1], "time_s": self.time_s}

    def observe(self) -> dict:
        """Return a detached, JSON-serializable evaluation/rendering snapshot."""
        cached = self._observed_cache
        if cached is not None and cached[0] == self._chemistry_revision:
            base = cached[1]
            out = {**base, "time_s": self.time_s}
            for key in self._OBSERVED_LIST_KEYS:
                out[key] = list(base[key])
            return out
        coverage = float(np.mean(self._coverage))
        damage = float(np.mean(1 - self._thickness / self.config["panel_thickness_m"]))
        front = -self.config["panel_thickness_m"] / 2 + self._loss[: self.cell_count]
        back = self.config["panel_thickness_m"] / 2 - self._loss[self.cell_count :]
        base = {
            "kind": "rust_pickling",
            "time_s": self.time_s,
            "seed": self.seed,
            "failure": self.failure,
            "target_area_m2": self.layout["target_area_m2"],
            "rust_coverage_fraction": coverage,
            "face_rust_coverage_fraction": (
                float(np.mean(self._coverage[: self.cell_count])),
                float(np.mean(self._coverage[self.cell_count :])),
            ),
            "rust_area_m2": coverage * self.layout["target_area_m2"],
            "clean": coverage <= self.config["max_rust_coverage"],
            "material_ready": coverage <= self.config["max_rust_coverage"] and not self.failure,
            "damage_fraction": damage,
            "quality_score": (1 - coverage) * (1 - damage),
            "body_connected": self._body_connected,
            "projected_hole_area_m2": float(np.sum(self._hole_mask)) * self.layout["cell_area_m2"],
            "largest_through_region_area_m2": self._largest_through_area,
            "largest_through_equivalent_diameter_m": sqrt(4 * self._largest_through_area / pi),
            "patch_wet_time_s": tuple(self._wet_time.tolist()),
            "patch_rust_remaining": tuple(self._rust_remaining.tolist()),
            # The renderer must use sqrt(coverage) in BOTH in-plane axes,
            # relative to full cell width/height, so visual area matches score.
            "patch_rust_coverage": tuple(self._coverage.tolist()),
            "patch_metal_loss_m": tuple(self._loss.tolist()),
            "cell_thickness_m": tuple(self._thickness.tolist()),
            "cell_center_y_m": tuple(((front + back) / 2).tolist()),
            "cell_front_y_m": tuple(front.tolist()),
            "cell_back_y_m": tuple(back.tolist()),
            "hole_mask": tuple(self._hole_mask.tolist()),
        }
        self._observed_cache = (self._chemistry_revision, base)
        out = dict(base)
        for key in self._OBSERVED_LIST_KEYS:
            out[key] = list(base[key])
        return out


# Visible rust removal with real carried-object immersion and explicit delivery.


def box_corners(center, half):
    return np.asarray(
        [[center[j] + signs[j] * half[j] for j in range(3)] for signs in product((-1, 1), repeat=3)]
    )


def immersion_fractions(local_samples, body, bath, lower, upper):
    """Nine area samples per face, transformed from actual measured body pose."""
    world = transform(np.asarray(local_samples).reshape(-1, 3), body)
    liquid = (world - np.asarray(bath["position"])) @ np.asarray(bath["rotation"])
    inside = np.all((liquid > lower) & (liquid < upper), axis=1)
    return inside.reshape(len(local_samples), -1).mean(axis=1)


def _score_facts(task, state):
    fields = task.state_fields()
    facts = {}
    process = fields.get("process", {})
    if "patch_wet_time_s" in process:
        facts["ever_immersed"] = any(value > 0 for value in process["patch_wet_time_s"])
    for source, destination in [
        ("material_ready", "material_ready"),
        ("clear_of_acid", "clear_of_acid"),
        ("delivered", "native_delivered"),
    ]:
        if source in process:
            facts[destination] = bool(process[source])
    return facts


def _score_fractions(facts, missing):
    wet = fact_boolean(facts, "ever_immersed", missing)
    return {
        "r1": float(wet),
        "r2": float(fact_boolean(facts, "material_ready", missing)),
        "r3": float(wet and fact_boolean(facts, "clear_of_acid", missing)),
        "r4": float(fact_boolean(facts, "native_delivered", missing)),
    }


class RustPicklingTask(BaseTask):
    task_id = "R-PICKLE-01"
    ledger_rule = LedgerRule(
        weights={"r1": 15, "r2": 35, "r3": 15, "r4": 25, "native": 10},
        modes={"r1": "historical", "r2": "current", "r3": "current", "r4": "current"},
        read=_score_facts,
        fractions=_score_fractions,
    )
    instruction = instruction_template("R-PICKLE-01")
    config_fields = frozenset(
        (
            "entities",
            "plate_id",
            "bath_id",
            "tray_id",
            "model",
            "liquid_bounds_m",
            "tray_inner_half_size_m",
            "tray_floor_m",
            "visual_hz",
            "required_dwell_s",
            "timeout_s",
            "pickup_jitter_m",
            "episode_layout",
        )
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)
        self._reset_model()

    def _reset_model(self):
        self._substep_lost = False
        # Immutable episode configuration belongs outside the 500 Hz hot path.
        self._plate_id = self.config.plate_id
        self._bath_id = self.config.bath_id
        self._tray_id = self.config.tray_id
        self._visual_hz = self.config.visual_hz
        self._tray_half_size = np.asarray(list(self.config.tray_inner_half_size_m), dtype=float)
        self._tray_floor = self.config.tray_floor_m
        self._required_dwell = self.config.required_dwell_s
        self._timeout = self.config.timeout_s
        cfg = self.config.model
        if OmegaConf.is_config(cfg):
            cfg = OmegaConf.to_container(cfg, resolve=True)
        self.model = RustPicklingModel(cfg, self.seed, rng=self.rng)
        plate_parameters = next(
            e for e in self.config.entities if e.entity_id == self._plate_id
        ).parameters
        self._rust_reference_coverage = float(plate_parameters.get("rust_reference_coverage", 0.75))
        anchors = plate_parameters.get(
            "rust_anchor_offsets_xz_m", ((0, 0),) * self.model.patch_count
        )
        try:
            self._rust_anchors = tuple(
                tuple(float(value) for value in anchor) for anchor in anchors
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("rust anchors must contain finite x/z pairs") from exc
        self._bubble_cells = tuple(plate_parameters.get("bubble_cell_indices", ()))
        centers = np.asarray(self.model.patch_centers_m)
        dx, dz = self.model.patch_size_m
        offsets = np.asarray(
            [(x * dx / 3, 0, z * dz / 3) for x, z in product((-1, 0, 1), repeat=2)]
        )
        self.samples = centers[:, None, :] + offsets
        self._flat_samples = np.ascontiguousarray(self.samples.reshape(-1, 3), dtype=float)
        self._zero_wet = np.zeros(self.model.patch_count, dtype=float)
        self._zero_wet.flags.writeable = False
        self.model._fast_zero = self._zero_wet
        self.lower, self.upper = np.asarray(self.config.liquid_bounds_m, dtype=float)
        w = self.model.config["panel_width_m"] / 2 + self.model.config["frame_width_m"]
        h = self.model.config["panel_height_m"] / 2 + self.model.config["frame_width_m"]
        self.blade_corners = box_corners(
            (0, 0, 0), (w, self.model.config["panel_thickness_m"] / 2, h)
        )
        self.delivery_corners = np.vstack(
            (self.blade_corners, box_corners((0, 0, 0.17), (0.0175, 0.012, 0.06)))
        )
        self._wet = self._zero_wet
        self._wet_mean = 0.0
        self.latest = self.model.observe_readonly()
        self._bubble_source_flags = (False,) * len(self._bubble_cells)
        self.visual_tick = -1
        self.collision_enabled = {}
        self._emitted_visuals = {}
        self._last_visual_chem_rev = None
        self.delivered_since = None
        self.is_delivered = False
        self.is_clear = True
        self.max_grasp_forces = [0.0, 0.0]
        self._visual_plate_pose = None
        self._visual_bath_pose = None
        self._last_tray_pose = None
        self._last_clear_check = None

    def validate_config(self):
        super().validate_config()
        names = {e.entity_id for e in self.scene_spec().entities}
        if any(self.config[n] not in names for n in ("plate_id", "bath_id", "tray_id")):
            raise ValueError("rust task references undeclared apparatus")
        if (
            self.lower.shape != (3,)
            or self.upper.shape != (3,)
            or not np.all(self.upper > self.lower)
        ):
            raise ValueError("acid bath requires ordered xyz volume bounds")
        if self.config.visual_hz <= 0 or 500 % self.config.visual_hz:
            raise ValueError("visual_hz must divide 500 Hz")
        # These dimensions and part indices are baked into the selected asset.
        # The pure process model permits other layouts, but this adapter cannot.
        for key, expected in {
            "nx": 12,
            "nz": 8,
            "panel_width_m": 0.24,
            "panel_height_m": 0.16,
            "panel_thickness_m": 0.002,
            "frame_width_m": 0.004,
            "initial_rust_thickness_m": 0.0012,
        }.items():
            if not np.isclose(self.model.config[key], expected, rtol=0, atol=1e-12):
                raise ValueError(f"{key} must be {expected} for the baked rust-pickling asset")
        if (
            not np.isfinite(self._rust_reference_coverage)
            or not np.isclose(self._rust_reference_coverage, 0.75, rtol=0, atol=1e-12)
            or self.model.config["initial_rust_coverage"] > self._rust_reference_coverage
        ):
            raise ValueError(
                "initial rust coverage must not exceed the asset reference coverage .75"
            )
        anchors = np.asarray(self._rust_anchors, dtype=float)
        if (
            anchors.shape != (self.model.patch_count, 2)
            or not np.all(np.isfinite(anchors))
            or np.any(np.abs(anchors) > np.asarray(self.model.patch_size_m) / 2)
        ):
            raise ValueError("rust anchors require 192 finite x/z pairs within patch half sizes")

    def build_scene(self, builder):
        for spec in self._episode_entities:
            builder.add(spec)

    @reset_scoring
    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.seed = seed
        self.sampled = {}
        self._episode_entities = configured_entities(self.task_id, self.config.entities)
        self._layout_reference = {}
        layout = self.config.get("episode_layout")
        if layout is None:
            return
        # Apparatus sampling leaves the chemistry RNG and its seed stream intact.
        rng = Random(f"{seed}:{self.task_id}:apparatus")
        entities = {entity.entity_id: entity for entity in self._episode_entities}
        bath, plate, tray = self.config.bath_id, self.config.plate_id, self.config.tray_id
        stand = layout.stand_id
        self._layout_reference = {name: entity_pose(entities[name]) for name in (bath, tray)}
        side = rng.choice((-1, 1))
        for _ in range(64):
            bath_yaw = rng.uniform(-layout.bath_yaw_deg, layout.bath_yaw_deg)
            stand_yaw = rng.uniform(-layout.stand_yaw_deg, layout.stand_yaw_deg)
            tray_yaw = rng.uniform(-layout.tray_yaw_deg, layout.tray_yaw_deg)
            bath_xy = (rng.uniform(*layout.bath_x_m), rng.uniform(*layout.bath_y_m))
            bath_angles = (0, -layout.bath_yaw_deg, layout.bath_yaw_deg, bath_yaw)
            bath_groups = [place_group(entities, (bath,), *bath_xy, angle) for angle in bath_angles]
            stand_group = place_group(
                entities,
                (stand, plate),
                rng.uniform(*layout.stand_x_m),
                side * rng.uniform(*layout.stand_abs_y_m),
                stand_yaw,
            )
            tray_group = place_group(
                entities,
                (tray,),
                rng.uniform(*layout.tray_x_m),
                -side * rng.uniform(*layout.tray_abs_y_m),
                tray_yaw,
            )
            # The fixed-yaw comparison accepts the same apparatus draws as the
            # rotated variant and leaves clearance for both ±yaw boundaries.
            if all(
                support_layout_fits(entities["table_support"], (group, stand_group, tray_group))
                for group in bath_groups
            ):
                break
        else:
            raise ValueError("R-PICKLE-01: sampled apparatus does not fit on the table")
        rotated = layout.get("rotate_bath", True)
        bath_group = bath_groups[-1] if rotated else bath_groups[0]
        bath_bounds = [entity_bounds(group[bath]) for group in bath_groups]
        self._bath_clearance = [
            [float(min(low[i] for low, _ in bath_bounds)) for i in range(2)],
            [float(max(high[i] for _, high in bath_bounds)) for i in range(2)],
        ]
        placed = bath_group | stand_group | tray_group
        self._episode_entities = tuple(
            placed.get(name, entity) for name, entity in entities.items()
        )
        self.sampled["apparatus"] = {
            "stand_side": "positive_y" if side > 0 else "negative_y",
            "yaw_deg": {bath: bath_yaw if rotated else 0, stand: stand_yaw, tray: tray_yaw},
            "poses": {
                name: {
                    "position_m": list(entity.position),
                    "orientation_wxyz": list(entity_pose(entity).orientation_wxyz),
                }
                for name, entity in placed.items()
            },
        }

    def background_clutter_spec(self):
        declaration = super().background_clutter_spec()
        layout = self.config.get("episode_layout")
        if declaration is None or layout is None:
            return declaration
        if OmegaConf.is_config(declaration):
            declaration = OmegaConf.to_container(declaration, resolve=True)
        assets = {item["name"]: item for item in declaration["assets"]}
        missing = set(layout.clutter_assets) - assets.keys()
        if missing:
            raise ValueError(f"R-PICKLE-01: unknown clutter assets: {sorted(missing)}")
        return {
            **declaration,
            "assets": [assets[name] for name in layout.clutter_assets],
            "reserved_xy_m": [*declaration["reserved_xy_m"], self._bath_clearance],
        }

    @reset_scoring
    def reset(self, context, rng):
        self._reset_model()
        plate = context.entity_specs[self.config.plate_id]
        layout = self.config.get("episode_layout")
        if layout is not None:
            for name in (self._bath_id, layout.stand_id, self._tray_id, self._plate_id):
                pose = entity_pose(context.entity_specs[name])
                context.set_initial_pose(name, pose.position_m, pose.orientation_wxyz)
            return
        dx, dy = self.config.pickup_jitter_m
        context.set_initial_pose(
            plate.entity_id,
            (
                plate.position[0] + rng.uniform(-dx, dx),
                plate.position[1] + rng.uniform(-dy, dy),
                plate.position[2],
            ),
            plate.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
        )

    @staticmethod
    def _quat_to_rot(wxyz):
        w, x, y, z = (float(v) for v in wxyz)
        return (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        )

    def _declared_entity_state(self, entity_id):
        spec = next(
            (e for e in getattr(self, "_episode_entities", ()) if e.entity_id == entity_id), None
        )
        if spec is None:
            return None
        pose = entity_pose(spec)
        return {
            "position": list(pose.position_m),
            "orientation_wxyz": list(pose.orientation_wxyz),
            "rotation": self._quat_to_rot(pose.orientation_wxyz),
            "velocity": (0.0, 0.0, 0.0),
            "angular_velocity": (0.0, 0.0, 0.0),
        }

    def _read_substep_state(self, scene, dt, sim_time_s):
        names = (self._plate_id, self._bath_id, self._tray_id)
        if hasattr(scene, "read_substep_state"):
            return scene.read_substep_state(names, dt, sim_time_s)
        robot = getattr(scene, "_substep_robot_contacts", None)
        loader = getattr(scene, "loader", None)
        offset = getattr(loader, "offset", (0.0, 0.0, 0.0))
        has_offset = bool(offset[0] or offset[1] or offset[2])
        fallbacks = {
            self._plate_id: getattr(self, "_visual_plate_pose", None),
            self._bath_id: getattr(self, "_visual_bath_pose", None),
            self._tray_id: getattr(self, "_last_tray_pose", None),
        }
        entities = {}
        for name in names:
            try:
                obj = scene.get(name)
            except KeyError:
                obj = None
            ent = None
            if obj is not None:
                if hasattr(obj, "read_substep_state"):
                    ent = obj.read_substep_state(dt, robot)
                elif hasattr(obj, "get_state"):
                    ent = obj.get_state(robot)
                elif hasattr(obj, "read_substep_kinematics"):
                    pos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
                    contact, support = (
                        obj.read_substep_contacts(robot)
                        if hasattr(obj, "read_substep_contacts")
                        else (None, {})
                    )
                    ent = {
                        "position": pos,
                        "orientation_wxyz": quat,
                        "rotation": rot,
                        "velocity": lin,
                        "angular_velocity": ang,
                        "grasped": False,
                        "contact_force_n": contact,
                        "support_contact_n": {
                            k: sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                            for k, v in support.items()
                        },
                        "support_contact_force_w": support,
                    }
                elif hasattr(obj, "read_substep_position"):
                    pos = obj.read_substep_position(dt)
                    base = fallbacks[name] or self._declared_entity_state(name)
                    if isinstance(base, Mapping):
                        ent = dict(base)
                    else:
                        ent = {
                            "orientation_wxyz": (1.0, 0.0, 0.0, 0.0),
                            "rotation": self._quat_to_rot((1.0, 0.0, 0.0, 0.0)),
                            "velocity": (0.0, 0.0, 0.0),
                            "angular_velocity": (0.0, 0.0, 0.0),
                        }
                    ent["position"] = pos
                    if name == self._plate_id:
                        ent["grasped"] = False
                        ent["support_contact_n"] = {}
                        ent["contact_force_n"] = {}
            if ent is None:
                base = fallbacks[name] or self._declared_entity_state(name)
                if base is None:
                    return None
                ent = dict(base)
            elif has_offset and "position" in ent:
                pos = ent["position"]
                ent = {
                    **ent,
                    "position": (pos[0] - offset[0], pos[1] - offset[1], pos[2] - offset[2]),
                }
            entities[name] = ent
        return {"sim_time_s": sim_time_s, "entities": entities}

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self.__dict__.get("_native_scored_terminal") is not None:
            return
        if not self._substep_lost:
            self._substep_lost = check_substep_min_z(scene, (self._plate_id,), 0.65, dt) is not None
        if self._substep_lost:
            sub_state = self._read_substep_state(scene, dt, sim_time_s)
            if sub_state is not None:
                self.evaluate(sub_state)
            return
        if self.model.failure:
            self.delivered_since = None
            return
        if not (
            self.latest["material_ready"]
            or self.delivered_since is not None
            or sim_time_s >= self._timeout
        ):
            return
        sub_state = self._read_substep_state(scene, dt, sim_time_s)
        if sub_state is None:
            return
        self._refresh_delivery(sub_state)
        ready_complete = (
            self.delivered_since is not None
            and self.is_delivered
            and duration_reached(sim_time_s - self.delivered_since, self._required_dwell)
            and self.latest["material_ready"]
        )
        if ready_complete or sim_time_s >= self._timeout:
            self.evaluate(sub_state)

    def begin_score_window(self, length):
        if self.__dict__.get("_native_scored_terminal") is not None:
            return None
        pid, tid, timeout, req = self._plate_id, self._tray_id, self._timeout, self._required_dwell
        failed, mat = bool(self.model.failure), bool(self.latest["material_ready"])
        need_del = not failed and (mat or self.delivered_since is not None)
        lost = bool(self._substep_lost)

        def observe(scene, dt, now):
            nonlocal lost
            need = lost or need_del or (not failed and now >= timeout)
            if hasattr(scene, "read_substep_state") and (need or not hasattr(scene, "get")):
                sub = self._read_substep_state(scene, dt, now)
                objs = getattr(scene, "objects", None)
                static = isinstance(objs, dict) and getattr(objs.get(pid), "body", True) is None
                z = None if lost or sub is None or static else sub["entities"][pid]["position"][2]
                lost = lost or (z is not None and z < 0.65)
                return (now, z, sub if need or lost else None)
            z = None if lost or (p := substep_local_position(scene, pid, dt)) is None else p[2]
            lost = lost or (z is not None and z < 0.65)
            return (now, z, self._read_substep_state(scene, dt, now) if lost or need else None)

        def reduce(frames, dt):
            if self.__dict__.get("_native_scored_terminal") is not None:
                return
            zs = np.fromiter((np.inf if f[1] is None else float(f[1]) for f in frames), float)
            hits = np.flatnonzero(zs < 0.65)
            drop_idx = 0 if self._substep_lost else (int(hits[0]) if hits.size else None)
            active = frames if drop_idx is None else frames[:drop_idx]
            if self.model.failure and active:
                self.delivered_since = None
            elif active:
                valid = [(now, s) for now, _, s in active if s is not None]
                if valid and (mat or self.delivered_since is not None or valid[-1][0] >= timeout):
                    if valid[-1][0] < timeout and not any(
                        not s["entities"][pid].get("grasped", False)
                        and s["entities"][pid].get("support_contact_n", {}).get(tid, 0) > 0.01
                        for _, s in valid
                    ):
                        self._refresh_delivery(valid[-1][1] if mat else valid[0][1])
                        valid = ()
                    for now, sub in valid:
                        if not (mat or self.delivered_since is not None or now >= timeout):
                            continue
                        self._refresh_delivery(sub)
                        since = self.delivered_since
                        done = mat and since is not None and duration_reached(now - since, req)
                        if (done or now >= timeout) and self.evaluate(sub).status != "running":
                            return
            if drop_idx is not None:
                self._substep_lost = True
                sub = next((s for _, _, s in frames[drop_idx:] if s is not None), None)
                if sub is not None:
                    self.evaluate(sub)

        return ScoreWindow(self, length, observe, reduce)

    def _delivery(self, state):
        if not self.is_clear:
            return False
        entities = state["entities"]
        plate = entities[self._plate_id]
        if plate.get("grasped", False):
            return False
        contact = plate.get("support_contact_n", {}).get(self._tray_id, 0)
        if contact <= 0.01:
            return False
        force = plate.get("contact_force_n") or {}
        robot_contact = force.get("robot_n")
        robot_clear = (
            (
                isinstance(robot_contact, (int, float, np.integer, np.floating))
                and not isinstance(robot_contact, (bool, np.bool_))
            )
            and isfinite(robot_contact)
            and 0 <= robot_contact <= 0.1
        )
        if (
            not robot_clear
            or max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
        ):
            return False
        v = plate["velocity"]
        if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] >= 0.0016:
            return False
        av = plate.get("angular_velocity", (0, 0, 0))
        if av[0] * av[0] + av[1] * av[1] + av[2] * av[2] >= 0.0625:
            return False
        tray = entities[self._tray_id]
        vertices = transform(self.delivery_corners, plate)
        points = (vertices - np.asarray(tray["position"])) @ np.asarray(tray["rotation"])
        half = self._tray_half_size
        floor = self._tray_floor
        return bool(
            np.all(np.abs(points[:, :2]) < half + 0.002)
            and points[:, 2].min() >= floor - 0.012
            and points[:, 2].max() <= floor + 0.085
        )

    def _refresh_delivery(self, state):
        """Recheck measured pose/contact, including the post-physics result."""
        entities = state["entities"]
        plate, bath = entities[self._plate_id], entities[self._bath_id]
        if self._tray_id in entities:
            self._last_tray_pose = entities[self._tray_id]
        pp, pq = plate["position"], plate["orientation_wxyz"]
        bp, bq = bath["position"], bath["orientation_wxyz"]
        prev = getattr(self, "_last_clear_check", None)
        if prev is not None and prev[0] == pp and prev[1] == pq and prev[2] == bp and prev[3] == bq:
            self.is_clear = prev[4]
        else:
            dx, dy, dz = pp[0] - bp[0], pp[1] - bp[1], pp[2] - bp[2]
            if dx * dx + dy * dy + dz * dz > 0.14:
                self.is_clear = True
            else:
                corners = (transform(self.blade_corners, plate) - np.asarray(bp)) @ np.asarray(
                    bath["rotation"]
                )
                self.is_clear = bool(
                    np.any(
                        (corners.max(axis=0) <= self.lower) | (corners.min(axis=0) >= self.upper)
                    )
                )
            self._last_clear_check = (list(pp), list(pq), list(bp), list(bq), self.is_clear)
        self.is_delivered = self._delivery(state)
        if self.is_delivered:
            if self.delivered_since is None:
                self.delivered_since = state["sim_time_s"]
        else:
            self.delivered_since = None

    def update(self, state, dt):
        entities = state["entities"]
        plate, bath = entities[self._plate_id], entities[self._bath_id]
        self._visual_plate_pose, self._visual_bath_pose = plate, bath
        if self._tray_id in entities:
            self._last_tray_pose = entities[self._tray_id]
        self._refresh_delivery(state)
        if self.is_clear:
            self._wet = self._zero_wet
            self._wet_mean = 0.0
        else:
            world = self._flat_samples @ np.asarray(plate["rotation"]).T + np.asarray(
                plate["position"]
            )
            liquid = (world - np.asarray(bath["position"])) @ np.asarray(bath["rotation"])
            inside = np.all((liquid > self.lower) & (liquid < self.upper), axis=1)
            self._wet = inside.reshape(len(self.samples), -1).mean(axis=1)
            self._wet_mean = float(np.mean(self._wet))
        self.model.advance(dt, self._wet)
        previous = self.latest
        self.latest = self.model.observe_readonly()
        bubble_sources = self._active_bubble_sources()
        bubbles_changed = bubble_sources != self._bubble_source_flags
        self._bubble_source_flags = bubble_sources
        topology_changed = (
            previous["hole_mask"] != self.latest["hole_mask"]
            or previous["failure"] != self.latest["failure"]
        )
        force = plate.get("contact_force_n") or {}
        self.max_grasp_forces = [
            max(self.max_grasp_forces[i], force.get(key, 0))
            for i, key in enumerate(("left_finger_n", "right_finger_n"))
        ]
        tick = int(self.model.time_s * self._visual_hz + 1e-8)
        if tick == self.visual_tick and not topology_changed and not bubbles_changed:
            return ()
        self.visual_tick = tick
        return tuple(self.visual_commands())

    def _active_bubble_sources(self):
        """Display strong bubbling only after the broad rust surface is clear.

        The 0.1% residual-area threshold is a visibility approximation, not a
        reaction or success gate. Local metal loss continues independently and
        an emitting source must itself be bare, wet and still present.
        """
        p = self.latest
        clear_surface = p["rust_coverage_fraction"] <= 0.001
        return tuple(
            bool(
                clear_surface
                and self._wet[i] > 0
                and p["patch_rust_remaining"][i] <= 1e-6
                and p["patch_metal_loss_m"][i] > 0
                and not p["hole_mask"][i]
            )
            for i in self._bubble_cells
        )

    def visual_commands_at_reset(self, state):
        self._emitted_visuals = {}
        self._last_visual_chem_rev = None
        return tuple(self.visual_commands(update_collisions=True, full=True))

    def visual_commands(self, *, update_collisions=True, full=False):
        p, name = self.latest, self._plate_id
        emitted = getattr(self, "_emitted_visuals", None)
        if emitted is None or full:
            emitted = self._emitted_visuals = {}

        def _emit_part(part_id, sc, tr, init_opac):
            prev = emitted.get(part_id)
            if not full and prev is not None:
                send_sc = None if prev[0] == sc else sc
                send_tr = None if prev[1] == tr else tr
                if send_sc is None and send_tr is None:
                    return None
                emitted[part_id] = (sc, tr)
                return VisualCommand(name, part_id, scale=send_sc, translation=send_tr)
            emitted[part_id] = (sc, tr)
            return VisualCommand(
                name, part_id, scale=sc, translation=tr, opacity=init_opac if full else None
            )

        chem_rev = getattr(self.model, "_chemistry_revision", None)
        if full or chem_rev is None or getattr(self, "_last_visual_chem_rev", None) != chem_rev:
            self._last_visual_chem_rev = chem_rev
            n = self.model.cell_count
            rust_anchors = self._rust_anchors
            thickness = self.model.config["panel_thickness_m"]
            rust_thickness = self.model.config["initial_rust_thickness_m"]
            for i, (x, _, z) in enumerate(self.model.cell_centers_m):
                alive = not p["hole_mask"][i]
                if update_collisions and self.collision_enabled.get(i) != alive:
                    yield PartCollisionCommand(name, f"collider_{i}", alive)
                    self.collision_enabled[i] = alive
                m_part = f"metal_{i}"
                if alive:
                    m_ratio = max(round((p["cell_thickness_m"][i] / thickness) * 25.0) / 25.0, 0.04)
                    m_scale = (1.0, m_ratio, 1.0)
                    m_trans = (x, round(p["cell_center_y_m"][i], 4), z)
                else:
                    m_scale = (1.0, 0.04, 1.0)
                    m_trans = (0.0, 0.0, -50.0)
                cmd = _emit_part(m_part, m_scale, m_trans, 1.0)
                if cmd is not None:
                    yield cmd
                for face, label, sign in ((0, "front", -1), (1, "back", 1)):
                    j = face * n + i
                    residual = p["patch_rust_remaining"][j]
                    r_part = f"rust_{label}_{i}"
                    if residual > 1e-6 and alive:
                        area = p["patch_rust_coverage"][j]
                        size = max(round(sqrt(area) * 25.0) / 25.0, 0.04)
                        q_res = max(round(residual * 20.0) / 20.0, 0.05)
                        face_y = p["cell_front_y_m"][i] if face == 0 else p["cell_back_y_m"][i]
                        anchor_x, anchor_z = rust_anchors[j]
                        r_scale = (size, q_res, size)
                        r_trans = (
                            x + anchor_x,
                            round(face_y + sign * rust_thickness * q_res / 2, 5),
                            z + anchor_z,
                        )
                    else:
                        r_scale = (0.04, 0.05, 0.04)
                        r_trans = (0.0, 0.0, -50.0)
                    cmd = _emit_part(r_part, r_scale, r_trans, 1.0)
                    if cmd is not None:
                        yield cmd
        # Existing non-colliding spheres visualize gas from wet, bare metal.
        for b, (i, active) in enumerate(zip(self._bubble_cells, self._active_bubble_sources())):
            b_part = f"bubble_{b}"
            if not active or self._visual_plate_pose is None:
                cmd = _emit_part(b_part, (0.5, 0.5, 0.5), (0.0, 0.0, -50.0), 0.75)
                if cmd is not None:
                    yield cmd
                continue
            x, _, z = self.model.cell_centers_m[i]
            phase = (self.model.time_s * 0.8 + b * 0.37) % 1
            scale = round(1.0 + phase * 0.4, 2)
            bubble = np.asarray((x + 0.001 * sin(b + phase * 6), p["cell_front_y_m"][i] - 0.004, z))
            body, bath = self._visual_plate_pose, self._visual_bath_pose
            world = transform(bubble, body) + np.asarray((0, 0, phase * 0.055))
            in_bath = (world - np.asarray(bath["position"])) @ np.asarray(bath["rotation"])
            # Hide a bubble before its surface leaves the liquid volume.
            margin = 0.0025 * scale
            if not bool(
                np.all(in_bath > self.lower + margin) and np.all(in_bath < self.upper - margin)
            ):
                cmd = _emit_part(b_part, (0.5, 0.5, 0.5), (0.0, 0.0, -50.0), 0.75)
                if cmd is not None:
                    yield cmd
                continue
            bubble = (world - np.asarray(body["position"])) @ np.asarray(body["rotation"])
            b_trans = (
                round(float(bubble[0]), 4),
                round(float(bubble[1]), 4),
                round(float(bubble[2]), 4),
            )
            b_scale = (scale,) * 3
            cmd = _emit_part(b_part, b_scale, b_trans, 0.75)
            if cmd is not None:
                yield cmd

    def state_fields(self):
        wet_val = getattr(self, "_wet_mean", None)
        if wet_val is None:
            wet_val = float(np.mean(self._wet))
        key = (
            id(self.latest),
            self.is_clear,
            wet_val,
            self.is_delivered,
            self.max_grasp_forces[0],
            self.max_grasp_forces[1],
        )
        cached = getattr(self, "_cached_state_fields", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        from ruabench.task.base import copy_state_fields

        fields = {
            "process": {
                **self.latest,
                "clear_of_acid": self.is_clear,
                "immersed_fraction": wet_val,
                "delivered": self.is_delivered,
                "max_grasp_force_n": list(self.max_grasp_forces),
            }
        }
        self._cached_state_fields = (key, fields)
        self._cached_world_extra = (fields, copy_state_fields(fields))
        return fields

    @scored_evaluation
    def evaluate(self, state):
        self._refresh_delivery(state)
        p = self.latest
        metrics = {
            key: float(p[key])
            for key in ("rust_coverage_fraction", "damage_fraction", "quality_score")
        }
        if self.model.failure:
            return TaskResult(TaskStatus.FAILURE, self.model.failure, metrics)
        plate = state["entities"][self._plate_id]
        if getattr(self, "_substep_lost", False) or plate["position"][2] < 0.65:
            return TaskResult(TaskStatus.FAILURE, "plate_dropped", metrics)
        if (
            self.delivered_since is not None
            and self.is_delivered
            and duration_reached(state["sim_time_s"] - self.delivered_since, self._required_dwell)
            and p["material_ready"]
        ):
            return TaskResult(TaskStatus.SUCCESS, "clean_intact_plate_delivered", metrics)
        if state["sim_time_s"] >= self._timeout:
            return TaskResult(
                TaskStatus.FAILURE, "rust_remaining" if not p["clean"] else "not_delivered", metrics
            )
        return TaskResult(TaskStatus.RUNNING)
