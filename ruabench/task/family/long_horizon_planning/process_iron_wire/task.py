"""Same-wire preparation and oxidation; all exposure comes from measured poses.

Engineered coupled exposure model; process truth and public policy observations are distinct.
The original83 finite oxygen/heat process is coupled to named material patches.
"""

from itertools import product
from math import cos, isfinite, sin, sqrt

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import BaseTask, TaskStatus
from ruabench.task.family.long_horizon_planning.burn_iron.base import IronOxygenTask, world_points
from ruabench.task.family.long_horizon_planning.process_iron_wire.process import (
    FULL_WETTING,
    NO_WETTING,
    PickleIronOxygenProcess,
    patch_layout,
)
from ruabench.task.family.long_horizon_planning.process_iron_wire.visuals import (
    IronSparkDisplay,
    rotation,
)
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.sampling import sample_tabletop_layout
from ruabench.task.shared.substep_guards import check_substep_min_z, substep_local_position


def _process(config):
    """Use the reviewed CPU kernel when its optional Numba dependency is installed."""
    try:
        from ruabench.task.family.long_horizon_planning.process_iron_wire.fast import (
            AcceleratedPickleProcess,
        )
    except ModuleNotFoundError as error:
        if error.name != "numba":
            raise
        return PickleIronOxygenProcess(config)
    return AcceleratedPickleProcess(config)


class Task(IronOxygenTask):
    task_id = "C-PICKLE-IRON-OXYGEN"
    evaluate_before_state_fields = True
    evaluate = BaseTask.evaluate
    subtask_scores = {
        "retrieve_holder": 10,
        "derust_coil": 25,
        "heat_coil": 20,
        "open_jar": 10,
        "insert_coil": 10,
        "sustain_reaction": 15,
    }
    subtask_names = tuple(subtask_scores)
    native_success_bonus = 10
    subtask_weights = {**subtask_scores, "native": native_success_bonus}
    instruction = instruction_template("C-PICKLE-IRON-OXYGEN")
    config_fields = IronOxygenTask.config_fields | {
        "acid_id",
        "rinse_id",
        "acid_liquid_bounds_m",
        "rinse_liquid_geometry",
        "preparation_requires_rinse",
        "minimum_cabinet_acid_dx_m",
    }
    _instruction_template = (
        "Find the visibly rusty wire holder in the opaque cabinet. Immerse only its coil "
        "in the rectangular acid bath and remove at least 95% of the initial old rust. "
        "Rinse the same coil in the round clean-water beaker and let excess water drain. "
        "Heat that same prepared coil over the alcohol lamp, then make it burn in the "
        "oxygen jar away from the flame. You may rest the holder on the original ceramic "
        "gauze to free the single gripper for the lid, then pick it up and insert it directly. "
        "A second heating step is not required. At least {conversion_percent:g}% of the "
        "original effective metallic iron must react in the jar after preparation, with "
        "{sustained_seconds:g} continuous seconds of self-sustaining reaction. "
        "Acid loss, remaining old rust, temperature and finite oxygen persist between "
        "stages; taking the sample out or closing the jar does not restore material or gas. "
        "Residual rust changes reactivity continuously; it is not an absolute ignition lock. "
        "Strong sparks indicate current self-sustaining combustion, not task completion."
    )

    def _sample_apparatus(self, seed, layout):
        """Sample measured assemblies with the episode RNG and protect their travel."""
        entities = {e.entity_id: e for e in self.definitions}
        groups = []
        for group in layout.values():
            bounds = [entity_bounds(entities[name]) for name in group["entities"]]
            groups.append(
                {
                    **group,
                    "bounds_xy_m": [
                        [min(box[0][axis] for box in bounds) for axis in range(2)],
                        [max(box[1][axis] for box in bounds) for axis in range(2)],
                    ],
                }
            )
        minimum_dx = self.config.get("minimum_cabinet_acid_dx_m", 0.34)
        try:
            as_float(minimum_dx, "minimum_cabinet_acid_dx_m", non_negative=True)
        except ValueError:
            raise ValueError(
                "minimum_cabinet_acid_dx_m requires a finite nonnegative distance"
            ) from None
        for attempt in range(64):
            definitions, offsets, occupied = sample_tabletop_layout(
                self.definitions, groups, self.rng
            )
            placed = {e.entity_id: e for e in definitions}
            # Nonoverlapping assets can still trap the hand between the open
            # drawer and the bath. Native seed 7 reproduced this blocked IK.
            cabinet = placed[self.config.drawer_ids[0]]
            acid = placed[self.config.get("acid_id", "acid_bath")]
            if acid.position[0] - cabinet.position[0] >= minimum_dx:
                self.definitions = definitions
                break
        else:
            raise ValueError("cabinet and acid bath cannot satisfy the operating clearance")
        # Clutter must also clear the gripper around the sampled apparatus.
        self._apparatus_occupied = [
            [[v - 0.035 for v in lo], [v + 0.035 for v in hi]] for lo, hi in occupied
        ]
        self.sampled.update(
            apparatus_offsets_xy_m=offsets,
            apparatus_occupied_xy_m=self._apparatus_occupied,
            apparatus_layout_attempts=attempt + 1,
        )

    @property
    def preparation_requires_rinse(self):
        return self.config.get("preparation_requires_rinse", True)

    def _describe_instruction(self):
        text = super()._describe_instruction()
        if not self.preparation_requires_rinse:
            text = text.replace(
                "Rinse the same coil in the round clean-water beaker and let excess water drain. ",
                "Lift the same coil out of the acid bath and proceed directly to heating. "
                "This engineered combustion demonstration does not require rinse purity; "
                "retained liquid dries while heating, and dissolved residues are not erased. ",
            )
        return text

    def _sample_preparation_ok(self):
        if self.preparation_requires_rinse:
            return bool(self.latest["preparation_quality_ok"])
        return (
            self.latest["old_rust_remaining_fraction"]
            <= self.model.config["maximum_preparation_rust_fraction"]
        )

    def _reset_process(self):
        self._sample_dropped = False
        cfg = self.config.get("model", {})
        if OmegaConf.is_config(cfg):
            cfg = OmegaConf.to_container(cfg, resolve=True)
        self.model = _process(cfg)
        self.instruction = self._describe_instruction()
        self.latest = self.model.observe(include_segments=False)
        self.flags = {}
        self.visual_tick = -1
        self.visual_burning = False
        self._prepared = False
        self._prepared_flame_energy_j = 0.0
        self._overall_success = False
        self._qualified_jar_iron_g = 0.0
        self._qualified_sustained_s = 0.0
        self._last_jar_iron_g = 0.0
        self._acid_severed = False
        self._subtask_completed_at = {}
        self._score_status = TaskStatus.RUNNING
        self._substep_eligible_s = 0.0
        self._substep_observed = False
        self._retrieval = {
            "source_supported": False,
            "source_accessible": False,
            "extracted": False,
        }
        self._source_drawer = self.config.drawer_ids[self.sampled["fixture_slot"]]
        self._subtask_conditions = dict.fromkeys(self.subtask_names, False)
        self._drawer_bounds = {}
        for entity in self.definitions:
            if entity.entity_id in self.config.drawer_ids:
                parts = entity.parameters["moving_parts"]
                self._drawer_bounds[entity.entity_id] = (
                    np.min([np.subtract(p["position"], p["half_size"]) for p in parts], axis=0),
                    np.max([np.add(p["position"], p["half_size"]) for p in parts], axis=0),
                )
        self._radii = np.ones(80, dtype=float)
        fixture = next(e for e in self.definitions if e.entity_id == "fixture")
        parts = {p["name"]: p for p in fixture.parameters["parts"]}
        physical = [p for p in parts.values() if p.get("collision", True) and "half_size" in p]
        lower = np.min(
            [
                np.asarray(p["position"])
                - np.abs(rotation(p.get("orientation_wxyz", (1, 0, 0, 0)))) @ p["half_size"]
                for p in physical
            ],
            axis=0,
        )
        upper = np.max(
            [
                np.asarray(p["position"])
                + np.abs(rotation(p.get("orientation_wxyz", (1, 0, 0, 0)))) @ p["half_size"]
                for p in physical
            ],
            axis=0,
        )
        self._fixture_envelope = np.asarray(list(product(*zip(lower, upper))))
        source = next(e for e in self.definitions if e.entity_id == self._source_drawer)
        self._source_spec = source
        self._source_frame = rotation(
            source.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
        )
        self._source_axis = np.asarray(source.parameters["axis"], dtype=float)
        self._source_axis /= np.linalg.norm(self._source_axis)
        self._source_front = max(
            np.dot(p["position"], self._source_axis) + np.abs(self._source_axis) @ p["half_size"]
            for p in source.parameters["fixed_parts"]
        )
        self._centers = []
        self._axial = []
        self._radial = []
        self._segment_rotations = []
        layout = patch_layout()
        for i in range(80):
            p = parts[f"coil_segment_{i:03d}"]
            rr = rotation(p["orientation_wxyz"])
            self._centers.append(p["position"])
            self._segment_rotations.append(rr)
            local = np.array([[0.0, 0.0, (q["t"] - 0.5) * 2 * p["half_size"][2]] for q in layout])
            radial = np.array(
                [
                    [
                        p["half_size"][0] * cos(q["angle_rad"]),
                        p["half_size"][0] * sin(q["angle_rad"]),
                        0.0,
                    ]
                    for q in layout
                ]
            )
            self._axial.append(local @ rr.T)
            self._radial.append(radial @ rr.T)
        self._centers = np.asarray(self._centers)
        self._axial = np.asarray(self._axial)
        self._radial = np.asarray(self._radial)
        self._segment_rotations = np.asarray(self._segment_rotations)
        self._coil_envelope = np.array(
            [
                [0.121 + x * 0.020, y * 0.014, 0.014 + z * 0.014]
                for x in (-1, 1)
                for y in (-1, 1)
                for z in (-1, 1)
            ]
        )
        self.spark_display = IronSparkDisplay(
            self.definitions,
            seed=934 + int(self.sampled.get("seed", 0)),
            density=self.config.get("spark_density", "dense"),
            min_visible_rate=self.model.config["visible_reaction_rate_g_s"],
            binary_ignition=True,
        )
        # Relate the original optical triangles to their actual segment frames.
        self._original_spark_triangles = self.spark_display.triangles.copy()
        if self._original_spark_triangles.size:
            mid = self._original_spark_triangles.mean(axis=1)
            self._triangle_segments = np.argmin(
                np.linalg.norm(mid[:, None, :] - self._centers[None, :, :], axis=-1), axis=1
            )
        self._visual_cache = ()
        self._emitted_coil_visuals = {}
        self._emitted_spark_visuals = {}
        self._last_coil_signature = None
        self._last_spark_radii = None
        self._acid_id = str(self.config.acid_id)
        self._rinse_id = self.config.get("rinse_id")
        self._visual_hz = float(self.config.visual_hz)
        self._prep_requires_rinse = bool(self.config.get("preparation_requires_rinse", True))
        self._acid_bounds = np.asarray(self.config.acid_liquid_bounds_m, dtype=float)
        self._acid_reach = float(np.linalg.norm(np.abs(self._acid_bounds).max(axis=0))) + 0.22
        rgeo = self.config.get("rinse_liquid_geometry")
        if rgeo is not None:
            r_r = float(rgeo["inner_radius_m"])
            r_lo = float(rgeo["bottom_m"])
            r_hi = float(rgeo["top_m"])
            self._rinse_geo = (r_r, r_lo, r_hi)
            self._rinse_reach = sqrt(r_r * r_r + max(abs(r_lo), abs(r_hi)) ** 2) + 0.22
        else:
            self._rinse_geo = None
            self._rinse_reach = 0.0

    def visual_commands_at_reset(self, _state):
        """Emit initial 80-segment coil visuals before timed stepping begins."""
        if self.visual_tick >= 0:
            return ()
        sig = (
            round(float(self.latest["glow_fraction"]), 4),
            round(float(self.latest["old_rust_remaining_fraction"]), 5),
            round(float(self.latest["jar_reacted_iron_g"]), 6),
            round(float(self.latest["metal_acid_dissolved_iron_g"]), 6),
            round(float(self.latest["iron_remaining_g"]), 6),
        )
        self._last_coil_signature = sig
        commands = self._coil_visuals()
        self._visual_cache = commands
        self._emitted_coil_visuals = {(c.entity_id, c.part_id): c for c in commands}
        return commands

    def validate_config(self):
        super().validate_config()
        if not isinstance(self.preparation_requires_rinse, bool):
            raise ValueError("preparation_requires_rinse must be bool")
        ids = {e.entity_id for e in self.definitions}
        rinse_id = self.config.get("rinse_id")
        if self.config.acid_id not in ids:
            raise ValueError("missing acid vessel")
        if self.preparation_requires_rinse and rinse_id not in ids:
            raise ValueError("missing rinse vessel")
        bounds = np.asarray(self.config.acid_liquid_bounds_m, dtype=float)
        if bounds.shape != (2, 3) or not np.all(bounds[1] > bounds[0]):
            raise ValueError("ordered acid volume bounds required")
        if rinse_id in ids:
            geo = self.config.rinse_liquid_geometry
            if not 0 < geo["inner_radius_m"] or not geo["bottom_m"] < geo["top_m"]:
                raise ValueError("invalid rinse volume")

    def _wetting(self, state, name, *, cylinder=False):
        fixture = state["entities"]["fixture"]
        bath = state["entities"][name]
        fp = fixture["position"]
        bp_raw = bath["position"]
        # Fast scalar broad-phase distance check before any NumPy/OmegaConf work.
        dx = fp[0] - bp_raw[0]
        dy = fp[1] - bp_raw[1]
        dz = fp[2] - bp_raw[2]
        reach = self._rinse_reach if cylinder else self._acid_reach
        if reach > 0.0 and dx * dx + dy * dy + dz * dz > reach * reach:
            return NO_WETTING, 0.0
        br = np.asarray(bath["rotation"], dtype=float)
        bp = np.asarray(bp_raw, dtype=float)
        envelope = (world_points(self._coil_envelope, fixture) - bp) @ br
        if cylinder:
            if self._rinse_geo is not None:
                r, lo, hi = self._rinse_geo
            else:
                g = self.config.rinse_liquid_geometry
                r, lo, hi = float(g["inner_radius_m"]), float(g["bottom_m"]), float(g["top_m"])
            if (
                envelope[:, 2].max() < lo
                or envelope[:, 2].min() > hi
                or any(envelope[:, j].min() > r or envelope[:, j].max() < -r for j in (0, 1))
            ):
                return NO_WETTING, 0.0
        else:
            lower, upper = self._acid_bounds[0], self._acid_bounds[1]
            if np.any(envelope.max(axis=0) < lower) or np.any(envelope.min(axis=0) > upper):
                return NO_WETTING, 0.0
        self._radii = np.asarray(self.model.solid_radius_ratios(), dtype=float)
        local = self._centers[:, None, :] + self._axial + self._radial * self._radii[:, None, None]
        points = world_points(local.reshape(-1, 3), fixture)
        p = (points - bp) @ br
        inside = (
            (np.linalg.norm(p[:, :2], axis=1) < r) & (p[:, 2] > lo) & (p[:, 2] < hi)
            if cylinder
            else np.all((p > lower) & (p < upper), axis=1)
        )
        count = int(inside.sum())
        if count == 0:
            return NO_WETTING, 0.0
        if count == len(inside):
            return FULL_WETTING, 1.0
        return tuple(tuple(float(v) for v in row) for row in inside.reshape(80, 32)), count / len(
            inside
        )

    def _observe_retrieval(self, state):
        if self._retrieval["extracted"]:
            return
        fixture = state["entities"]["fixture"]
        drawer = state["entities"][self._source_drawer]
        frame = np.asarray(drawer["rotation"])
        local = (np.asarray(fixture["position"]) - drawer["position"]) @ frame
        points = (world_points(self._fixture_envelope, fixture) - drawer["position"]) @ frame
        support = (fixture.get("support_contact_n") or {}).get(self._source_drawer)
        force = np.asarray(
            (fixture.get("support_contact_force_w") or {}).get(self._source_drawer, [])
        )
        if not np.isfinite(local).all() or not np.isfinite(points).all():
            return
        lo, hi = self._drawer_bounds[self._source_drawer]
        inside_xy = bool(np.all(local[:2] >= lo[:2]) and np.all(local[:2] <= hi[:2]))
        floor = self._source_spec.parameters["support_height_m"]
        supported = (
            inside_xy
            and floor - 0.008 <= points[:, 2].min() <= floor + 0.016
            and isinstance(support, (int, float))
            and isfinite(support)
            and support > 0.05
            and force.shape == (3,)
            and np.isfinite(force).all()
            and force @ frame[:, 2] > 0.05
        )
        self._retrieval["source_supported"] |= bool(supported)
        opening = drawer.get("displacement_m")
        cabinet_local = (
            np.asarray(fixture["position"]) - self._source_spec.position
        ) @ self._source_frame
        accessible = (
            self._retrieval["source_supported"]
            and isinstance(opening, (int, float))
            and isfinite(opening)
            and opening > 0
            and inside_xy
            and cabinet_local @ self._source_axis > self._source_front
            and floor - 0.008 <= points[:, 2].min() <= hi[2] + 0.002
        )
        self._retrieval["source_accessible"] |= bool(accessible)
        clear = bool(
            np.any(points.min(axis=0) > hi + 0.002) or np.any(points.max(axis=0) < lo - 0.002)
        )
        self._retrieval["extracted"] |= bool(
            self._retrieval["source_accessible"]
            and clear
            and isinstance(support, (int, float))
            and isfinite(support)
            and 0 <= support < 0.05
        )
        if self._retrieval["extracted"]:
            self._subtask_conditions["retrieve_holder"] = True
            self._subtask_completed_at.setdefault("retrieve_holder", state["sim_time_s"])

    def update(self, state, dt):
        self._observe_retrieval(state)
        flags = super().geometric_conditions(state)
        # Exposure geometry follows material at every physics step (radii are
        # refreshed inside _wetting after broad-phase reject, and in _coil_visuals).
        acid_id = getattr(self, "_acid_id", None)
        if acid_id is None:
            acid_id = self.config.acid_id
        acid, af = self._wetting(state, acid_id)
        rinse_id = getattr(self, "_rinse_id", None)
        if rinse_id is None and not hasattr(self, "_rinse_id"):
            rinse_id = self.config.get("rinse_id")
        rinse, rf = (
            self._wetting(state, rinse_id, cylinder=True)
            if rinse_id is not None and rinse_id in state["entities"]
            else (NO_WETTING, 0.0)
        )
        self.flags = {**flags, "acid_wetted_fraction": af, "rinse_wetted_fraction": rf}
        self.latest = self.model.step(dt, acid_fractions=acid, rinse_fractions=rinse, **flags)
        self._update_success(dt)
        self._update_subtasks(state)
        burning = self.latest["sustained_reaction_s"] > 0
        self.spark_display.advance(state, dt, self.latest["reaction_rate_g_s"], burning=burning)
        visual_hz = getattr(self, "_visual_hz", None)
        if visual_hz is None:
            visual_hz = float(self.config.visual_hz)
        tick = int(state["sim_time_s"] * visual_hz)
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        sig = (
            round(float(self.latest["glow_fraction"]), 4),
            round(float(self.latest["old_rust_remaining_fraction"]), 5),
            round(float(self.latest["jar_reacted_iron_g"]), 6),
            round(float(self.latest["metal_acid_dissolved_iron_g"]), 6),
            round(float(self.latest["iron_remaining_g"]), 6),
        )
        if sig == getattr(self, "_last_coil_signature", None):
            return ()
        self._last_coil_signature = sig
        commands = self._coil_visuals()
        self._visual_cache = commands
        emitted = getattr(self, "_emitted_coil_visuals", None)
        if emitted is None:
            emitted = self._emitted_coil_visuals = {}
        changed = []
        for command in commands:
            key = (command.entity_id, command.part_id)
            if emitted.get(key) != command:
                emitted[key] = command
                changed.append(command)
        return tuple(changed)

    def _update_success(self, dt):
        """Account only for prepared, flame-free reaction of the original sample."""
        self._acid_severed = self._acid_severed or bool(self.latest.get("acid_wire_severed", False))
        qualified = self._sample_preparation_ok()
        # Preparation must exist outside the reaction vessel before eligible
        # combustion. Cleaning after a dirty combustion cannot retroactively
        # validate the earlier consumed iron or its sustained duration.
        prep_requires_rinse = getattr(self, "_prep_requires_rinse", None)
        if prep_requires_rinse is None:
            prep_requires_rinse = bool(self.config.get("preparation_requires_rinse", True))
        if (
            qualified
            and not self.flags["in_jar"]
            and not self.flags["in_flame"]
            and (prep_requires_rinse or self.flags["acid_wetted_fraction"] == 0.0)
        ):
            if not self._prepared:
                self._prepared_flame_energy_j = self.latest["flame_energy_j"]
            self._prepared = True
        eligible = (
            self._retrieval["extracted"]
            and self._prepared
            and qualified
            and self.flags["in_jar"]
            and not self.flags["in_flame"]
        )
        delta = max(0.0, self.latest["jar_reacted_iron_g"] - self._last_jar_iron_g)
        if eligible:
            self._qualified_jar_iron_g += delta
        self._last_jar_iron_g = self.latest["jar_reacted_iron_g"]
        burning = self.latest["sustained_reaction_s"] > 0
        # Substep monitoring already measured the eligible fraction of this
        # control interval, so a 5 ms exit from the jar cannot be averaged away.
        elapsed = self._substep_eligible_s if getattr(self, "_substep_observed", False) else dt
        self._substep_eligible_s = 0.0
        self._substep_observed = False
        self._qualified_sustained_s = (
            min(self._qualified_sustained_s + elapsed, self.latest["sustained_reaction_s"])
            if eligible and burning
            else 0.0
        )
        if (
            eligible
            and not self._acid_severed
            and self._qualified_sustained_s >= self.model.config["required_sustained_reaction_s"]
            and self._qualified_jar_iron_g / self.model.initial_metal_iron_g
            >= self.model.config["required_jar_conversion_fraction"]
        ):
            self._overall_success = True

    @staticmethod
    def _lid_moved(jar, lid):
        jar_rotation = np.asarray(jar.get("rotation", np.eye(3)))
        lid_rotation = np.asarray(lid.get("rotation", np.eye(3)))
        cap = (np.asarray(lid["position"]) - jar["position"]) @ jar_rotation
        # A missing contact sample alone must not mark a still-seated lid open.
        return bool(
            np.linalg.norm(cap - (0, 0, 0.24)) > 0.002
            or np.dot(jar_rotation[:, 2], lid_rotation[:, 2]) < 0.9998
        )

    def _update_subtasks(self, state):
        """Record physical milestones without imposing a prescribed route."""
        jar, lid = state["entities"]["jar"], state["entities"]["lid"]
        self._subtask_conditions = {
            "retrieve_holder": self._retrieval["extracted"],
            "derust_coil": self._prepared,
            # Positive heat received after preparation, rather than a prescribed
            # dwell or ignition temperature; the process decides sustained burning.
            "heat_coil": self._prepared
            and self.flags["in_flame"]
            and not self.flags["acid_wetted_fraction"]
            and self.latest["flame_energy_j"] > self._prepared_flame_energy_j + 1e-6,
            "open_jar": self.flags["lid_open"] and self._lid_moved(jar, lid),
            "insert_coil": self._prepared
            and self.flags["in_jar"]
            and not self.flags["in_flame"]
            and not self.flags["acid_wetted_fraction"],
            "sustain_reaction": self._overall_success,
        }
        for name, satisfied in self._subtask_conditions.items():
            if satisfied:
                self._subtask_completed_at.setdefault(name, state["sim_time_s"])

    def subtask_status(self):
        return {
            name: {
                "completed": name in self._subtask_completed_at,
                "condition_met": bool(self._subtask_conditions[name]),
                "completed_at_s": self._subtask_completed_at.get(name),
                "score": self.subtask_scores[name] if name in self._subtask_completed_at else 0,
                "max_score": self.subtask_scores[name],
            }
            for name in self.subtask_names
        }

    def _score_metrics(self, status=None):
        """Accumulate milestones; native success overrides the total to full marks."""
        subtask_score = sum(
            points
            for name, points in self.subtask_scores.items()
            if name in self._subtask_completed_at
        )
        max_score = sum(self.subtask_scores.values()) + self.native_success_bonus
        complete = (self._score_status if status is None else status) == TaskStatus.SUCCESS
        native_success_score = self.native_success_bonus if complete else 0
        total = max_score if complete else subtask_score
        return {
            "subtask_score": float(subtask_score),
            "native_success_score": float(native_success_score),
            "native_success_override": float(complete),
            "score": total,
            "score_native": native_success_score,
            "score_completion_adjustment": total - subtask_score - native_success_score,
            "max_score": float(max_score),
        }

    def _coil_visuals(self):
        self._radii = np.asarray(self.model.solid_radius_ratios(), dtype=float)
        detail = self.model.observe()
        segments = detail["segments"]
        self._acid_severed = self._acid_severed or bool(detail.get("acid_wire_severed", False))
        glow = self.latest["glow_fraction"]
        hot = np.array([0.65 + 0.25 * glow, 0.015 + 0.06 * glow, 0.004])
        commands = []
        for i, s in enumerate(segments):
            rust = max(0.0, min(1.0, s["rust_coverage"]))
            retained = max(
                0.0,
                s.get(
                    "retained_solid_cross_section_ratio",
                    (s["metal_iron_g"] + s["new_oxide_iron_g"])
                    / (self.model.initial_metal_iron_g / 80),
                ),
            )
            radial = sqrt(retained)
            oxide = min(1.0, s["new_oxide_iron_g"] / (self.model.initial_metal_iron_g / 80))
            cold = np.array([0.42, 0.45, 0.48]) * (1 - 0.8 * oxide)
            base = np.array([0.34, 0.105, 0.026]) * rust + cold * (1 - rust)
            color = base * (1 - glow) + hot * glow
            commands.append(
                VisualCommand(
                    "fixture",
                    f"coil_surface_{i:03d}",
                    color=tuple(color),
                    roughness=0.35 + 0.56 * rust,
                    emissive_color=(1.5 * glow, 0.03 * glow**2, 0.002 * glow**2),
                    scale=(radial, radial, 1.0),
                )
            )
        if self._original_spark_triangles.size and (
            getattr(self, "_last_spark_radii", None) is None
            or not np.allclose(self._radii, self._last_spark_radii, atol=1e-4)
        ):
            self._last_spark_radii = self._radii.copy()
            ix = self._triangle_segments
            rr = self._segment_rotations[ix]
            centers = self._centers[ix, None, :]
            local = np.einsum("tvi,tij->tvj", self._original_spark_triangles - centers, rr)
            local[:, :, :2] *= self._radii[ix, None, None]
            triangles = np.einsum("tvi,tji->tvj", local, rr) + centers
            self.spark_display.triangles = triangles
            area = np.linalg.norm(
                np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
                axis=1,
            )
            self.spark_display.probability = (
                area / area.sum() if area.sum() > 0 else np.ones(len(area)) / len(area)
            )
        return tuple(commands)

    def visual_commands_at_capture(self, state):
        # Capture is a read-only projection: no chemical advance or new births.
        # Coil surface commands are already applied and diffed in update(); only
        # emit changed spark projections here to avoid re-pushing 80+ unchanged
        # USD shader edits every camera frame.
        emitted = getattr(self, "_emitted_spark_visuals", None)
        if emitted is None:
            emitted = self._emitted_spark_visuals = {}
        commands = []
        visible = self.spark_display.project(state)
        for name in self.spark_display.names:
            command = VisualCommand(
                "fixture",
                name,
                **visible.get(name, {"opacity": 0.0, "emissive_color": (0.0, 0.0, 0.0)}),
            )
            if emitted.get(name) != command:
                emitted[name] = command
                commands.append(command)
        return tuple(commands)

    def state_fields(self):
        fields = super().state_fields()
        fields["process"].update(
            sample_preparation_quality_ok=self._sample_preparation_ok(),
            preparation_requires_rinse=self.preparation_requires_rinse,
            rinse_purity_quality_ok=bool(self.latest["preparation_quality_ok"]),
        )
        fields["process"].update(
            preparation_completed=self._prepared,
            qualified_jar_reacted_iron_g=self._qualified_jar_iron_g,
            qualified_jar_conversion_fraction=self._qualified_jar_iron_g
            / self.model.initial_metal_iron_g,
            qualified_sustained_reaction_s=self._qualified_sustained_s,
            acid_wire_severed=self._acid_severed,
            overall_success=self._overall_success,
            retrieval_history=dict(self._retrieval),
            source_drawer=self._source_drawer,
            subtasks=self.subtask_status(),
            **self._score_metrics(),
            material_scope="effective1g metallic Fe mapped to authored approximately10.54g display geometry; fixed95g holder body; conservative original wire colliders; noCFD",
        )
        return fields

    def _observe_jar_opening(self, state):
        jar, lid = state["entities"]["jar"], state["entities"]["lid"]
        opened = self.lid_is_open(jar, lid) and self._lid_moved(jar, lid)
        self._subtask_conditions["open_jar"] = opened
        if opened:
            self._subtask_completed_at.setdefault("open_jar", state["sim_time_s"])

    def check_subtasks(self, state):
        self._observe_retrieval(state)
        if "lid" in state["entities"] and "jar" in state["entities"]:
            self._observe_jar_opening(state)
        return {name: name in self._subtask_completed_at for name in self.subtask_names}, ""

    def calculate_score(self, subtasks, status):
        self._score_status = status
        metrics = {
            k: self.latest[k]
            for k in (
                "jar_conversion_fraction",
                "sustained_reaction_s",
                "sample_temperature_k",
                "oxygen_fraction",
                "old_rust_remaining_fraction",
                "metal_acid_dissolved_iron_g",
                "film_chloride_mol",
            )
        }
        metrics.update(
            qualified_jar_conversion_fraction=self._qualified_jar_iron_g
            / self.model.initial_metal_iron_g,
            qualified_sustained_reaction_s=self._qualified_sustained_s,
            preparation_completed=float(self._prepared),
            coil_in_jar=float(self.flags.get("in_jar", False)),
            coil_in_flame=float(self.flags.get("in_flame", False)),
            acid_wetted_fraction=self.flags.get("acid_wetted_fraction", 0.0),
            subtask_progress=len(self._subtask_completed_at) / len(self.subtask_names),
        )
        metrics.update(
            (f"subtask_{name}", float(name in self._subtask_completed_at))
            for name in self.subtask_names
        )
        metrics.update(
            (f"subtask_{name}_score", float(status["score"]))
            for name, status in self.subtask_status().items()
        )
        metrics.update(
            {
                f"score_{name}": self.subtask_scores[name] if passed else 0
                for name, passed in subtasks.items()
            }
        )
        metrics.update(
            {
                f"current_subtask_{name}": bool(value)
                for name, value in self._subtask_conditions.items()
            }
        )
        metrics["subtask_native"] = status == TaskStatus.SUCCESS
        metrics["current_subtask_native"] = status == TaskStatus.SUCCESS
        metrics.update(self._score_metrics(status))
        return int(metrics["score"]), metrics

    def _observe_reaction_substep(self, scene, dt, sim_time_s, *, state=None):
        """Measure eligible reaction time at 200 Hz between 20 Hz evaluations."""
        if self._overall_success or not (self._prepared and self._retrieval["extracted"]):
            return
        if state is None:
            state = scene.read_substep_state(("fixture", "jar", "lid", "lamp"), dt, sim_time_s)
        flags = self.geometric_conditions(state)
        eligible = self._sample_preparation_ok() and flags["in_jar"] and not flags["in_flame"]
        burning = self.latest["sustained_reaction_s"] > 0
        self._substep_observed = True
        if not (eligible and burning):
            # An interruption in the middle of the control interval restarts
            # the continuous duration instead of silently crediting the gap.
            self._qualified_sustained_s = 0.0
            self._substep_eligible_s = 0.0
            return
        self._substep_eligible_s += dt
        duration = min(
            self._qualified_sustained_s + self._substep_eligible_s,
            self.latest["sustained_reaction_s"],
        )
        if (
            duration >= self.model.config["required_sustained_reaction_s"]
            and self._qualified_jar_iron_g / self.model.initial_metal_iron_g
            >= self.model.config["required_jar_conversion_fraction"]
        ):
            self._overall_success = True

    def step_substep_events(self, scene, dt, sim_time_s):
        if not self._sample_dropped:
            self._sample_dropped = check_substep_min_z(scene, ("fixture",), 0.65, dt) is not None
        if not self._sample_dropped and "open_jar" not in self._subtask_completed_at:
            # Measure seal and displacement together before the lid can reseat.
            self._observe_jar_opening(scene.read_substep_state(("jar", "lid"), dt, sim_time_s))
        if not self._sample_dropped:
            self._observe_reaction_substep(scene, dt, sim_time_s)

    def begin_score_window(self, length):
        """Batch one union substep read and reduce the latches once per 20 Hz tick."""
        if self._sample_dropped:
            return None
        from ruabench.task.shared.scoring.score_window import ScoreWindow

        return ScoreWindow(self, length, self._read_reaction_frame, self._reaction_window)

    def _read_reaction_frame(self, scene, dt, now):
        """Read only the entities this substep can consume, never the scene itself."""
        if self._sample_dropped:
            return None
        position = substep_local_position(scene, "fixture", dt)
        if position is not None and position[2] < 0.65:
            return True, None
        read_state = getattr(scene, "read_substep_state", None)
        if read_state is None:
            return False, None
        need_open = "open_jar" not in self._subtask_completed_at
        need_reaction = (
            not self._overall_success and self._prepared and self._retrieval["extracted"]
        )
        if need_reaction:
            names = ("fixture", "jar", "lid", "lamp")
        elif need_open:
            names = ("fixture", "jar", "lid")
        else:
            return False, None
        return False, read_state(names, dt, now)

    def _reaction_window(self, frames, dt):
        """Replay the drop/open/reaction latches in physical substep order."""
        for dropped, state in frames:
            if self._sample_dropped:
                return
            if dropped:
                self._sample_dropped = True
                continue
            if state is None:
                continue
            entities = state["entities"]
            if (
                "open_jar" not in self._subtask_completed_at
                and "jar" in entities
                and "lid" in entities
            ):
                # Measure seal and displacement together before the lid can reseat.
                self._observe_jar_opening(state)
            if (
                not self._overall_success
                and self._prepared
                and self._retrieval["extracted"]
                and "lamp" in entities
            ):
                self._observe_reaction_substep(None, dt, state["sim_time_s"], state=state)

    def verify(self, state, checked):
        if self._acid_severed:
            return TaskStatus.FAILURE, "acid_severed_wire"
        if (
            self.latest["iron_remaining_g"] + self._qualified_jar_iron_g
            < self.model.initial_metal_iron_g
            * self.model.config["required_jar_conversion_fraction"]
        ):
            return TaskStatus.FAILURE, "irreversible_insufficient_metal"
        if (
            getattr(self, "_sample_dropped", False)
            or state["entities"]["fixture"]["position"][2] < 0.65
        ):
            return TaskStatus.FAILURE, "sample_dropped"
        if state["sim_time_s"] > self.config.timeout_s:
            return TaskStatus.FAILURE, "preparation_or_reaction_target_not_reached"
        if self._overall_success and self._retrieval["extracted"]:
            return TaskStatus.SUCCESS, "same_wire_prepared_and_sustained_oxidation"
        if state["sim_time_s"] == self.config.timeout_s:
            return TaskStatus.FAILURE, "preparation_or_reaction_target_not_reached"
        return TaskStatus.RUNNING, ""
