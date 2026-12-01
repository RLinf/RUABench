import math
from copy import copy
from dataclasses import asdict, dataclass, fields, replace
from math import floor, isfinite, pi
from random import Random

import cv2
import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.assets import asset_root
from rbench.env.scene.scene_types import VisualCommand
from rbench.motion.types import Pose
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.background_clutter import lab_background_clutter
from rbench.task.shared.process import ProcessTask as ProcessTask
from rbench.task.shared.sampling import sample_tabletop_layout
from rbench.task.shared.scoring import reset_scoring, scored_evaluation

__all__ = [
    "Config",
    "ManualFoamModel",
    "ManualSyringeInvalidError",
    "POSITION_RESOLUTION_M",
    "Process",
    "SEGMENTS",
    "Task",
    "vessel_visual_commands",
]

# Engineering foam-control model with conserved active/inactive antifoam.
#
# Phenomenological rates are task parameters, not a fit to a named cell culture.
# State amounts are ppm-equivalents relative to the initial working volume.
# Real diluted-solution volume is tracked, and concentration includes dilution.
#


@dataclass(frozen=True)
class Config:
    completion_mode: str = "legacy"
    observation_window_s: float = 30.0
    duration_s: float = 600.0
    handoff_s: float = 30.0
    timeout_s: float = 720.0
    dose_response_tail_s: float = 60.0
    initial_foam_mm: float = 38.0
    exhaust_height_mm: float = 94.0
    reference_height_mm: float = 56.0
    foam_generation_mm_s: float = 1.2
    drainage_s_inv: float = 0.006
    collapse_s_inv_per_ppm: float = 0.008
    activity_loss_s_inv: float = 0.4
    initial_do_fraction: float = 0.35
    do_min_fraction: float = 0.30
    kla0_s_inv: float = 0.012
    kla_floor_ratio: float = 0.15
    kla_scale_ppm: float = 1.0
    inactive_kla_weight: float = 0.0
    aeration_factor: float = 0.8
    oxygen_uptake_s_inv: float = 0.0136
    do_max_fraction: float = 0.50
    minimum_foam_mm: float = 1.5
    load_seed: int = 0
    load_amplitude: float = 0.06
    load_interval_s: tuple[float, float] = (20.0, 35.0)
    mixing_tau_s: float = 0.5
    probe_tau_s: float = 5.0
    initial_liquid_ml: float = 584.060497
    liquid_area_mm2: float = math.pi * 57.0**2
    stock_ml: float = 1.8
    dose_equivalent_ppm_per_ml: float = 16.666666666666668
    pulse_ml: float = 0.15
    pulse_flow_ml_s: float = 0.075
    observe_wait_s: float = 1.0
    expert_motion_delay_s: float = 9.0
    expert_flow_ml_s: float = 0.39
    expert_trigger_fraction: float = 0.43
    expert_max_pulse_ml: float = 4.0
    expert_pulse_resolution_ml: float = 0.25

    def __post_init__(self):
        if not 0 <= self.do_min_fraction < self.do_max_fraction < 1:
            raise ValueError("DO limits must satisfy 0 <= minimum < maximum < 1")
        if (
            not 0 <= self.load_amplitude < 1
            or not 0 < self.load_interval_s[0] <= self.load_interval_s[1]
        ):
            raise ValueError("aeration load needs a bounded amplitude and positive time intervals")
        if not 0 < self.minimum_foam_mm < self.exhaust_height_mm:
            raise ValueError("minimum visible foam must fit inside the bottle")
        positive = (
            self.kla0_s_inv,
            self.aeration_factor,
            self.oxygen_uptake_s_inv,
            self.drainage_s_inv,
            self.mixing_tau_s,
            self.probe_tau_s,
            self.kla_scale_ppm,
            self.initial_liquid_ml,
            self.liquid_area_mm2,
        )
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("gas-contact rates, time constants and volumes must be positive")
        if not 0 < self.kla_floor_ratio <= 1 or not 0 <= self.inactive_kla_weight <= 1:
            raise ValueError("gas-contact and residual weights must lie in their unit intervals")
        if self.completion_mode not in {"legacy", "fixed_observation", "continuous_control"}:
            raise ValueError("unknown foam completion mode")
        if self.completion_mode == "fixed_observation" and not (
            0 < self.observation_window_s < self.duration_s
        ):
            raise ValueError("fixed observation window must fit inside the run")


class Process:
    def __init__(self, config=Config()):
        self.config = config
        self.time = 0.0
        self.pending = self.active = self.inactive = 0.0
        self.delivered_ml = 0.0
        self.do = config.initial_do_fraction
        self.measured_do = self.do
        self.last_dose_s = None
        self.handoff_elapsed = 0.0
        self.events = {}
        self.done = False
        self.success = False
        rng = Random(f"{config.load_seed}:R-FOAM-01:aeration")
        self._load_schedule = [(0.0, rng.uniform(-1.0, 1.0))]
        while self._load_schedule[-1][0] < config.duration_s + config.timeout_s:
            self._load_schedule.append(
                (
                    self._load_schedule[-1][0] + rng.uniform(*config.load_interval_s),
                    rng.uniform(-1.0, 1.0),
                )
            )
        self._load_index = 0
        self.max_foam_mm = self.foam_mm
        self.min_do = self.do
        self.max_mass_error = 0.0
        self.min_displayed_do_percent = self.displayed_do_percent

    @property
    def displayed_do_percent(self):
        return round(1000 * self.measured_do) / 10

    def transfer_rate(self):
        c = self.config
        dilution = 1 + self.delivered_ml / c.initial_liquid_ml
        burden = (self.active + c.inactive_kla_weight * self.inactive) / dilution
        return (
            self.aeration_load()
            * c.aeration_factor
            * c.kla0_s_inv
            * (c.kla_floor_ratio + (1 - c.kla_floor_ratio) * math.exp(-burden / c.kla_scale_ppm))
        )

    @property
    def foam_mm(self):
        """Task-defined DO indicator; this is not a physical foam/DO law."""
        c = self.config
        reading = self.displayed_do_percent / 100
        if reading < c.do_min_fraction:
            return 0.0
        fraction = min(1.0, (reading - c.do_min_fraction) / (c.do_max_fraction - c.do_min_fraction))
        added_mm = self.delivered_ml * 1000 / c.liquid_area_mm2
        headspace = max(0.0, c.exhaust_height_mm - added_mm)
        return min(headspace, c.minimum_foam_mm + fraction * (headspace - c.minimum_foam_mm))

    def aeration_load(self):
        while (
            self._load_index + 2 < len(self._load_schedule)
            and self.time > self._load_schedule[self._load_index + 1][0]
        ):
            self._load_index += 1
        left, right = self._load_schedule[self._load_index : self._load_index + 2]
        phase = min(1.0, max(0.0, (self.time - left[0]) / (right[0] - left[0])))
        blend = (1 - math.cos(math.pi * phase)) / 2
        return 1 + self.config.load_amplitude * (left[1] + blend * (right[1] - left[1]))

    def do_rate(self):
        c = self.config
        dilution = 1 + self.delivered_ml / c.initial_liquid_ml
        return self.transfer_rate() * (1 - self.do) - c.oxygen_uptake_s_inv / dilution

    def predict_dose(self, volume_ml, delay_s, flow_ml_s, horizon_s=25.0):
        """Forecast a bounded control horizon without changing live state."""
        model = copy(self)
        start = self.time + delay_s
        stop = start + volume_ml / flow_ml_s
        minimum = maximum = model.do
        end = min(model.config.duration_s, model.time + horizon_s)
        while model.time < end - 1e-9:
            dt = min(0.10, end - model.time)
            dose = flow_ml_s * max(0.0, min(model.time + dt, stop) - max(model.time, start))
            model._integrate(dt, dose, True, True, False)
            minimum, maximum = min(minimum, model.do), max(maximum, model.do)
        return minimum, maximum

    def advance(
        self,
        dt,
        delivered_ml=0.0,
        *,
        aeration=True,
        probe_present=True,
        pump_busy=False,
        withdrawn=False,
    ):
        if self.done:
            return
        if not math.isfinite(dt) or dt <= 0 or delivered_ml < 0 or not math.isfinite(delivered_ml):
            raise ValueError("non-finite or negative physical sample")
        if self.delivered_ml + delivered_ml > self.config.stock_ml + 1e-7:
            raise ValueError("physical displacement exceeds configured stock")
        if self.config.completion_mode in {"fixed_observation", "continuous_control"}:
            end = min(self.time + dt, self.config.duration_s)
            window = (
                self.config.duration_s
                if self.config.completion_mode == "continuous_control"
                else self.config.duration_s - self.config.observation_window_s
            )
            rate = delivered_ml / dt
            # Fixed boundaries are split explicitly: no integration step can
            # extend observation beyond the declared deadline.
            while not self.done and self.time < end - 1e-10:
                boundary = window if self.time < window - 1e-10 else self.config.duration_s
                step = min(0.1, end - self.time, boundary - self.time)
                self._fixed_safety(withdrawn)
                if self.done:
                    break
                if (
                    self.config.completion_mode == "fixed_observation"
                    and self.time >= window - 1e-10
                    and rate > 0
                ):
                    self.events.setdefault("dosing_in_observation_window", self.time)
                self._step(step, rate * step, aeration, probe_present, pump_busy)
                self._fixed_safety(withdrawn)
            if abs(self.time - self.config.duration_s) < 1e-8:
                self.time = self.config.duration_s
                self.done = True
                self.success = not self.events
            return
        # Integrate on a bounded process step even if a caller supplies a long interval.
        n = max(1, math.ceil(dt / 0.1))
        for _ in range(n):
            self._step(dt / n, delivered_ml / n, aeration, probe_present, pump_busy)
            if self.done:
                break

    def _step(self, dt, dose, aeration, probe_present, pump_busy):
        if not aeration:
            self.events.setdefault("aeration_stopped", self.time)
        if not probe_present:
            self.events.setdefault("probe_unavailable", self.time)
        self._integrate(dt, dose, aeration, probe_present, pump_busy)

    def _integrate(self, dt, dose, aeration, probe_present, pump_busy):
        c = self.config
        self.delivered_ml += dose
        self.pending += dose * c.dose_equivalent_ppm_per_ml
        if dose > 1e-10:
            self.last_dose_s = self.time + dt
        mixed = self.pending * (-math.expm1(-dt / c.mixing_tau_s))
        self.pending -= mixed
        self.active += mixed
        # Interfacial activity loss: material transfers to I, never disappears.
        exhausted = self.active * (-math.expm1(-dt * c.activity_loss_s_inv)) if aeration else 0.0
        self.active -= exhausted
        self.inactive += exhausted
        dilution = 1 + self.delivered_ml / c.initial_liquid_ml
        transfer = self.transfer_rate() if aeration else 0.0
        uptake = c.oxygen_uptake_s_inv / dilution
        if transfer:
            eq = 1 - uptake / transfer
            self.do = max(0.0, eq + (self.do - eq) * math.exp(-transfer * dt))
        else:
            self.do = max(0.0, self.do - uptake * dt)
        if probe_present:
            if c.completion_mode in {"fixed_observation", "continuous_control"}:
                self.measured_do = self.do
            else:
                self.measured_do = self.do + (self.measured_do - self.do) * math.exp(
                    -dt / c.probe_tau_s
                )
        self.time += dt
        self.max_foam_mm = max(self.max_foam_mm, self.foam_mm)
        self.min_do = min(self.min_do, self.do)
        self.min_displayed_do_percent = min(
            self.min_displayed_do_percent, self.displayed_do_percent
        )
        expected = self.delivered_ml * c.dose_equivalent_ppm_per_ml
        self.max_mass_error = max(
            self.max_mass_error, abs(expected - self.pending - self.active - self.inactive)
        )
        foam_top = self.foam_mm + self.delivered_ml * 1000 / c.liquid_area_mm2
        if c.completion_mode in {"fixed_observation", "continuous_control"}:
            return
        if foam_top >= c.exhaust_height_mm:
            self.events.setdefault("exhaust_wetted", self.time)
        if self.do < c.do_min_fraction:
            self.events.setdefault("oxygen_below_requirement", self.time)
        # Public finite handoff; no hidden infinite-future equilibrium criterion.
        tail_clear = (
            self.last_dose_s is None or self.time - self.last_dose_s >= c.dose_response_tail_s
        )
        ready = (
            self.time >= c.duration_s
            and tail_clear
            and self.pending < 0.01
            and not pump_busy
            and foam_top < c.exhaust_height_mm
            and self.do >= c.do_min_fraction
        )
        self.handoff_elapsed = self.handoff_elapsed + dt if ready else 0.0
        if self.events:
            self.done = True
        elif self.handoff_elapsed >= c.handoff_s - 1e-8:
            self.done = True
            self.success = True
        elif self.time >= c.timeout_s - 1e-8:
            self.events.setdefault("handoff_timeout", self.time)
            self.done = True

    def _fixed_safety(self, withdrawn):
        c = self.config
        shown = self.displayed_do_percent
        if shown >= 100 * c.do_max_fraction:
            self.events.setdefault("foam_overflow", self.time)
        if shown < 100 * c.do_min_fraction:
            self.events.setdefault("oxygen_below_requirement", self.time)
        window = c.duration_s - c.observation_window_s
        if (
            c.completion_mode == "fixed_observation"
            and self.time >= window - 1e-10
            and not withdrawn
        ):
            self.events.setdefault(
                "hand_not_withdrawn_in_observation_window", max(window, self.time)
            )
        if self.events:
            self.done = True
            self.success = False

    def observe(self):
        return dict(
            time_s=self.time,
            foam_mm=self.foam_mm,
            foam_top_mm=self.foam_mm + self.delivered_ml * 1000 / self.config.liquid_area_mm2,
            measured_do_percent=(
                self.displayed_do_percent
                if self.config.completion_mode in {"fixed_observation", "continuous_control"}
                else 100 * self.measured_do
            ),
            delivered_ml=self.delivered_ml,
        )

    def truth(self):
        return dict(
            **self.observe(),
            do_percent=100 * self.do,
            pending_ppm_equiv=self.pending,
            active_ppm_equiv=self.active,
            inactive_ppm_equiv=self.inactive,
            kla_per_hour=3600 * self.transfer_rate(),
            aeration_load=self.aeration_load(),
            do_rate_percent_s=100 * self.do_rate(),
            handoff_elapsed_s=self.handoff_elapsed,
            done=self.done,
            success=self.success,
            events=dict(self.events),
        )

    def result(self):
        return dict(
            success=self.success,
            done=self.done,
            time_s=self.time,
            events=dict(self.events),
            dose_ml=self.delivered_ml,
            min_do_percent=(
                self.min_displayed_do_percent
                if self.config.completion_mode in {"fixed_observation", "continuous_control"}
                else 100 * self.min_do
            ),
            max_foam_mm=self.max_foam_mm,
            max_mass_error_ppm_equiv=self.max_mass_error,
            config=asdict(self.config),
        )


# Foam envelope, liquid displacement and DO LCD driven by the process state.


SEGMENTS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
_DISPLAY_BACKGROUND = (0.94, 0.97, 0.97)
_DISPLAY_FOREGROUND = (0.005, 0.008, 0.01)


_DISPLAY_OCCLUSION_TOLERANCE = 32
_DYNAMIC_CAMERA_VIEWS = frozenset({"wrist", "wrist_batch"})


class _FoamDisplay:
    """Compose this task's DO digits on static meter surfaces without per-frame seg readback.

    ``foam_meter`` is static in the scene and faces the static external camera. Attaching
    ``instance_id_segmentation_fast`` permanently forces a ~12-16 ms/frame GPU->CPU readback
    on both views. Instead, we capture the compact meter ROI masks and neutral screen
    reference RGB once on the initial frame of each episode, immediately detach the
    Replicator annotator, and composite active digits on the small ROI with an RGB-drift
    occlusion guard.
    """

    def __init__(self, root_path, episode_id=None):
        self.root_path = root_path.rstrip("/") + "/"
        self.episode_id = episode_id
        self.parts = frozenset(
            {"screen"}
            | {f"do_digit{index}_{segment}" for index in range(3) for segment in "abcdefg"}
        )
        self.active_parts = frozenset()
        self.color_ratio = np.asarray(_DISPLAY_FOREGROUND, dtype=np.float32) / np.asarray(
            _DISPLAY_BACKGROUND, dtype=np.float32
        )
        self._annotators = {}
        self._cache = {}
        self._alpha_cache = {}

    def snapshot(self):
        return {
            "factory": f"{__name__}:_FoamDisplay",
            "config": {"root_path": self.root_path, "episode_id": self.episode_id},
            "state": {"active_parts": sorted(self.active_parts)},
        }

    def update_state(self, state):
        self.active_parts = frozenset(state["active_parts"])

    def attach(self, render_products):
        import omni.replicator.core as rep

        self._cache.clear()
        self._alpha_cache.clear()
        for view, paths in render_products.items():
            if view in _DYNAMIC_CAMERA_VIEWS:
                continue
            annotator = rep.AnnotatorRegistry.get_annotator(
                "instance_id_segmentation_fast", init_params={"colorize": False}, device="cpu"
            )
            annotator.attach(paths)
            self._annotators[view] = (annotator, paths)

    def process(self, view, rgb):
        cached = self._cache.get(view)
        if cached is not None:
            self._apply_cached_view(rgb, cached)
            return
        entry = self._annotators.get(view)
        if entry is None:
            return
        annotator, paths = entry
        packet = annotator.get_data()
        if not isinstance(packet, dict) or not getattr(packet.get("data"), "size", 0):
            raise RuntimeError("foam display visibility data is unavailable")
        ids = np.asarray(packet["data"])
        labels = packet.get("info", {}).get("idToLabels", {})
        if rgb.ndim == 4:
            # Match the segmentation atlas to the RGB tiles for this render product.
            height, width = rgb.shape[1:3]
            if ids.ndim == 3 and ids.shape[-1] == 1:
                ids = ids[..., 0]
            if ids.ndim != 2 or ids.shape[1] % width or ids.shape[0] % height:
                raise ValueError("foam display segmentation atlas does not match RGB tiles")
            columns = ids.shape[1] // width
            if ids.shape[0] // height * columns < len(rgb):
                raise ValueError("foam display segmentation atlas has too few tiles")
            cached_entries = []
            for index, image in enumerate(rgb):
                row, column = divmod(index, columns)
                tile = ids[row * height : (row + 1) * height, column * width : (column + 1) * width]
                cached_entries.append(self._build_cache_entry(image, tile, labels))
            cached = tuple(cached_entries)
        else:
            cached = self._build_cache_entry(rgb, ids.reshape(rgb.shape[:2]), labels)
        self._cache[view] = cached
        annotator.detach(paths)
        del self._annotators[view]
        self._apply_cached_view(rgb, cached)

    def close(self):
        for annotator, paths in self._annotators.values():
            annotator.detach(paths)
        self._annotators.clear()
        self._cache.clear()
        self._alpha_cache.clear()

    def _build_cache_entry(self, rgb, instance_ids, labels):
        part_to_ids = {}
        for key, path in labels.items():
            if not isinstance(path, str) or not path.startswith(self.root_path):
                continue
            part = path[len(self.root_path) :].split("/", 1)[0]
            if part in self.parts:
                part_to_ids.setdefault(part, []).append(int(key))
        if not part_to_ids:
            return None
        visible_ids = [item for ids_list in part_to_ids.values() for item in ids_list]
        visible_mask = np.isin(instance_ids, visible_ids)
        ys, xs = np.nonzero(visible_mask)
        if ys.size == 0:
            return None
        height, width = instance_ids.shape
        y0 = max(0, int(ys.min()) - 2)
        y1 = min(height, int(ys.max()) + 3)
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(width, int(xs.max()) + 3)
        ids_roi = instance_ids[y0:y1, x0:x1]
        visible_roi = visible_mask[y0:y1, x0:x1]
        ref_rgb = rgb[y0:y1, x0:x1].astype(np.int16).copy()
        part_masks = {
            part: np.isin(ids_roi, ids_list)
            for part, ids_list in part_to_ids.items()
            if part != "screen"
        }
        return (y0, y1, x0, x1, visible_roi, part_masks, ref_rgb)

    def _apply_cached_view(self, rgb, cached):
        if rgb.ndim == 4:
            for image, entry in zip(rgb, cached):
                self._apply_cached(image, entry)
        else:
            self._apply_cached(rgb, cached)

    def _apply_cached(self, rgb, entry):
        if entry is None or not self.active_parts:
            return
        y0, y1, x0, x1, visible_roi, part_masks, ref_rgb = entry
        cache_key = (id(entry), self.active_parts)
        alpha = self._alpha_cache.get(cache_key)
        if alpha is None:
            segment_mask = np.zeros(visible_roi.shape, dtype=np.float32)
            has_active = False
            for part in self.active_parts:
                mask = part_masks.get(part)
                if mask is not None:
                    segment_mask[mask] = 1.0
                    has_active = True
            if not has_active:
                return
            # Soften glyph edges while leaving foreground occluders untouched.
            alpha = cv2.GaussianBlur(segment_mask, (3, 3), 0.35)
            alpha[~visible_roi] = 0
            if len(self._alpha_cache) >= 256:
                self._alpha_cache.clear()
            self._alpha_cache[cache_key] = alpha
        roi = rgb[y0:y1, x0:x1]
        unoccluded = np.max(np.abs(roi.astype(np.int16) - ref_rgb), axis=-1) <= (
            _DISPLAY_OCCLUSION_TOLERANCE
        )
        changed = (alpha > 0) & unoccluded
        if not np.any(changed):
            return
        roi[changed] = (
            np.rint(
                roi[changed].astype(np.float32)
                * (1 - alpha[changed, None] * (1 - self.color_ratio))
            )
            .clip(0, 255)
            .astype(np.uint8)
        )


def vessel_visual_commands(self):
    commands = []
    c = self.model.config
    process = self.model.process
    specs = self._visual_specs
    reactor = specs["reactor"]["parameters"]
    parts = {p["name"]: p for p in reactor.get("parts", ())}
    visual = reactor.get("foam_visual", {})
    geometry = reactor.get("foam_geometry", {})
    original_surface = self._liquid["surface_z_m"]
    surface = original_surface
    area = geometry.get(
        "liquid_surface_area_m2", visual.get("liquid_area_m2", 0.009503317777109125)
    )
    surface += self.model.metered_ml * 1e-6 / area
    height = max(0.0001, min(c.exhaust_height_mm + 5, process.foam_mm) / 1000)
    body = geometry.get("foam_body_part", visual.get("body_part", "foam_body"))
    if body in parts:
        p = parts[body]
        base_height = visual.get("body_base_height_m", 2 * p["half_size"][2])
        commands.append(
            VisualCommand(
                "reactor",
                body,
                scale=(1, 1, height / base_height),
                translation=(p["position"][0], p["position"][1], surface + height / 2),
            )
        )
    for item in geometry.get("beads", visual.get("bubble_parts", ())):
        name = item["name"]
        p = parts[name]
        z = surface + height + item.get("surface_offset_m", -0.0015)
        commands.append(
            VisualCommand("reactor", name, translation=(p["position"][0], p["position"][1], z))
        )
    # An actual liquid addition moves the liquid surface by its real volume.
    added_liquid = geometry.get("added_liquid_part", "foam_added_liquid")
    if added_liquid in parts:
        p = parts[added_liquid]
        base_height = 2 * p["half_size"][2]
        added_height = self.model.metered_ml * 1e-6 / area
        commands.append(
            VisualCommand(
                "reactor",
                added_liquid,
                scale=(1, 1, max(1e-5, added_height / base_height)),
                translation=(
                    p["position"][0],
                    p["position"][1],
                    original_surface + added_height / 2,
                ),
                opacity=geometry.get("liquid_opacity", 0.9) if added_height > 0 else 0.0,
            )
        )
    panel_id = next(name for name in ("foam_meter", "culture_lamp", "instrument") if name in specs)
    panel_parts = {p["name"] for p in specs[panel_id]["parameters"].get("parts", ())}
    number = f"{max(0, min(999, round(process.displayed_do_percent * 10))):03d}"
    if getattr(self, "_display_number", None) is None:
        # Neutral segment surfaces keep numeric changes out of DLAA scene history.
        for index in range(3):
            for segment in "abcdefg":
                name = f"do_digit{index}_{segment}"
                if name in panel_parts:
                    commands.append(
                        VisualCommand(
                            panel_id,
                            name,
                            color=_DISPLAY_BACKGROUND,
                            scale=(1.05, 1.5, 1) if segment in "adg" else (1.5, 1, 1),
                            opacity=1.0,
                            roughness=1.0,
                        )
                    )
        if "screen" in panel_parts:
            commands.append(
                VisualCommand(panel_id, "screen", color=_DISPLAY_BACKGROUND, roughness=1.0)
            )
        if "do_decimal" in panel_parts:
            commands.append(
                VisualCommand(
                    panel_id,
                    "do_decimal",
                    scale=(1.4, 1.4, 1),
                    color=_DISPLAY_FOREGROUND,
                    roughness=1.0,
                )
            )
    self._display_number = number
    if "busy_lamp" in panel_parts:
        commands.append(
            VisualCommand(
                panel_id,
                "busy_lamp",
                color=(0.95, 0.55, 0.08) if self.model.busy else (0.09, 0.11, 0.10),
            )
        )
    return tuple(commands)


# R-FOAM-01: contact-driven antifoam dosing over a configured observation interval.


POSITION_RESOLUTION_M = 1e-6


class ManualSyringeInvalidError(RuntimeError):
    """The device left its supported physical regime; this run cannot be scored."""

    def __init__(self, model):
        self.reason = model.failure
        self.evidence = model.observe()
        super().__init__(
            f"infra_invalid: {self.reason}; actual_q_m={model.actual_q:.9f}; "
            f"metered_ml={model.metered_ml:.9f}"
        )


class ManualFoamModel:
    def __init__(self, config, syringe):
        self.config = config
        self.process = Process(config)
        bore = syringe.get("bore_diameter_m", 0.00729)
        if not isfinite(bore) or bore <= 0:
            raise ValueError("manual syringe bore must be finite and positive")
        self.area_m2 = pi * (bore / 2) ** 2
        self.initial_q = 0.0
        self.actual_q = self.high_water_q = 0.0
        self.metered_ml = 0.0
        self.travel_m = config.stock_ml * 1e-6 / self.area_m2
        self.busy = False
        self.failure = None
        self.unforced_travel_m = 0.0
        self.stroke_count = 0
        self.device_events = []
        self.hand_withdrawn = False
        self.minimum_tip_clearance_m = None

    @property
    def time(self):
        return self.process.time

    def advance(self, dt, sample):
        if self.process.done or self.failure:
            return
        q = sample["pump_q_m"]
        contact = sample.get("hand_contact", False)
        if not isfinite(q) or q < -0.0002 or q > self.travel_m + 0.0002:
            raise ValueError("manual syringe outside configured physical travel")
        previous_high_water = self.high_water_q
        self.actual_q = q
        measured = floor((max(0, min(self.travel_m, q)) + 1e-12) / POSITION_RESOLUTION_M)
        self.high_water_q = max(self.high_water_q, measured * POSITION_RESOLUTION_M)
        volume = min(self.config.stock_ml, self.high_water_q * self.area_m2 * 1e6)
        delivered = max(0, volume - self.metered_ml)
        self.metered_ml = volume
        if contact:
            self.unforced_travel_m = 0.0
        else:
            self.unforced_travel_m += self.high_water_q - previous_high_water
        if self.high_water_q - q > 0.0002:
            self.failure = "manual_plunger_retraction"
        elif self.unforced_travel_m > 0.0002:
            self.failure = "uncommanded_plunger_motion"
        if contact != self.busy:
            self.device_events.append(
                dict(
                    time_s=self.time,
                    event="contact" if contact else "release",
                    actual_q_m=q,
                    metered_ml=volume,
                )
            )
            if contact:
                self.stroke_count += 1
        self.busy = contact
        self.hand_withdrawn = sample.get("withdrawn", False)
        self.minimum_tip_clearance_m = sample.get("minimum_tip_clearance_m")
        # Even faulty unforced motion is measured, never silently discarded.
        self.process.advance(
            dt,
            delivered,
            aeration=sample.get("aeration", True),
            probe_present=sample.get("probe_present", True),
            pump_busy=contact or delivered > 0,
            withdrawn=self.hand_withdrawn,
        )
        if self.failure:
            self.device_events.append(
                dict(time_s=self.time, event=self.failure, actual_q_m=q, metered_ml=volume)
            )

    def observe(self):
        return dict(
            **self.process.truth(),
            kind="foam_manual",
            metered_ml=self.metered_ml,
            pump_actual_q_m=self.actual_q,
            pump_high_water_q_m=self.high_water_q,
            pump_busy=self.busy,
            stroke_count=self.stroke_count,
            last_dose_completed_s=self.process.last_dose_s,
            device_events=list(self.device_events),
            device_failure=self.failure,
            remaining_stock_ml=self.config.stock_ml - self.metered_ml,
            hand_withdrawn=self.hand_withdrawn,
            minimum_tip_clearance_m=self.minimum_tip_clearance_m,
        )


class Task(ProcessTask):
    """A passive manual syringe with visible foam/oxygen constraints."""

    task_id = "R-FOAM-01"
    config_fields = ProcessTask.config_fields | {
        "apparatus_layout",
        "liquid_depth_range_mm",
        "initial_do_range",
    }
    instruction = (
        "Keep dissolved oxygen at or above 30% and below 50% for 120 seconds "
        "by dosing the manual antifoam syringe. Foam height follows the DO reading."
    )

    def __init__(self, config):
        ProcessTask.__init__(self, config)
        self.sample_episode(self.configured_seed)
        self._visual_specs = {
            e["entity_id"]: e for e in OmegaConf.to_container(config.entities, resolve=True)
        }
        self.syringe = self._visual_specs["reactor"]["parameters"].get("manual_syringe", {})
        c = self.model.config
        self.instruction = (
            f"Run this aerated culture for exactly {c.duration_s:g} seconds. Throughout the run, "
            f"keep the DO meter in [{100 * c.do_min_fraction:g}%, {100 * c.do_max_fraction:g}%). "
            "Foam grows uniformly from a thin surface layer at the lower limit to the lid at the upper limit. "
            f"Push the upright syringe to add diluted antifoam; the syringe holds {c.stock_ml:g} mL. "
            f"About {c.pulse_ml:g} mL is a reference addition, not an automatic dose. Actual plunger travel determines delivery. "
            "Wait for mixing and watch how foam and oxygen respond. More antifoam suppresses foam more strongly but can reduce oxygen transfer. "
            "Do not pull the plunger back or refill it. "
            "Keep adjusting throughout the run as needed. The run ends at the stated time, without an extra waiting period."
        )

    @reset_scoring
    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.sampled = {"seed": seed}
        self.occupied_xy_m = ()
        layout = self.config.get("apparatus_layout")
        if layout is None:
            return
        rng = Random(f"{seed}:{self.task_id}:apparatus")
        side = rng.choice(("left", "right"))
        syringe_side = rng.choice(("left", "right"))
        if syringe_side == "right":
            self.definitions = self._swap_syringe_and_meter(layout)
        group = {
            "entities": layout.entities,
            "x_m": layout.x_m,
            "y_m": layout.y_m[side],
            "bounds_xy_m": layout.bounds_xy_m[syringe_side],
        }
        self.definitions, offsets, self.occupied_xy_m = sample_tabletop_layout(
            self.definitions, (group,), rng
        )
        self.sampled.update(
            apparatus_side=side, syringe_side=syringe_side, apparatus_offsets_xy_m=offsets
        )

    def _swap_syringe_and_meter(self, layout):
        reactor_overlay = asset_root() / layout.right_syringe_usd
        shifts = {
            "nutrient_syringe": layout.syringe_swap_y_m,
            "syringe_stand": layout.syringe_swap_y_m,
            "foam_meter": layout.meter_swap_y_m,
        }
        entities = []
        for entity in self.definitions:
            if entity.entity_id == "reactor":
                entity = replace(
                    entity, parameters={**entity.parameters, "usd_path": str(reactor_overlay)}
                )
            if entity.entity_id in shifts:
                x, y, z = entity.position
                entity = replace(entity, position=(x, y + shifts[entity.entity_id], z))
            entities.append(entity)
        return tuple(entities)

    def background_clutter_spec(self):
        spec = super().background_clutter_spec()
        if self.config.get("apparatus_layout") is None:
            return spec
        return lab_background_clutter(spec, self.occupied_xy_m)

    def liquid_state(self, seed):
        params = next(e for e in self.config.entities if e["entity_id"] == "reactor")["parameters"]
        geometry = params["foam_geometry"]
        parts = {p["name"]: p for p in params["parts"]}
        floor = geometry["liquid_floor_z_m"]
        full = parts["lid"]["position"][2] - parts["lid"]["half_size"][2]
        low, high = self.config.get("liquid_depth_range_mm", (55.0, 75.0))
        low = max(float(low), 1000 * (geometry["do_probe_tip_m"][2] + 0.010 - floor))
        high = min(float(high), 1000 * (full - 0.070 - floor))
        if low > high:
            raise ValueError("liquid range cannot immerse the DO probe and retain foam headspace")
        depth = Random(f"{seed}:R-FOAM-01:liquid").uniform(low, high)
        surface = floor + depth / 1000
        volume = (
            geometry["working_volume_ml"]
            + (surface - geometry["liquid_top_z_m"]) * geometry["liquid_surface_area_m2"] * 1e6
        )
        return dict(
            depth_mm=depth,
            surface_z_m=surface,
            full_z_m=full,
            volume_ml=volume,
            reference_volume_ml=geometry["working_volume_ml"],
        )

    def create_model(self, seed=0):
        params = next(e for e in self.config.entities if e["entity_id"] == "reactor")["parameters"]
        self._liquid = self.liquid_state(seed)
        geometry = params["foam_geometry"]
        overrides = dict(params.get("foam_process_config", {}))
        overrides["initial_liquid_ml"] = self._liquid["volume_ml"]
        overrides["liquid_area_mm2"] = geometry["liquid_surface_area_m2"] * 1e6
        overrides["exhaust_height_mm"] = 1000 * (
            self._liquid["full_z_m"] - self._liquid["surface_z_m"]
        )
        overrides["load_seed"] = seed
        low_do, high_do = map(float, self.config.get("initial_do_range", (0.35, 0.40)))
        if not Config.do_min_fraction < low_do <= high_do < Config.do_max_fraction:
            raise ValueError("initial DO range must lie inside the safe interval")
        overrides["initial_do_fraction"] = Random(f"{seed}:R-FOAM-01:initial-do").uniform(
            low_do, high_do
        )
        overrides["dose_equivalent_ppm_per_ml"] = (
            overrides.get("dose_equivalent_ppm_per_ml", Config.dose_equivalent_ppm_per_ml)
            * self._liquid["reference_volume_ml"]
            / self._liquid["volume_ml"]
        )
        valid = {f.name for f in fields(Config)}
        if set(overrides) - valid:
            raise ValueError("unknown foam process parameter")
        return ManualFoamModel(Config(**overrides), params.get("manual_syringe", {}))

    def validate_config(self):
        ProcessTask.validate_config(self)
        if self.model.config.completion_mode not in {"fixed_observation", "continuous_control"}:
            raise ValueError("R-FOAM-01 requires a timed control interval")
        if self.config.button_ids or self.config.work_ids or self.config.process_rate != 1:
            raise ValueError(
                "manual foam task uses direct syringe contact without buttons/workpieces"
            )
        p = next(e for e in self.config.entities if e["entity_id"] == "nutrient_syringe")[
            "parameters"
        ]
        if self.syringe.get("slow_press"):
            required = {
                "bore_diameter_m",
                "preload_ml",
                "stock_part",
                "stock_base_height_m",
                "stock_bottom_z_m",
            }
            missing = required - self.syringe.keys()
            if missing:
                raise ValueError(
                    f"slow press requires complete manual_syringe metadata; missing: {sorted(missing)}"
                )
            if abs(self.syringe["preload_ml"] - self.model.config.stock_ml) > 1e-8:
                raise ValueError("slow press preload must match actual process stock")
            if abs(self.syringe["stock_base_height_m"] - self.model.travel_m) > 1e-6:
                raise ValueError("slow press stock visual must match syringe bore and volume")
            if not isfinite(self.syringe["stock_bottom_z_m"]):
                raise ValueError("slow press stock visual needs a finite bottom position")
            parts = {"fixed/" + part["name"] for part in p.get("fixed_parts", ())}
            if self.syringe["stock_part"] not in parts:
                raise ValueError("slow press stock visual must be a declared fixed syringe part")
        if self.model.config.completion_mode in {"fixed_observation", "continuous_control"}:
            for name in ("cap_radius_m", "fingertip_offset_m"):
                value = self.syringe.get(name)
                if value is None or not isfinite(value) or value <= 0:
                    raise ValueError(f"timed control requires physical {name}")
        if tuple(p["axis"]) != (0, 0, -1) or p.get("initial_position_m", 0) != 0:
            raise ValueError("manual syringe must start at zero with downward positive travel")
        if p.get("joint_stiffness", 0) != 0:
            raise ValueError("manual syringe cannot have a powered position drive")
        if abs(p["travel_m"] - self.model.travel_m) > 1e-6:
            raise ValueError("syringe stroke must match bore and actual preloaded volume")

    def sample(self, state, *, detect_presses=False):
        obj = state["entities"]["nutrient_syringe"]
        force = obj.get("contact_force_n") or {}
        result = dict(
            pump_q_m=obj["displacement_m"],
            hand_contact=max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1,
        )
        if self.model.config.completion_mode in {"fixed_observation", "continuous_control"}:
            robot = state["robot"]
            offset = Pose((0, 0, 0), tuple(robot["hand_quaternion"])).apply(
                (0, 0, self.syringe.get("fingertip_offset_m", 0.054))
            )
            cap = obj["handle_position"]
            radius = self.syringe["cap_radius_m"]
            points = [robot[name] for name in ("left_finger_position", "right_finger_position")]
            clearances = []
            for finger in points:
                tip = [finger[i] + offset[i] for i in range(3)]
                radial = ((tip[0] - cap[0]) ** 2 + (tip[1] - cap[1]) ** 2) ** 0.5 - radius
                clearances.append(max(tip[2] - cap[2], radial))
            clearance = min(clearances)
            result.update(
                withdrawn=clearance >= 0.01 and not result["hand_contact"],
                minimum_tip_clearance_m=clearance,
            )
        return result

    def update(self, state, dt):
        self.model.advance(dt, self.sample(state))
        if self.model.failure:
            raise ManualSyringeInvalidError(self.model)
        tick = int(self.model.time * self.config.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        return self.visual_commands()

    def visual_commands(self):
        commands = list(vessel_visual_commands(self))
        reactor = self._visual_specs["reactor"]["parameters"]
        geometry = reactor["foam_geometry"]
        contents = next(p for p in reactor["parts"] if p["name"] == "contents")
        bottom = geometry["contents_lower_z_m"]
        height = self._liquid["surface_z_m"] - bottom
        commands.append(
            VisualCommand(
                "reactor",
                "contents",
                scale=(1, 1, height / (geometry["liquid_top_z_m"] - bottom)),
                translation=(*contents["position"][:2], bottom + height / 2),
            )
        )
        # The previous VENT label is below the new bottle-full boundary.
        for name in ("vent_level_line", "vent_level_label"):
            commands.append(VisualCommand("reactor", name, opacity=0.0))
        p = self._visual_specs["reactor"]["parameters"].get("manual_syringe", {})
        if "stock_part" in p:
            remaining = max(0, self.model.config.stock_ml - self.model.metered_ml)
            height = remaining * 1e-6 / self.model.area_m2
            commands.append(
                VisualCommand(
                    "nutrient_syringe",
                    p["stock_part"],
                    scale=(1, 1, max(1e-6, height / p["stock_base_height_m"])),
                    translation=(*p.get("stock_xy_m", [0, 0]), p["stock_bottom_z_m"] + height / 2),
                    opacity=0.8 if remaining > 1e-5 else 0,
                )
            )
        reactor = self._visual_specs["reactor"]["parameters"]
        geometry = reactor.get("foam_geometry", {})
        if geometry.get("clusters"):
            surface = (
                self._liquid["surface_z_m"]
                + self.model.metered_ml * 1e-6 / geometry["liquid_surface_area_m2"]
            )
            height = max(0.000001, self.model.process.foam_mm / 1000)
            parts = {part["name"]: part for part in reactor["parts"]}
            nominal_full = max(
                layer.get("fixed_bottom_m", 0) + layer["local_z_max_m"] - layer["local_z_min_m"]
                for layer in geometry["clusters"]
            )
            stretch = self.model.config.exhaust_height_mm / 1000 / nominal_full
            for layer in geometry["clusters"]:
                low, high = layer["local_z_min_m"], layer["local_z_max_m"]
                thickness = (high - low) * stretch
                opacity = layer["opacity"]
                if "fixed_bottom_m" in layer:
                    available = max(0.0, height - layer["fixed_bottom_m"] * stretch)
                    scale = min(1.0, available / thickness)
                    bottom = surface + layer["fixed_bottom_m"] * stretch
                    z = bottom - low * scale * stretch
                    opacity *= scale
                elif "top_depth_m" in layer:
                    available = max(0.0, height - layer["top_depth_m"] * stretch)
                    scale = min(1.0, available / thickness)
                    z = surface + available - high * scale * stretch
                    opacity *= scale
                else:
                    scale = min(1.0, height / thickness) if thickness > 0 else 1.0
                    bottom = surface + layer["normalized_height"] * max(
                        0, height - thickness * scale
                    )
                    z = bottom - low * scale * stretch
                position = parts[layer["name"]]["position"]
                commands.append(
                    VisualCommand(
                        "reactor",
                        layer["name"],
                        scale=(1, 1, max(1e-6, scale * stretch)),
                        translation=(*position[:2], z),
                        opacity=opacity
                        if self.model.process.displayed_do_percent
                        >= 100 * self.model.config.do_min_fraction
                        else 0.0,
                    )
                )
        return tuple(commands)

    def _dose_volume(self, state):
        c = self.model.config
        remaining_s = c.duration_s - state["time_s"]
        if remaining_s <= c.expert_motion_delay_s:
            return 0.0
        scale = self._liquid["volume_ml"] / self._liquid["reference_volume_ml"]
        process = self.model.process
        # Re-evaluate at observation cadence, before the visible warning band.
        tick = int(state["time_s"] * 2)
        if getattr(self, "_dose_forecast_tick", None) == tick:
            return self._dose_forecast_volume
        horizon = min(25.0, remaining_s)
        lower, upper = c.do_min_fraction + 0.02, c.do_max_fraction - 0.01
        without = process.predict_dose(0, c.expert_motion_delay_s, c.expert_flow_ml_s, horizon)
        volume = 0.0
        if without[1] >= c.expert_trigger_fraction:
            candidates = []
            count = round(c.expert_max_pulse_ml / c.expert_pulse_resolution_ml)
            available = c.stock_ml - state["metered_ml"]
            for i in range(1, count + 1):
                amount = i * c.expert_pulse_resolution_ml * scale
                if amount > available:
                    break
                minimum, maximum = process.predict_dose(
                    amount, c.expert_motion_delay_s, c.expert_flow_ml_s, horizon
                )
                if lower <= minimum and maximum < upper:
                    candidates.append(
                        (
                            abs(
                                (minimum + maximum) / 2
                                - (c.do_min_fraction + c.do_max_fraction) / 2
                            ),
                            amount,
                        )
                    )
            if candidates:
                volume = min(candidates)[1]
        self._dose_forecast_tick, self._dose_forecast_volume = tick, volume
        return volume

    def expert_targets(self, selector, state, completed, context):
        single = selector == "foam_manual_single_press"
        if selector not in {"foam_manual_dose", "foam_manual_single_press"}:
            return ProcessTask.expert_targets(self, selector, state, completed, context)
        if single and completed:
            return [], True
        p = state["process"]
        if p["done"] or p["device_failure"]:
            return [], True
        c = self.model.config
        last = p["last_dose_completed_s"]
        ready = (
            not p["pump_busy"]
            and (last is None or p["time_s"] - last >= c.observe_wait_s)
            and p["remaining_stock_ml"] > 0.001
        )
        if not ready and not single:
            return [], False
        volume = self._dose_volume(p) if not single else c.pulse_ml
        if volume <= 0 and not single:
            return [], False
        obj = state["entities"]["nutrient_syringe"]
        handle = obj.get("handle_position", obj["position"])
        settings = dict(
            approach_height_m=handle[2]
            + self.syringe.get("fingertip_offset_m", 0.054)
            + 2 * self.syringe.get("withdrawal_clearance_m", 0.010),
            retreat_height_m=handle[2]
            + self.syringe.get("fingertip_offset_m", 0.054)
            + 2 * self.syringe.get("withdrawal_clearance_m", 0.010),
            # Panda finger midpoint is about 54 mm above its contact tips.
            # Limit the planned overtravel to a few mm, then stop on actual dose.
            contact_offset_m=0.050,
            collider_clearance_m=0.001,
        )
        target = min(c.stock_ml, p["metered_ml"] + volume)
        slow = self.syringe.get("slow_press")
        if slow:
            settings = dict(
                approach_height_m=handle[2]
                + self.syringe.get("fingertip_offset_m", 0.054)
                + 2 * self.syringe.get("withdrawal_clearance_m", 0.010),
                retreat_height_m=handle[2]
                + self.syringe.get("fingertip_offset_m", 0.054)
                + 2 * self.syringe.get("withdrawal_clearance_m", 0.010),
                stroke_m=(target - p["metered_ml"]) * 1e-6 / self.model.area_m2,
                **slow,
            )
        return [
            dict(
                key=f"dose:{p['metered_ml']:.6f}",
                target_id="nutrient_syringe",
                target_ml=target,
                settings=settings,
            )
        ], False

    def expert_condition(self, name, state, context, condition):
        if name == "manual_dose_reached":
            p = state["process"]
            volume_bin_ml = POSITION_RESOLUTION_M * self.model.area_m2 * 1e6
            return (
                p["metered_ml"] >= condition["target_ml"] - volume_bin_ml
                or p["done"]
                or bool(p["device_failure"])
            )
        return ProcessTask.expert_condition(self, name, state, context, condition)

    @scored_evaluation
    def evaluate(self, state):
        if self.model.failure:
            raise ManualSyringeInvalidError(self.model)
        r = self.model.process.result()
        metrics = {k: r[k] for k in ("time_s", "dose_ml", "min_do_percent", "max_foam_mm")}
        if not r["done"]:
            return TaskResult(TaskStatus.RUNNING, metrics=metrics)
        if r["success"]:
            return TaskResult(
                TaskStatus.SUCCESS,
                "foam_control_complete"
                if self.model.config.completion_mode == "continuous_control"
                else "foam_fixed_observation_complete",
                metrics,
            )
        return TaskResult(
            TaskStatus.FAILURE, next(iter(r["events"]), "foam_control_failure"), metrics
        )

    @reset_scoring
    def reset(self, context, rng):
        self._display_number = None
        self._dose_forecast_tick = None
        super().reset(context, rng)
        self.sampled["initial_liquid"] = dict(self._liquid)
        self.sampled["initial_do_fraction"] = self.model.config.initial_do_fraction
        for command in self.visual_commands():
            context.get(command.entity_id).apply_visual(command)
        self.frame_processors = (
            _FoamDisplay(context.get("foam_meter").prim_path, episode_id=context.episode_id),
        )
        self.visual_commands_at_capture(None)

    def visual_commands_at_capture(self, state):
        commands = self.visual_commands()
        self.frame_processors[0].active_parts = frozenset(
            f"do_digit{index}_{segment}"
            for index, digit in enumerate(self._display_number)
            for segment in SEGMENTS[int(digit)]
        )
        return commands

    def video_labels(self, state):
        p = state["process"]
        return (
            f"DO={p['measured_do_percent']:.1f}% | safe 30 <= DO < 50 | t={p['time_s']:.1f}/{self.model.config.duration_s:g}s",
            f"Liquid depth={self._liquid['depth_mm']:.1f}mm | actual dose={p['metered_ml']:.3f}mL",
        )
