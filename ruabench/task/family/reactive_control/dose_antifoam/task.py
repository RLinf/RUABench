import math
from dataclasses import asdict, dataclass, fields, replace
from math import floor, isfinite, pi
from random import Random

import cv2
import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import as_range
from ruabench.core.language import instruction_template
from ruabench.core.types import Pose
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.family.reactive_control.dose_antifoam.visuals import (
    apply_cached_meter,
    build_meter_cache_entry,
    foam_vessel_visual_commands,
)
from ruabench.task.shared.background_clutter import lab_background_clutter
from ruabench.task.shared.process import ProcessTask as ProcessTask
from ruabench.task.shared.sampling import sample_tabletop_layout
from ruabench.task.shared.scoring import (
    LedgerRule,
    fact_boolean,
    fact_number,
    reset_scoring,
    scored_evaluation,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow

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

    supports_grouped_rgbd_views = True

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
        return build_meter_cache_entry(self, rgb, instance_ids, labels, np=np)

    def _apply_cached_view(self, rgb, cached):
        if rgb.ndim == 4:
            for image, entry in zip(rgb, cached):
                self._apply_cached(image, entry)
        else:
            self._apply_cached(rgb, cached)

    def _apply_cached(self, rgb, entry):
        return apply_cached_meter(
            self,
            rgb,
            entry,
            _DISPLAY_OCCLUSION_TOLERANCE=_DISPLAY_OCCLUSION_TOLERANCE,
            cv2=cv2,
            np=np,
        )


def vessel_visual_commands(self):
    return foam_vessel_visual_commands(
        self,
        VisualCommand=VisualCommand,
        _DISPLAY_BACKGROUND=_DISPLAY_BACKGROUND,
        _DISPLAY_FOREGROUND=_DISPLAY_FOREGROUND,
    )


# R-FOAM-01: contact-driven antifoam dosing over a configured observation interval.


POSITION_RESOLUTION_M = 1e-6
_MAX_UNFORCED_UNITS = round(0.0002 / POSITION_RESOLUTION_M)


def _robot_touches_plunger(force):
    return (
        max(
            force.get("robot_n", 0.0),
            force.get("hand_max_n", 0.0),
            force.get("left_finger_n", 0.0),
            force.get("right_finger_n", 0.0),
        )
        > 0.1
    )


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
        self.actual_q = 0.0
        self._high_water_units = 0
        self.metered_ml = 0.0
        self.robot_dosed = False
        self.travel_m = config.stock_ml * 1e-6 / self.area_m2
        self.busy = False
        self.failure = None
        self._unforced_units = 0
        self.stroke_count = 0
        self.device_events = []
        self.hand_withdrawn = False
        self.minimum_tip_clearance_m = None

    @property
    def time(self):
        return self.process.time

    @property
    def high_water_q(self):
        return self._high_water_units * POSITION_RESOLUTION_M

    @property
    def unforced_travel_m(self):
        return self._unforced_units * POSITION_RESOLUTION_M

    def advance(self, dt, sample):
        if self.process.done or self.failure:
            return
        q = sample["pump_q_m"]
        contact = sample.get("robot_contact", False)
        if not isfinite(q) or q < -0.0002 or q > self.travel_m + 0.0002:
            raise ValueError("manual syringe outside configured physical travel")
        previous_high_water = self._high_water_units
        self.actual_q = q
        measured = floor((max(0, min(self.travel_m, q)) + 1e-12) / POSITION_RESOLUTION_M)
        # Returning to a previous depth does not refill the syringe or deliver more dose.
        self._high_water_units = max(previous_high_water, measured)
        volume = min(self.config.stock_ml, self.high_water_q * self.area_m2 * 1e6)
        delivered = max(0, volume - self.metered_ml)
        self.metered_ml = volume
        if sample.get("robot_contact_during_step", contact):
            if delivered > 0.0:
                self.robot_dosed = True
            self._unforced_units = 0
        else:
            # Compare whole sensor increments so exactly 200 µm never rounds above the limit.
            self._unforced_units += self._high_water_units - previous_high_water
        if self._unforced_units > _MAX_UNFORCED_UNITS:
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
            robot_dosed=self.robot_dosed,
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


def _score_facts(task, state):
    fields = task.state_fields()
    facts = {}
    process = fields.get("process", {})
    for source, destination in [
        ("metered_ml", "metered_dose_ml"),
        ("time_s", "process_time_s"),
    ]:
        if source in process:
            facts[destination] = process[source]
    facts["duration_s"] = task.model.config.duration_s
    facts["metering_valid"] = task.model.failure is None and task.model.robot_dosed
    if "events" in process:
        events = process["events"]
        facts["first_safety_event_s"] = min(events.values()) if events else None
    return facts


def _score_fractions(facts, missing):
    dose = fact_number(facts, "metered_dose_ml", missing)
    valid = fact_boolean(facts, "metering_valid", missing)
    elapsed = fact_number(facts, "process_time_s", missing)
    duration = fact_number(facts, "duration_s", missing, 120.0)
    if duration <= 0:
        raise ValueError("duration_s must be positive")
    if "first_safety_event_s" not in facts:
        missing.add("first_safety_event_s")
        safe = 0.0
    elif facts["first_safety_event_s"] is None:
        safe = elapsed
    else:
        event = fact_number(facts, "first_safety_event_s", missing)
        safe = min(elapsed, event)
    given = valid and dose > 0
    return {
        "r1": float(given),
        "r2": min(1.0, safe / duration) if given and "duration_s" in facts else 0.0,
    }


class Task(ProcessTask):
    """A passive manual syringe with visible foam/oxygen constraints."""

    task_id = "R-FOAM-01"
    ledger_rule = LedgerRule(
        weights={"r1": 10, "r2": 80, "native": 10},
        modes={"r1": "historical", "r2": "historical"},
        read=_score_facts,
        fractions=_score_fractions,
        extra_violations=frozenset({"forbidden_refill"}),
    )
    config_fields = ProcessTask.config_fields | {
        "apparatus_layout",
        "liquid_depth_range_mm",
        "initial_do_range",
    }
    instruction = instruction_template("R-FOAM-01")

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
        try:
            low_do, high_do = as_range(
                tuple(map(float, self.config.get("initial_do_range", (0.35, 0.40)))),
                "initial_do_range",
            )
        except ValueError:
            raise ValueError("initial DO range must lie inside the safe interval") from None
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

    def _plunger_robot_force(self, scene, dt):
        syringe = scene.get("nutrient_syringe")
        if syringe.contact is None:
            return 0.0
        if self._plunger_contact_view is None:
            from pxr import Usd, UsdPhysics

            from ruabench.env.robot import RobotManager

            robot = next(entity for entity in scene.entity_specs.values() if entity.role == "robot")
            root = scene.sim.stage.GetPrimAtPath(robot.prim_path)
            links = [
                str(prim.GetPath())
                for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and RobotManager._rigid_body_has_enabled_collider(prim, Usd, UsdPhysics)
            ]
            sensor_path = syringe.contact.contact_physx_view.sensor_paths[0]
            view = syringe.body._physics_sim_view.create_rigid_contact_view(sensor_path, links)
            if not links or view.filter_count != len(links):
                raise RuntimeError("plunger contact view does not match the robot collision links")
            self._plunger_contact_view = view
        matrix = self._plunger_contact_view.get_contact_force_matrix(dt=dt)
        return float(matrix.norm(dim=-1).sum())

    def _advance_plunger_substep(self, dt, displacement, contact):
        self._plunger_steps_left -= 1
        self._plunger_substeps_sampled = True
        self.model.advance(dt, {"pump_q_m": displacement, "robot_contact": contact})
        if self.model.failure:
            raise ManualSyringeInvalidError(self.model)

    def step_substep_events(self, scene, dt, sim_time_s):
        force = self._plunger_robot_force(scene, dt)
        if getattr(self, "_plunger_steps_left", 0):
            # Native process updates consume the pose before each physics step.
            # The last pose of this window belongs to the next control update.
            displacement, _ = scene.get("nutrient_syringe").read_substep_displacement(dt)
            self._advance_plunger_substep(dt, displacement, force > 0.1)
        else:
            self._plunger_contact_peak_n = max(self._plunger_contact_peak_n, force)

    def begin_score_window(self, length):
        remaining = getattr(self, "_plunger_steps_left", 0)
        captured = 0

        def observe(scene, dt, _now):
            nonlocal captured
            force = self._plunger_robot_force(scene, dt)
            if captured < remaining:
                displacement, _ = scene.get("nutrient_syringe").read_substep_displacement(dt)
            else:
                displacement = None
            captured += 1
            return (force, displacement)

        return ScoreWindow(
            self,
            length,
            observe,
            lambda frames, dt: self._reduce_score_window(frames, dt, remaining),
        )

    def _reduce_score_window(self, frames, dt, remaining):
        count = len(frames)
        forces = np.fromiter((f for f, _ in frames), dtype=np.float64, count=count)
        contacts = (forces > 0.1).tolist()
        advance_count = min(remaining, getattr(self, "_plunger_steps_left", 0), count)
        for i in range(advance_count):
            self._advance_plunger_substep(dt, frames[i][1], contacts[i])
        if advance_count < count:
            peak = float(forces[advance_count:].max())
            current = getattr(self, "_plunger_contact_peak_n", 0.0)
            self._plunger_contact_peak_n = peak if peak > current else current

    def _read_plunger_contact(self, scene, entities, robot_state):
        force = self._plunger_robot_force(scene, scene.sim.get_physics_dt())
        syringe = entities["nutrient_syringe"]
        syringe["contact_force_n"] = {**(syringe["contact_force_n"] or {}), "robot_n": force}
        syringe["contact_force_peak_n"] = {
            **(syringe.get("contact_force_peak_n") or {}),
            "robot_n": max(force, self._plunger_contact_peak_n),
        }

    def sample(self, state, *, detect_presses=False):
        obj = state["entities"]["nutrient_syringe"]
        contact = _robot_touches_plunger(obj.get("contact_force_n") or {})
        if getattr(self, "_plunger_substeps_sampled", False):
            # Earlier finger peaks already accompanied their own displacement samples.
            # Only the pending step's robot impulse may outlive its live contact.
            peak_contact = self._plunger_contact_peak_n > 0.1
        else:
            peak_contact = _robot_touches_plunger(obj.get("contact_force_peak_n") or {})
        result = dict(
            pump_q_m=obj["displacement_m"],
            robot_contact=contact,
            robot_contact_during_step=contact or peak_contact,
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
                withdrawn=clearance >= 0.01 and not result["robot_contact"],
                minimum_tip_clearance_m=clearance,
            )
        return result

    def update(self, state, dt):
        steps = 1
        if self.model.config.completion_mode == "continuous_control":
            steps = getattr(self, "_ruabench_decimated_substeps", 1)
        self._plunger_steps_left = steps - 1
        self.model.advance(dt / steps, self.sample(state))
        self._plunger_contact_peak_n = 0.0
        self._plunger_substeps_sampled = False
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
        self._plunger_steps_left = 0
        self._plunger_substeps_sampled = False
        self._plunger_contact_view = None
        self._plunger_contact_peak_n = 0.0
        super().reset(context, rng)
        context.set_state_reader(self._read_plunger_contact)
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
