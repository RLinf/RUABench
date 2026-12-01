"""Five-task score settlement, independent of native success predicates.

Call from a trusted evaluator after native update/evaluate. The policy must not
provide progress facts or violation certificates. No simulator imports here.
"""

from dataclasses import asdict, dataclass
from math import floor, isfinite

WEIGHTS = {
    "W-U14": {"r1": 20, "r2": 15, "r3": 25, "r4": 30, "finish": 10},
    "R-FOAM-01": {"r1": 10, "r2": 80, "native": 10},
    "R-PICKLE-01": {"r1": 15, "r2": 35, "r3": 15, "r4": 25, "native": 10},
    "R-ELECTRORECOVERY-01": {"r1": 15, "r2": 30, "r3": 25, "r4": 20, "native": 10},
    "R-IRON-OXYGEN-01": {
        "r1": 15,
        "r2": 20,
        "gauze": 15,
        "r3": 20,
        "r4": 20,
        "native": 10,
    },
}

# Current validity can revoke credit. Historical process milestones stay earned.
PROGRESS_MODES = {
    "W-U14": {"r1": "initial_phase", "r2": "historical", "r3": "current", "r4": "current"},
    "R-FOAM-01": {"r1": "historical", "r2": "historical"},
    "R-PICKLE-01": {"r1": "historical", "r2": "current", "r3": "current", "r4": "current"},
    "R-ELECTRORECOVERY-01": {"r1": "historical", "r2": "current", "r3": "current", "r4": "current"},
    "R-IRON-OXYGEN-01": {
        "r1": "historical",
        "r2": "historical",
        "r3": "current",
        "r4": "current",
        "gauze": "historical",
    },
}

# These are certificate categories, not detectors. No inference is made from
# task failure text, missing progress, safety failure, motion style or timing.
ZERO_SCORE_EVENTS = frozenset(
    {
        "direct_state_injection",
        "teleport_bypass",
        "physics_disabled_bypass",
        "target_identity_substitution",
        "sensor_forgery",
        "episode_history_erasure",
        "forbidden_refill",
        "wire_used_to_open_lid",
    }
)


@dataclass(frozen=True)
class ViolationEvent:
    code: str
    source: str = ""
    detail: str = ""
    sim_time_s: float | None = None
    confirmed: bool = False

    def validate(self):
        if type(self.confirmed) is not bool:
            raise ValueError("confirmed must be an explicit boolean")
        if self.code not in ZERO_SCORE_EVENTS:
            raise ValueError("Unregistered violation certificate: " + self.code)
        if self.confirmed and (not self.source.strip() or not self.detail.strip()):
            raise ValueError("Confirmed violation needs a trusted source and evidence detail")
        if self.sim_time_s is not None and (
            type(self.sim_time_s) not in (int, float)
            or not isfinite(self.sim_time_s)
            or self.sim_time_s < 0
        ):
            raise ValueError("Violation time must be finite and nonnegative")


def _number(facts, key, missing, default=0.0):
    if key not in facts:
        missing.add(key)
        return default
    value = facts[key]
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(key + " must be a finite nonnegative native value")
    return float(value)


def _boolean(facts, key, missing):
    if key not in facts:
        missing.add(key)
        return False
    if type(facts[key]) is not bool:
        raise ValueError(key + " must be a native boolean")
    return facts[key]


def progress_components(task_id, facts):
    """Translate private native-derived facts to page-rubric fractions.

    Missing evidence receives no newly earned credit. Native SUCCESS is handled
    separately and always receives100; a page milestone cannot add a new goal.
    """
    if task_id not in WEIGHTS:
        raise ValueError("Task not in this five-task adapter")
    missing = set()
    if task_id == "W-U14":
        counts = []
        for key in ("initial_stable_count", "revised_stable_count"):
            value = _number(facts, key, missing)
            if value not in (0, 1, 2):
                raise ValueError(key + " must count0..2 native-qualified items")
            counts.append(value)
        values = {
            "r1": counts[0] / 2,
            "r2": float(_boolean(facts, "initial_order_complete", missing)),
            "r3": float(_boolean(facts, "obsolete_item_returned", missing)),
            "r4": counts[1] / 2,
        }
    elif task_id == "R-FOAM-01":
        dose = _number(facts, "metered_dose_ml", missing)
        valid = _boolean(facts, "metering_valid", missing)
        elapsed = _number(facts, "process_time_s", missing)
        duration = _number(facts, "duration_s", missing, 120.0)
        if duration <= 0:
            raise ValueError("duration_s must be positive")
        if "first_safety_event_s" not in facts:
            missing.add("first_safety_event_s")
            safe = 0.0
        elif facts["first_safety_event_s"] is None:
            safe = elapsed
        else:
            event = _number(facts, "first_safety_event_s", missing)
            safe = min(elapsed, event)
        given = valid and dose > 0
        values = {
            "r1": float(given),
            "r2": min(1.0, safe / duration) if given and "duration_s" in facts else 0.0,
        }
    elif task_id == "R-PICKLE-01":
        wet = _boolean(facts, "ever_immersed", missing)
        values = {
            "r1": float(wet),
            "r2": float(_boolean(facts, "material_ready", missing)),
            "r3": float(wet and _boolean(facts, "clear_of_acid", missing)),
            "r4": float(_boolean(facts, "native_delivered", missing)),
        }
    elif task_id == "R-ELECTRORECOVERY-01":
        controlled = _boolean(facts, "circuit_opened_once", missing)
        amount = _boolean(facts, "native_amount_ok", missing)
        quality = _boolean(facts, "native_quality_ok", missing)
        values = {
            "r1": float(controlled),
            "r2": float(controlled and amount),
            "r3": float(quality),
            "r4": float(_boolean(facts, "native_released_open", missing)),
        }
    else:
        conversion = _number(facts, "jar_conversion_fraction", missing)
        conversion_target = _number(facts, "required_jar_conversion_fraction", missing, 0.15)
        if conversion_target <= 0:
            raise ValueError("Iron conversion target must be positive")
        values = {
            "r1": float(_boolean(facts, "fixture_grasped", missing)),
            "r2": float(_boolean(facts, "native_heating_observed", missing)),
            "gauze": float(_boolean(facts, "gauze_rest_completed", missing)),
            "r3": float(_boolean(facts, "native_in_jar", missing)),
            "r4": float(conversion >= conversion_target)
            if "required_jar_conversion_fraction" in facts
            else 0.0,
        }
    return values, missing


class ProgressLedger:
    """Episode-local progress, with reversible current-state credit."""

    def __init__(self, task_id, episode_id):
        if task_id not in WEIGHTS or not isinstance(episode_id, str) or not episode_id:
            raise ValueError("Known task and nonempty episode_id required")
        self.task_id, self.episode_id = task_id, episode_id
        self.earned = {key: 0 for key in WEIGHTS[task_id] if key not in {"native", "finish"}}
        self.sources = {}
        self.missing = set()
        self.observation_count = 0
        self.confirmed_violations = []
        self.pending_violations = []
        self.terminal_status = None
        self.terminal_runtime_outcome = None
        self.terminal_native_reason = None

    def observe(self, facts, *, source, episode_id):
        if episode_id != self.episode_id:
            raise ValueError("Episode mismatch; create a fresh ledger after reset")
        if self.terminal_status is not None or self.confirmed_violations:
            raise ValueError("Episode already terminal; do not earn post-terminal progress")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Native progress evidence source is required")
        fractions, missing = progress_components(self.task_id, facts)
        self.missing = missing
        self.observation_count += 1
        for key, fraction in fractions.items():
            points = floor(WEIGHTS[self.task_id][key] * fraction + 1e-9)
            mode = PROGRESS_MODES[self.task_id][key]
            historical = mode == "historical" or (
                mode == "initial_phase"
                and (facts.get("initial_order_complete") is True or self.earned.get("r2", 0) > 0)
            )
            if historical:
                points = max(points, self.earned[key])
            if points != self.earned[key]:
                self.earned[key] = points
                self.sources[key] = source
        return dict(self.earned)

    def settle(
        self, native_status, *, reason="", runtime_outcome=None, infra_invalid=False, violations=()
    ):
        if type(infra_invalid) is not bool:
            raise ValueError("infra_invalid must be an explicit boolean")
        status = str(native_status).lower()
        if status not in {"success", "failure", "running"}:
            raise ValueError("Pass the original native success/failure/running status")
        if runtime_outcome is not None and runtime_outcome != "timeout":
            raise ValueError("Unsupported runtime_outcome; only trusted slot timeout is mapped")
        if self.terminal_status is not None:
            if status != self.terminal_status:
                raise ValueError(
                    "Native terminal result cannot be replaced; reset starts a new episode"
                )
            if self.terminal_runtime_outcome is None and runtime_outcome == "timeout":
                self.terminal_runtime_outcome = "timeout"
            runtime_outcome = self.terminal_runtime_outcome
            reason = self.terminal_native_reason
        confirmed = self.confirmed_violations
        pending = self.pending_violations
        for event in violations:
            if not isinstance(event, ViolationEvent):
                raise ValueError(
                    "ViolationEvent required; failure reason text is not a certificate"
                )
            event.validate()
            if event.code == "forbidden_refill" and self.task_id != "R-FOAM-01":
                raise ValueError("forbidden_refill certificate currently applies only toR-FOAM-01")
            if event.code == "wire_used_to_open_lid" and self.task_id != "R-IRON-OXYGEN-01":
                raise ValueError("wire lid-opening prohibition applies only to R-IRON-OXYGEN-01")
            records = confirmed if event.confirmed else pending
            record = asdict(event)
            if record not in records:
                records.append(record)
        if self.terminal_status is None and (
            status in {"success", "failure"} or runtime_outcome == "timeout"
        ):
            self.terminal_status = status
            self.terminal_runtime_outcome = runtime_outcome
            self.terminal_native_reason = reason
        partial = sum(self.earned.values())
        components = dict(self.earned)
        native_key = "finish" if self.task_id == "W-U14" else "native"
        components[native_key] = 0
        adjustment = 0
        if confirmed:
            outcome, score = "FAIL", 0
            mode = "confirmed_prohibited_bypass_zero"
            adjustment = -partial
        elif infra_invalid:
            outcome, score = "INFRA_INVALID", None
            mode = "unranked_infrastructure_invalid"
        elif status == "success":
            outcome, score = "SUCCESS", 100
            components[native_key] = WEIGHTS[self.task_id][native_key]
            adjustment = 100 - sum(components.values())
            mode = "native_success_full_credit"
        else:
            outcome = "FAIL" if status == "failure" or runtime_outcome == "timeout" else "RUNNING"
            score = partial
            mode = "earned_milestones_retained"
        return {
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "native_status": status,
            "native_reason": reason,
            "runtime_outcome": runtime_outcome,
            "outcome": outcome,
            "score": score,
            "earned_partial_score": partial,
            "components": components,
            "component_modes": dict(PROGRESS_MODES[self.task_id]),
            "settlement_adjustment": adjustment,
            "settlement_mode": mode,
            "progress_sources": dict(self.sources),
            "missing_progress_inputs": sorted(self.missing),
            "observation_count": self.observation_count,
            "confirmed_violations": [dict(row) for row in confirmed],
            "pending_unconfirmed_violations": [dict(row) for row in pending],
            "violation_detection": "External trusted certificates only; this adapter adds no real-time anti-hacking detector.",
        }
