"""Episode history for the optional R-IRON-OXYGEN handling contract.

Inputs come from native rigid-body/contact snapshots, never policy assertions.
The chemistry model and the visual spark proxy do not drive these checks.
"""

from math import isfinite

import numpy as np


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


class IronHandlingGuard:
    def __init__(self, stand_parameters, *, gauze_dwell_s):
        if not _finite(gauze_dwell_s) or gauze_dwell_s <= 0:
            raise ValueError("gauze_dwell_s must be finite and positive")
        self.dwell_s = float(gauze_dwell_s)
        self.half_xy = np.asarray(stand_parameters["half_size"][:2], dtype=float)
        self.height = float(stand_parameters["support_height_m"])
        self.gauze_since = None
        self.gauze_completed = False
        self.gauze_completed_at = None
        self.violation = None
        self._previous = None
        self._opening_armed = False
        self._opening_origin = None
        self._last_time = None

    def _resting(self, entities):
        fixture, stand = entities["fixture"], entities["stand"]
        contact = fixture.get("contact_force_n") or {}
        scalars = [contact.get(name) for name in ("robot_n", "left_finger_n", "right_finger_n")]
        support = fixture.get("support_contact_n", {}).get("stand")
        upward = np.asarray(fixture.get("support_contact_force_w", {}).get("stand", []))
        rotation = np.asarray(stand.get("rotation", np.eye(3)), dtype=float)
        local = (np.asarray(fixture["position"]) - np.asarray(stand["position"])) @ rotation
        velocity = np.asarray(fixture.get("velocity", []), dtype=float)
        angular = np.asarray(fixture.get("angular_velocity", []), dtype=float)
        return bool(
            fixture.get("grasped") is False
            and fixture.get("grasped_source") == "bilateral_contact"
            and all(_finite(value) and 0 <= value < 0.01 for value in scalars)
            and _finite(support)
            and support > 0.05
            and upward.shape == (3,)
            and np.all(np.isfinite(upward))
            and float(upward @ rotation[:, 2]) > 0.05
            and np.all(np.isfinite(local))
            and np.all(np.abs(local[:2]) < self.half_xy)
            and self.height - 0.006 <= local[2] <= self.height + 0.012
            and velocity.shape == (3,)
            and np.all(np.isfinite(velocity))
            and np.linalg.norm(velocity) < 0.02
            and angular.shape == (3,)
            and np.all(np.isfinite(angular))
            and np.linalg.norm(angular) < 0.2
        )

    def observe(self, state, *, lid_open):
        now = float(state["sim_time_s"])
        if not isfinite(now) or now < 0 or (self._last_time is not None and now < self._last_time):
            raise ValueError("Iron handling requires monotonic episode time; reset clears history")
        # Evaluator re-reads must not accumulate dwell or fabricate a second motion step.
        if self._last_time == now:
            return
        self._last_time = now
        entities = state["entities"]
        if self._resting(entities):
            if self.gauze_since is None:
                self.gauze_since = now
            if now - self.gauze_since >= self.dwell_s - 1e-9:
                self.gauze_completed = True
                if self.gauze_completed_at is None:
                    self.gauze_completed_at = now
        else:
            self.gauze_since = None

        fixture, lid, jar = (entities[name] for name in ("fixture", "lid", "jar"))
        forces = fixture.get("contact_force_n") or {}
        held = (
            fixture.get("grasped") is True
            and fixture.get("grasped_source") == "bilateral_contact"
            and all(
                _finite(forces.get(side)) and forces[side] > 0.1
                for side in ("left_finger_n", "right_finger_n")
            )
        )
        measured = fixture.get("support_contact_n", {}).get("lid")
        loaded_contact = held and _finite(measured) and measured > 0.02
        jar_rotation = np.asarray(jar.get("rotation", np.eye(3)), dtype=float)
        position = (np.asarray(lid["position"]) - np.asarray(jar["position"])) @ jar_rotation
        rotation = jar_rotation.T @ np.asarray(lid.get("rotation", np.eye(3)))
        previous = self._previous
        origin = self._opening_origin
        moved = origin is not None and (
            np.linalg.norm(position - origin["position"]) > 1e-5
            or np.linalg.norm(rotation - origin["rotation"]) > 1e-4
        )
        if not lid_open:
            self._opening_armed = True
            self._opening_origin = dict(position=position.copy(), rotation=rotation.copy())
        elif self._opening_armed and moved:
            if self.violation is None and (loaded_contact or previous["loaded_contact"]):
                self.violation = {
                    "code": "wire_used_to_open_lid",
                    "sim_time_s": now,
                    "source": "native:iron_handling:measured_fixture_lid_contact",
                    "detail": (
                        "Held fixture/lid force coincided with opening from the seated state; "
                        f"current_force_n={measured!r}, previous_force_n={previous['force_n']!r}, "
                        f"lid_translation_m={np.linalg.norm(position - origin['position']):.9g}, "
                        f"lid_rotation_matrix_delta={np.linalg.norm(rotation - origin['rotation']):.9g}."
                    ),
                }
            self._opening_armed = False
        self._previous = dict(
            position=position.copy(),
            rotation=rotation.copy(),
            loaded_contact=loaded_contact,
            force_n=measured,
        )

    def state_fields(self):
        return {
            "gauze_rest_completed": self.gauze_completed,
            "gauze_rest_completed_at_s": self.gauze_completed_at,
            "gauze_rest_since_s": self.gauze_since,
            "required_gauze_dwell_s": self.dwell_s,
            "violation": None if self.violation is None else dict(self.violation),
        }
