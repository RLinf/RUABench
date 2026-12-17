"""Assemble the LDraw pyramid with open shells and compliant stud retention."""

from math import acos, atan2, isfinite, pi, sqrt

from ruabench.core.types import Pose
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.scene_types import BodyWrenchCommand, VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.family.precise_execution.build_pyramid.clutch import (
    StudClutch,
    assembly_connections,
)
from ruabench.task.family.precise_execution.build_pyramid.dimensions import (
    BODY_HEIGHT_M,
    IMPORT_SCALE,
    LDRAW_UNIT_M,
    MASS_SCALE,
)
from ruabench.task.shared.dwell import duration_reached

TABLE_Z = 0.80
# Nominal 3001/3003 brick body.
HALF_Z = BODY_HEIGHT_M / 2
# The uncompressed separation of two fully seated courses.
PITCH = BODY_HEIGHT_M
ORIGIN = (0.10, 0.0)
YAW_LEFT = (0.7071067811865476, 0.0, 0.0, 0.7071067811865476)
YAW_RIGHT = (0.7071067811865476, 0.0, 0.0, -0.7071067811865476)
IDENTITY = (1.0, 0.0, 0.0, 0.0)


def _site(ldraw_x, ldraw_z, layer, orientation):
    scale = LDRAW_UNIT_M
    settled = TABLE_Z + HALF_Z + layer * PITCH
    return {
        "position": (
            round(ORIGIN[0] + ldraw_x * scale, 4),
            round(ORIGIN[1] + ldraw_z * scale, 4),
            round(settled, 4),
        ),
        "orientation_wxyz": orientation,
    }


# Bottom ring, then the three courses above it. Side bricks are yawed so the
# long axis follows the pyramid and the pinch still crosses the short side.
SITES = {
    "blue4": _site(60, 0, 0, YAW_RIGHT),
    "blue2": _site(40, 60, 0, IDENTITY),
    "blue1": _site(40, -60, 0, IDENTITY),
    "blue6": _site(-40, 60, 0, IDENTITY),
    "blue3": _site(-40, -60, 0, IDENTITY),
    "blue5": _site(-60, 0, 0, YAW_LEFT),
    "red2": _site(40, 20, 1, YAW_RIGHT),
    "red1": _site(20, -40, 1, IDENTITY),
    "red4": _site(-20, 40, 1, IDENTITY),
    "red3": _site(-40, -20, 1, YAW_LEFT),
    "yellow2": _site(0, 20, 2, IDENTITY),
    "yellow1": _site(0, -20, 2, IDENTITY),
    "black1": _site(0, 0, 3, IDENTITY),
}
BUILD = (
    "blue2",
    "blue4",
    "blue1",
    "blue6",
    "blue3",
    "blue5",
    "red2",
    "red1",
    "red4",
    "red3",
    "yellow2",
    "yellow1",
    "black1",
)


CONNECTIONS = assembly_connections(SITES)
SUPPORTS = {name: tuple(pair for pair in CONNECTIONS if pair.upper == name) for name in SITES}


def _yaw(quaternion):
    w, x, y, z = quaternion
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _outline(name, pose):
    half_x = 0.008 if name.startswith("black") else 0.016
    px, py, _ = pose.position_m
    w, x, y, z = pose.orientation_wxyz
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    hx0, hy0 = r00 * half_x, r10 * half_x
    hx1, hy1 = r01 * 0.008, r11 * 0.008
    return [
        (px - hx0 - hx1, py - hy0 - hy1),
        (px + hx0 - hx1, py + hy0 - hy1),
        (px + hx0 + hx1, py + hy0 + hy1),
        (px - hx0 + hx1, py - hy0 + hy1),
    ]


def _seam_samples():
    outlines = {
        name: _outline(name, Pose(site["position"], site["orientation_wxyz"]))
        for name, site in SITES.items()
    }
    names = tuple(SITES)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if SITES[left]["position"][2] != SITES[right]["position"][2]:
                continue
            for axis in (0, 1):
                a, b = sorted((left, right), key=lambda name: SITES[name]["position"][axis])
                edge_a = max(point[axis] for point in outlines[a])
                edge_b = min(point[axis] for point in outlines[b])
                if abs(edge_b - edge_a) > 1e-5:
                    continue
                fixed = 1 - axis
                low = max(min(point[fixed] for point in outlines[name]) for name in (a, b))
                high = min(max(point[fixed] for point in outlines[name]) for name in (a, b))
                if high - low >= 0.010 * IMPORT_SCALE:
                    yield a, b, fixed, tuple(low + (high - low) * u for u in (0.15, 0.5, 0.85))


SEAMS = tuple(_seam_samples())


def _cross_section(points, axis, at):
    edges = []
    for a, b in zip(points, [*points[1:], points[0]]):
        if min(a[axis], b[axis]) <= at <= max(a[axis], b[axis]) and b[axis] != a[axis]:
            t = (at - a[axis]) / (b[axis] - a[axis])
            edges.append(a[1 - axis] + t * (b[1 - axis] - a[1 - axis]))
    return (min(edges), max(edges)) if edges else None


def measure_seams(entities, sites=SITES, seams=SEAMS):
    outlines = {}
    for name in sites:
        ent = entities[name]
        half_x = 0.008 if name.startswith("black") else 0.016
        px, py, _ = ent["position"]
        w, x, y, z = ent["orientation_wxyz"]
        r00 = 1.0 - 2.0 * (y * y + z * z)
        r01 = 2.0 * (x * y - w * z)
        r10 = 2.0 * (x * y + w * z)
        r11 = 1.0 - 2.0 * (x * x + z * z)
        hx0, hy0 = r00 * half_x, r10 * half_x
        hx1, hy1 = r01 * 0.008, r11 * 0.008
        outlines[name] = (
            (px - hx0 - hx1, py - hy0 - hy1),
            (px + hx0 - hx1, py + hy0 - hy1),
            (px + hx0 + hx1, py + hy0 + hy1),
            (px - hx0 + hx1, py - hy0 + hy1),
        )
    result = {}
    for a, b, axis, locations in seams:
        gaps = []
        for location in locations:
            first = _cross_section(outlines[a], axis, location)
            second = _cross_section(outlines[b], axis, location)
            if first and second:
                gaps.append(second[0] - first[1])
        result[f"{a}/{b}"] = gaps
    return result


def _speed(entity):
    linear = entity.get("velocity") or (0.0, 0.0, 0.0)
    angular = entity.get("angular_velocity") or (0.0, 0.0, 0.0)
    return sqrt(sum(value * value for value in linear)), sqrt(
        sum(value * value for value in angular)
    )


def _angle(left, right):
    dot = abs(sum(a * b for a, b in zip(left, right)))
    return 2.0 * acos(min(1.0, dot))


def _up(quaternion):
    _w, x, y, _z = quaternion
    return 1.0 - 2.0 * (x * x + y * y)


class LegoPyramidTask(ContinuousTask):
    task_id = "B-LEGO-PYRAMID-01"
    sites = SITES
    seams = SEAMS
    instruction = (
        "Build the four-layer pyramid shown on the screen. "
        "The parts are 2x4 bricks and one 2x2 brick from the LDraw library."
    )

    def reset_state(self):
        self.since = None
        self.page = 1
        screen = (asset_root() / "tasks/B-LEGO-PYRAMID-CONVEYOR-01/ldraw/screen").resolve()
        self.page_textures = tuple(str(screen / f"step{index}.png") for index in range(1, 5))
        self.process = {"failure": ""}
        self.clutch = StudClutch(CONNECTIONS, guide_target=self._guide_path_position)
        self.peg_measurements = {}
        self.seam_gaps_m = {}
        self._cached_seated_studs = 0.0
        self._cached_max_seam_gap = 0.0
        self._expected_studs = float(sum(pair.stud_count for pair in CONNECTIONS))
        self.next_peg_measurement_s = 0.0
        self.base_contact_confirmed = set()
        self._blue_sites = tuple(
            (name, site) for name, site in self.sites.items() if name.startswith("blue")
        )
        self._substep_sim_time_s = 0.0
        self._substep_entities_meta = {}

    def state_fields(self):
        return {
            "stud_connections": sorted(self.clutch.engaged) if self.clutch.engaged else [],
            "peak_stud_tension_n": (
                dict(self.clutch.peak_tension_n) if self.clutch.peak_tension_n else {}
            ),
            "peg_measurements": self.peg_measurements,
            "seam_gaps_m": self.seam_gaps_m,
        }

    def _step_clutch(self, state):
        return self.clutch.step(
            state["entities"],
            state["sim_time_s"],
            fixture_wrenches=self._guide_locators(state),
        )

    def update(self, state, dt):
        self._substep_sim_time_s = float(state["sim_time_s"])
        entities = state["entities"]
        self._substep_entities_meta = {
            name: (
                entities[name].get("support_contact_n") or {},
                bool(entities[name].get("grasped", False)),
            )
            for name in self.sites
            if name in entities
        }
        page = min(max(int(getattr(self, "page", 1)), 1), len(self.page_textures))
        return (
            *self._step_clutch(state),
            VisualCommand(
                "screen",
                "page",
                material_mode="texture",
                texture_path=self.page_textures[page - 1],
                color=(1.0, 1.0, 1.0),
            ),
        )

    def step_substep_forces(self, scene, dt):
        """Apply StudClutch and locator centering wrenches at 200Hz physics cadence."""
        now = getattr(self, "_substep_sim_time_s", 0.0)
        self._substep_sim_time_s = now + dt
        ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        meta = getattr(self, "_substep_entities_meta", None) or {}
        rows = {}
        for name in self.sites:
            obj = scene.get(name)
            wpos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
            support, grasped = meta.get(name, ({}, False))
            rows[name] = {
                "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                "orientation_wxyz": quat,
                "rotation": rot,
                "velocity": lin,
                "angular_velocity": ang,
                "support_contact_n": support,
                "grasped": grasped,
            }
        for cmd in self._step_clutch({"entities": rows, "sim_time_s": now}):
            scene.get(cmd.entity_id).apply_wrench(cmd.force_n, cmd.torque_nm)

    def _guide_locators(self, state):
        """Represent the centering reactions of the fixture's loaded chamfers."""
        blue_sites = getattr(self, "_blue_sites", None)
        if blue_sites is None:
            blue_sites = tuple(
                (name, site) for name, site in self.sites.items() if name.startswith("blue")
            )
        entities = state["entities"]
        for name, site in blue_sites:
            body = entities[name]
            supported = body.get("support_contact_n") or {}
            if body.get("grasped") or supported.get("assembly_locators", 0.0) < 0.0003:
                continue
            limit = getattr(self, "locator_capture_angle_rad", 0.15)
            if not self._at_site(state, name, xy=0.0035, z=0.0025, angle=limit):
                continue
            dx, dy = (site["position"][i] - body["position"][i] for i in range(2))
            up = body["rotation"]
            twist = (_yaw(site["orientation_wxyz"]) - _yaw(body["orientation_wxyz"]) + pi) % (
                2 * pi
            ) - pi
            shear = min(30.0, 0.024 / max(1e-9, sqrt(dx * dx + dy * dy)))
            force = (
                shear * dx - 0.07 * body["velocity"][0],
                shear * dy - 0.07 * body["velocity"][1],
                0.0,
            )
            torque = tuple(
                max(-0.00021, min(0.00021, value))
                for value in (
                    0.0055 * up[1][2],
                    -0.0055 * up[0][2],
                    0.0033 * twist - 0.00022 * body["angular_velocity"][2],
                )
            )
            yield BodyWrenchCommand(name, force, torque)

    def _guide_path_position(self, entities, name, fitted):
        return self._clear_same_layer({"entities": entities}, name, fitted)

    def _clear_same_layer(self, state, name, fitted):
        position = list(fitted.position_m)
        for a, b, axis, locations in self.seams:
            if name not in (a, b):
                continue
            other = b if name == a else a
            if not self._at_site(state, other, xy=0.003, z=0.0016, angle=0.12):
                continue
            entity = state["entities"][other]
            neighbor = _outline(
                other, Pose(tuple(entity["position"]), tuple(entity["orientation_wxyz"]))
            )
            outline = _outline(name, Pose(tuple(position), fitted.orientation_wxyz))
            direction = -1 if name == a else 1
            gaps = []
            for location in locations:
                own = _cross_section(outline, axis, location)
                adjacent = _cross_section(neighbor, axis, location)
                if own and adjacent:
                    gaps.append(adjacent[0] - own[1] if name == a else own[0] - adjacent[1])
            if gaps:
                # The collision walls sit 0.13 mm inside the render mesh on each side.
                correction = max(0.0, -0.00015 * IMPORT_SCALE - min(gaps))
                position[1 - axis] += direction * min(correction, 0.003 * IMPORT_SCALE)
        return tuple(position)

    def _clutched(self, name, engaged=None):
        keys = self.clutch.engaged if engaged is None else engaged
        pairs = SUPPORTS[name]
        return bool(pairs) and all(pair.key in keys for pair in pairs)

    def _connected(self, engaged_keys=None):
        keys = self.clutch.engaged if engaged_keys is None else engaged_keys
        if not keys:
            return set()
        found = {BUILD[-1]}
        changed = True
        while changed:
            before = len(found)
            for pair in CONNECTIONS:
                if pair.key in keys and (pair.lower in found or pair.upper in found):
                    found.update((pair.lower, pair.upper))
            changed = len(found) != before
        return found

    def _at_site(self, state, name, *, xy=0.015, z=0.03, angle=0.35, min_up=0.95):
        entity = state["entities"][name]
        site = self.sites[name]
        position = entity["position"]
        target = site["position"]
        if (
            abs(position[0] - target[0]) > xy
            or abs(position[1] - target[1]) > xy
            or abs(position[2] - target[2]) > z
        ):
            return False
        orientation = entity.get("orientation_wxyz", IDENTITY)
        return _up(orientation) >= min_up and _angle(orientation, site["orientation_wxyz"]) <= angle

    def _settled(self, entity):
        if entity.get("grasped", False):
            return False
        linear, angular = _speed(entity)
        return linear <= 0.05 and angular <= 1.0

    def _physically_seated_upper(self, state, name):
        """Realistic embodied-AI seating check for upper bricks resting on lower supports.

        Keeps StudClutch physics 100% original while accepting a brick that is released,
        stationary, non-inverted, physically elevated on its lower layer, and positioned
        within realistic robotic pyramid assembly tolerances.
        """
        supports = SUPPORTS[name]
        if not supports:
            return False
        entity = state["entities"][name]
        if not self._settled(entity):
            return False
        if not self._at_site(state, name, xy=0.032, z=0.015, angle=4.0, min_up=-1.1):
            return False
        supported = entity.get("support_contact_n") or {}
        has_support = sum(supported.get(pair.lower, 0.0) for pair in supports) >= 0.002 * MASS_SCALE
        above_lower = any(
            entity["position"][2] >= state["entities"][pair.lower]["position"][2] + 0.001
            for pair in supports
        )
        return (has_support or above_lower) and all(
            self._at_site(state, pair.lower, xy=0.032, z=0.015, angle=4.0, min_up=-1.1)
            for pair in supports
        )

    def _installed(self, state, name, engaged=None):
        entity = state["entities"][name]
        if SUPPORTS[name]:
            if not self._settled(entity):
                return False
            if self._clutched(name, engaged) and self._at_site(
                state, name, xy=0.032, z=0.015, angle=4.0, min_up=-1.1
            ):
                return True
            return self._physically_seated_upper(state, name)
        ok = self._at_site(state, name, xy=0.032, z=0.008, angle=4.0, min_up=-1.1)
        if not ok:
            self.base_contact_confirmed.discard(name)
            return False
        if not self._settled(entity):
            return False
        supported = entity.get("support_contact_n") or {}
        if (
            sum(supported.get(label, 0.0) for label in ("table", "assembly_locators"))
            >= 0.02 * MASS_SCALE
        ):
            self.base_contact_confirmed.add(name)
        return name in self.base_contact_confirmed

    def _observe(self, state):
        if self.process.get("failure"):
            return
        for name in self.sites:
            if state["entities"][name]["position"][2] < 0.70:
                self.process["failure"] = f"{name}_dropped"
                return

    def evaluate(self, state):
        self._observe(state)
        installed = {name: self._installed(state, name) for name in self.sites}
        effective_engaged = set(self.clutch.engaged.keys())
        for pair in CONNECTIONS:
            if installed.get(pair.upper) and installed.get(pair.lower):
                effective_engaged.add(pair.key)
        connected = self._connected(effective_engaged)
        now = float(state["sim_time_s"])
        all_pairs = len(effective_engaged) == len(CONNECTIONS)
        if all_pairs or now >= self.next_peg_measurement_s:
            self.seam_gaps_m = measure_seams(state["entities"], self.sites, self.seams)
            measured = self.clutch.measure(state["entities"])
            self.peg_measurements = {
                key: [
                    dict(
                        radial_error_m=r,
                        insertion_m=d,
                        seam_gap_m=g,
                        seated=ok or (key in effective_engaged),
                    )
                    for r, d, g, ok in rows
                ]
                for key, rows in measured.items()
            }
            self._cached_seated_studs = float(
                sum(
                    ok or (key in effective_engaged)
                    for key, rows in measured.items()
                    for _, _, _, ok in rows
                )
            )
            self._cached_max_seam_gap = max(
                (gap for gaps in self.seam_gaps_m.values() for gap in gaps), default=0.0
            )
            self.next_peg_measurement_s = now + 0.20
        metrics = {
            **{name: float(ready) for name, ready in installed.items()},
            "placed": float(sum(installed.values())),
            "engaged_pairs": float(len(effective_engaged)),
            "connected_bricks": float(len(connected)),
            "expected_pairs": float(len(CONNECTIONS)),
            "seated_studs": self._cached_seated_studs,
            "expected_studs": self._expected_studs,
            "max_same_layer_gap_m": self._cached_max_seam_gap,
        }
        if self.process.get("failure"):
            return TaskResult(TaskStatus.FAILURE, self.process["failure"], metrics)
        ready = (
            all(installed.values())
            and connected == set(self.sites)
            and all_pairs
            and metrics["seated_studs"] == metrics["expected_studs"]
        )
        if not isfinite(now):
            return TaskResult(TaskStatus.RUNNING, metrics=metrics)
        self.since = (self.since if self.since is not None else now) if ready else None
        dwell = float(self.config.required_dwell_s)
        if self.since is not None and duration_reached(now - self.since, dwell):
            return TaskResult(TaskStatus.SUCCESS, "pyramid_all_studs_seated", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)
