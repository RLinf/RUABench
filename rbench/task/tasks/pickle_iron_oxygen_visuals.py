"""Task-specific noncolliding hot-particle display, not a combustion solver.

World-born trajectories use actual coil surface triangles. Real apparatus clips
optical footprints. The task opts into binary ignition display; the historical
rate display remains available for old optical comparisons. Capture is read-only.
"""

import math
from dataclasses import dataclass

import numpy as np

PADDING = 5e-6


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def box_hit(a, b, half):
    lo, hi = 0.0, 1.0
    for p, d, h in zip(a, b - a, half):
        if abs(d) < 1e-14:
            if abs(p) > h:
                return False
        else:
            u, v = sorted(((-h - p) / d, (h - p) / d))
            lo, hi = max(lo, u), min(hi, v)
            if lo > hi:
                return False
    return True


def cylinder_hit(a, b, radius, half_height):
    d = b - a
    lo, hi = 0.0, 1.0
    if abs(d[2]) < 1e-14:
        if abs(a[2]) > half_height:
            return False
    else:
        u, v = sorted(((-half_height - a[2]) / d[2], (half_height - a[2]) / d[2]))
        lo, hi = max(lo, u), min(hi, v)
    aa, bb = float(d[:2] @ d[:2]), float(2 * a[:2] @ d[:2])
    cc = float(a[:2] @ a[:2] - radius * radius)
    if aa < 1e-20:
        if cc > 0:
            return False
    else:
        disc = bb * bb - 4 * aa * cc
        if disc < 0:
            return False
        u, v = sorted(((-bb - math.sqrt(disc)) / (2 * aa), (-bb + math.sqrt(disc)) / (2 * aa)))
        lo, hi = max(lo, u), min(hi, v)
    return lo <= hi


@dataclass
class Obstacle:
    name: str
    center: np.ndarray
    rotation: np.ndarray
    half: np.ndarray
    shape: str = "box"


def swept_hit(a, b, radius, previous, current):
    """Conservative whole-segment clipping including moving boundary sweep."""
    turn = math.acos(
        float(np.clip((np.trace(previous.rotation.T @ current.rotation) - 1) / 2, -1, 1))
    )
    margin = (
        radius
        + PADDING
        + float(np.linalg.norm(current.center - previous.center))
        + float(np.linalg.norm(current.half)) * turn
    )
    if np.any(
        np.minimum(a, b) > current.center + np.abs(current.rotation) @ current.half + margin
    ) or np.any(
        np.maximum(a, b) < current.center - np.abs(current.rotation) @ current.half - margin
    ):
        return False
    pa = current.rotation.T @ (a - current.center)
    pb = current.rotation.T @ (b - current.center)
    if current.shape == "cylinder":
        return cylinder_hit(pa, pb, max(current.half[:2]) + margin, current.half[2] + margin)
    if current.shape == "sphere":
        # A box around the real sphere is an explicit conservative optical clip.
        return box_hit(pa, pb, current.half + margin)
    return box_hit(pa, pb, current.half + margin)


def prepare_sweep(old, new):
    """Batch broad-phase bounds once per real state interval, shared by events."""
    items = list(new.values())
    if not items:
        return items, np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    previous = [old.get(ob.name, ob) for ob in items]
    centers = np.asarray([ob.center for ob in items])
    old_centers = np.asarray([ob.center for ob in previous])
    rotations = np.asarray([ob.rotation for ob in items])
    old_rotations = np.asarray([ob.rotation for ob in previous])
    halves = np.asarray([ob.half for ob in items])
    traces = np.einsum("nij,nij->n", old_rotations, rotations)
    angles = np.arccos(np.clip((traces - 1) / 2, -1, 1))
    padding = (
        PADDING
        + np.linalg.norm(centers - old_centers, axis=1)
        + np.linalg.norm(halves, axis=1) * angles
    )
    extents = np.einsum("nij,nj->ni", np.abs(rotations), halves) + padding[:, None]
    return items, centers - extents, centers + extents, padding


@dataclass
class Event:
    slot: int
    birth: float
    origin: np.ndarray
    velocity: np.ndarray
    lifetime: float
    amplitude: float
    radius: float
    dead: bool = False
    reason: str = ""

    def position(self, t):
        age = max(0.0, t - self.birth)
        return self.origin + self.velocity * age + np.array([0.0, 0.0, -4.905 * age * age])


class IronSparkDisplay:
    """Finite pool with per-physics integration and pure capture-time projection."""

    def __init__(
        self, definitions, seed=934, density="base", min_visible_rate=0.005, binary_ignition=False
    ):
        if density not in ("base", "dense"):
            raise ValueError("spark_density must be base or dense")
        if (
            isinstance(min_visible_rate, bool)
            or not math.isfinite(min_visible_rate)
            or min_visible_rate <= 0
        ):
            raise ValueError("min_visible_rate must be finite and positive")
        self.min_visible_rate = float(min_visible_rate)
        self.multiplier, self.cap = (1200.0, 36.0) if density == "base" else (2400.0, 72.0)
        self.definitions = tuple(definitions)
        fixture = next(e for e in definitions if e.entity_id == "fixture")
        params = fixture.parameters
        self.names = list(params.get("spark_parts", []))
        self.binary_ignition = binary_ignition
        self.burning_active = False
        self.display_scale = 2.4 if binary_ignition else 1.0
        if binary_ignition:
            self.cap = min(120.0, 2.5 * len(self.names))
        self.triangles = np.asarray(params.get("spark_surface_triangles_m", []), dtype=float)
        if self.names and self.triangles.size == 0:
            raise ValueError("Stateful spark display requires fixture optical revision 3")
        if self.triangles.size:
            area = np.linalg.norm(
                np.cross(
                    self.triangles[:, 1] - self.triangles[:, 0],
                    self.triangles[:, 2] - self.triangles[:, 0],
                ),
                axis=1,
            )
            self.probability = area / area.sum()
        parts = {p["name"]: p for p in params.get("parts", [])}
        self.radii = [
            self.display_scale * float(np.linalg.norm(parts[n]["half_size"]))
            if parts[n].get("shape") == "cylinder"
            else self.display_scale * float(max(parts[n]["half_size"]))
            for n in self.names
        ]
        self.rng = np.random.default_rng(seed)
        self.clock_rng = np.random.default_rng(seed + 1)
        self.threshold = float(self.clock_rng.uniform(0.7, 1.3))
        self.budget = 0.0
        self.events = []
        self.last_time = None
        self.last_obstacles = {}
        self.cursor = 0
        self.born_count = 0
        self.death_counts = {}
        self.max_live = 0
        self.templates = []
        for e in definitions:
            p = e.parameters
            groups = [("parts", False), ("moving_parts", False), ("fixed_parts", True)]
            for group, fixed in groups:
                for part in p.get(group, []):
                    name = part["name"]
                    if not part.get("collision", True):
                        continue
                    # Optical emission begins on the source surface. The coil's
                    # own footprint overlap is not a physical fragment contact.
                    if e.entity_id == "fixture" and name not in ("handle", "rod"):
                        continue
                    self.templates.append(
                        (
                            e.entity_id,
                            fixed,
                            name,
                            np.asarray(part["position"], float),
                            rotation(part.get("orientation_wxyz", [1, 0, 0, 0])),
                            np.asarray(part["half_size"], float),
                            part.get("shape", "box"),
                        )
                    )

    def obstacles(self, state):
        out = {}
        for entity, fixed, name, local, orient, half, shape in self.templates:
            body = state["entities"][entity]
            r = np.asarray(body.get("rotation", np.eye(3)))
            p = np.asarray(body["position"], float)
            if fixed:
                p = p - float(body.get("displacement_m", 0)) * np.asarray(
                    body.get("axis", [0, 0, 0])
                )
            key = entity + ":" + name
            out[key] = Obstacle(key, p + r @ local, r @ orient, half, shape)
        # Actual workcell slab bounds. This task-specific plane is not a jar lid.
        out["table"] = Obstacle(
            "table", np.array([0.0, 0.0, 0.78]), np.eye(3), np.array([0.4, 1.75, 0.02])
        )
        return out

    def hit_reason(self, event, t0, t1, old, new, sweep=None):
        begin, end = max(event.birth, t0), min(t1, event.birth + event.lifetime)
        if end < begin:
            return None
        items, lower, upper, padding = prepare_sweep(old, new) if sweep is None else sweep
        # <=2ms gravity chords: maximum parabola/chord deviation <5 micrometres.
        times = np.linspace(begin, end, max(1, math.ceil((end - begin) / 0.002)) + 1)
        for a_time, b_time in zip(times[:-1], times[1:]):
            a, b = event.position(a_time), event.position(b_time)
            candidates = np.flatnonzero(
                np.all(np.minimum(a, b) <= upper + event.radius, axis=1)
                & np.all(np.maximum(a, b) >= lower - event.radius, axis=1)
            )
            for index in candidates:
                ob = items[index]
                margin = event.radius + padding[index]
                pa, pb = ob.rotation.T @ (a - ob.center), ob.rotation.T @ (b - ob.center)
                hit = (
                    cylinder_hit(pa, pb, max(ob.half[:2]) + margin, ob.half[2] + margin)
                    if ob.shape == "cylinder"
                    else box_hit(pa, pb, ob.half + margin)
                )
                if hit:
                    return ob.name
        return None

    def advance(self, state, dt, rate, *, burning=False):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Display requires a finite positive physics dt")
        # hit_reason subdivides the swept interval into chords of at most 2 ms,
        # independently of the environment physics step.
        t = float(state["sim_time_s"])
        if self.last_time is not None and t < self.last_time:
            raise ValueError("Spark clock moved backwards")
        burst = 0
        if self.binary_ignition:
            if not burning:
                self.events.clear()
                self.budget = 0.0
                self.burning_active = False
                self.last_time, self.last_obstacles = t, {}
                return
            if not self.burning_active:
                # The first burning frame must show the effect immediately, without
                # waiting for an emission budget or inventing earlier births.
                burst = min(len(self.names), max(1, min(12, len(self.names) // 4)))
            self.burning_active = True
        active = [e for e in self.events if not e.dead]
        # Weak oxidation is not a visible shower of hot fragments. Fade optical
        # emission in between one and two times the configured visible reaction
        # rate; retain the original emission law above that interval. This does
        # not alter chemistry or thermal glow. Binary ignition overrides this
        # historical rate-dependent law with a constant emission frequency.
        strength = min(1.0, max(0.0, float(rate) / self.min_visible_rate - 1.0))
        visibility = strength * strength * (3.0 - 2.0 * strength)
        if visibility == 0 and not self.binary_ignition:
            self.budget = 0.0  # invisible oxidation cannot save up a later burst
        increment = min(self.cap, self.multiplier * max(0.0, float(rate))) * visibility * dt
        if self.binary_ignition:
            increment = self.cap * dt
        needs_birth = bool(self.names) and (burst or self.budget + increment >= self.threshold)
        obs = self.obstacles(state) if active or needs_birth else {}
        sweep = prepare_sweep(self.last_obstacles, obs) if active else None
        for e in active:
            reason = self.hit_reason(
                e,
                self.last_time if self.last_time is not None else t,
                t,
                self.last_obstacles,
                obs,
                sweep,
            )
            if reason or t >= e.birth + e.lifetime:
                e.dead = True
                e.reason = reason or "lifetime"
                self.death_counts[e.reason] = self.death_counts.get(e.reason, 0) + 1
        self.events = [e for e in self.events if not e.dead]
        self.last_time, self.last_obstacles = t, obs
        if not self.names:
            return
        self.budget += increment
        while burst or self.budget >= self.threshold:
            if burst:
                burst -= 1
            else:
                self.budget -= self.threshold
                self.threshold = float(self.clock_rng.uniform(0.7, 1.3))
            used = {e.slot for e in self.events}
            free = [
                (self.cursor + i) % len(self.names)
                for i in range(len(self.names))
                if (self.cursor + i) % len(self.names) not in used
            ]
            if not free:
                raise RuntimeError(
                    "Spark optical pool capacity exceeded; refusing live-slot overwrite"
                )
            slot = free[0]
            self.cursor = (slot + 1) % len(self.names)
            tri = self.triangles[self.rng.choice(len(self.triangles), p=self.probability)]
            u, v = self.rng.random(2)
            u = math.sqrt(u)
            local = (1 - u) * tri[0] + u * (1 - v) * tri[1] + u * v * tri[2]
            pose = state["entities"]["fixture"]
            origin = (
                np.asarray(pose["position"]) + np.asarray(pose.get("rotation", np.eye(3))) @ local
            )
            angle = self.rng.uniform(0, 2 * math.pi)
            speed, vz, life = (
                self.rng.uniform(0.06, 0.16),
                self.rng.uniform(-0.12, 0.04),
                self.rng.uniform(0.14, 0.18),
            )
            amplitude = 6 * min(max(0.0, float(rate)) / 0.02, 1.5) ** 0.25
            if self.binary_ignition:
                amplitude = 12.0
            self.events.append(
                Event(
                    slot,
                    t,
                    origin,
                    np.array([speed * math.cos(angle), speed * math.sin(angle), vz]),
                    life,
                    amplitude,
                    self.radii[slot],
                )
            )
            self.born_count += 1
        self.max_live = max(self.max_live, len(self.events))

    def project(self, state):
        """Idempotent; does not change events, random state, chemistry or deaths."""
        t = float(state["sim_time_s"])
        pose = state["entities"]["fixture"]
        r = np.asarray(pose.get("rotation", np.eye(3)))
        p = np.asarray(pose["position"])
        obs = self.obstacles(state) if self.events else {}
        sweep = prepare_sweep(self.last_obstacles, obs) if self.events else None
        output = {}
        for e in self.events:
            age = t - e.birth
            if e.dead or age < 0 or age >= e.lifetime:
                continue
            if self.hit_reason(
                e,
                self.last_time if self.last_time is not None else t,
                t,
                self.last_obstacles,
                obs,
                sweep,
            ):
                continue
            amp = 4 * e.amplitude * math.exp(-age / 0.11) * min(1.0, (e.lifetime - age) / 0.02)
            output[self.names[e.slot]] = {
                "translation": tuple(r.T @ (e.position(t) - p)),
                "opacity": 0.85,
                "color": (1.0, 0.70, 0.35),
                "emissive_color": (amp, 0.70 * amp, 0.35 * amp),
            }
            if self.binary_ignition:
                output[self.names[e.slot]]["scale"] = (self.display_scale,) * 3
        return output
