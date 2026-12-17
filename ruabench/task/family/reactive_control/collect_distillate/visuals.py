"""Read-only representative boiling/condensation visuals, never process physics.

Water vapor is invisible. The faint ellipsoids represent condensed fine water
droplets *inside the cooled condenser*, not white steam in the hot head or an
external smoke plume. Counts are representative, not a particle-fluid model.
Only evaporation rate, condensation rate, held condensate and elapsed time
drive these parts. No success, flame, target amount or score is consulted.

Asset contract:32 sphere bubbles R3mm;4 XY torus ripples majorR10mm/tubeR0.3mm;
12 sphere condensate drops R1.3mm;6 independently shaded mist spheres R2mm.
Translations are local to the fixed distillation apparatus. All are strictly
noncolliding visual parts. Caller may pass a dimensionless0..1 boiling strength
with a short visual-only lag (~0.35s) to retain already-rising bubbles.
"""

from math import cos, isfinite, pi, sin, sqrt

REFERENCE_RATE_ML_S = 0.0211148069976
REFERENCE_CONDENSATE_ML = REFERENCE_RATE_ML_S * 2.0
BOILER_CENTER_M = (0.0, 0.0, 0.243)
BOILER_RADIUS_M = 0.072
LIQUID_SURFACE_Z_M = 0.2317498660062675
CONDENSER_A_M = (0.0, 0.065, 0.435)
CONDENSER_B_M = (0.0, 0.50, 0.285)
CONDENSER_INNER_RADIUS_M = 0.006


def _clamp(value):
    return max(0.0, min(1.0, value))


def _signal(obs, key):
    value = float(obs.get(key, 0.0))
    if not isfinite(value) or value < 0:
        raise ValueError(f"visual process signal {key} must be finite and nonnegative")
    return value


def _part(name, position, scale, opacity):
    return {
        "name": name,
        "translation": tuple(float(v) for v in position),
        "scale": tuple(float(v) for v in scale),
        "opacity": _clamp(float(opacity)),
    }


def process_visual_state(obs, time_s, boiling_visual_strength=None):
    """Return54 nonphysical part states without changing ``obs``.

    Rates/stock only set activity; elapsed time phases existing representative
    objects. The zero-flow boundary never depends on success or flame state.
    ``boiling_visual_strength`` is already normalized0..1, not mL/s.
    """
    time_s = float(time_s)
    if not isfinite(time_s) or time_s < 0:
        raise ValueError("visual time must be finite and nonnegative")
    boil = _signal(obs, "boiling_rate_ml_s")
    condense = _signal(obs, "condensing_rate_ml_s")
    condensate = _signal(obs, "condensate_ml")
    strength = _clamp(boil / REFERENCE_RATE_ML_S)
    if boiling_visual_strength is not None:
        if isinstance(boiling_visual_strength, bool):
            raise ValueError("boiling visual strength is a numerical activity, not a flag")
        value = float(boiling_visual_strength)
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("boiling visual strength must lie in0..1")
        strength = value
    condensation = _clamp(condense / REFERENCE_RATE_ML_S)
    liquid_loading = _clamp(condensate / REFERENCE_CONDENSATE_ML)
    states = []

    # Twelve active representative paths at nominal boiling. Place them on the
    # front(+X) half so the main camera can see them through the water/flask.
    # Paths/radii leave an explicit margin inside the spherical liquid cavity.
    for i in range(32):
        radial = 0.010 + 0.025 * ((i * 7) % 17) / 16
        angle = -1.15 + 2.30 * ((i * 11) % 29) / 28
        x, y = radial * cos(angle), radial * sin(angle)
        maximum_radius = 0.0025 + 0.0013 * ((i * 5) % 13) / 12
        floor = BOILER_CENTER_M[2] - sqrt(BOILER_RADIUS_M**2 - radial**2)
        bottom = floor + 0.005 + maximum_radius
        top = LIQUID_SURFACE_Z_M - maximum_radius - 0.0003
        lifetime = (top - bottom) / (0.13 + 0.035 * (i % 5) / 4)
        phase = (time_s / lifetime + i * 0.38196601125) % 1.0
        z = bottom + (top - bottom) * phase
        radius = 0.002 + (maximum_radius - 0.002) * phase
        active = _clamp(strength * 12.0 - i)
        envelope = sin(pi * phase) ** 0.35
        states.append(
            _part(f"boil_bubble_{i}", (x, y, z), (radius / 0.003,) * 3, 0.72 * active * envelope)
        )

    # Surface rings are separate thin visuals; no mean liquid level/volume is
    # changed. They expand and fade at the actual boiler liquid surface.
    for i in range(4):
        phase = (time_s / 0.85 + i * 0.25) % 1.0
        radius = 0.0035 + 0.0165 * phase
        x = 0.015 + 0.004 * (i % 2)
        y = (-0.012, 0.009, -0.003, 0.016)[i]
        states.append(
            _part(
                f"boil_ripple_{i}",
                (x, y, LIQUID_SURFACE_Z_M + 0.00010),
                (radius / 0.010, radius / 0.010, 0.6),
                0.42 * strength * (1.0 - phase) ** 0.8,
            )
        )

    direction = tuple(b - a for a, b in zip(CONDENSER_A_M, CONDENSER_B_M))
    length = sqrt(sum(v * v for v in direction))
    axis = tuple(v / length for v in direction)
    # Gravity projected onto the radial plane gives the lower inner wall.
    lower = (0.0, axis[2], -axis[1])
    for i in range(12):
        phase = (time_s / (3.0 + 0.2 * (i % 3)) + i * 0.38196601125) % 1.0
        along = 0.08 + 0.84 * phase
        radius = 0.0009 + 0.0004 * phase
        around = -0.55 + 1.1 * ((i * 5) % 11) / 10
        radial = CONDENSER_INNER_RADIUS_M - radius - 0.00035
        offset = (
            radial * sin(around),
            radial * cos(around) * lower[1],
            radial * cos(around) * lower[2],
        )
        position = tuple(a + along * d + off for a, d, off in zip(CONDENSER_A_M, direction, offset))
        active = _clamp(liquid_loading * 4.0 - i)
        envelope = min(1.0, phase / 0.06, (1.0 - phase) / 0.06)
        # At small inventory, shrink the water bead as well as fading it; do
        # not leave large solid-looking drops after the actual pool drains.
        size = max(0.03, liquid_loading ** (1.0 / 3.0)) * radius / 0.0013
        states.append(_part(f"condense_drop_{i}", position, (size,) * 3, 0.80 * active * envelope))

    # These faint moving spots are a conservative condensation-scattering
    # approximation inside the cold tube, not a visible water-vapor density.
    # R2mm*max(scale)=3.6mm plus0.4mm center offset stays inside R6mm core.
    for i in range(6):
        along = 0.20 + 0.105 * i + 0.018 * sin(time_s * 1.1 + i)
        center = tuple(a + along * d for a, d in zip(CONDENSER_A_M, direction))
        position = (center[0] + 0.00035 * sin(time_s * 0.8 + i), center[1], center[2])
        flutter = 0.65 + 0.35 * sin(time_s * 1.3 + i * 0.7) ** 2
        states.append(
            _part(f"condense_mist_{i}", position, (0.8, 1.8, 0.8), 0.045 * condensation * flutter)
        )
    return states
