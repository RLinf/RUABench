"""Accelerated, qualitative CuSO4 concentration model; not a lab protocol.

Solute is measured as anhydrous-equivalent grams. The solubility curve and
heat-transfer parameters are illustrative, not fitted experimental data.
"""

from math import isfinite


class CopperEvaporation:
    def __init__(self, rate=1.0):
        if not isfinite(rate) or rate <= 0:
            raise ValueError("process rate must be positive")
        self.rate = rate
        self.time = 0.0
        self.items = [
            dict(temp=95.0, water_g=20.0, free_water_g=20.0, crystal_g=0.0, dehydration=0.0)
        ]
        self.failure = ""
        self.off_time = 0.0
        self.solute_g = 12.0
        self.on = True

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("process dt must be positive")
        if self.failure:
            return
        self.time += dt
        s = self.items[0]
        o = sample["items"][0]
        h = dt * self.rate
        self.on = bool(o["heating_zone"])
        self.off_time = 0.0 if self.on else self.off_time + dt
        # Stored sensible heat remains after removal; evaporation continues.
        power = 3.0 * (155.0 - s["temp"]) if self.on else -0.7 * (s["temp"] - 22.0)
        capacity = 30.0 + 4.18 * s["water_g"]
        energy = power * h
        evaporation = min(s["free_water_g"], max(0, s["temp"] - 45) * 0.00012 * h)
        energy -= evaporation * 2260
        if s["temp"] + energy / capacity > 102 and s["free_water_g"] > 0.01:
            # Effective wet boiling plateau; not a universal 100 C threshold.
            boiling = min(
                max(0, s["free_water_g"] - evaporation),
                max(0, energy - (102 - s["temp"]) * capacity) / 2260,
            )
            evaporation += boiling
            energy -= boiling * 2260
        s["temp"] += energy / capacity
        s["water_g"] = max(0, s["water_g"] - evaporation)
        # Hydrate-bound water is separate from liquid mother liquor.
        solubility = 0.20 + 0.0055 * min(102, max(20, s["temp"]))
        bound_ratio = 90.075 / 159.609
        crystals = max(
            0, (self.solute_g - solubility * s["water_g"]) / (1 - solubility * bound_ratio)
        )
        s["crystal_g"] = min(self.solute_g, crystals)
        s["free_water_g"] = max(0, s["water_g"] - bound_ratio * s["crystal_g"])
        if s["free_water_g"] < 0.2 and s["temp"] > 105:
            s["dehydration"] = min(1, s["dehydration"] + (s["temp"] - 105) * h / 1800)
        if s["dehydration"] >= 0.15:
            self.failure = "crystals_overheated"
        if o["p"][2] < 0.65:
            self.failure = "object_lost"

    def ready(self, sample):
        s = self.items[0]
        return (
            not self.failure
            and not self.on
            and self.off_time >= 5
            and sample["items"][0]["delivered"]
            and 1 <= s["free_water_g"] <= 12
            and s["water_g"] <= 14
            and s["crystal_g"] >= 1
            and s["dehydration"] < 0.02
        )

    def observe(self):
        return dict(
            kind="copper_evaporation",
            time_s=self.time,
            on=self.on,
            items=[dict(self.items[0])],
            failure=self.failure,
            off_time_s=self.off_time,
            solute_g=self.solute_g,
        )


class CaramelConcentration:
    """Qualitative sugar concentration/browning with continuous residual heating."""

    def __init__(self, rate=1.0):
        if not isfinite(rate) or rate <= 0:
            raise ValueError("process rate must be positive")
        self.rate, self.time, self.off_time = rate, 0.0, 0.0
        self.failure, self.on = "", True
        self.items = [dict(temp=95.0, water_g=10.0, caramel=0.0, burnt=0.0)]

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("process dt must be positive")
        if self.failure:
            return
        self.time += dt
        s, o = self.items[0], sample["items"][0]
        h = dt * self.rate
        self.on = bool(o["heating_zone"])
        self.off_time = 0 if self.on else self.off_time + dt
        capacity = 45 + 4.18 * s["water_g"]
        energy = (3 * (190 - s["temp"]) if self.on else -0.9 * (s["temp"] - 22)) * h
        boiling_point = 102 + 5 * (10 - s["water_g"])
        evaporation = min(
            s["water_g"], max(0, energy - (boiling_point - s["temp"]) * capacity) / 2260
        )
        energy -= evaporation * 2260
        s["water_g"] -= evaporation
        s["temp"] += energy / capacity
        s["caramel"] = min(1, s["caramel"] + max(0, s["temp"] - 145) * h / 1800)
        s["burnt"] = min(
            1, s["burnt"] + max(0, s["caramel"] - 0.8) * max(0, s["temp"] - 145) * h / 300
        )
        if s["burnt"] >= 0.10 or s["caramel"] >= 0.98:
            self.failure = "caramel_burnt"
        if o["p"][2] < 0.65:
            self.failure = "object_lost"

    def ready(self, sample):
        s = self.items[0]
        return (
            not self.failure
            and not self.on
            and self.off_time >= 5
            and sample["items"][0]["delivered"]
            and 0.4 <= s["caramel"] <= 0.85
            and s["burnt"] < 0.02
        )

    def observe(self):
        return dict(
            kind="caramel",
            time_s=self.time,
            on=self.on,
            items=[dict(self.items[0])],
            failure=self.failure,
        )


class DualConcentration:
    def __init__(self, rate=1.0):
        self.models = [CopperEvaporation(rate), CaramelConcentration(rate)]
        self.items = [m.items[0] for m in self.models]

    @property
    def time(self):
        return self.models[0].time

    @property
    def failure(self):
        return next(
            (
                f"{name}_{m.failure}"
                for name, m in zip(("copper", "sugar"), self.models)
                if m.failure
            ),
            "",
        )

    def advance(self, dt, sample):
        for m, o in zip(self.models, sample["items"], strict=True):
            m.advance(dt, {"items": [o]})

    def ready(self, sample):
        return not self.failure and all(
            m.ready({"items": [o]}) for m, o in zip(self.models, sample["items"], strict=True)
        )

    def observe(self):
        return dict(
            kind="dual_concentration",
            time_s=self.time,
            items=[dict(s) for s in self.items],
            failure=self.failure,
            sources_on=[m.on for m in self.models],
        )
