"""Mass-conserving qualitative aqueous CuSO4 model, not a laboratory recipe."""

from math import exp, isfinite


class ColdCrystallization:
    """One temperature across hotplate, room and cabinet; accelerated chemistry only.

    The smooth solubility approximation is deliberately qualitative over 4--102 C.
    Crystal mass is anhydrous-equivalent; bound hydrate water remains conserved.
    """

    def __init__(self, rate=3.0):
        if not isfinite(rate) or rate <= 0:
            raise ValueError("process rate must be positive")
        self.rate = rate
        self.temp = 95.0
        self.water_g = 20.0
        self.solute_g = 12.0
        self.crystal_g = 0.0
        self.free_water_g = 20.0
        self.heated_s = 0.0
        self.concentrated = False
        self.entry_crystal_g = None
        self.failure = ""
        self.was_inside = False

    def advance(self, dt, *, heating, inside, closed):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        if self.failure:
            return
        if inside and not self.was_inside:
            if self.temp > 30:
                self.failure = "sample_entered_cabinet_hot"
            elif not self.concentrated:
                self.failure = "sample_not_concentrated"
            elif self.entry_crystal_g is None:
                self.entry_crystal_g = self.crystal_g
        self.was_inside = inside
        h = dt * self.rate
        if heating:
            self.heated_s += dt
            capacity = 30 + 4.18 * self.water_g
            energy = 3 * (155 - self.temp) * h
            evaporation = min(
                self.free_water_g, max(0, energy - (102 - self.temp) * capacity) / 2260
            )
            self.water_g -= evaporation
            self.temp += (energy - evaporation * 2260) / capacity
        else:
            equilibrium, tau = (4.0, 40.0) if inside and closed else (22.0, 55.0)
            self.temp = equilibrium + (self.temp - equilibrium) * exp(-h / tau)
        solubility = 0.20 + 0.0055 * min(102.0, max(4.0, self.temp))
        bound_ratio = 90.075 / 159.609
        self.crystal_g = min(
            self.solute_g,
            max(0, (self.solute_g - solubility * self.water_g) / (1 - solubility * bound_ratio)),
        )
        self.free_water_g = max(0, self.water_g - bound_ratio * self.crystal_g)
        if self.heated_s >= 2 and self.water_g <= 14 and self.crystal_g >= 0.5:
            self.concentrated = True
        if self.free_water_g < 1:
            self.failure = "mother_liquor_depleted"

    def observe(self):
        return {k: v for k, v in vars(self).items() if k != "was_inside"}
