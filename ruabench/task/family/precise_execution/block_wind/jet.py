"""Velocity model for the measured fan outlet."""

from math import sqrt


def local_air_velocity(self, position):
    field = self.config.wind_field
    delta = [position[i] - self.outlet[i] for i in range(3)]
    axial = sum(delta[i] * self.jet_direction[i] for i in range(3))
    if not 0 < axial < field.length_m:
        return (0, 0, 0)
    radial = sqrt(max(0, sum(v * v for v in delta) - axial * axial))
    radius = self.outlet_radius + field.spread * axial
    if radial >= radius:
        return (0, 0, 0)
    speed = (
        field.speed_m_s * (1 - (radial / radius) ** 4) / (1 + (axial / field.decay_length_m) ** 2)
    )
    return tuple(speed * value for value in self.jet_direction)
