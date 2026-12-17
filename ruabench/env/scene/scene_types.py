from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EntitySpec:
    entity_id: str
    role: str
    asset_id: str
    position: tuple[float, float, float]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    prim_path: str | None = None
    kind: str = "usd"

    def __post_init__(self):
        from math import isfinite

        if not self.entity_id or self.role not in {
            "robot",
            "conveyor",
            "movable",
            "container",
            "movable_container",
            "static",
            "mechanism",
        }:
            raise ValueError("invalid entity identity or role")
        if len(self.position) != 3 or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, float, np.integer, np.floating))
            or not isfinite(v)
            for v in self.position
        ):
            raise ValueError("entity position must contain three finite numbers")
        if self.prim_path is not None and not self.prim_path.startswith("/World/"):
            raise ValueError("entity prim_path must be below /World")


@dataclass(frozen=True)
class RaySpec:
    ray_id: str
    origin: tuple[float, float, float]
    direction: tuple[float, float, float] = (0, 0, -1)
    distance_m: float = 2.0
    origin_entity: str = ""
    exclude_entities: tuple[str, ...] = ()
    footprint_half_size_m: tuple[float, float] = (0.0, 0.0)
    footprint_targets: tuple[str, ...] = ()

    def __post_init__(self):
        from math import isfinite

        for name in (
            "origin",
            "direction",
            "exclude_entities",
            "footprint_half_size_m",
            "footprint_targets",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.ray_id or len(self.origin) != 3 or len(self.direction) != 3:
            raise ValueError("ray requires identity and finite xyz vectors")
        if not all(isfinite(v) for v in (*self.origin, *self.direction, self.distance_m)):
            raise ValueError("ray values must be finite")
        if self.distance_m <= 0 or abs(sum(v * v for v in self.direction) - 1) > 1e-8:
            raise ValueError("ray requires positive distance and unit direction")
        if not isinstance(self.origin_entity, str) or any(
            not isinstance(n, str) or not n for n in self.exclude_entities
        ):
            raise ValueError("ray entities require names")
        half = self.footprint_half_size_m
        if (
            len(half) != 2
            or not all(isfinite(v) and v >= 0 for v in half)
            or bool(self.footprint_targets) != all(v > 0 for v in half)
            or (not self.footprint_targets and any(half))
            or any(not isinstance(n, str) or not n for n in self.footprint_targets)
            or len(set(self.footprint_targets)) != len(self.footprint_targets)
            or (self.footprint_targets and self.direction != (0, 0, -1))
        ):
            raise ValueError(
                "ray footprint requires positive xy half-size, named targets and vertical direction"
            )


@dataclass(frozen=True)
class SceneSpec:
    entities: tuple[EntitySpec, ...]
    sampled: Mapping[str, Any]
    label: str = ""
    rays: tuple[RaySpec, ...] = ()

    def __post_init__(self):
        ids = {entity.entity_id for entity in self.entities}
        for ray in self.rays:
            if (ray.origin_entity and ray.origin_entity not in ids) or any(
                name not in ids for name in (*ray.exclude_entities, *ray.footprint_targets)
            ):
                raise ValueError("ray must reference declared entities")


def configured_entities(task_id: str, definitions) -> tuple[EntitySpec, ...]:
    if not definitions:
        raise ValueError(f"{task_id}: resolved task entities are required")
    from omegaconf import OmegaConf

    if OmegaConf.is_config(definitions):
        definitions = OmegaConf.to_container(definitions, resolve=True)
    builder = SceneBuilder()
    for data in definitions:
        if not isinstance(data, dict) or set(data) - {
            "entity_id",
            "role",
            "asset_id",
            "position",
            "parameters",
            "prim_path",
            "kind",
        }:
            raise ValueError("unknown or invalid entity fields")
        builder.add(EntitySpec(**data))
    return builder.entities


class SceneBuilder:
    def __init__(self) -> None:
        self._entities: dict[str, EntitySpec] = {}
        self._rays: dict[str, RaySpec] = {}

    def add_ray(self, ray: RaySpec) -> None:
        if ray.ray_id in self._rays:
            raise ValueError(f"duplicate ray_id: {ray.ray_id}")
        self._rays[ray.ray_id] = ray

    @property
    def rays(self) -> tuple[RaySpec, ...]:
        return tuple(self._rays.values())

    def add(self, entity: EntitySpec) -> None:
        if entity.entity_id in self._entities:
            raise ValueError(f"duplicate entity_id: {entity.entity_id}")
        self._entities[entity.entity_id] = entity

    @property
    def entities(self) -> tuple[EntitySpec, ...]:
        return tuple(self._entities.values())


@dataclass(frozen=True)
class DeviceCommand:
    entity_id: str
    speed_m_s: float


@dataclass(frozen=True)
class JointPositionCommand:
    entity_id: str
    position_m: float


@dataclass(frozen=True)
class JointAngleCommand:
    entity_id: str
    angle_rad: float


@dataclass(frozen=True)
class JointVelocityCommand:
    entity_id: str
    velocity_m_s: float


@dataclass(frozen=True)
class JointTargetsCommand:
    entity_id: str
    positions: tuple[float, ...]


@dataclass(frozen=True)
class BodyWrenchCommand:
    """World-frame force (N) and torque (N m), applied for one physics step."""

    entity_id: str
    force_n: tuple[float, float, float] = (0, 0, 0)
    torque_nm: tuple[float, float, float] = (0, 0, 0)


@dataclass(frozen=True)
class PartCollisionCommand:
    """Toggle one explicitly declared consumable collider, never an entity root."""

    entity_id: str
    part_id: str
    enabled: bool


@dataclass(frozen=True)
class VisualCommand:
    entity_id: str
    part_id: str = ""
    color: tuple[float, float, float] | None = None
    scale: tuple[float, float, float] | None = None
    translation: tuple[float, float, float] | None = None
    opacity: float | None = None
    orientation_wxyz: tuple[float, float, float, float] | None = None
    emissive_color: tuple[float, float, float] | None = None
    mesh_points: tuple[tuple[float, float, float], ...] | NDArray | None = None
    mesh_uvs: tuple[tuple[float, float], ...] | None = None
    mesh_colors: tuple[tuple[float, float, float], ...] | NDArray | None = None
    roughness: float | None = None
    material_mode: str | None = None
    texture_path: str | None = None
    material_filters: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConveyorStockCommand:
    """Move enrolled stock between off-camera infeed and return positions."""

    entity_id: str
    position_m: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
    speed_m_s: float = 0.0


@dataclass(frozen=True)
class BodyReleaseCommand:
    """Place a reserved projectile at its outlet once, then use normal physics."""

    entity_id: str
    position_m: tuple[float, float, float]
    linear_m_s: tuple[float, float, float]
    angular_rad_s: tuple[float, float, float]


@dataclass(frozen=True)
class ReleaseConnectionCommand:
    entity_id: str
    connection_id: str
