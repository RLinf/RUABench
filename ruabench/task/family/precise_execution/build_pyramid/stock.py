"""Finite inventories on a continuously running conveyor with an off-camera return."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from ruabench.env.scene.scene_types import ConveyorStockCommand
from ruabench.task.family.precise_execution.build_pyramid.mixed_stock import (
    MAX_PICK_X_M,
    MIN_PICK_X_M,
    WIDE_STOCK_BANDS,
    mixed_stock_pose,
)

SPEED_M_S = 0.02
INFEED_Y_M = -1.255
OUTFEED_Y_M = 1.10
MIXED_INFEED_SPACING_M = 0.112
DECK_Z_M = 0.821
PICK_Y_M = {"left": 0.20, "right": -0.20}
PICK_X_M = {"left": 0.121, "right": 0.113}
IDENTITY = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Stock:
    name: str
    lane_x: float
    half_z: float
    orientation: tuple
    on_belt: bool
    park: tuple
    time_to_feed: float
    kind: str
    arm: str


class ContinuousStock:
    """Meter seed-reproducible stock independently of any agent or policy."""

    def __init__(self, declarations, seed):
        self.speed_m_s = next(
            (float(e.parameters["speed_m_s"]) for e in declarations if e.entity_id == "feed"),
            SPEED_M_S,
        )
        self.mixed_stock = any(
            e.entity_id == "feed" and e.parameters.get("mixed_stock") for e in declarations
        )
        feed = next((e.parameters for e in declarations if e.entity_id == "feed"), {})
        self.infeed_y_m = float(feed.get("infeed_y_m", INFEED_Y_M))
        self.wide = feed.get("wide_stock", False)
        self.bands = WIDE_STOCK_BANDS[1:] if feed.get("outer_only") else WIDE_STOCK_BANDS
        self.spacing_m = float(feed.get("stock_spacing_m", MIXED_INFEED_SPACING_M))
        self.x_range = tuple(feed.get("stock_x_range_m", (MIN_PICK_X_M, MAX_PICK_X_M)))
        self.rng = Random(seed)
        self.station_mix = {
            "left": {"required": Counter(), "other": Counter()},
            "right": {"required": Counter(), "other": Counter()},
        }
        self.rows = {}
        self.waiting = {}
        self.loads = Counter()
        self.returns = Counter()
        self.total_returns = 0
        self.arrivals = []
        self.visible_passes = Counter()
        self.last_position = {}
        self.live = set()
        self.next_band = {}
        self.clock_s = 0.0
        for decl in declarations:
            p = decl.parameters
            if not p.get("conveyor_stock"):
                continue
            row = Stock(
                decl.entity_id,
                float(p["stock_x"]),
                float(p["stock_half_z"]),
                tuple(p["initial_orientation_wxyz"]),
                bool(p.get("stock_on_belt")),
                tuple(p["stock_park"]),
                float(p.get("stock_first_s", 0)),
                p.get("pyramid_kind", ""),
                p.get("grasp_arm_id", ""),
            )
            self.rows[row.name] = row
            if self.wide:
                band = min(
                    range(len(self.bands)),
                    key=lambda index: abs(row.lane_x - sum(self.bands[index][0]) / 2),
                )
                # Recycle every item through all three regions of the belt.
                self.next_band[row.name] = (
                    (band + 1) % len(self.bands)
                    if row.on_belt
                    else (len(self.next_band) % len(self.bands))
                )
            if row.on_belt:
                self.live.add(row.name)
                self.loads[row.name] = 1
            else:
                self.waiting[row.name] = row.time_to_feed
        order = list(self.rows)
        self.rng.shuffle(order)
        self.inlet_rank = {name: index for index, name in enumerate(order)}
        self.next_infeed_s = (
            self.rng.uniform(0.07, 0.14) if self.mixed_stock else Random(seed).uniform(0.07, 0.14)
        )
        self.next_wanted_s = 3.3

    def ready(self, state, now):
        if now < self.next_infeed_s:
            return False
        spacing = self.spacing_m if self.mixed_stock else 0.064
        belt_guard = any(
            state[name]["position"][1] < self.infeed_y_m + spacing
            for name in self.live
            if name in state and state[name]["position"][2] >= DECK_Z_M - 0.005
        )
        return now >= self.next_infeed_s and not belt_guard

    def open_bands(self, entities):
        inlet_stock = [
            entities[name]["position"]
            for name in self.live
            if entities[name]["position"][2] >= DECK_Z_M - 0.005
        ]
        return [
            index
            for index, (bounds, spacing, _) in enumerate(self.bands)
            if all(
                not bounds[0] - 0.025 <= x <= bounds[1] + 0.025 or y >= self.infeed_y_m + spacing
                for x, y, _ in inlet_stock
            )
        ]

    def update(self, state):
        now = float(state["sim_time_s"])
        entities = state["entities"]
        cmds = []
        self.clock_s = now
        live_tuple = getattr(self, "_sorted_live_cache", None)
        if live_tuple is None or len(live_tuple) != len(self.live):
            live_tuple = self._sorted_live_cache = tuple(sorted(self.live))
        for name in live_tuple:
            piece = entities[name]
            x, y, z = piece["position"]
            previous_y = self.last_position.get(name, y)
            self.last_position[name] = y
            if previous_y < -0.62 <= y and x > 0.086 and z >= DECK_Z_M - 0.004:
                self.visible_passes[name] += 1
            if self.mixed_stock and 0.815 < z < 0.88 and not piece.get("grasped"):
                group = "required" if self.rows[name].kind else "other"
                for arm, station in PICK_Y_M.items():
                    if previous_y < station <= y:
                        self.station_mix[arm][group][str(round(x * 100))] += 1
            if not piece.get("grasped") and (
                (y >= OUTFEED_Y_M and x > 0.086) or (abs(y) > 1.02 and z < 0.74)
            ):
                row = self.rows[name]
                cmds.append(ConveyorStockCommand(name, row.park, row.orientation))
                self.live.remove(name)
                self._sorted_live_cache = None
                self.returns[name] += 1
                self.total_returns += 1
                self.last_position.pop(name, None)
                self.waiting[name] = now + (
                    0.45 if self.mixed_stock else (2.4 if row.kind else 0.35)
                )
        open_bands = self.open_bands(entities) if self.wide and now >= self.next_infeed_s else []
        if open_bands or (not self.wide and self.ready(entities, now)):
            available = [
                (name, time)
                for name, time in self.waiting.items()
                if time <= now
                and (not self.wide or self.next_band[name] in open_bands)
                and (self.mixed_stock or not self.rows[name].kind or now >= self.next_wanted_s)
            ]
            if available:
                if self.mixed_stock:
                    name, _ = min(available, key=lambda pair: (pair[1], self.inlet_rank[pair[0]]))
                else:
                    name, _ = min(
                        available,
                        key=lambda pair: (
                            not bool(self.rows[pair[0]].kind and not self.loads[pair[0]]),
                            pair[1],
                            pair[0],
                        ),
                    )
                row = self.rows[name]
                band = self.next_band[name] if self.wide else None
                bounds = self.bands[band][0] if band is not None else self.x_range
                if band is not None:
                    self.next_band[name] = (band + 1) % len(self.bands)
                inlet_x, orientation = (
                    mixed_stock_pose(self.rng, bounds)
                    if self.mixed_stock
                    else (row.lane_x, row.orientation)
                )
                cmds.append(
                    ConveyorStockCommand(
                        name,
                        (inlet_x, self.infeed_y_m, DECK_Z_M + row.half_z + 0.00003),
                        orientation,
                        self.speed_m_s,
                    )
                )
                self.live.add(name)
                self._sorted_live_cache = None
                self.loads[name] += 1
                del self.waiting[name]
                self.arrivals.append((round(now, 4), name))
                self.next_infeed_s = now + (0.24 if self.wide else 0.80)
                if row.kind:
                    self.next_wanted_s = now + 3.30
        return tuple(cmds)
