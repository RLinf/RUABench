"""Physical trip and concurrency evidence derived solely from simulation state."""

import numpy as np

from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids


class Cooperation:
    def __init__(self):
        self.support = {}
        self.held = {}
        self.released = {}
        self.trips = []
        self.pairs = {}
        self.proof = None
        self.last_s = None

    def observe(self, state, locations, targets):
        t = state["sim_time_s"]
        if t == self.last_s:
            return
        self.last_s = t
        owners = {}
        for name, location in locations.items():
            entity = state["entities"][name]
            ids = grasping_arm_ids(entity)
            if len(ids) == 1:
                force = contact_forces_by_arm(entity).get(ids[0], {})
                if min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1:
                    owners[name] = ids[0]
            trip = self.held.get(name)
            if trip is not None and owners.get(name) != trip["arm"]:
                self.released[name] = self.held.pop(name)
                trip["release_s"] = t
            if name in owners and name not in self.held:
                self.released.pop(name, None)
                origin = self.support.pop(name, None)
                trip = dict(
                    id=len(self.trips),
                    arm=owners[name],
                    bowl=name,
                    start_s=t,
                    origin=origin,
                    delivered=None,
                )
                self.trips.append(trip)
                self.held[name] = trip
            if name not in owners and location:
                self.support[name] = location
                trip = self.released.get(name)
                if trip is not None and location in ("table_support", "receiver"):
                    if (
                        trip["origin"] in ("conveyor", "table_support")
                        and location != trip["origin"]
                    ):
                        trip.update(
                            delivered=location, delivered_s=t, target_xy=targets[name][location]
                        )
                    self.released.pop(name)
        active = sorted(self.held.values(), key=lambda trip: trip["arm"])
        if len(active) == 2 and active[0]["arm"] != active[1]["arm"]:
            key = tuple(trip["id"] for trip in active)
            self.pairs.setdefault(key, []).append(
                [t, *[v for trip in active for v in state["entities"][trip["bowl"]]["position"]]]
            )
        if self.proof is None:
            for ids in list(self.pairs):
                a, b = (self.trips[i] for i in ids)
                if not (a["delivered"] and b["delivered"]):
                    continue
                rows = np.asarray(self.pairs.pop(ids))
                for end in range(len(rows)):
                    count = np.searchsorted(rows[:, 0], rows[end, 0] - 0.5 + 1e-9, side="right")
                    if not count:
                        continue
                    advances = []
                    for k, trip in enumerate((a, b)):
                        xyz = rows[:, 1 + 3 * k : 4 + 3 * k]
                        distance = np.linalg.norm(xyz[:, :2] - trip["target_xy"], axis=1)
                        advances.append(
                            np.maximum(
                                xyz[end, 2] - xyz[:count, 2], distance[:count] - distance[end]
                            )
                        )
                    ok = np.flatnonzero(np.minimum(*advances) >= 0.010)
                    if len(ok):
                        start = int(ok[-1])
                        self.proof = dict(
                            trips=list(ids),
                            start_s=float(rows[start, 0]),
                            end_s=float(rows[end, 0]),
                            progress_m=[float(x[start]) for x in advances],
                            samples=end - start + 1,
                        )
                        return

    def summary(self):
        return dict(
            passed=self.proof is not None, interval=self.proof, trips=[dict(x) for x in self.trips]
        )
