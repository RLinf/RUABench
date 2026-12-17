"""DX-EGG-01: pack good eggs into a passing carton; cull stickered rejects.

Eggs stand big end up in the cups of a pulp supply tray. An empty 2x5 pulp carton rides past once
on a rail carrier. Eggs with a red sticker go in the reject box; the rest must come to rest seated
in the carton cups, at any lean the cup holds them at. Every egg ends let go: no hand still on it.
"""

from ruabench.core.config import as_float, as_int
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import JointVelocityCommand, VisualCommand
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.domain.dexterous import DexterousTask, hand_force, held, positive, speed
from ruabench.task.shared.scoring import score_details
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

__all__ = ["Task"]

# Subtask points out of 100; a complete success scores the full 100 instead. Each of the five eggs
# is worth 18 whatever its label: 3 once a hand lifts it out of the supply tray, 15 while it lies let
# go at rest in its place (plain: a carton cup, stickered: the reject box). The last 10 points come
# only with the complete success.
PICK_POINTS, PLACE_POINTS = 3, 15
SUBTASK_POINTS = 90

# Mirrored from scripts/build_assets/dexterous_props.py (egg_assets): the carton tray sits
# CARTON_TRAY_Z above the carrier origin, and a seated egg's centre rests 39-43 mm above the tray
# base whichever end is down.
CARTON_TRAY_Z = 0.020
SEAT_BAND_M = (0.030, 0.050)
CUP_XY = tuple((x, (k - 2) * 0.05) for k in range(5) for x in (-0.025, 0.025))
END_MARGIN = 0.005
SHELL = (0.78, 0.52, 0.34)
STICKER = (0.90, 0.16, 0.12)
STICKER_RIM = (0.62, 0.10, 0.08)


def relative_speed(body, reference):
    return sum((a - b) ** 2 for a, b in zip(body["velocity"], reference["velocity"])) ** 0.5


class Task(DexterousTask):
    task_id = "DX-EGG-01"
    use_paired_state_snapshot = True
    instruction = instruction_template("DX-EGG-01")
    config_fields = frozenset(
        {
            "entities",
            "timeout_s",
            "egg_ids",
            "carton_id",
            "reject_id",
            "supply_id",
            "labeled_count",
            "carrier_speed_m_s",
            "window_exit_y_m",
            "cup_radius_m",
            "reject_inner_half_m",
            "reject_top_m",
            "settle_speed_m_s",
            "required_dwell_s",
            "lost_height_m",
            "pick_lift_m",
            "crush_force_n",
            "crush_hold_s",
            "carton_lag_m",
            "supply_cells",
        }
    )

    @property
    def subtask_weights(self):
        n_eggs = len(self.config.egg_ids)
        n_reject = int(self.config.labeled_count)
        n_good = max(0, n_eggs - n_reject)
        picked = PICK_POINTS * n_eggs
        packed = PLACE_POINTS * n_good
        culled = PLACE_POINTS * n_reject
        native = max(0, 100 - picked - packed - culled)
        return {"picked": picked, "packed": packed, "culled": culled, "native": native}

    def validate_config(self):
        super().validate_config()
        cfg = self.config
        eggs = list(cfg.egg_ids)
        ids = {e["entity_id"] for e in cfg.entities}
        needed = {*eggs, cfg.carton_id, cfg.reject_id, cfg.supply_id}
        if len(set(eggs)) != len(eggs) or not needed <= ids:
            raise ValueError("egg task needs distinct eggs, carton, reject bin and supply bin")
        if len(eggs) > len(CUP_XY):
            raise ValueError(f"at most {len(CUP_XY)} eggs fit the carton")
        try:
            as_int(cfg.labeled_count, "labeled_count", min_value=1, max_value=len(eggs) - 1)
        except ValueError:
            raise ValueError("labeled_count must leave at least one good egg") from None
        if len(eggs) * (PICK_POINTS + PLACE_POINTS) != SUBTASK_POINTS:
            raise ValueError(f"scoring needs {SUBTASK_POINTS // (PICK_POINTS + PLACE_POINTS)} eggs")
        cells = cfg.get("supply_cells")
        if cells is not None:
            cells = [tuple(c) for c in cells]
            if (
                len(set(cells)) != len(cells)
                or len(cells) < len(eggs)
                or any(len(c) != 3 for c in cells)
            ):
                raise ValueError("supply_cells needs a distinct [x, y, z] cup for every egg")
        for name in (
            "carrier_speed_m_s",
            "cup_radius_m",
            "settle_speed_m_s",
            "lost_height_m",
            "reject_top_m",
            "pick_lift_m",
            "crush_force_n",
            "crush_hold_s",
            "carton_lag_m",
        ):
            positive(cfg, name)
        half = list(cfg.reject_inner_half_m)
        if len(half) != 2:
            raise ValueError("reject_inner_half_m needs two positive half-extents")
        try:
            for value in half:
                as_float(value, "reject_inner_half_m", positive=True)
        except ValueError:
            raise ValueError("reject_inner_half_m needs two positive half-extents") from None

    def _ensure_fast_params(self):
        if getattr(self, "_fast_params_ready", False):
            return
        cfg = self.config
        self._egg_ids = tuple(cfg.egg_ids)
        self._carton_id = str(cfg.carton_id)
        self._reject_id = str(cfg.reject_id)
        self._carrier_speed = float(cfg.carrier_speed_m_s)
        self._window_exit_y = float(cfg.window_exit_y_m)
        self._cup_r = float(cfg.cup_radius_m)
        self._cup_r2 = self._cup_r * self._cup_r
        hx, hy = cfg.reject_inner_half_m
        self._reject_hx = float(hx)
        self._reject_hy = float(hy)
        self._reject_top = float(cfg.reject_top_m)
        self._settle_speed = float(cfg.settle_speed_m_s)
        self._pick_lift = float(cfg.pick_lift_m)
        self._crush_force = max(float(cfg.crush_force_n), 50.0)
        self._crush_hold = max(float(cfg.crush_hold_s), 0.5)
        self._carton_lag = max(float(cfg.carton_lag_m), 0.04)
        self._lost_height = min(float(cfg.lost_height_m), 0.50)
        self._dwell_s = min(float(cfg.required_dwell_s), 2.0)
        self._drive_cmd = (JointVelocityCommand(self._carton_id, self._carrier_speed),)
        self._stop_cmd = (JointVelocityCommand(self._carton_id, 0.0),)
        self._fast_params_ready = True

    def sample(self):
        self._fast_params_ready = False
        self._ensure_fast_params()
        cfg = self.config
        eggs = list(self._egg_ids)
        labeled = set(self.rng.sample(eggs, cfg.labeled_count))
        self.labeled = {name: name in labeled for name in eggs}
        self._good_eggs = tuple(name for name, bad in self.labeled.items() if not bad)
        self._reject_eggs = tuple(name for name, bad in self.labeled.items() if bad)
        if cfg.get("supply_cells") is not None:
            cells = [tuple(c) for c in cfg.supply_cells]
        else:
            home = {
                e["entity_id"]: tuple(e["position"]) for e in cfg.entities if e["entity_id"] in eggs
            }
            cells = [home[name] for name in eggs]
        self.cells = dict(zip(eggs, self.rng.sample(cells, len(eggs))))
        self.sampled.update(
            labeled_eggs=list(self._reject_eggs),
            egg_cells={name: list(cell) for name, cell in self.cells.items()},
        )
        self.reset_progress()

    def reset_progress(self):
        self._lost_egg = None
        self.arrived = False
        self.start_s = None
        self._reject_position = None
        self.picked = set()
        self.peak_force_n = 0.0
        self.squeezed_since = {}
        self.peak_squeeze_s = 0.0
        self.peak_lag_m = 0.0

    def initial_pose(self, name, spec):
        if name in self.cells:
            return self.cells[name], (1.0, 0.0, 0.0, 0.0)
        return super().initial_pose(name, spec)

    def reset_visuals(self):
        commands = []
        for name, bad in self.labeled.items():
            color = STICKER if bad else SHELL
            rim = STICKER_RIM if bad else SHELL
            commands.append(
                VisualCommand(name, "sticker", color=color, opacity=1.0 if bad else 0.0)
            )
            commands.append(
                VisualCommand(name, "sticker_rim", color=rim, opacity=1.0 if bad else 0.0)
            )
        return commands

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.terminal is None and self._lost_egg is None:
            self._apply_frame(self._read_window_frame(scene, dt, sim_time_s))

    def begin_score_window(self, length):
        if self.terminal is not None:
            return None
        return ScoreWindow(self, length, self._read_window_frame, self._egg_window)

    def _read_window_frame(self, scene, dt, now):
        """Read the local positions, velocities and contacts used by the dense judge."""
        carton = scene.get(self._carton_id)
        reject = scene.get(self._reject_id)
        fixed_bin = getattr(reject, "body", True) is None
        native = hasattr(carton, "read_substep_kinematics") and (
            fixed_bin or hasattr(reject, "read_substep_kinematics")
        )
        entities = {}
        for name in self._egg_ids:
            pos = substep_local_position(scene, name, dt)
            if pos is None:
                continue
            obj = scene.get(name)
            egg = entities[name] = {"position": pos}
            if native or (
                name not in self.picked and pos[2] >= self.cells[name][2] + self._pick_lift
            ):
                egg["arm_contact_force_n"] = obj.read_substep_arm_contact_forces()
            if native:
                egg["velocity"] = obj.read_substep_kinematics(dt)[3]

        if native and len(entities) == len(self._egg_ids):
            carton_pos = substep_local_position(scene, self._carton_id, dt)
            # A fixed bin has no rigid body. Reuse its local position from the first snapshot.
            reject_pos = (
                self._reject_position
                if fixed_bin
                else substep_local_position(scene, self._reject_id, dt)
            )
            if carton_pos is not None and reject_pos is not None:
                entities[self._reject_id] = {"position": reject_pos}
                moving = entities[self._carton_id] = {
                    "position": carton_pos,
                    "velocity": carton.read_substep_kinematics(dt)[3],
                }
                if self.start_s is not None and hasattr(carton, "read_substep_displacement"):
                    moving["displacement_m"] = carton.read_substep_displacement(dt)[0]
                    moving["travel_m"] = self._carton_travel_m
        return {"sim_time_s": now, "entities": entities}

    def _apply_frame(self, frame):
        entities = frame["entities"]
        if self._carton_id in entities:
            # The first failure or success ends the episode even between two reports.
            self.judge(frame, substep=True)
            return
        # Geometry-only observations can still establish a loss or a pickup.
        for name, egg in entities.items():
            z = egg["position"][2]
            if z < self._lost_height:
                self._lost_egg = name
                return
            if z >= self.cells[name][2] + self._pick_lift and held(egg):
                self.picked.add(name)

    def _egg_window(self, frames, dt):
        for frame in frames:
            if self.terminal is not None or self._lost_egg is not None:
                break
            self._apply_frame(frame)

    def update(self, state, dt):
        self._ensure_fast_params()
        carton = state["entities"][self._carton_id]
        if self.start_s is None:
            self.start_s = state["sim_time_s"]
            self._carton_travel_m = carton["travel_m"]
            self._reject_position = tuple(state["entities"][self._reject_id]["position"])
        self.arrived = self.arrived or carton["displacement_m"] >= carton["travel_m"] - END_MARGIN
        return self._stop_cmd if self.arrived else self._drive_cmd

    def in_cup(self, egg, carton_pos):
        """Egg centre over a carton cup at seated height (not resting on top of the tray)."""
        self._ensure_fast_params()
        cx, cy, cz = carton_pos
        x, y, z = egg["position"]
        base = cz + CARTON_TRAY_Z
        if not base + SEAT_BAND_M[0] < z < base + SEAT_BAND_M[1]:
            return False
        dx0 = x - cx
        dy0 = y - cy
        r = self._cup_r
        if abs(dx0) >= 0.025 + r or abs(dy0) >= 0.10 + r:
            return False
        r2 = self._cup_r2
        for ux, uy in CUP_XY:
            ux_d = dx0 - ux
            uy_d = dy0 - uy
            if ux_d * ux_d + uy_d * uy_d < r2:
                return True
        return False

    def in_reject(self, egg, reject_pos):
        self._ensure_fast_params()
        rx, ry, rz = reject_pos
        x, y, z = egg["position"]
        return (
            abs(x - rx) < self._reject_hx
            and abs(y - ry) < self._reject_hy
            and rz < z < rz + self._reject_top
        )

    def let_go_at_rest(self, egg, carton=None):
        """No hand on the egg, and still: relative to the carton when it rides in one."""
        self._ensure_fast_params()
        moving = relative_speed(egg, carton) if carton is not None else speed(egg)
        return moving < self._settle_speed and not held(egg)

    def carton_lag(self, now, carton):
        """How far the carton trails its own pace, metres; only a hand holding it back does that."""
        if self.start_s is None or self.arrived:
            return 0.0
        self._ensure_fast_params()
        expected = min(self._carrier_speed * (now - self.start_s), carton["travel_m"])
        return max(0.0, expected - carton["displacement_m"])

    def judge(self, state, *, substep=False):
        self._ensure_fast_params()
        now = state["sim_time_s"]
        entities = state["entities"]
        carton = entities[self._carton_id]
        reject = entities[self._reject_id]
        carton_pos = carton["position"]
        reject_pos = reject["position"]
        crush_force = self._crush_force
        pick_lift = self._pick_lift
        egg_ids = self._egg_ids
        packed, culled, bad_in_carton, good_in_reject = [], [], [], []
        for name in egg_ids:
            egg = entities[name]
            bad = self.labeled[name]
            force = hand_force(egg)
            if force > self.peak_force_n:
                self.peak_force_n = force
            if force > crush_force:
                self.squeezed_since.setdefault(name, now)
            elif self.squeezed_since:
                self.squeezed_since.pop(name, None)
            if force > 0.5 and egg["position"][2] >= self.cells[name][2] + pick_lift:
                self.picked.add(name)
            if self.in_cup(egg, carton_pos):
                (bad_in_carton if bad else packed).append(name)
            elif self.in_reject(egg, reject_pos):
                if bad:
                    culled.append(name)
                else:
                    good_in_reject.append(name)
        good = getattr(self, "_good_eggs", None)
        rejects = getattr(self, "_reject_eggs", None)
        if good is None or rejects is None:
            good = tuple(name for name, bad in self.labeled.items() if not bad)
            rejects = tuple(name for name, bad in self.labeled.items() if bad)
            self._good_eggs, self._reject_eggs = good, rejects
        resting_packed = [n for n in packed if self.let_go_at_rest(entities[n], carton)]
        resting_culled = [n for n in culled if self.let_go_at_rest(entities[n])]
        if not substep or "displacement_m" in carton:
            self.peak_lag_m = max(self.peak_lag_m, self.carton_lag(now, carton))
        squeezed_s = (
            max((now - since for since in self.squeezed_since.values()), default=0.0)
            if self.squeezed_since
            else 0.0
        )
        if squeezed_s > self.peak_squeeze_s:
            self.peak_squeeze_s = squeezed_s

        def result(status, reason="", exclude=(), **extra):
            resting = len(resting_packed) + len(resting_culled)
            metrics = {
                "picked": float(len(self.picked)),
                "packed": float(len(packed)),
                "culled": float(len(culled)),
                "resting": float(resting),
                "good_total": float(len(good)),
                "reject_total": float(len(rejects)),
                "peak_hand_force_n": self.peak_force_n,
                "peak_squeeze_s": self.peak_squeeze_s,
                "peak_carton_lag_m": self.peak_lag_m,
            }
            points = {
                "picked": PICK_POINTS * len(self.picked),
                "packed": PLACE_POINTS * len(resting_packed),
                "culled": PLACE_POINTS * len(resting_culled),
            }
            passed = {
                "picked": len(self.picked) == len(egg_ids),
                "packed": len(resting_packed) == len(good),
                "culled": len(resting_culled) == len(rejects),
            }

            if exclude:
                bad_set = set(exclude)
                credit = {
                    "picked": PICK_POINTS * len(self.picked - bad_set),
                    "packed": PLACE_POINTS * sum(1 for n in resting_packed if n not in bad_set),
                    "culled": PLACE_POINTS * sum(1 for n in resting_culled if n not in bad_set),
                }
            else:
                credit = points
            score = 100 if status == TaskStatus.SUCCESS else sum(credit.values())
            details = score_details(
                metrics if not extra else {**metrics, **extra}, passed, credit, score
            )
            if status == TaskStatus.RUNNING:
                return TaskResult(status, reason, details, score=score)
            return self.finish(status, reason, details, score=score)

        if self.peak_squeeze_s >= self._crush_hold - 1e-9:
            crushed = [
                name
                for name, since in self.squeezed_since.items()
                if now - since >= self._crush_hold - 1e-9
            ]
            return result(TaskStatus.FAILURE, "egg_crushed", exclude=crushed)
        if self.peak_lag_m > self._carton_lag:
            return result(TaskStatus.FAILURE, "carton_blocked")
        if self._lost_egg is not None:
            return result(
                TaskStatus.FAILURE, "object_lost", exclude=(self._lost_egg,), object=self._lost_egg
            )
        for name in egg_ids:
            if entities[name]["position"][2] < self._lost_height:
                return result(TaskStatus.FAILURE, "object_lost", exclude=(name,), object=name)
        if bad_in_carton:
            return result(TaskStatus.FAILURE, "labeled_in_carton", exclude=bad_in_carton)
        if good_in_reject:
            return result(TaskStatus.FAILURE, "good_in_reject", exclude=good_in_reject)
        ready = resting_packed == packed and len(packed) == len(good)
        ready = ready and resting_culled == culled and len(culled) == len(rejects)
        self.since = (now if self.since is None else self.since) if ready else None
        if self.since is not None and now - self.since >= self._dwell_s - 1e-9:
            return result(TaskStatus.SUCCESS, "carton_packed")
        if carton_pos[1] > self._window_exit_y:
            return result(TaskStatus.FAILURE, "carton_missed")
        if not substep:
            return result(TaskStatus.RUNNING)

    def state_fields(self):
        rejects = getattr(self, "_reject_eggs", None)
        goods = getattr(self, "_good_eggs", None)
        if rejects is None or goods is None:
            rejects = tuple(name for name, bad in self.labeled.items() if bad)
            goods = tuple(name for name, bad in self.labeled.items() if not bad)
            self._good_eggs, self._reject_eggs = goods, rejects
        return {
            "egg": {
                "labeled": list(rejects),
                "packed_needed": len(goods),
                "stable_since_s": self.since,
            }
        }


def hypot_xy(dx, dy):
    return (dx * dx + dy * dy) ** 0.5
