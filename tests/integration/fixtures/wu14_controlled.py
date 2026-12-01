"""Controlled native W-U14 timing fixture; no physics or replacement assets."""


def build_helpers(source, probe_dir):
    import copy
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import yaml
    from omegaconf import OmegaConf

    from rbench.env.scene.assets import expand_entity
    from rbench.env.scene.scene_types import configured_entities
    from rbench.task.shared.support_geometry import asset_support_bounds
    from rbench.task.tasks.w_u14 import Task

    raw_path = source / "rbench/task/config/W-U14/task.yaml"
    raw = yaml.safe_load(raw_path.read_text(encoding="utf-8"))
    args = SimpleNamespace(source=source, asset_root=None)
    traces = []

    def fixture(official=False):
        definitions = []
        for j in range(2):
            definitions.append(
                dict(
                    entity_id=f"carrier{j}",
                    role="movable",
                    asset_id="audit/controlled",
                    position=[0 if j == 0 else 0.2, 0 if j == 0 else -0.2, 0.8],
                    parameters=dict(half_size=[0.09, 0.08, 0.02], support_height_m=0.01),
                    prim_path=f"/World/Assembly/carrier{j}",
                )
            )
        for i in range(3):
            definitions.append(
                dict(
                    entity_id=f"part{i}",
                    role="movable",
                    asset_id="audit/controlled",
                    position=[-0.3, 0.2, 0.835],
                    parameters=dict(
                        half_size=[0.02, 0.015, 0.025],
                        placement_requires_upright=False,
                        usd_path=str(probe_dir / "controlled-only-not-usd.usda"),
                        support_geometry_file="controlled-support.json",
                    ),
                    prim_path=f"/World/Assembly/part{i}",
                )
            )
        definitions.append(
            dict(
                entity_id="stock_box0",
                role="static",
                asset_id="audit/controlled",
                position=[-0.3, 0.2, 0.8],
                parameters=dict(half_size=[0.15, 0.14, 0.035], support_height_m=0.01),
                prim_path="/World/Stock/controlled_box",
            )
        )
        if official:
            requested = {"carrier0", "carrier1", "part0", "part1", "part2"}
            originals = {e["entity_id"]: e for e in raw["entities"]}

            def read(path, _sources):
                return yaml.safe_load(path.read_text())

            for index, data in enumerate(definitions):
                if data["entity_id"] not in requested:
                    continue
                original = copy.deepcopy(originals[data["entity_id"]])
                parts = Path(original["asset"]).parts
                original["asset"] = str(
                    args.asset_root.joinpath(*parts[parts.index("assets") + 1 :])
                )
                expanded = expand_entity(original, raw_path, read)
                definitions[index] = expanded
        config = OmegaConf.create({**copy.deepcopy(raw["parameters"]), "entities": definitions})
        task = object.__new__(Task)
        task.config = config
        task.order_trays = [0, 1]
        task.order_page_count = 0
        task.initial_order_since = task.initial_order_completed_at = None
        task.return_box = "stock_box0"
        task.return_offset = (0, 0)
        task._set_entities(
            configured_entities("W-U14", definitions),
            [
                dict(
                    entity_id=f"carrier{j}",
                    floor_part="body_floor",
                    yaw_rad=0,
                    moving=True,
                    source=False,
                )
                for j in range(2)
            ]
            + [
                dict(
                    entity_id="stock_box0",
                    floor_part="Collisions/panel_0",
                    yaw_rad=0,
                    moving=False,
                    source=False,
                )
            ],
            [(0, 0), (2, 1)],
            ["tile"] * 3,
            0,
        )
        task.audit_mode = (
            "official_asset_geometry_controlled_pose_contact"
            if official
            else "controlled_geometry_pose_contact"
        )
        return task

    def state(task, t=1.0, phase="initial", cover=None):
        data = {}
        for e in task.definitions:
            half = list(e.parameters["half_size"])
            data[e.entity_id] = dict(
                position=list(e.position),
                half_size=half,
                extents=half,
                rotation=np.eye(3).tolist(),
                velocity=[0.0, 0.0, 0.0],
                link_velocity=[0.0, 0.0, 0.0],
                grasped=False,
                contact_force_n={"robot_n": 0.0},
                support_contact_n={"stock_box0": 1.0},
            )
        for j in range(2):
            data[f"carrier{j}"]["position"] = [0.0 if j == 0 else 0.2, 0.0 if j == 0 else -0.2, 0.8]
            spec = next((e for e in task.definitions if e.entity_id == f"carrier{j}"))
            data[f"carrier{j}"]["floor_z"] = 0.8 + spec.parameters["support_height_m"]
        data["order_cover"] = dict(
            displacement_m=(0.2 if phase == "revised" else 0.0) if cover is None else cover
        )
        s = dict(sim_time_s=t, entities=data, contact_pairs=[], **task.state_fields())
        for i, j in task.initial_goals if phase == "initial" else [*task.goals, (1, 2)]:
            seat(task, s, i, j)
        return s

    def seat(task, s, i, j):
        item = s["entities"][f"part{i}"]
        spec = next((e for e in task.definitions if e.entity_id == f"part{i}"))
        bounds = asset_support_bounds(spec.parameters, item["rotation"], axis=2)
        bottom = -item["extents"][2] if bounds is None else float(bounds[0])
        target = (
            task.expert_target("return_slot", s, {}, {}) if j == 2 else s["entities"][f"carrier{j}"]
        )
        floor = target["floor_z"]
        item["position"] = [*target["position"][:2], floor - bottom]
        slot = task.slots[j]
        s["contact_pairs"].append(
            (task.paths[f"part{i}"], task.paths[slot["entity_id"]] + "/" + slot["floor_part"])
        )

    def step(task, s):
        s.update(task.state_fields())
        before = copy.deepcopy(s["order"])
        result = task.evaluate(s)
        after = task.state_fields()
        traces.append(
            dict(
                mode=task.audit_mode,
                time=s["sim_time_s"],
                cover=s["entities"]["order_cover"]["displacement_m"],
                status=str(result.status),
                reason=result.reason,
                before_order=before,
                after_fields=after,
                state=copy.deepcopy(s),
            )
        )
        return result

    def prime(task):
        step(task, state(task, 1.0))
        step(task, state(task, 1.5))
        assert task.initial_order_completed_at == 1.5

    return fixture, state, step, prime, traces
