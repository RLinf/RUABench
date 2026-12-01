"""Portable Task56 presets for the reviewed passive rotary separation apparatus."""

import argparse
import copy
import math

import yaml

from scripts.build_assets import read_task_profile, write_task_profile
from scripts.build_assets.extraction_apparatus import STANDS, TABLE_Z, VALVES
from scripts.build_assets.mixing_assets import DESIGNS, ROOT
from scripts.build_assets.separation_assets import PROFILES

DIRECTORY = ROOT / "rbench/task/config/L-EXTRACT-01"


def grip_settings():
    return dict(
        approach_height_m=1.15,
        retreat_height_m=1.15,
        grasp_height_offset_m=0.001,
        grasp_offset_xy_m=[0.040, 0],
        close_duration_s=0.7,
        release_duration_s=0.5,
        grasp_orientation_wxyz=[2**-0.5, 0, -(2**-0.5), 0],
        gripper_yaw_rad=0,
        retreat_xy_m=[0.05, -0.12],
    )


def mixing_steps():
    center, amplitude = (0.04, -0.22, 1.06), (0.025, 0.020)
    first = [center[0], center[1] + amplitude[1], center[2]]
    targets = [
        dict(
            key=str(i),
            position=[
                center[0] + amplitude[0] * math.sin((i + 1) * math.pi / 4),
                center[1] + amplitude[1] * math.cos((i + 1) * math.pi / 4),
                center[2],
            ],
        )
        for i in range(96)
    ]
    return [
        dict(skill="move_object", object_id="work", position_m=first, tolerance_m=0.003),
        dict(
            repeat=dict(
                targets=targets,
                steps=[
                    dict(
                        skill="move_object",
                        object_id="work",
                        position_m="$position",
                        tolerance_m=0.003,
                    )
                ],
            )
        ),
    ]


def build_config(index, *, version=6, close_ml=21, legacy=None):
    config = copy.deepcopy(legacy or read_task_profile(DIRECTORY / "task.yaml", "refined"))
    # Image-based refraction can incorrectly erase the opaque gripper in front
    # of these glass vessels. Use traced refractions for this task only.
    render = config.setdefault("overrides", {}).setdefault("rendering", {})
    settings = render.setdefault("settings", {})
    settings["carb_settings"] = {
        **(settings.get("carb_settings") or {}),
        "/rtx/translucency/worldEps": 0.0,
    }
    funnel, cup = list(PROFILES)[index], DESIGNS[index]
    entity = {e["entity_id"]: e for e in config["entities"]}
    entity["work"]["asset"] = (
        f"../../../../assets/models/containers/transfer_beaker/variants/{cup}_clear_white/v5/parameters.yaml"
    )
    entity["work"]["position"][2] = 0.855 if cup.startswith("tall") else 0.8475
    entity["separator"]["asset"] = (
        f"../../../../assets/models/containers/separatory_funnel/variants/{funnel}_clear_white/v4/parameters.yaml"
    )
    entity["separator"]["position"][2] = 0.935
    entity["receiver"]["asset"] = (
        f"../../../../assets/models/containers/collection_beaker/variants/{cup}_clear_white/v2/parameters.yaml"
    )
    receiver_z = TABLE_Z + (0 if STANDS[index] == "u_single" else 0.012) + 0.00005
    entity["receiver"]["position"][2] = receiver_z
    entity["valve"]["position"][2] = 0.915
    entity["valve"]["asset"] = (
        f"../../../../assets/models/mechanisms/separation_stopcock/variants/{VALVES[index]}_molded_polymer_graphite/v{version}/parameters.yaml"
    )
    entity["apparatus"]["position"][2] = TABLE_Z
    entity["apparatus"]["asset"] = (
        f"../../../../assets/models/furniture/separation_stand/variants/{STANDS[index]}_molded_polymer_graphite/v{version}/parameters.yaml"
    )
    if index == 0:
        # This side-grasp arm branch settles at ~5.03mrad under contact load;
        # keep final hinge/task tolerances unchanged while accepting 6mrad
        # joint trajectory tracking so successive physical turns can proceed.
        config["overrides"]["robot"]["motion"]["settle_error_rad"] = 0.006
    else:
        # Keep these validated variants independent of the new A1 default.
        config["overrides"]["robot"]["motion"]["settle_error_rad"] = 0.005
    config["parameters"]["outlet_m"][2] = 0.895
    receiver_parameters = yaml.safe_load(
        (DIRECTORY / entity["receiver"]["asset"]).resolve().read_text()
    )["parameters"]
    vessel = receiver_parameters["liquid_vessel"]
    height = vessel.get("rim_m", 2 * receiver_parameters["half_size"][2]) - vessel["floor_m"]
    close_fraction = close_ml * 1e-6 / vessel["section_area_m2"] / height
    settings = grip_settings()
    if index in (0, 2, 4):
        # Lower the approach waypoint to avoid the arm branch reached by the
        # high hover. Retraction remains at the original safe clearance.
        settings["approach_height_m"] = 1.05
    old_steps = config["expert"]["steps"]
    grasp = copy.deepcopy(next(s for s in old_steps if s["skill"] == "grasp"))
    place = copy.deepcopy(next(s for s in old_steps if s["skill"] == "place"))
    pour = dict(
        skill="pour",
        object_id="work",
        target_id="separator",
        feature_query="pour_lips",
        tilt_rad=1.72,
        height_m=1.15,
        until=dict(name="extraction_pour_tilted", tilt_rad=1.72, upright_tolerance=0.02, dwell_s=6),
    )
    valve_approach = []
    calibrated_hover = {
        2: [-0.484663, 1.173442, 0.805093, -1.226786, -0.131552, 0.618466, -1.733869],
        4: [-0.539267, 1.116714, 0.816404, -1.365541, -0.122996, 0.682721, -1.735225],
    }
    if index in calibrated_hover:
        # Calibrated arm posture selects the collision-free hover branch.
        # The following valve turn still uses observed physical finger contact.
        valve_approach = [
            dict(
                skill="move",
                goal=dict(
                    joint_names=[f"panda_joint{i}" for i in range(1, 8)],
                    positions_rad=calibrated_hover[index],
                ),
            )
        ]
    config["expert"]["steps"] = [
        grasp,
        *mixing_steps(),
        dict(skill="move_object", object_id="work", target_id="separator", height_m=1.125),
        pour,
        dict(skill="move_object", object_id="work", target_id="separator", height_m=1.125),
        dict(skill="wait", condition=dict(elapsed_s=1)),
        place,
        dict(skill="wait", condition=dict(elapsed_s=20), position_m=[0, -0.15, 1.15], grip=1),
        *valve_approach,
        dict(
            skill="turn_handle",
            target_id="valve",
            settings=copy.deepcopy(settings),
            keep_grasp=True,
            angle_rad=-math.pi / 2,
        ),
        dict(
            skill="wait",
            condition=dict(name="extraction_receiver_level", min_fraction=close_fraction),
        ),
        # Slight passive closing preload remains within the native +0.03 rad stop.
        # With the original 0.025 rad completion tolerance this requests zero
        # flow rather than stopping on the still-open side of the nominal zero.
        dict(
            skill="turn_handle",
            target_id="valve",
            settings=copy.deepcopy(settings),
            continue_grasp=True,
            angle_rad=0.025,
        ),
        dict(skill="move", position_m=[0.05, -0.15, 1.15], grip=1),
    ]
    return config


def build_boundary_config(pear):
    """Use the explicit accepted pickup boundary without another random offset."""
    config = copy.deepcopy(pear)
    work = next(e for e in config["entities"] if e["entity_id"] == "work")
    work["position"][:2] = [0.106, -0.235]
    config["randomization"]["pickup_jitter_m"] = [0, 0]
    return config


def build_legacy_config(original, promoted, original_groups):
    """Preserve the original effective task under deep variant-layer merging.

    Entity and expert lists replace the new default wholesale. Group overrides
    are deep-merged, so every leaf introduced by the promoted default must be
    explicitly restored to the original resolved value. Refuse novel task keys
    rather than silently inheriting parameters absent from the old task.
    """
    legacy = copy.deepcopy(original)
    for group in ("parameters", "randomization"):
        added = set(promoted.get(group, {})) - set(original.get(group, {}))
        if added:
            raise ValueError(
                f"Cannot preserve legacy {group} with inherited new fields: {sorted(added)}"
            )
    for group in promoted.get("defaults", {}):
        legacy.setdefault("defaults", {}).setdefault(group, group + ".yaml")

    def restore(introduced, previous):
        # Nullable groups, such as carb_settings, must reset the whole mapping
        # rather than inherit the promoted task's newly introduced leaves.
        if previous is None:
            return None
        if isinstance(introduced, dict):
            if not isinstance(previous, dict):
                raise ValueError("Legacy group structure differs from the original environment")
            return {key: restore(value, previous[key]) for key, value in introduced.items()}
        return copy.deepcopy(previous)

    def update(target, values):
        for key, value in values.items():
            if isinstance(value, dict):
                update(target.setdefault(key, {}), value)
            else:
                target[key] = value

    update(
        legacy.setdefault("overrides", {}),
        {
            group: restore(values, original_groups[group])
            for group, values in promoted.get("overrides", {}).items()
        },
    )
    return legacy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=6)
    parser.add_argument("--close-ml", type=float, default=21)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    baseline = read_task_profile(DIRECTORY / "task.yaml", "refined")
    configurations = [
        (shape, build_config(index, version=args.version, close_ml=args.close_ml, legacy=baseline))
        for index, shape in enumerate(PROFILES)
    ]
    if args.promote:
        from rbench.runner import resolve_episode

        current = resolve_episode({"config": DIRECTORY / "task.yaml"})
        accepted = [
            step.get("settings", {}).get("grasp_frame")
            for step in current.expert["steps"]
            if step.get("skill") == "turn_handle"
        ]
        if any(frame is not None for frame in accepted):
            for _, config in configurations:
                turns = [
                    step for step in config["expert"]["steps"] if step.get("skill") == "turn_handle"
                ]
                if len(turns) != len(accepted):
                    raise ValueError(
                        "cannot preserve accepted handle frames across changed turn count"
                    )
                for step, frame in zip(turns, accepted):
                    if frame is not None:
                        step.setdefault("settings", {})["grasp_frame"] = frame
    first = configurations[0][1]
    if args.promote:
        from omegaconf import OmegaConf

        from rbench.runner import resolve_episode

        preserved = {name: name for name in ("refined", "camera_pear")}
        if "legacy" not in yaml.safe_load((DIRECTORY / "task.yaml").read_text()).get(
            "variants", {}
        ):
            preserved["legacy"] = None
        snapshots = {}
        for target, source in preserved.items():
            original = read_task_profile(DIRECTORY / "task.yaml", source)
            if target == "legacy" and any(
                "/separation_stopcock/variants/capsule_" in e.get("asset", "")
                for e in original["entities"]
            ):
                raise ValueError(
                    "Cannot create an original legacy snapshot after the default was promoted"
                )
            episode = resolve_episode(dict(config=DIRECTORY / "task.yaml", variant=source))
            groups = OmegaConf.to_container(episode.environment, resolve=True)
            groups["runtime"] = OmegaConf.to_container(episode.run, resolve=True)
            groups["policy"] = OmegaConf.to_container(episode.policy, resolve=True)
            snapshots[target] = build_legacy_config(original, first, groups)
        for name, snapshot in snapshots.items():
            write_task_profile(DIRECTORY / "task.yaml", snapshot, name)
    for shape, config in configurations:
        name = f"design_{shape}" if args.promote else f"compact_{shape}"
        write_task_profile(DIRECTORY / "task.yaml", config, name)
    if args.promote:
        write_task_profile(DIRECTORY / "task.yaml", first)
    boundary_name = "boundary" if args.promote else "compact_boundary"
    write_task_profile(DIRECTORY / "task.yaml", build_boundary_config(first), boundary_name)
    print(
        "Prepared five native compact extraction presets"
        + ("; default promoted" if args.promote else "")
    )


if __name__ == "__main__":
    main()
