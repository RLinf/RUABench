"""Select drinking-water dispenser bundles for task 31 without altering old assets."""

import argparse
import json
from math import pi
from pathlib import Path

import yaml

from scripts.build_assets import read_task_profile, write_task_profile

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "rbench/task/config/F-DEV-01"
DESIGNS = ("d1_box", "d2_arch", "d3_tower", "d4_side", "d5_bridge")
CUPS = ("low_spout", "low_plain", "tall_spout", "tall_plain", "heavy_wall")
TRAYS = ("wire_basket", "perforated_bin", "rounded_tub", "ribbed_tote", "oval_basin")
MATS = ("ribbed_pad", "grid_pad", "diamond_pad", "quilted_pad", "bordered_pad")
BUTTONS = ("round_flat", "round_raised", "mushroom", "square", "rectangular")


def asset(relative):
    return "../../../../assets/models/" + relative


def entity(name, role, position, relative, parameters=None):
    result = dict(
        entity_id=name,
        role=role,
        position=list(position),
        prim_path="/World/Task_" + name,
        asset=asset(relative),
    )
    if parameters:
        result["parameters"] = parameters
    return result


def configuration(index, asset_version=None, cup_version=4):
    if asset_version is None:
        asset_version = 5 if index == 0 else 4
    design, cup = DESIGNS[index], CUPS[index]
    dispenser_relative = f"furniture/water_dispenser/variants/{design}_molded_polymer_white/v{asset_version}/parameters.yaml"
    fixture_file = ROOT / "assets/models" / dispenser_relative
    fixture = yaml.safe_load(fixture_file.read_text())["parameters"]
    interface = fixture["functional_interface"]
    cup_relative = (
        f"containers/transfer_beaker/variants/25ml_{cup}_clear_white/v{cup_version}/parameters.yaml"
    )
    cup_params = yaml.safe_load((ROOT / "assets/models" / cup_relative).read_text())["parameters"]
    root_height = cup_params["half_size"][2]
    fixture_position = (0.08, -0.22, 0.8)
    # Functional points are fixture-local meters, authored with the real shell.
    outlet = interface["outlet_local_m"]
    buttons = interface["button_roots_local_m"]
    source = [fixture_position[j] + outlet[j] for j in range(3)]
    station_top = fixture["support_height_m"]
    tray_top = 0.0064 if TRAYS[index] == "oval_basin" else 0.008
    home_position = (0.12, 0.20, 0.805)
    cup_position = (home_position[0], home_position[1], 0.81 + root_height)
    entities = [
        entity(
            "dest0",
            "container",
            (-0.18, 0.20, 0.801),
            f"containers/receptacle/variants/{TRAYS[index]}_molded_polymer_ivory/"
            f"v{2 if index == 4 else 1}/parameters.yaml",
            dict(support_height_m=tray_top),
        ),
        entity(
            "home",
            "static",
            home_position,
            f"furniture/contact_support_mat/variants/{MATS[index]}_fine_rubber_ivory/v1/parameters.yaml",
        ),
        entity("station", "container", fixture_position, dispenser_relative),
        entity(
            "work0",
            "movable",
            cup_position,
            cup_relative,
            dict(support_contacts=["home", "station", "dest0"]),
        ),
        entity(
            "flow_display",
            "static",
            (0, 0, 0),
            "furniture/compound/parameters/compound_flow_display_5.yaml",
        ),
    ]
    for j, color in enumerate(("green", "red")):
        position = [fixture_position[k] + buttons[j][k] for k in range(3)]
        entities.append(
            entity(
                f"button{j}",
                "mechanism",
                position,
                f"mechanisms/pushbutton/variants/{BUTTONS[index]}_molded_polymer_{color}/v1/parameters.yaml",
            )
        )
    carry = dict(
        transport_height_m=0.98,
        retreat_height_m=1.04,
        lifted_height_m=0.88,
        approach_clearance_m=0.08,
        keep_object_upright=True,
        align_held_object=True,
        placement_tolerance_m=0.008,
        lift_offset_xy_m=[-0.10, 0.06],
    )
    fill_place = dict(
        carry,
        transport_height_m=0.94,
        placement_root_height_m=root_height,
        placement_contact_tolerance_m=0.008,
        placement_clearance_m=0.007,
        release_duration_s=0.8,
        retreat_height_m=0.95,
        release_retract_m=0.04,
        retreat_offset_xy_m=[0.0, 0.18],
    )
    # The tower's back column requires a diagonal wrist orientation. Keep the
    # same approach orientation when picking the filled cup back up.
    fill_yaw = pi / 4 if design in {"d1_box", "d3_tower"} else 0.0
    if fill_yaw:
        fill_place["placement_yaw_rad"] = fill_yaw
    if design == "d1_box":
        fill_place["transport_height_m"] = 0.90
    final_place = dict(
        carry,
        transport_height_m=1.02,
        placement_root_height_m=root_height,
        placement_contact_tolerance_m=0.008,
        placement_clearance_m=0.007,
        placement_yaw_rad=0.7853981633974483,
        release_duration_s=0.8,
    )
    press = dict(approach_height_m=1.25, retreat_height_m=1.25)
    if design in {"d2_arch", "d5_bridge"}:
        press["gripper_yaw_rad"] = pi / 2
    steps = [
        dict(skill="grasp", object_id="work0", settings=dict(carry, transport_height_m=1.02)),
        dict(skill="place", object_id="work0", target_id="station", settings=fill_place),
        dict(
            skill="press",
            target_id="button0",
            settings=press,
            until=dict(field="process.on", equals=True),
        ),
        dict(
            skill="wait",
            target_id="button1",
            height_m=1.25,
            grip=-1,
            condition=dict(name="fill_stop", lead_ml=1.5),
        ),
        dict(
            skill="press",
            target_id="button1",
            settings=press,
            until=dict(field="process.on", equals=False),
        ),
        dict(skill="wait", condition=dict(field="process.flow_ml_s", max=0.0)),
        dict(
            skill="grasp",
            object_id="work0",
            settings=dict(
                carry,
                approach_clearance_m=0.07,
                gripper_yaw_rad=fill_yaw,
                lift_offset_xy_m=[0.0, 0.18],
                pre_grasp_waypoints_m=[[0.08, -0.07, 0.96]],
            ),
        ),
        dict(skill="place", object_id="work0", target_id="dest0", settings=final_place),
        dict(skill="move", position_m=[-0.12, 0.12, 1.12], grip=1),
    ]
    if design == "d5_bridge":
        steps.insert(
            2, dict(skill="move", position_m=[0.08, -0.04, 0.95], keep_orientation=True, grip=1)
        )
    if design == "d1_box":
        # Preserve the elbow branch whose complete native-USD collision mesh
        # has clearance through the box. The cup remains physically grasped;
        # object_id retains its measured attachment in motion planning only.
        steps.insert(
            1,
            dict(
                skill="move",
                object_id="work0",
                goal=dict(
                    joint_names=[f"panda_joint{i}" for i in range(1, 8)],
                    positions_rad=[
                        0.33045031019074067,
                        1.1198431377686877,
                        -0.8,
                        -1.574293062986749,
                        0.9774440010286347,
                        2.2506538292701466,
                        -0.8439846935386635,
                    ],
                ),
            ),
        )
        steps.insert(
            3, dict(skill="move", position_m=[0.08, -0.04, 0.95], keep_orientation=True, grip=1)
        )
        retrieval = next(
            step
            for step in steps
            if step["skill"] == "grasp" and step.get("settings", {}).get("pre_grasp_waypoints_m")
        )
        retrieval["settings"].update(
            approach_clearance_m=0.050,
            pre_grasp_waypoints_m=[[0.08, -0.04, 0.90]],
            transport_height_m=0.91,
            lifted_height_m=0.85,
        )
    result = dict(
        task_id="F-DEV-01",
        defaults=dict(
            camera="../../../../assets/scenes/warehouse/configs/cameras/agent_warehouse.yaml",
            scene="../../../../assets/scenes/warehouse/configs/warehouse_process.yaml",
        ),
        parameters=dict(
            required_dwell_s=5.0 if cup == "tall_spout" else 0.5,
            process_kind="fill",
            work_ids=["work0"],
            destination_ids=["dest0"],
            source_ids=["home"],
            button_ids=["button0", "button1"],
            variant=1,
            process_rate=1,
            lid_id="lid",
            parking_id="park",
            visual_hz=25,
            flow_origin_m=source,
            station_id="station",
            catch_id="catch",
            catchsite_id="catchsite",
            water_dispenser=dict(
                flow_ml_s=1.2,
                supply_ml=36.0,
                target_ml=25.0,
                minimum_ml=22.0,
                maximum_ml=26.0,
                overflow_ml=30.0,
                stop_tail_s=0.5,
            ),
        ),
        randomization=dict(pickup_jitter_m=[0.003, 0.003]),
        entities=entities,
        expert=dict(steps=steps),
        overrides=dict(
            rendering=dict(settings=dict(carb_settings={"/rtx/translucency/worldEps": 0.0001})),
            runtime=dict(max_sim_time_s=90),
            simulation=dict(contact_sensor=True, profile_timing=True),
            robot=dict(
                motion=dict(attachment_spheres=2048, goal_timeout_s=180, trajectory_iterations=25)
            ),
        ),
    )
    return result, dict(
        design=design,
        cup=cup,
        station_top_world_m=0.8 + station_top,
        flow_origin_m=source,
        cup_root_height_m=root_height,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", choices=DESIGNS, default="d4_side")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--set-default", action="store_true")
    parser.add_argument("--asset-version", type=int, default=None)
    parser.add_argument("--cup-version", type=int, default=4)
    args = parser.parse_args()
    records = []
    for i in range(5) if args.all else (DESIGNS.index(args.design),):
        config, record = configuration(i, args.asset_version, args.cup_version)
        write_task_profile(TASK / "task.yaml", config, f"dispenser_{DESIGNS[i]}")
        if args.set_default and DESIGNS[i] == args.design:
            document = yaml.safe_load((TASK / "task.yaml").read_text())
            if "continuous_legacy" not in document.get("variants", {}):
                write_task_profile(
                    TASK / "task.yaml", read_task_profile(TASK / "task.yaml"), "continuous_legacy"
                )
            write_task_profile(TASK / "task.yaml", config)
        records.append(record)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
