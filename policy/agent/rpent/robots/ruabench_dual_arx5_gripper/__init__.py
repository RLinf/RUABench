"""RPent environment for the dual ARX5 gripper."""

TOOL_OVERRIDES = {
    "move_pose": {
        "description": (
            "Plan to world XYZ metres and an explicit world wxyz target_quaternion for the "
            "selected arm's tool frame (link6). [0.70710678,0,0.70710678,0] points link6 +X down with jaws opening "
            "along world Y. Omitted gripper commands are held (parallel gripper commands range "
            "from -1 open to +1 closed). substeps defaults to 25 and accepts integers from 1 "
            "through 25; named-arm sessions may settle at the end of the path when substeps >= 5. "
            "Planning checks robot self/table collisions only, not objects or held cargo. "
            "Inspect converged and final_dist_m. Pass arm_id from control_metadata['arms']."
        ),
    },
    "rotate_wrist": {
        "description": (
            "Plan a world-Z rotation in radians at current hand XYZ. "
            "Supply target_yaw (heading of link6 +Z in world XY from +X) OR delta_yaw. "
            "Full planning may move the hand along the path; "
            "position_hold_ok checks sampled feedback, not continuous safety. "
            "Omitted gripper command is held. Same substeps choices as move_pose."
        ),
    },
    "rotate_pitch": {
        "description": (
            "Plan a world-X rotation in radians at current hand XYZ. "
            "Supply target_pitch (tilt of link6 +X from world -Z toward +Y) OR delta_pitch. "
            "Use move_pose for general 3-D orientation. Same sampling as move_pose. "
            "Inspect position_hold_ok; the path need not keep hand position fixed."
        ),
    },
}


def get_robot_spec():
    from robots._ruabench_common.robot_spec import get_robot_spec as factory

    from .prompts.code_policy import code_system_prompt
    from .prompts.system import system_prompt
    from .prompts.user import user_prompt

    return factory(
        "ruabench_dual_arx5_gripper",
        system=system_prompt,
        user=user_prompt,
        code=code_system_prompt,
    )


def get_toolkit(**kwargs):
    from robots._ruabench_common.robot_spec import get_toolkit as factory

    overrides = TOOL_OVERRIDES
    if not kwargs["runtime_kwargs"]["metadata"].get("tactile_feedback"):
        overrides = dict(overrides)
        for name in ("move_delta", "move_pose"):
            overrides[name] = {**overrides.get(name, {}), "exclude": ("stop_on_contact_n",)}

    return factory(
        disabled_primitives=("set_hand", "hand_quat", "grasp_hand"),
        tool_overrides=overrides,
        use_bimanual_toolkit=True,
        **kwargs,
    )
