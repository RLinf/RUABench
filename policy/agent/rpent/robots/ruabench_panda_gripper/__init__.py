"""RPent environment for the single-arm Panda parallel gripper."""

TOOL_OVERRIDES = {
    "move_pose": {
        "description": (
            "Plan a collision-checked cuRobo path to world XYZ metres and an explicit world "
            "wxyz target_quaternion for panda_hand. [0,1,0,0] points fingers down with jaws "
            "opening along world Y. Omitted gripper command is held. substeps defaults to 25 "
            "and accepts 1, 5, 10, or 25. Each waypoint executes for 1/control_hz seconds; "
            "sampling changes timing and can skip detours. Planning checks robot self/table "
            "collisions only, not task objects or held cargo. Inspect converged and final_dist_m."
        ),
    },
    "rotate_wrist": {
        "description": (
            "Plan a world-Z rotation in radians at current hand XYZ. "
            "Supply target_yaw OR delta_yaw. Full planning may move the hand along the "
            "path; position_hold_ok checks sampled feedback, not continuous safety. "
            "Omitted gripper command is held. Same substeps choices as move_pose."
        ),
    },
    "rotate_pitch": {
        "description": (
            "Plan a world-X rotation in radians at current hand XYZ. "
            "Supply target_pitch (atan2(R12,-R22)) OR delta_pitch. Use move_pose for "
            "general 3-D orientation. Same path sampling as move_pose. Inspect position_hold_ok; "
            "the path need not keep hand position fixed."
        ),
    },
}


def get_robot_spec():
    from robots._ruabench_common.robot_spec import get_robot_spec as factory

    from .prompts.code_policy import code_system_prompt
    from .prompts.system import system_prompt
    from .prompts.user import user_prompt

    return factory(
        "ruabench_panda_gripper", system=system_prompt, user=user_prompt, code=code_system_prompt
    )


def get_toolkit(**kwargs):
    from robots._ruabench_common.robot_spec import get_toolkit as factory

    return factory(
        tool_overrides=TOOL_OVERRIDES,
        use_bimanual_toolkit=False,
        **kwargs,
    )
