"""RPent environment for the dual ARX5 with Sharpa dexterous hands."""

TOOL_OVERRIDES = {
    "move_delta": {
        "exclude": ("gripper",),
        "description": (
            "Plan a short relative world-frame displacement [dx, dy, dz] in metres from "
            "the selected arm's current hand_position, with optional world-Z delta_yaw and world-X "
            "delta_pitch in radians. Defaults to substeps=5 for responsive micro-adjustments, "
            "hinged lid arcs, pouring tilts, or moving targets. Omitted orientation is held. "
            "Pass arm_id ('left' or 'right') from control_metadata['arms']."
        ),
    },
    "move_dual": {
        "exclude": ("left_gripper", "right_gripper"),
        "description": (
            "Plan and execute both arms simultaneously in lockstep on the same physics ticks. "
            "Provide world XYZ and/or wxyz quaternion targets for one or both arms; omitted "
            "orientation or XYZ on a requested arm holds its current value. Use grasp_hand or "
            "set_hand for Sharpa finger actuation. Both paths are planned before any motion "
            "runs — if either plan fails, nothing moves. Paths are resampled to equal length so "
            "both arms start and finish together. On motion_conflict, observe both arms again "
            "and plan a new path from their current poses. Default arm IDs are 'left' and 'right'. Pass "
            "left_arm_id/right_arm_id if configured differently in control_metadata['arms']."
        ),
    },
    "move_pose": {
        "exclude": ("gripper",),
        "description": (
            "Plan to world XYZ metres and an explicit world wxyz target_quaternion for the "
            "selected arm's tool frame (link6). Compute target_quaternion via "
            "hand_quat(approach_dir=..., jaw_dir=..., arm_id=...) instead of guessing quaternions; "
            "use grasp_hand or set_hand for Sharpa finger actuation. substeps defaults to 25 and "
            "accepts integers from 1 through 25; named-arm, dexterous or tactile sessions may "
            "settle at the end of the path when substeps >= 5. Collision checks cover the robot, "
            "the other arm and fixed worktops. Allow clearance for task objects and held cargo "
            "yourself. Pass arm_id ('left' or 'right'). Use "
            "stop_on_contact_n (at least 12 N) only for guarded blind empty-hand approaches "
            "toward flat surfaces. Inspect converged and final_dist_m."
        ),
    },
    "rotate_wrist": {
        "exclude": ("gripper",),
        "description": (
            "Plan a world-Z rotation in radians at current hand XYZ for the selected arm_id. "
            "Supply target_yaw (heading of link6 +Z in world XY from +X) OR delta_yaw. "
            "Full planning may move the hand along the path; "
            "position_hold_ok checks sampled feedback, not continuous safety. "
            "Same substeps choices as move_pose."
        ),
    },
    "rotate_pitch": {
        "exclude": ("gripper",),
        "description": (
            "Plan a world-X rotation in radians at current hand XYZ for the selected arm_id. "
            "Supply target_pitch (tilt of link6 +X from world -Z toward +Y) OR delta_pitch. "
            "Use move_pose for general 3-D orientation. Same sampling as move_pose. "
            "Inspect position_hold_ok; the path need not keep hand position fixed."
        ),
    },
    "hand_quat": {
        "description": (
            "Compute an exact right-handed world [w,x,y,z] quaternion for the selected arm's "
            "ARX5+Sharpa tool_frame (link6), handling left vs right chirality automatically. "
            "Always pass arm_id ('left' or 'right'). Pure kinematics; uses no sim time.\n\n"
            "Two modes:\n"
            "1. Level-jaw grasp mode (RECOMMENDED for grasping): pass approach_dir, jaw_dir, and arm_id.\n"
            "   - approach_dir: world direction the hand approaches the object (e.g. [0,0,-1] top-down,\n"
            "     [1,0,0] horizontal reach-in).\n"
            "   - jaw_dir: world axis across the object between thumb and opposing fingers (e.g. [1,0,0]\n"
            "     or [0,1,0]). Automatically pitches the hand 45 deg so thumb pulp and index/middle pulps\n"
            "     arrive LEVEL along jaw_dir, and canonicalizes jaw_dir sign when needed (unless\n"
            "     strict_jaw_sign=True) to avoid inward/upside-down 135-deg wrist twists.\n"
            "2. Direct palm/finger mode: pass finger_dir (wrist-to-fingertips in world), palm_dir\n"
            "   (inner palm normal in world), and arm_id."
        ),
    },
}


def get_robot_spec():
    from robots._ruabench_common.robot_spec import get_robot_spec as factory

    from .prompts.code_policy import code_system_prompt
    from .prompts.system import system_prompt
    from .prompts.user import user_prompt

    return factory(
        "ruabench_dual_arx5_sharpa", system=system_prompt, user=user_prompt, code=code_system_prompt
    )


def get_toolkit(**kwargs):
    from robots._ruabench_common.robot_spec import get_toolkit as factory

    return factory(
        disabled_primitives=("set_gripper", "release"),
        tool_overrides=TOOL_OVERRIDES,
        use_bimanual_toolkit=True,
        **kwargs,
    )
