"""RPent environment for the single-arm FR3 with a Sharpa dexterous hand."""

TOOL_OVERRIDES = {
    "move_delta": {
        "exclude": ("gripper", "arm_id"),
        "description": (
            "Plan a short relative world-frame displacement [dx, dy, dz] in metres from "
            "the arm's current hand_position, with optional world-Z delta_yaw and world-X "
            "delta_pitch in radians. Defaults to substeps=5 for responsive micro-adjustments, "
            "hinged lid arcs, pouring tilts, or moving targets. Omitted orientation is held."
        ),
    },
    "move_pose": {
        "exclude": ("gripper", "arm_id"),
        "description": (
            "Plan to world XYZ metres and an explicit world wxyz target_quaternion for the "
            "arm's tool frame (right_hand_C_MC). Compute target_quaternion via "
            "hand_quat(approach_dir=..., jaw_dir=...) instead of guessing quaternions; use "
            "grasp_hand or set_hand for Sharpa finger actuation. substeps defaults to 25 and "
            "accepts integers from 1 through 25; dexterous or tactile sessions may settle at "
            "the end of the path when substeps >= 5. Planning checks robot self/table collisions "
            "only, not objects or held cargo. Use stop_on_contact_n (at least 12 N) only for "
            "guarded blind empty-hand approaches toward flat surfaces. Inspect converged and "
            "final_dist_m."
        ),
    },
    "rotate_wrist": {
        "exclude": ("gripper", "arm_id"),
        "description": (
            "Plan a world-Z rotation in radians at current hand XYZ. "
            "Supply target_yaw OR delta_yaw. Full planning may move the hand along the path; "
            "position_hold_ok checks sampled feedback, not continuous safety. "
            "Same substeps choices as move_pose."
        ),
    },
    "rotate_pitch": {
        "exclude": ("gripper", "arm_id"),
        "description": (
            "Plan a world-X rotation in radians at current hand XYZ. "
            "Supply target_pitch (atan2(R12,-R22)) OR delta_pitch. Use move_pose for "
            "general 3-D orientation. Same sampling as move_pose. Inspect position_hold_ok; "
            "the path need not keep hand position fixed."
        ),
    },
    "set_hand": {
        "exclude": ("arm_id",),
    },
    "hand_quat": {
        "exclude": ("arm_id",),
        "description": (
            "Compute an exact right-handed world [w,x,y,z] quaternion for the FR3+Sharpa "
            "tool_frame (right_hand_C_MC). Pure kinematics; uses no sim time.\n\n"
            "Two modes:\n"
            "1. Level-jaw grasp mode (RECOMMENDED for grasping): pass approach_dir and jaw_dir.\n"
            "   - approach_dir: world direction the hand approaches the object (e.g. [0,0,-1] top-down,\n"
            "     [1,0,0] horizontal reach-in).\n"
            "   - jaw_dir: world axis across the object between thumb and opposing fingers (e.g. [1,0,0]\n"
            "     or [0,1,0]). Automatically pitches the hand 45 deg so thumb pulp and index/middle pulps\n"
            "     arrive LEVEL along jaw_dir, and canonicalizes jaw_dir sign when needed (unless\n"
            "     strict_jaw_sign=True) to avoid inward/upside-down 135-deg wrist twists.\n"
            "2. Direct palm/finger mode: pass finger_dir (wrist-to-fingertips in world) and palm_dir\n"
            "   (inner palm normal in world)."
        ),
    },
    "grasp_hand": {
        "exclude": ("arm_id",),
        "description": (
            "Execute a URDF rubber-pulp-calibrated dexterous-hand synergy with 200 Hz tactile stopping.\n\n"
            "All closing/pre-shape synergies share a stationary pinch center and a constant 45-deg jaw\n"
            "axis (matching hand_quat(approach_dir=..., jaw_dir=...)), closing thumb pulp and\n"
            "opposing finger pulps straight together without scissoring or sideways drift. Control opening\n"
            "continuously via aperture_m (metres between rubber pads) OR closure in [0.0..1.0]:\n"
            "- open: all fingers flat/straight (~11.5 cm span), no force stop.\n"
            "- pregrasp: 5-finger opposed pre-shape (0.5..10.8 cm, default 10.8 cm), no force stop.\n"
            "- pinch_pregrasp: 3-finger tripod pre-shape with ring/pinky tucked (0.2..9.2 cm, default 5.8 cm), no force stop.\n"
            "- pinch: 3-finger tripod opposing closure down to 0.16 cm (ring/pinky tucked); defaults to\n"
            "  closure=0.92, max_contact_force_n=6.5 N.\n"
            "- power: 5-finger opposing wrap closure down to 0.5 cm; defaults to closure=0.90,\n"
            "  max_contact_force_n=10.0 N."
        ),
    },
    "point_at_pixel": {
        "exclude": ("arm_id",),
    },
}


def get_robot_spec():
    from robots._ruabench_common.robot_spec import get_robot_spec as factory

    from .prompts.code_policy import code_system_prompt
    from .prompts.system import system_prompt
    from .prompts.user import user_prompt

    return factory(
        "ruabench_fr3_sharpa", system=system_prompt, user=user_prompt, code=code_system_prompt
    )


def get_toolkit(**kwargs):
    from robots._ruabench_common.robot_spec import get_toolkit as factory

    return factory(
        disabled_primitives=("move_dual", "set_gripper", "release"),
        tool_overrides=TOOL_OVERRIDES,
        use_bimanual_toolkit=True,
        **kwargs,
    )
