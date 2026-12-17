"""Wire and checkpoint contracts for Panda and dual-ARX5 GR00T N1.7 fine-tunes."""

from policy.common.embodiment import EmbodimentContract

EMBODIMENT = "new_embodiment"
LANGUAGE_KEY = "annotation.human.task_description"
HORIZON = 16
CONTROL_HZ = 20
REQUEST_IDS = ("env_id", "episode_id", "request_id")
SINGLE_ARM_PROTOCOL = "ruabench.gr00t.v1"
BIMANUAL_PROTOCOL = "ruabench.gr00t.bimanual.v1"
PANDA_GROUPS = (("arm", 7, True), ("gripper", 1, False))
ARX5_GROUPS = (
    ("left_arm", 6, True),
    ("left_gripper", 1, False),
    ("right_arm", 6, True),
    ("right_gripper", 1, False),
)
PANDA_VIEWS = (("main_rgb", "front"), ("wrist_rgb", "wrist"))
ARX5_VIEWS = (
    ("main_rgb", "front"),
    ("left_wrist_rgb", "left_wrist"),
    ("right_wrist_rgb", "right_wrist"),
)


def protocol_for(contract: EmbodimentContract) -> str:
    return SINGLE_ARM_PROTOCOL if len(contract.arms) == 1 else BIMANUAL_PROTOCOL


def expected_metadata_for(
    contract: EmbodimentContract,
    *,
    protocol: str | None = None,
) -> dict:
    resolved_protocol = protocol or protocol_for(contract)
    return {
        "protocol": resolved_protocol,
        "embodiment": EMBODIMENT,
        "action_kind": "joint_abs",
        "action_dim": contract.total_dimension,
        "chunk_size": HORIZON,
        "control_hz": CONTROL_HZ,
        **contract.metadata(resolved_protocol),
    }


_DEFAULT_PANDA_CONTRACT = EmbodimentContract.from_dict(
    {
        "embodiment": "panda_gripper",
        "control_hz": CONTROL_HZ,
        "execute_steps": HORIZON,
        "clip_gripper_width": True,
    }
)
METADATA = expected_metadata_for(_DEFAULT_PANDA_CONTRACT)


def check_modalities(config, *, bimanual: bool = False):
    groups = ARX5_GROUPS if bimanual else PANDA_GROUPS
    views = ARX5_VIEWS if bimanual else PANDA_VIEWS
    group_keys = [name for name, _, _ in groups]
    expected = {
        "video": ([view for _, view in views], [0]),
        "state": (group_keys, [0]),
        "language": ([LANGUAGE_KEY], [0]),
        "action": (group_keys, list(range(HORIZON))),
    }
    for name, (expected_keys, indices) in expected.items():
        if name not in config or (config[name].modality_keys, config[name].delta_indices) != (
            expected_keys,
            indices,
        ):
            raise ValueError(
                f"Checkpoint {name} must have keys {expected_keys} and delta_indices {indices}"
            )
    representations = [
        (group.rep.value, group.type.value, group.format.value, group.state_key)
        for group in config["action"].action_configs or ()
    ]
    if representations != [
        (
            "relative" if relative else "absolute",
            "non_eef",
            "default",
            name if relative else None,
        )
        for name, _, relative in groups
    ]:
        raise ValueError("Expected relative arm targets and absolute gripper widths")
