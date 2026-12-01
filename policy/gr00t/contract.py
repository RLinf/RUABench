"""Wire and checkpoint contract of the single-arm GR00T N1.7 fine-tune."""

EMBODIMENT = "new_embodiment"
LANGUAGE_KEY = "annotation.human.task_description"
HORIZON = 16
CONTROL_HZ = 20
REQUEST_IDS = ("env_id", "episode_id", "request_id")
METADATA = {
    "protocol": "rbench.gr00t.v1",
    "embodiment": EMBODIMENT,
    "action_kind": "joint_abs",
    "action_dim": 8,
    "chunk_size": HORIZON,
    "control_hz": CONTROL_HZ,
}


def check_modalities(config):
    expected = {
        "video": (["front", "wrist"], [0]),
        "state": (["arm", "gripper"], [0]),
        "language": ([LANGUAGE_KEY], [0]),
        "action": (["arm", "gripper"], list(range(HORIZON))),
    }
    for name, (keys, indices) in expected.items():
        if name not in config or (config[name].modality_keys, config[name].delta_indices) != (
            keys,
            indices,
        ):
            raise ValueError(f"Checkpoint {name} must have keys {keys} and delta_indices {indices}")
    representations = [
        (group.rep.value, group.type.value, group.format.value, group.state_key)
        for group in config["action"].action_configs or ()
    ]
    if representations != [
        ("relative", "non_eef", "default", "arm"),
        ("absolute", "non_eef", "default", None),
    ]:
        raise ValueError("Expected relative joint arm targets and absolute gripper width")
