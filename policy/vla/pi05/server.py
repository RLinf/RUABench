"""Serve single-arm or bimanual pi05 via OpenPI outside Isaac."""

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from policy.common.episode_rng import EpisodeRNG

from . import SPEC
from .client import load_contract, protocol_for


def _load_policy(config, checkpoint, asset_id):
    """Use the released robot's statistics when present, otherwise keep OpenPI's defaults."""
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    config = get_config(config)
    assets = Path(checkpoint) / "assets"
    if (assets / asset_id / "norm_stats.json").is_file():
        from openpi.training.checkpoints import load_norm_stats

        return create_trained_policy(config, checkpoint, norm_stats=load_norm_stats(assets, asset_id))
    return create_trained_policy(config, checkpoint)


class MockBackend:
    """Hold measured joints for a transport smoke check, never a model score."""

    def __init__(self, contract):
        if (
            len(contract.arms) != 1
            or contract.action_kind != "joint_abs"
            or contract.state_fields != ("joint_positions_rad", "gripper_width_m")
            or contract.arms[0].hand_joint_names
            or contract.arms[0].gripper_encoding != "width_m"
            or contract.arms[0].arm_scale
            or contract.arms[0].arm_offset
            or contract.total_dimension != 8
        ):
            raise ValueError(
                "mock requires single-arm 8D joint_abs, joint_positions_rad+gripper_width_m, width_m, no scaling"
            )
        self.contract = contract

    def __call__(self, observation):
        state = np.asarray(observation["state"], dtype=float)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("mock expects eight finite state values")
        return {
            "actions": np.tile(state, (self.contract.execute_steps or 1, 1)),
            **{name: observation[name] for name in ("env_id", "episode_id", "request_id")},
        }


class SingleArmOpenPiBackend:
    """Use the checkpoint's OpenPI config for two-camera Panda absolute controls."""

    def __init__(self, contract, *, config=None, checkpoint=None):
        if len(contract.arms) != 1:
            raise ValueError("SingleArmOpenPiBackend requires a 1-arm contract")
        self.contract = contract
        self.model = None
        self.rng = EpisodeRNG()
        if config is not None:
            self.model = _load_policy(config, checkpoint, "ruabench-panda-pi05-h50")

    def warmup(self):
        """Compile the OpenPI policy before serving bounded-latency inference requests."""
        if self.model is None:
            return None
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        return self(
            {
                "main_rgb": image,
                "wrist_rgb": image if self.contract.arms[0].wrist_view is not None else None,
                "state": [0.0, -0.6, 0.0, -2.3, 0.0, 1.6, 0.7, 0.08],
                "prompt": "Warmup observation.",
                "env_id": 0,
                "episode_id": "__warmup__",
                "request_id": 0,
            }
        )

    def __call__(self, observation):
        main = np.asarray(observation["main_rgb"])
        wrist = observation.get("wrist_rgb")
        if main.dtype != np.uint8 or main.ndim != 3 or main.shape[-1] != 3:
            raise ValueError("main_rgb must be HxWx3 uint8 RGB")
        if self.contract.arms[0].wrist_view is not None and wrist is None:
            raise ValueError("training contract requires wrist_rgb")
        if wrist is not None:
            wrist = np.asarray(wrist)
            if wrist.dtype != np.uint8 or wrist.ndim != 3 or wrist.shape[-1] != 3:
                raise ValueError("wrist_rgb must be HxWx3 uint8 RGB")
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("state must be an 8D finite vector in training order")
        with self.rng.openpi(observation, self.model):
            model_seconds = None
            if self.model is None:
                actions = np.tile(state, (self.contract.execute_steps or 1, 1))
            else:
                payload = {
                    "observation/image": main,
                    "observation/wrist_image": wrist if wrist is not None else np.zeros_like(main),
                    "observation/state": state,
                    "prompt": observation["prompt"],
                }
                started = time.monotonic()
                actions = np.asarray(self.model.infer(payload)["actions"])
                model_seconds = time.monotonic() - started
            if (
                actions.ndim != 2
                or actions.shape[0] < 1
                or actions.shape[1] != 8
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    "Checkpoint returned actions incompatible with the single-arm contract"
                )
        return {
            "actions": actions,
            "model_inference_s": model_seconds,
            **{name: observation[name] for name in ("env_id", "episode_id", "request_id")},
        }


class BimanualOpenPiBackend:
    """Use the checkpoint's own configuration for three images and absolute controls."""

    def __init__(self, contract, *, config=None, checkpoint=None):
        if len(contract.arms) != 2:
            raise ValueError("BimanualOpenPiBackend requires a 2-arm contract")
        self.contract = contract
        self.model = None
        self.rng = EpisodeRNG()
        if config is not None:
            self.model = _load_policy(config, checkpoint, "ruabench-arx5-pi05-h50")

    def warmup(self):
        """Compile the OpenPI policy before serving bounded-latency inference requests."""
        if self.model is None:
            return None
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        width = self.contract.total_dimension
        return self(
            {
                "main_rgb": image,
                "left_wrist_rgb": image,
                "right_wrist_rgb": image,
                "state": [0.0] * width,
                "prompt": "Warmup observation.",
                "env_id": 0,
                "episode_id": "__warmup__",
                "request_id": 0,
            }
        )

    def __call__(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        width = self.contract.total_dimension
        if state.shape != (width,) or not np.isfinite(state).all():
            raise ValueError("Invalid bimanual input state")
        images = {
            "cam_high": observation["main_rgb"],
            "cam_left_wrist": observation["left_wrist_rgb"],
            "cam_right_wrist": observation["right_wrist_rgb"],
        }
        with self.rng.openpi(observation, self.model):
            model_seconds = None
            if self.model is None:
                actions = np.tile(state, (self.contract.execute_steps or 1, 1))
            else:
                # OpenPI's Aloha-style observation transform consumes CHW images.
                payload = {
                    "images": {name: np.moveaxis(image, -1, 0) for name, image in images.items()},
                    "state": state,
                    "prompt": observation["prompt"],
                }
                started = time.monotonic()
                actions = np.asarray(self.model.infer(payload)["actions"])
                model_seconds = time.monotonic() - started
            if (
                actions.ndim != 2
                or actions.shape[0] < 1
                or actions.shape[1] != width
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    "Checkpoint returned actions incompatible with the bimanual contract"
                )
        return {
            "actions": actions,
            "model_inference_s": model_seconds,
            **{key: observation[key] for key in ("env_id", "episode_id", "request_id")},
        }


def main(argv=None):
    from policy.common.transport import make_server

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--backend", choices=("openpi", "mock"), default="openpi")
    parser.add_argument("--bimanual", action="store_true")
    parser.add_argument("--openpi-config", help="registered OpenPI training config for the weights")
    parser.add_argument("--checkpoint", type=Path, help="OpenPI checkpoint directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=SPEC.default_port)
    args = parser.parse_args(argv)
    contract = load_contract(args.contract)
    if args.bimanual and len(contract.arms) != 2:
        raise ValueError("--bimanual requires a 2-arm contract")
    if args.backend == "openpi" and (not args.openpi_config or args.checkpoint is None):
        parser.error("--backend openpi requires --openpi-config and --checkpoint")
    if len(contract.arms) == 2:
        backend = (
            BimanualOpenPiBackend(contract, config=args.openpi_config, checkpoint=args.checkpoint)
            if args.backend == "openpi"
            else BimanualOpenPiBackend(contract)
        )
    else:
        backend = (
            SingleArmOpenPiBackend(contract, config=args.openpi_config, checkpoint=args.checkpoint)
            if args.backend == "openpi"
            else MockBackend(contract)
        )
    if args.backend == "openpi":
        backend.warmup()
    metadata = {**contract.metadata(protocol_for(contract)), "backend": args.backend}
    with make_server(args.host, args.port, backend, metadata) as server:
        logging.basicConfig(level=logging.INFO)
        logging.info("pi05 %s server listening at %s:%s", args.backend, *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logging.debug("pi05 server interrupted during shutdown")


if __name__ == "__main__":
    main()
