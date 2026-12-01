"""Serve native RLinf pi05 in its own Python environment, outside Isaac."""

import argparse
import logging
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .adapter import Pi05Contract


def load_model_config(path, *, checkpoint=None, norm_stats=None):
    """Accept a resolved training YAML or a resolved actor.model subtree.

    Match RLinf's rollout merge without reconstructing Hydra experiment defaults.
    Keep the original task and mixed-precision settings, including RL heads.
    """
    root = OmegaConf.load(path)
    if OmegaConf.select(root, "defaults") is not None:
        raise ValueError("provide resolved training YAML, with Hydra defaults already composed")
    OmegaConf.resolve(root)
    actor = OmegaConf.select(root, "actor.model")
    config = (
        OmegaConf.merge(actor, OmegaConf.select(root, "rollout.model", default={}))
        if actor is not None
        else root
    )
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    if config.get("model_type") != "openpi" or config.get("pi05") is not True:
        raise ValueError(
            "model configuration must explicitly select model_type=openpi and pi05=true"
        )
    task = OmegaConf.select(config, "openpi.task")
    if task not in {"rl", "eval", "dagger"}:
        raise ValueError(
            "this server supports native RLinf rl/eval/dagger tasks; preserve the training task"
        )
    for name in ("short_memory", "rtc_enabled", "use_rlt"):
        if OmegaConf.select(config, f"openpi.{name}", default=False):
            raise ValueError(f"openpi.{name} requires a dedicated observation/sampling integration")
    if not OmegaConf.select(config, "openpi.config_name"):
        raise ValueError("openpi.config_name must match the training transforms")
    if checkpoint is not None:
        config.model_path = str(Path(checkpoint).expanduser().resolve())
    model_path = OmegaConf.select(config, "model_path")
    if not model_path:
        raise ValueError("provide a checkpoint via --checkpoint or model_path")
    model_path = Path(model_path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if norm_stats is not None:
        OmegaConf.update(
            config,
            "openpi_data.norm_stats_path",
            str(Path(norm_stats).expanduser().resolve()),
            force_add=True,
        )
    # RLinf can silently skip normalization when an implicit stats path is absent.
    stats = OmegaConf.select(config, "openpi_data.norm_stats_path")
    if not stats or not Path(stats).expanduser().is_file():
        raise ValueError(
            "provide the training norm_stats.json via --norm-stats or openpi_data.norm_stats_path"
        )
    return config


class RLinfBackend:
    """Native loading and eval; RLinf retains ownership of model transforms."""

    def __init__(self, config, contract, *, device="cuda:0"):
        import torch
        from rlinf.models.embodiment.openpi import get_model

        self.torch, self.contract = torch, contract
        self.model = get_model(config).to(device).eval()

    def __call__(self, observation):
        torch = self.torch
        main = np.asarray(observation["main_rgb"])
        wrist = observation.get("wrist_rgb")
        if main.dtype != np.uint8 or main.ndim != 3 or main.shape[-1] != 3:
            raise ValueError("main_rgb must be HxWx3 uint8 RGB")
        if self.contract.require_wrist and wrist is None:
            raise ValueError("training contract requires wrist_rgb")
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.ndim != 1 or not state.size or not np.isfinite(state).all():
            raise ValueError("state must be a finite vector in training order")
        env_obs = {
            "main_images": torch.from_numpy(main[None].copy()),
            "states": torch.from_numpy(state[None]),
            "task_descriptions": [observation["prompt"]],
        }
        if wrist is not None:
            wrist = np.asarray(wrist)
            if wrist.dtype != np.uint8 or wrist.ndim != 3 or wrist.shape[-1] != 3:
                raise ValueError("wrist_rgb must be HxWx3 uint8 RGB")
            env_obs["wrist_images"] = torch.from_numpy(wrist[None].copy())
        with torch.inference_mode():
            actions, _ = self.model.predict_action_batch(env_obs, mode="eval")
        actions = actions.detach().float().cpu().numpy()
        if actions.ndim != 3 or actions.shape[0] != 1:
            raise ValueError("RLinf must return [1, H, D] decoded actions")
        return {
            "actions": actions[0],
            **{name: observation[name] for name in ("env_id", "episode_id", "request_id")},
        }


class MockBackend:
    """Hold measured joints for a transport smoke check, never a model score."""

    def __init__(self, contract):
        if (
            contract.action_kind != "joint_abs"
            or contract.state_fields != ("joint_positions_rad", "gripper_width_m")
            or contract.gripper_encoding != "width_m"
            or contract.arm_scale
            or contract.arm_offset
        ):
            raise ValueError(
                "mock requires joint_abs, joint_positions_rad+gripper_width_m, width_m, no scaling"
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


def main(argv=None):
    from policy.pi05.transport import make_server

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--backend", choices=("rlinf", "mock"), default="rlinf")
    parser.add_argument(
        "--model-config", type=Path, help="resolved training YAML or resolved model subtree"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="native full weights or checkpoint directory"
    )
    parser.add_argument("--norm-stats", type=Path, help="training norm_stats.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args(argv)
    contract = Pi05Contract.load(args.contract)
    if args.backend == "mock":
        backend = MockBackend(contract)
    else:
        if args.model_config is None:
            parser.error("--model-config is required for the rlinf backend")
        config = load_model_config(
            args.model_config, checkpoint=args.checkpoint, norm_stats=args.norm_stats
        )
        backend = RLinfBackend(config, contract, device=args.device)
    metadata = {**contract.metadata(), "backend": args.backend}
    with make_server(args.host, args.port, backend, metadata) as server:
        logging.basicConfig(level=logging.INFO)
        logging.info("pi05 %s server listening at %s:%s", args.backend, *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
