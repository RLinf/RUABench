"""Serve a single-arm Panda or dual-arm ARX5 GR00T N1.7 checkpoint over HTTP."""

import argparse
import json
import time
from contextlib import chdir, nullcontext
from pathlib import Path

import numpy as np

from policy.common.episode_rng import EpisodeRNG, seed_torch
from policy.common.transport import make_server

from . import SPEC
from .client import DEFAULT_SINGLE_CONTRACT, load_contract
from .contract import (
    ARX5_GROUPS,
    ARX5_VIEWS,
    EMBODIMENT,
    HORIZON,
    LANGUAGE_KEY,
    PANDA_GROUPS,
    PANDA_VIEWS,
    REQUEST_IDS,
    check_modalities,
    expected_metadata_for,
)


class Gr00tBackend:
    def __init__(
        self, policy, *, bimanual: bool = False, seed: int | None = None, device: str = "cuda:0"
    ):
        check_modalities(policy.get_modality_config(), bimanual=bimanual)
        if not policy.processor.use_relative_action:
            raise ValueError("GR00T checkpoint must enable relative action decoding")
        if policy.processor.use_percentiles:
            raise ValueError("GR00T checkpoint requires min/max normalization")
        self.policy = policy
        self.groups = ARX5_GROUPS if bimanual else PANDA_GROUPS
        self.views = ARX5_VIEWS if bimanual else PANDA_VIEWS
        self.width = sum(size for _, size, _ in self.groups)
        self.seed = seed
        self.device = device
        self.rng = EpisodeRNG()

    def __call__(self, observation):
        videos = {}
        for source, view in self.views:
            image = np.asarray(observation.get(source))
            if image.ndim != 3 or image.shape[-1] != 3 or not image.size or image.dtype != np.uint8:
                raise ValueError(f"{source} must be HxWx3 uint8 RGB")
            videos[view] = image[None, None]
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (self.width,) or not np.isfinite(state).all():
            raise ValueError(f"Expected {self.width} finite joint and gripper state values")
        prompt = observation["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty episode instruction")
        ids = {key: observation[key] for key in REQUEST_IDS}
        state_fields = {}
        offset = 0
        for name, size, _ in self.groups:
            state_fields[name] = state[None, None, offset : offset + size]
            offset += size
        inputs = {
            "video": videos,
            "state": state_fields,
            "language": {LANGUAGE_KEY: [[prompt]]},
        }

        sampling = (
            self.rng.pytorch(observation, self.seed, device=self.device)
            if self.seed is not None
            else nullcontext()
        )
        with sampling:
            start = time.perf_counter()
            decoded, _ = self.policy.get_action(inputs)
            # The processor already unnormalizes and reconstructs absolute arm
            # targets using this observation. Adding the pose again would shift them.
            parts = []
            for name, size, _ in self.groups:
                values = np.asarray(decoded[name])
                if values.shape != (1, HORIZON, size):
                    raise ValueError(f"GR00T decoded {name} must have shape (1,{HORIZON},{size})")
                parts.append(values[0])
            actions = np.concatenate(parts, axis=-1)
            if not np.isfinite(actions).all():
                raise ValueError("GR00T decoded nonfinite actions")
            elapsed = time.perf_counter() - start
        return {**ids, "actions": actions, "model_inference_s": elapsed, "inference_s": elapsed}


def _load_gr00t_policy_cls():
    try:
        from gr00t.policy.gr00t_policy import Gr00tPolicy
    except ModuleNotFoundError as exc:
        if exc.name not in {"gr00t.policy.gr00t_policy", "gr00t.policy", "gr00t"}:
            raise
        from gr00t.policy.vla.gr00t_policy import Gr00tPolicy
    return Gr00tPolicy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--contract", type=Path, default=DEFAULT_SINGLE_CONTRACT)
    parser.add_argument(
        "--cosmos-root",
        type=Path,
        help="local directory containing the pinned nvidia/Cosmos-Reason2-2B snapshot",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=SPEC.default_port)
    parser.add_argument("--seed", type=int, default=0, help="model sampling seed for each episode")
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args(argv)

    contract = load_contract(args.contract)
    bimanual = len(contract.arms) == 2

    # Upstream loads the backbone and processor by this literal Hub ID. Resolving
    # it as a local directory also avoids the Transformers 4.57.3 tokenizer's
    # remote model_info lookup when running with HF_HUB_OFFLINE=1.
    if (
        args.cosmos_root
        and not (args.cosmos_root / "nvidia/Cosmos-Reason2-2B/config.json").is_file()
    ):
        parser.error("--cosmos-root must contain nvidia/Cosmos-Reason2-2B/config.json")

    Gr00tPolicy = _load_gr00t_policy_cls()

    seed_torch(args.seed)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    with chdir(args.cosmos_root) if args.cosmos_root else nullcontext():
        policy = Gr00tPolicy(EMBODIMENT, str(checkpoint), device=args.device, strict=True)
    backend = Gr00tBackend(policy, bimanual=bimanual, seed=args.seed, device=args.device)
    initial_state = (
        [0.0] * 6 + [0.04] + [0.0] * 6 + [0.04]
        if bimanual
        else [0, -0.785, 0, -2.356, 0, 1.571, 0.785, 0.08]
    )
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    warmup_observation = {
        **{source: rgb for source, _ in backend.views},
        "state": initial_state,
        "prompt": "Pick up the object.",
        "env_id": 0,
        "episode_id": "__warmup__",
    }
    warmups = [backend({**warmup_observation, "request_id": i}) for i in range(2)]
    # A cold start and its synthetic warm-ups must not advance episode sampling.
    seed_torch(args.seed)
    metadata = {
        **expected_metadata_for(contract),
        "checkpoint": str(checkpoint),
        "device": args.device,
        "seed": args.seed,
        "warmup_inference_s": [result["model_inference_s"] for result in warmups],
    }
    if args.smoke_output:
        smoke = {**metadata, "actions": warmups[-1]["actions"].tolist()}
        args.smoke_output.write_text(json.dumps(smoke, indent=2, allow_nan=False) + "\n")
    with make_server(args.host, args.port, backend, metadata) as server:
        port = getattr(server, "server_port", server.server_address[1])
        print(json.dumps({**metadata, "port": port}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
