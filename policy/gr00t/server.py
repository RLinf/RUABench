"""Serve the official GR00T N1.7 checkpoint from its own model environment."""

import argparse
import json
import time
from contextlib import chdir, nullcontext
from pathlib import Path

import numpy as np

from policy.pi05.transport import make_server

from .contract import EMBODIMENT, HORIZON, LANGUAGE_KEY, METADATA, REQUEST_IDS, check_modalities


class Gr00tBackend:
    def __init__(self, policy):
        check_modalities(policy.get_modality_config())
        if not policy.processor.use_relative_action:
            raise ValueError("GR00T checkpoint must enable relative action decoding")
        if policy.processor.use_percentiles:
            raise ValueError("GR00T Franka checkpoint requires min/max normalization")
        self.policy = policy

    def __call__(self, observation):
        videos = {}
        for source, view in (("main_rgb", "front"), ("wrist_rgb", "wrist")):
            image = np.asarray(observation.get(source))
            if image.ndim != 3 or image.shape[-1] != 3 or not image.size or image.dtype != np.uint8:
                raise ValueError(f"{source} must be HxWx3 uint8 RGB")
            videos[view] = image[None, None]
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected seven measured Panda joint angles and one finger gap")
        prompt = observation["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty episode instruction")
        ids = {key: observation[key] for key in REQUEST_IDS}
        inputs = {
            "video": videos,
            "state": {"arm": state[None, None, :7], "gripper": state[None, None, 7:]},
            "language": {LANGUAGE_KEY: [[prompt]]},
        }

        start = time.perf_counter()
        decoded, _ = self.policy.get_action(inputs)
        # The processor already unnormalizes and reconstructs absolute arm
        # targets using this observation. Adding the pose again would shift them.
        arm = np.asarray(decoded["arm"])
        gripper = np.asarray(decoded["gripper"])
        if arm.shape != (1, HORIZON, 7) or gripper.shape != (1, HORIZON, 1):
            raise ValueError("GR00T decoded groups must have shapes (1,16,7) and (1,16,1)")
        actions = np.concatenate((arm[0], gripper[0]), axis=-1)
        if not np.isfinite(actions).all():
            raise ValueError("GR00T decoded nonfinite actions")
        return {**ids, "actions": actions, "inference_s": time.perf_counter() - start}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--cosmos-root",
        type=Path,
        help="local directory containing the pinned nvidia/Cosmos-Reason2-2B snapshot",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8779)
    parser.add_argument("--seed", type=int, default=0, help="model sampling seed at startup")
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args(argv)
    import torch

    from gr00t.policy.gr00t_policy import Gr00tPolicy

    torch.manual_seed(args.seed)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    # Upstream loads the backbone and processor by this literal Hub ID. Resolving
    # it as a local directory also avoids the Transformers 4.57.3 tokenizer's
    # remote model_info lookup when running with HF_HUB_OFFLINE=1.
    if (
        args.cosmos_root
        and not (args.cosmos_root / "nvidia/Cosmos-Reason2-2B/config.json").is_file()
    ):
        parser.error("--cosmos-root must contain nvidia/Cosmos-Reason2-2B/config.json")
    with chdir(args.cosmos_root) if args.cosmos_root else nullcontext():
        policy = Gr00tPolicy(EMBODIMENT, str(checkpoint), device=args.device, strict=True)
    backend = Gr00tBackend(policy)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    warmup_observation = {
        "main_rgb": rgb,
        "wrist_rgb": rgb,
        "state": [0, -0.785, 0, -2.356, 0, 1.571, 0.785, 0.08],
        "prompt": "Pick up the object.",
        **dict.fromkeys(REQUEST_IDS, 0),
    }
    warmups = [backend(warmup_observation) for _ in range(2)]
    # A cold start and its synthetic warm-ups must not advance episode sampling.
    torch.manual_seed(args.seed)
    smoke = {
        **METADATA,
        "checkpoint": str(checkpoint),
        "device": args.device,
        "seed": args.seed,
        "warmup_inference_s": [result["inference_s"] for result in warmups],
        "actions": warmups[-1]["actions"].tolist(),
    }
    if args.smoke_output:
        args.smoke_output.write_text(json.dumps(smoke, indent=2, allow_nan=False) + "\n")
    metadata = {key: value for key, value in smoke.items() if key != "actions"}
    with make_server("127.0.0.1", args.port, backend, metadata) as server:
        print(json.dumps({**metadata, "port": server.server_port}), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
