"""Load the unmerged RBench LoRA + FiLM checkpoint in a separate GPU process."""

import argparse
import io
import json
import os
import threading
import time
from pathlib import Path

os.environ["OPENVLA_ROBOT_PLATFORM"] = "RBENCH"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image


def load_component(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {key.removeprefix("module."): value for key, value in state.items()}


class Policy:
    def __init__(self, base, checkpoint, center_crop=True):
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.extern.hf.processing_prismatic import (
            PrismaticImageProcessor,
            PrismaticProcessor,
        )
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
        from prismatic.models.projectors import ProprioProjector
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        checkpoint = Path(checkpoint)
        config = OpenVLAConfig.from_pretrained(base)
        model = OpenVLAForActionPrediction.from_pretrained(
            base,
            config=config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.vision_backbone.set_num_images_in_input(2)
        # Match training order exactly: inject LoRA, then wrap the vision backbone.
        wrapped = get_peft_model(model, LoraConfig.from_pretrained(checkpoint / "lora_adapter"))
        wrapped.model.vision_backbone = FiLMedPrismaticVisionBackbone(
            vision_backbone=wrapped.model.vision_backbone,
            llm_dim=wrapped.llm_dim,
        )
        adapters = load_file(str(checkpoint / "lora_adapter/adapter_model.safetensors"))
        loaded = set_peft_model_state_dict(wrapped, adapters)
        missing_lora = [key for key in loaded.missing_keys if "lora_" in key]
        if missing_lora or loaded.unexpected_keys:
            raise ValueError(f"LoRA mismatch: {missing_lora}, {loaded.unexpected_keys}")
        wrapped.model.vision_backbone.load_state_dict(
            load_component(checkpoint / "vision_backbone--110000_checkpoint.pt"),
            strict=True,
        )
        self.model = wrapped.model.to(device="cuda", dtype=torch.bfloat16).eval()
        self.model.norm_stats = json.loads((checkpoint / "dataset_statistics.json").read_text())
        self.head = L1RegressionActionHead(
            input_dim=model.llm_dim,
            hidden_dim=model.llm_dim,
            action_dim=8,
        )
        self.head.load_state_dict(load_component(checkpoint / "action_head--110000_checkpoint.pt"))
        self.head = self.head.to(device="cuda", dtype=torch.bfloat16).eval()
        self.proprio = ProprioProjector(llm_dim=model.llm_dim, proprio_dim=8)
        self.proprio.load_state_dict(
            load_component(checkpoint / "proprio_projector--110000_checkpoint.pt")
        )
        self.proprio = self.proprio.to(device="cuda", dtype=torch.bfloat16).eval()
        self.processor = PrismaticProcessor(
            image_processor=PrismaticImageProcessor.from_pretrained(checkpoint),
            tokenizer=AutoTokenizer.from_pretrained(checkpoint),
        )
        self.checkpoint = str(checkpoint)
        self.center_crop = center_crop
        self.lock = threading.Lock()

    def predict(self, main_rgb, wrist_rgb, state, instruction):
        import tensorflow as tf

        # TF is used only for upstream JPEG/lanczos3 preprocessing, never on GPU.
        tf.config.set_visible_devices([], "GPU")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected finite eight-dimensional proprioception")
        stats = self.model.norm_stats["rbench_all"]["proprio"]
        low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
        state = np.clip(
            np.where(
                stats.get("mask", [True] * 8), 2 * (state - low) / (high - low + 1e-8) - 1, state
            ),
            -1,
            1,
        )
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        images = []
        for image in (main_rgb, wrist_rgb):
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError("Expected HWC uint8 RGB images")
            image = tf.io.decode_image(tf.image.encode_jpeg(image), expand_animations=False)
            image = tf.image.resize(image, (224, 224), method="lanczos3", antialias=True)
            image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()
            if self.center_crop:
                offset = (1 - np.sqrt(0.9)) / 2
                image = tf.image.convert_image_dtype(image, tf.float32)[None]
                image = tf.image.crop_and_resize(
                    image,
                    [[offset, offset, 1 - offset, 1 - offset]],
                    [0],
                    (224, 224),
                )[0]
                image = tf.image.convert_image_dtype(
                    tf.clip_by_value(image, 0, 1),
                    tf.uint8,
                    saturate=True,
                ).numpy()
            images.append(Image.fromarray(image))
        with self.lock, torch.inference_mode():
            inputs = self.processor(prompt, images[0]).to("cuda", dtype=torch.bfloat16)
            wrist = self.processor(prompt, images[1]).to("cuda", dtype=torch.bfloat16)
            inputs["pixel_values"] = torch.cat(
                (inputs["pixel_values"], wrist["pixel_values"]), dim=1
            )
            actions, _ = self.model.predict_action(
                **inputs,
                unnorm_key="rbench_all",
                do_sample=False,
                proprio=state,
                proprio_projector=self.proprio,
                action_head=self.head,
                use_film=True,
            )
        actions = np.asarray(actions)
        if actions.shape != (8, 8) or not np.isfinite(actions).all():
            raise ValueError("Invalid predicted chunk")
        return actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=8778)
    parser.add_argument("--smoke-output", type=Path)
    parser.add_argument("--center-crop", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    policy = Policy(args.base, args.checkpoint, args.center_crop)
    # Warm up before reporting readiness so initialization is not episode latency.
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    state = np.asarray(policy.model.norm_stats["rbench_all"]["proprio"]["mean"])
    timings = []
    for _ in range(2):
        start = time.monotonic()
        actions = policy.predict(image, image, state, "Pick up the object.")
        torch.cuda.synchronize()
        timings.append(time.monotonic() - start)
    health = dict(
        action_kind="joint_abs",
        action_dim=8,
        chunk_size=8,
        checkpoint=policy.checkpoint,
        smoke_latency_s=timings,
        center_crop=args.center_crop,
        gpu_memory_allocated_bytes=torch.cuda.memory_allocated(),
    )
    print(json.dumps(health), flush=True)
    if args.smoke_output:
        args.smoke_output.write_text(json.dumps(dict(health, actions=actions.tolist()), indent=2))
        return
    import uvicorn
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()

    @app.get("/health")
    def get_health():
        return health

    @app.post("/predict")
    async def predict(request: Request):
        try:
            with np.load(io.BytesIO(await request.body()), allow_pickle=False) as packet:
                actions = policy.predict(
                    packet["main_rgb"],
                    packet["wrist_rgb"],
                    packet["state"],
                    str(packet["instruction"].item()),
                )
            return {"actions": actions.tolist()}
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
