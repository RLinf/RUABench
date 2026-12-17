"""Serve a native single-arm Panda or dual-arm ARX5 FastWAM checkpoint over HTTP."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchvision.transforms.functional import resize

from policy.common.transport import make_server

from . import SPEC
from .client import (
    BIMANUAL_ACTION_DIM,
    DEFAULT_BIMANUAL_CONTRACT,
    DEFAULT_SINGLE_CONTRACT,
    HORIZON,
    SINGLE_ARM_ACTION_DIM,
    load_contract,
    protocol_for,
)

BIMANUAL_VIEW_KEYS = ("main_rgb", "left_wrist_rgb", "right_wrist_rgb")
BIMANUAL_TRAINING_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
SINGLE_VIEW_KEYS = ("main_rgb", "wrist_rgb")
SINGLE_TRAINING_CAMERAS = ("image", "wrist_image")
RAW_SHAPE = (3, 480, 640)
MOSAIC_SIZES = ((256, 320), (128, 160), (128, 160))


def _text_cache_entry_path(
    text_cache: Path, context_len: int, instruction: str
) -> tuple[str, Path]:
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    prompt = DEFAULT_PROMPT.format(task=instruction)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return prompt, text_cache / f"{digest}.t5_len{context_len}.wan22ti2v5b.pt"


def _finalize_text_embedding(
    raw_context: torch.Tensor,
    raw_mask: torch.Tensor,
    *,
    context_len: int,
    text_dim: int,
    source: Path | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    context, mask = raw_context.clone(), raw_mask.bool()
    if (
        context.shape != (context_len, text_dim)
        or mask.shape != (context_len,)
        or not torch.isfinite(context).all()
    ):
        raise ValueError(f"Invalid FastWAM text embedding: {source}")
    context[~mask] = 0
    return context, torch.ones_like(mask)


@lru_cache(maxsize=64)
def _cached_text_embedding(text_cache: Path, context_len: int, text_dim: int, instruction: str):
    _, path = _text_cache_entry_path(text_cache, context_len, instruction)
    if not path.is_file():
        raise ValueError(f"No FastWAM text embedding for this exact instruction: {instruction!r}")
    cached = torch.load(path, map_location="cpu", weights_only=True)
    return _finalize_text_embedding(
        cached["context"],
        cached["mask"],
        context_len=context_len,
        text_dim=text_dim,
        source=path,
    )


class OnlineWanTextEncoder:
    """Wan2.2 UMT5 text encoder fallback for uncached v2 layout instructions."""

    def __init__(self, *, context_len: int, text_dim: int, device: str = "cpu"):
        self.context_len = context_len
        self.text_dim = text_dim
        self.device = device
        self._encoder = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._encoder is not None:
            return
        from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
        from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

        base_dir = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH") or "./checkpoints")
        has_local_pth = (
            base_dir / "Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"
        ).is_file()
        has_local_converted = (
            base_dir
            / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors"
        ).is_file()
        env_source = (os.environ.get("DIFFSYNTH_DOWNLOAD_SOURCE") or "").strip().lower()
        use_huggingface = env_source == "huggingface" or (
            not env_source and importlib.util.find_spec("modelscope") is None
        )
        redirect_common_files = has_local_converted or (not has_local_pth and not use_huggingface)
        tok_model_id = (
            "Wan-AI/Wan2.2-TI2V-5B"
            if (base_dir / "Wan-AI/Wan2.2-TI2V-5B/google/umt5-xxl").is_dir() or use_huggingface
            else "Wan-AI/Wan2.1-T2V-1.3B"
        )
        _, text_cfg, _, tok_cfg = _resolve_configs(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            tokenizer_model_id=tok_model_id,
            redirect_common_files=redirect_common_files,
        )
        if use_huggingface and not env_source:
            for cfg_item in (text_cfg, tok_cfg):
                if hasattr(cfg_item, "download_source") and cfg_item.download_source is None:
                    cfg_item.download_source = "huggingface"
        text_cfg.download_if_necessary()
        tok_cfg.download_if_necessary()
        if (
            not text_cfg.path
            or not tok_cfg.path
            or (
                isinstance(tok_cfg.path, str)
                and tok_cfg.path.startswith(("/", "."))
                and not Path(tok_cfg.path).exists()
                and not getattr(text_cfg, "skip_download", False)
                and os.environ.get("DIFFSYNTH_SKIP_DOWNLOAD", "").lower() == "true"
            )
        ):
            raise FileNotFoundError(
                "Wan2.2 UMT5 text encoder or tokenizer weights were not found under "
                f"{base_dir} (DIFFSYNTH_SKIP_DOWNLOAD={os.environ.get('DIFFSYNTH_SKIP_DOWNLOAD')!r}); "
                "pre-download Wan2.2 UMT5 weights or unset DIFFSYNTH_SKIP_DOWNLOAD=true"
            )
        dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
        tokenizer = HuggingfaceTokenizer(
            name=tok_cfg.path,
            seq_len=self.context_len,
            clean="whitespace",
        )
        encoder = _load_registered_model(
            text_cfg.path,
            "wan_video_text_encoder",
            torch_dtype=dtype,
            device=self.device,
        ).eval()
        self._tokenizer, self._encoder = tokenizer, encoder

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_loaded()
        ids, mask = self._tokenizer([prompt], return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask_dev = mask.to(device=self.device, dtype=torch.bool)
        raw_context = (
            self._encoder(ids, mask_dev)[0]
            .detach()
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous()
        )
        raw_mask = mask_dev[0].detach().to(device="cpu", dtype=torch.bool).contiguous()
        if (
            raw_context.shape != (self.context_len, self.text_dim)
            or raw_mask.shape != (self.context_len,)
            or not torch.isfinite(raw_context).all()
        ):
            raise ValueError("Online FastWAM UMT5 encoder returned invalid embedding shape or NaNs")
        return raw_context, raw_mask


def _select_dataset_cfg(cfg, *, single_arm: bool):
    if single_arm:
        return cfg.data.train
    val = getattr(cfg.data, "val", None)
    return val if val is not None else cfg.data.train


class _BaseFastwamInputs:
    def __init__(
        self,
        dataset,
        cfg,
        stats,
        text_cache,
        action_dim,
        *,
        text_encoder=None,
        save_encoded_text: bool = False,
    ):
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

        self.processor = instantiate(dataset.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
        self.state_key = dataset.shape_meta.state[0].key
        action_key = dataset.shape_meta.action[0].key
        self.action_normalizer = self.processor.normalizer.normalizers["action"][action_key]
        self.context_len = dataset.context_len
        self.text_dim = cfg.model.video_dit_config.text_dim
        self.text_cache = text_cache
        self.action_dim = action_dim
        self.text_encoder = text_encoder
        self.save_encoded_text = bool(save_encoded_text)
        self._online_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def context(self, instruction):
        cache_root = Path(self.text_cache).resolve() if self.text_cache is not None else None
        if self.text_encoder is None:
            if cache_root is None:
                raise ValueError("FastWAM requires --text-cache or --encode-missing-text")
            context, mask = _cached_text_embedding(
                cache_root, self.context_len, self.text_dim, instruction
            )
            return context.clone(), mask.clone()

        if cache_root is not None:
            _, entry_path = _text_cache_entry_path(cache_root, self.context_len, instruction)
            if entry_path.is_file():
                context, mask = _cached_text_embedding(
                    cache_root, self.context_len, self.text_dim, instruction
                )
                return context.clone(), mask.clone()
        else:
            entry_path = None

        cached_online = self._online_cache.get(instruction)
        if cached_online is not None:
            return cached_online[0].clone(), cached_online[1].clone()

        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

        prompt = DEFAULT_PROMPT.format(task=instruction)
        raw_context, raw_mask = self.text_encoder.encode_prompt(prompt)
        if self.save_encoded_text and entry_path is not None:
            entry_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = entry_path.with_name(f".{entry_path.name}.{os.getpid()}.tmp")
            torch.save({"context": raw_context, "mask": raw_mask}, tmp_path)
            os.replace(tmp_path, entry_path)
        context, mask = _finalize_text_embedding(
            raw_context,
            raw_mask,
            context_len=self.context_len,
            text_dim=self.text_dim,
            source=instruction,
        )
        self._online_cache[instruction] = (context, mask)
        return context.clone(), mask.clone()

    def _prepare_proprio_and_context(self, observation):
        proprio = torch.as_tensor(observation["state"], dtype=torch.float32)
        if proprio.shape != (self.action_dim,) or not torch.isfinite(proprio).all():
            raise ValueError(f"FastWAM requires one finite {self.action_dim}D position observation")
        state = self.processor.action_state_transform({"state": {self.state_key: proprio[None]}})
        proprio = self.processor.normalizer.forward(state)["state"][self.state_key]
        instruction = observation["prompt"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("FastWAM requires a nonempty episode instruction")
        context, mask = self.context(instruction)
        return proprio, context, mask


class PandaFastwamInputs(_BaseFastwamInputs):
    """Two-camera horizontal concat (192x512) preprocessor for single-arm Panda FastWAM."""

    def __init__(
        self,
        cfg,
        stats,
        text_cache,
        *,
        text_encoder=None,
        save_encoded_text: bool = False,
    ):
        dataset = _select_dataset_cfg(cfg, single_arm=True)
        cameras = dataset.shape_meta.images
        if (
            tuple(camera.source_key for camera in cameras) != SINGLE_TRAINING_CAMERAS
            or any(tuple(camera.shape) != (3, 192, 256) for camera in cameras)
            or tuple(dataset.video_size) != (192, 512)
            or dataset.concat_multi_camera != "horizontal"
            or dataset.global_sample_stride != 1
            or dataset.num_frames != HORIZON + 1
            or cfg.model.proprio_dim != SINGLE_ARM_ACTION_DIM
            or cfg.model.action_dit_config.action_dim != SINGLE_ARM_ACTION_DIM
            or dataset.processor.action_state_transforms
            or dataset.processor.get("delta_action_dim_mask")
        ):
            raise ValueError("Config does not match the trained FastWAM Panda contract")
        self.cameras = cameras
        super().__init__(
            dataset,
            cfg,
            stats,
            text_cache,
            SINGLE_ARM_ACTION_DIM,
            text_encoder=text_encoder,
            save_encoded_text=save_encoded_text,
        )

    def prepare(self, observation):
        views = []
        for key, camera in zip(SINGLE_VIEW_KEYS, self.cameras, strict=True):
            rgb = np.asarray(observation[key])
            height, width = camera.raw_shape[1:]
            if rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
                raise ValueError(f"{key} must be one {width}x{height} uint8 RGB image")
            view = torch.from_numpy(rgb).permute(2, 0, 1)
            for transform in self.processor.val_transforms:
                view = transform(view)
            views.append(view)
        proprio, context, mask = self._prepare_proprio_and_context(observation)
        return dict(
            input_image=torch.cat(views, dim=-1).mul(2).sub(1),
            proprio=proprio,
            context=context,
            context_mask=mask,
        )


class FastwamInputs(_BaseFastwamInputs):
    """Three-camera robotwin mosaic (384x320) preprocessor for dual-arm ARX5 FastWAM."""

    def __init__(
        self,
        cfg,
        stats,
        text_cache,
        *,
        text_encoder=None,
        save_encoded_text: bool = False,
    ):
        dataset = _select_dataset_cfg(cfg, single_arm=False)
        if (
            tuple(meta.source_key for meta in dataset.shape_meta.images)
            != BIMANUAL_TRAINING_CAMERAS
            or any(tuple(meta.raw_shape) != RAW_SHAPE for meta in dataset.shape_meta.images)
            or tuple(dataset.video_size) != (384, 320)
            or dataset.concat_multi_camera != "robotwin"
            or dataset.num_frames != HORIZON + 1
            or dataset.global_sample_stride != 1
            or cfg.model.proprio_dim != BIMANUAL_ACTION_DIM
            or cfg.model.action_dit_config.action_dim != BIMANUAL_ACTION_DIM
            or any(
                len(fields) != 1 or fields[0].raw_shape != BIMANUAL_ACTION_DIM
                for fields in (dataset.shape_meta.state, dataset.shape_meta.action)
            )
            or dataset.processor.action_state_transforms
            or dataset.processor.use_stepwise_action_norm
        ):
            raise ValueError("Config does not match the trained FastWAM absolute-position contract")
        super().__init__(
            dataset,
            cfg,
            stats,
            text_cache,
            BIMANUAL_ACTION_DIM,
            text_encoder=text_encoder,
            save_encoded_text=save_encoded_text,
        )

    def prepare(self, observation):
        views = []
        for key, size in zip(BIMANUAL_VIEW_KEYS, MOSAIC_SIZES, strict=True):
            rgb = np.asarray(observation[key])
            if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
                raise ValueError(f"{key} must be one 640×480 uint8 RGB image")
            image = torch.from_numpy(rgb).permute(2, 0, 1)
            for transform in self.processor.val_transforms:
                image = transform(image)
            views.append(resize(image, list(size), antialias=True))
        mosaic = torch.cat((views[0], torch.cat(views[1:], dim=-1)), dim=-2)
        proprio, context, mask = self._prepare_proprio_and_context(observation)
        return dict(
            input_image=mosaic.mul(2).sub(1),
            proprio=proprio,
            context=context,
            context_mask=mask,
        )


class FastwamBackend:
    def __init__(self, model, inputs, *, seed, denoise_steps):
        self.model = model
        self.inputs = inputs
        self.seed = seed
        self.denoise_steps = denoise_steps

    @torch.inference_mode()
    def __call__(self, observation):
        ids = {key: observation[key] for key in ("env_id", "episode_id", "request_id")}
        inputs = self.inputs.prepare(observation)
        start = time.perf_counter()
        normalized = self.model.infer_action(
            **inputs,
            prompt=None,
            action_horizon=HORIZON,
            num_inference_steps=self.denoise_steps,
            seed=self.seed,
            rand_device="cpu",
        )["action"]
        actions = self.inputs.action_normalizer.backward(normalized).float().cpu().numpy()
        inference_s = time.perf_counter() - start
        expected_shape = (HORIZON, self.inputs.action_dim)
        if actions.shape != expected_shape or not np.isfinite(actions).all():
            raise ValueError(
                f"FastWAM did not return a finite {HORIZON} × {self.inputs.action_dim} action chunk"
            )
        return {**ids, "actions": actions, "model_inference_s": inference_s}


@contextmanager
def _skip_linear_init():
    """Skip redundant random parameter initialization before loading a full checkpoint."""
    names = ("kaiming_uniform_", "uniform_", "normal_", "xavier_uniform_", "xavier_normal_")
    originals = {name: getattr(torch.nn.init, name) for name in names}

    def _noop(tensor, *args, **kwargs):
        return tensor

    for name in names:
        setattr(torch.nn.init, name, _noop)
    try:
        yield
    finally:
        for name, fn in originals.items():
            setattr(torch.nn.init, name, fn)


def _extract_trainable_sections(weights) -> tuple[dict, dict] | None:
    """Extract (mot, proprio_encoder) state dicts from nested or flat RLinf FSDP2 checkpoints."""
    if not isinstance(weights, dict):
        return None
    candidate = weights
    if isinstance(candidate.get("fsdp_checkpoint"), dict) and isinstance(
        candidate["fsdp_checkpoint"].get("model"), dict
    ):
        candidate = candidate["fsdp_checkpoint"]["model"]
    elif isinstance(candidate.get("state_dict"), dict):
        candidate = candidate["state_dict"]
    elif isinstance(candidate.get("model"), dict) and "mot" not in candidate:
        candidate = candidate["model"]

    if isinstance(candidate.get("mot"), dict) and isinstance(
        candidate.get("proprio_encoder"), dict
    ):
        return candidate["mot"], candidate["proprio_encoder"]

    mot_sd = {}
    proprio_sd = {}
    for raw_key, value in candidate.items():
        if not isinstance(raw_key, str):
            continue
        key = raw_key
        for prefix in ("fsdp_checkpoint.model.", "_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key.removeprefix(prefix)
        if key.startswith("mot."):
            mot_sd[key.removeprefix("mot.")] = value
        elif key.startswith("proprio_encoder."):
            proprio_sd[key.removeprefix("proprio_encoder.")] = value
    if mot_sd and proprio_sd:
        return mot_sd, proprio_sd
    return None


def _read_dcp_sections(
    dcp_dir: Path, sections: tuple[str, ...] = ("mot", "proprio_encoder")
) -> dict[str, dict]:
    """Read trainable FastWAM module weights directly from an RLinf FSDP2 DCP directory."""
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = FileSystemReader(dcp_dir)
    metadata = reader.read_metadata().state_dict_metadata
    state = {"fsdp_checkpoint": {"model": {name: {} for name in sections}}}
    for name, tensors in state["fsdp_checkpoint"]["model"].items():
        prefix = f"fsdp_checkpoint.model.{name}."
        for key, spec in metadata.items():
            if key.startswith(prefix):
                if not isinstance(spec, TensorStorageMetadata):
                    raise ValueError(f"Expected tensor metadata for {key}")
                tensors[key.removeprefix(prefix)] = torch.empty(
                    spec.size, dtype=spec.properties.dtype
                )
        if not tensors:
            raise ValueError(f"DCP at {dcp_dir} has no weights under {prefix}")
    load(state, storage_reader=reader)
    return state["fsdp_checkpoint"]["model"]


def _load_weights(model, checkpoint: Path):
    if checkpoint.is_dir():
        sections = _read_dcp_sections(checkpoint)
        model.mot.load_state_dict(sections["mot"], strict=True)
        model.proprio_encoder.load_state_dict(sections["proprio_encoder"], strict=True)
        del sections
        return
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    extracted = _extract_trainable_sections(weights)
    if extracted is not None:
        mot_sd, proprio_sd = extracted
        model.mot.load_state_dict(mot_sd, strict=True)
        model.proprio_encoder.load_state_dict(proprio_sd, strict=True)
    else:
        del weights
        weights = model.load_checkpoint(str(checkpoint))
        for name in ("mot", "proprio_encoder"):
            if weights[name].keys() != getattr(model, name).state_dict().keys():
                raise ValueError(f"FastWAM checkpoint keys do not match {name}")
    del weights


def _resolve_bundle_paths(
    checkpoint: Path,
    config: Path | None,
    stats: Path | None,
    text_cache: Path | None,
    *,
    allow_missing_text_cache: bool = False,
) -> tuple[Path, Path, Path, Path, Path]:
    if not checkpoint.exists():
        raise FileNotFoundError(f"FastWAM checkpoint does not exist: {checkpoint}")
    if checkpoint.is_dir():
        resolved_dir = checkpoint.resolve(strict=True)
        if (resolved_dir / ".metadata").is_file():
            checkpoint_file = resolved_dir
            bundle_dir = (
                resolved_dir.parents[1]
                if resolved_dir.name == "dcp_checkpoint" and resolved_dir.parent.name == "actor"
                else resolved_dir.parent
            )
        elif (resolved_dir / "actor/dcp_checkpoint/.metadata").is_file():
            bundle_dir = resolved_dir
            checkpoint_file = (resolved_dir / "actor/dcp_checkpoint").resolve(strict=True)
        else:
            bundle_dir = resolved_dir
            candidates = sorted(p for p in bundle_dir.glob("*.pt") if p.is_file())
            if len(candidates) > 1:
                non_backbone = [p for p in candidates if not p.name.startswith("action_dit")]
                if len(non_backbone) == 1:
                    candidates = non_backbone
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected exactly one .pt checkpoint in {bundle_dir}, found {len(candidates)}"
                )
            checkpoint_file = candidates[0].resolve(strict=True)
    else:
        bundle_dir = Path(os.path.abspath(checkpoint)).parent
        checkpoint_file = checkpoint.resolve(strict=True)

    if config is None:
        config = next(
            (
                bundle_dir / name
                for name in ("resolved-fastwam.yaml", "resolved-config.yaml")
                if (bundle_dir / name).is_file()
            ),
            None,
        )
        if config is None:
            raise ValueError(
                f"No resolved-fastwam.yaml or resolved-config.yaml in {bundle_dir}; pass --config"
            )
    if stats is None:
        stats = bundle_dir / "dataset_stats.json"
        if not stats.is_file():
            raise ValueError(f"No dataset_stats.json in {bundle_dir}; pass --stats")
    if text_cache is None:
        text_cache = (
            bundle_dir / "text"
            if not (bundle_dir / "text_cache").is_dir() and (bundle_dir / "text").is_dir()
            else bundle_dir / "text_cache"
        )
        if not text_cache.is_dir() and not allow_missing_text_cache:
            raise ValueError(
                f"No text_cache/ or text/ directory in {bundle_dir}; pass --text-cache"
            )
    return bundle_dir, checkpoint_file, config, stats, text_cache


def _configure_bundle_runtime(bundle_dir: Path, *, allow_text_download: bool = False) -> None:
    for root in (bundle_dir, *bundle_dir.parents[:3]):
        src = root / "FastWAM" / "src"
        if src.is_dir():
            src_str = str(src)
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
        wan = root / "wan"
        if "DIFFSYNTH_MODEL_BASE_PATH" not in os.environ and wan.is_dir():
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(wan)
            if not allow_text_download:
                os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    for name in ("config", "stats", "text-cache"):
        parser.add_argument(f"--{name}", type=Path, default=None)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=SPEC.default_port)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument(
        "--encode-missing-text",
        action="store_true",
        help="load Wan2.2 UMT5 at startup to encode uncached instructions",
    )
    parser.add_argument(
        "--text-encoder-device",
        default="cpu",
        help="device for optional UMT5 text encoding (default: cpu)",
    )
    parser.add_argument(
        "--save-encoded-text",
        action="store_true",
        help="persist online-encoded UMT5 embeddings into --text-cache",
    )
    args = parser.parse_args(argv)
    if args.denoise_steps < 1:
        parser.error("--denoise-steps must be positive")
    bundle_dir, checkpoint_file, config_path, stats_path, text_cache_path = _resolve_bundle_paths(
        args.checkpoint,
        args.config,
        args.stats,
        args.text_cache,
        allow_missing_text_cache=args.encode_missing_text,
    )
    _configure_bundle_runtime(bundle_dir, allow_text_download=args.encode_missing_text)
    cfg = OmegaConf.load(config_path)
    proprio_dim = int(cfg.model.proprio_dim)
    if args.contract is None:
        contract_path = (
            DEFAULT_SINGLE_CONTRACT
            if proprio_dim == SINGLE_ARM_ACTION_DIM
            else DEFAULT_BIMANUAL_CONTRACT
        )
    else:
        contract_path = args.contract
    contract = load_contract(contract_path)
    if contract.total_dimension != proprio_dim:
        raise ValueError(
            f"Contract dimension {contract.total_dimension} disagrees with model proprio_dim {proprio_dim}"
        )
    single_arm = len(contract.arms) == 1
    dataset_cfg = _select_dataset_cfg(cfg, single_arm=single_arm)
    online_encoder = (
        OnlineWanTextEncoder(
            context_len=int(dataset_cfg.context_len),
            text_dim=int(cfg.model.video_dit_config.text_dim),
            device=args.text_encoder_device,
        )
        if args.encode_missing_text
        else None
    )
    inputs = (
        PandaFastwamInputs(
            cfg,
            stats_path,
            text_cache_path,
            text_encoder=online_encoder,
            save_encoded_text=args.save_encoded_text,
        )
        if single_arm
        else FastwamInputs(
            cfg,
            stats_path,
            text_cache_path,
            text_encoder=online_encoder,
            save_encoded_text=args.save_encoded_text,
        )
    )
    with _skip_linear_init():
        model = instantiate(
            cfg.model,
            model_dtype=torch.bfloat16,
            device=args.device,
            load_text_encoder=False,
            skip_dit_load_from_pretrain=True,
            action_dit_pretrained_path=None,
        ).eval()
    _load_weights(model, checkpoint_file)
    if online_encoder is not None:
        # Loading UMT5 on the first cache miss can exceed the worker's inference deadline.
        online_encoder._ensure_loaded()
    backend = FastwamBackend(model, inputs, seed=args.seed, denoise_steps=args.denoise_steps)
    protocol = protocol_for(contract)
    metadata = {
        **contract.metadata(protocol),
        "backend": "fastwam",
        "checkpoint": str(checkpoint_file.resolve()),
        "action_dim": contract.total_dimension,
        "control_hz": contract.control_hz,
        "chunk_size": HORIZON,
        "action_horizon": HORIZON,
        "denoise_steps": args.denoise_steps,
        "action_infer_shift": float(cfg.model.action_scheduler.infer_shift),
        "seed": args.seed,
    }
    with make_server(args.host, args.port, backend, metadata) as server:
        print(json.dumps({**metadata, "port": server.server_port}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
