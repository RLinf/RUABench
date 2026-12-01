from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import yaml
from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True)
class EpisodeConfig:
    run: DictConfig
    environment: DictConfig
    task: DictConfig
    policy: DictConfig
    source: Path | None = None
    task_id: str = "C-TR-01"
    expert: dict = field(default_factory=lambda: {"type": "pick_place"})
    config_sources: tuple[dict, ...] = ()

    task_groups: dict = field(kw_only=True)
    environments: tuple[EpisodeConfig, ...] = field(default=(), kw_only=True)

    resolution_args: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    save_layout: bool = field(default=False, kw_only=True)
    save_replay: bool = field(default=False, kw_only=True)
    replay_controller: str = field(default="expert", kw_only=True)
    layout: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    layout_source: bytes | None = field(default=None, kw_only=True, repr=False, compare=False)

    @cached_property
    def runtime_task(self):
        """Share the prepared immutable settings across task instances for this episode config."""
        from rbench.task.registry import runtime_task_config

        return runtime_task_config(self.task)

    def resample(self, seed):
        """Resolve a new episode through the same asset, appearance and expert selection path."""
        from dataclasses import replace

        from rbench.runner import _resolve_episode

        if self.resolution_args is None:
            return self
        sampled = _resolve_episode(
            self.resolution_args,
            parallel=True,
            episode_seed=seed,
            background_seed=self.environment.rendering.background.seed,
            background_texture=self.environment.rendering.background.texture,
        )
        run = OmegaConf.merge(self.run, {"seed": seed, "seeds": [seed], "num_envs": 1})
        OmegaConf.set_struct(run, True)
        OmegaConf.set_readonly(run, True)
        return replace(sampled, run=run)

    def as_dict(self) -> dict:
        data = {
            "run": OmegaConf.to_container(self.run, resolve=True),
            "environment": OmegaConf.to_container(self.environment, resolve=True),
            "task": {"id": self.task_id, **self.task_groups},
            "policy": OmegaConf.to_container(self.policy, resolve=True),
            "expert": self.expert,
            "config_sources": self.config_sources,
        }
        data["environment"].pop("output_dir")
        if self.layout is not None:
            data["layout_id"] = self.layout["layout_id"]
        if self.environments:
            data["environments"] = [config.as_dict() for config in self.environments]
        return json.loads(json.dumps(data, default=str, allow_nan=False))

    def write(self, path: Path) -> None:
        path.write_text(
            yaml.safe_dump(self.as_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )


def validate_recording(camera):
    if camera.enabled and (camera.width % 2 or camera.height % 2):
        raise ValueError("H.264 recording requires even camera dimensions")
