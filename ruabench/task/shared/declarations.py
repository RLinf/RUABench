"""Apply task-specific adapters to declarative configuration."""

from pathlib import Path

from ruabench.core import config as core_config
from ruabench.env.scene.assets import expand_entity, resolve_references
from ruabench.task.shared.configuration import (
    normalize_modes as normalize_modes,
)
from ruabench.task.shared.configuration import (
    prepare_adaptations,
    prepare_pool,
)
from ruabench.task.shared.configuration import (
    sample_lighting as sample_lighting,
)
from ruabench.task.shared.configuration import (
    select_combination as select_combination,
)


def prepare_paths(data, group, owner, sources=None, *, prepare_layer, path_fields):
    result = core_config.prepare_paths(
        data, group, owner, resolve_references=resolve_references, path_fields=path_fields
    )
    if group != "task":
        return result
    if "asset_pool" in result:
        result["asset_pool"] = prepare_pool(
            result["asset_pool"], Path(owner), prepare_layer=prepare_layer
        )
    if "distractors" in result:
        spec = result["distractors"]
        profile = spec.get("profile") if spec.get("enabled") is True else None
        if profile == "background_clutter":
            from ruabench.task.shared.background_clutter import prepare_background_clutter

            result["distractors"] = prepare_background_clutter(
                spec, Path(owner), sources, task_id=result.get("task_id")
            )
        else:
            if profile == "steak_tabletop":
                from ruabench.task.family.reactive_control.sear_steak.task import (
                    prepare_tabletop_distractors as prepare,
                )
            else:
                from ruabench.task.shared.clutter import prepare_clutter as prepare

            result["distractors"] = prepare(spec, Path(owner), sources)
    if "asset_adaptations" in result:
        result["asset_adaptations"] = prepare_adaptations(
            result["asset_adaptations"], Path(owner), prepare_layer=prepare_layer
        )
    core_config.prepare_asset_overrides(result, owner, sources, expand_entity=expand_entity)
    return result
