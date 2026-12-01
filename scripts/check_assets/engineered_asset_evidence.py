"""Strict engineered-asset identity, authored collision audit and video evidence.

Importable without Isaac. PhysX cooking/contact are runtime checks, never inferred
from this USD audit. All native execution belongs to an ordinary EVA SSH terminal.
"""

import hashlib
import json
import os
import signal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "assets/catalog/mechanical_runtime_selections.json"
VARIANT = None  # Evidence schema: no task YAML variant; assets are selected by task.yaml.


def load_manifest(*, historical=False):
    """Use current pins; retain the old CAD identities for explicit historical tests."""
    entries = json.loads(MANIFEST.read_text())["tasks"]
    if not historical:
        document = json.loads(
            (ROOT / "assets/catalog/current_semantics_runtime_selections.json").read_text()
        )
        current = document["tasks"]
        retired = set(document.get("retired_engineered_defaults", ()))
        from rbench.task.registry import ACTIVE_TASK_IDS as ACTIVE_TASK_IDS

        entries = {
            task: {**row, **current.get(task, {})}
            for task, row in entries.items()
            if task not in retired and task in ACTIVE_TASK_IDS
        }
    return entries


def acceptance_context(root=ROOT):
    """Invalidate old smoke/framing gates after scene, camera or runtime migration.

    Relative filenames make the digest portable to a materialized frozen tree.
    Old evidence lacking this field is historical evidence, not a current gate.
    """
    paths = set((root / "assets/scenes/warehouse/configs").rglob("*.yaml"))
    for directory in ("rbench/runtime", "rbench/env", "rbench/motion", "rbench/task/config"):
        paths.update((root / directory).rglob("*.py" if "config" not in directory else "*.yaml"))
    paths.add(root / "rbench/runner.py")
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def collision_inventory(path):
    """Audit authored geometry and nearest body owner, not native cooked shapes."""
    from pxr import Usd, UsdGeom, UsdPhysics

    # Frozen runs share the immutable asset tree through a symlink. Emit the
    # same physical-file identity as verify_selection, not that symlink alias.
    path = Path(path).resolve(strict=True)
    stage = Usd.Stage.Open(str(path))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f"invalid USD: {path}")
    shapes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        enabled = prim.HasAPI(UsdPhysics.CollisionAPI) and bool(
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        )
        approximation = (
            UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI)
            else None
        )
        if (
            enabled
            and body
            and prim.IsA(UsdGeom.Mesh)
            and approximation
            not in {"convexHull", "convexDecomposition", "boundingCube", "boundingSphere", "sdf"}
        ):
            raise ValueError(f"dynamic mesh needs explicit cooking approximation: {prim.GetPath()}")
        if enabled and "/moving/" in str(prim.GetPath()) and str(body.GetPath()) != "/Model/moving":
            raise ValueError(f"moving collider has wrong body: {prim.GetPath()}")
        shapes.append(
            {
                "path": str(prim.GetPath()),
                "shape": prim.GetTypeName(),
                "visual_visibility": str(UsdGeom.Imageable(prim).ComputeVisibility()),
                "collision_enabled": enabled,
                "rigid_owner": str(body.GetPath()) if body else None,
                "static_world_collision": bool(enabled and not body),
                "mesh_approximation": approximation,
            }
        )
    if not any(s["collision_enabled"] for s in shapes):
        raise ValueError(f"no enabled colliders: {path}")
    box = (
        UsdGeom.BBoxCache(0, ["default", "render"], False, True)
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    return {
        "usd": str(path),
        "bounds": {"bounds_min_m": list(box.GetMin()), "bounds_max_m": list(box.GetMax())},
        "authored_collision": "checked",
        "native_cooking": "not_run",
        "contact_validation": "not_run",
        "shapes": shapes,
    }


def verify_selection(config, seed=0, *, inspect_collisions=True, expected=None):
    from rbench.env.scene.assets import AssetResolver
    from rbench.task.registry import create_task as create_task

    explicit_pin = expected is not None
    expected = load_manifest().get(config.task_id) if expected is None else expected
    if expected is None:
        raise ValueError(f"no integrated engineered variant: {config.task_id}")
    selected_ids = {
        e["entity_id"] for e in config.task.entities if e.get("parameters", {}).get("usd_path")
    }
    if not config.task.get("asset_overrides") and not all(
        row["entity_id"] in selected_ids for row in expected["selections"]
    ):
        raise ValueError(f"{config.task_id}: explicit asset selection missing; no fallback allowed")
    task = create_task(config.task_id, config.task)
    task.sample_episode(seed)
    specs = {s.entity_id: s for s in task.scene_spec().entities}
    selected = []
    pool_recipes = {}
    if config.task_id == "W-U07" and not explicit_pin:
        from rbench.runner import load_task_definition
        from rbench.utils.config import read_document

        definition = load_task_definition(config.source)
        for entity_id, choices in definition.get("asset_pool", {}).items():
            for choice in choices.values():
                for owner, recipe in choice.get("assets", {}).items():
                    if owner != entity_id:
                        raise ValueError("hook pool entity mismatch; no fallback allowed")
                    recipe_path = Path(recipe).resolve(strict=True)
                    authored = read_document(recipe_path)
                    usd = Path(authored["parameters"]["usd_path"])
                    usd = usd if usd.is_absolute() else recipe_path.parent / usd
                    pool_recipes[(owner, usd.resolve(strict=True))] = recipe_path
    for row in expected["selections"]:
        spec = specs[row["entity_id"]]
        actual = AssetResolver().resolve(spec, files=True).usd_path.resolve()
        if pool_recipes:
            recipe = pool_recipes.get((spec.entity_id, actual))
            if recipe is None:
                raise ValueError(
                    f"{config.task_id}/{spec.entity_id}: asset outside current pool; no fallback allowed"
                )
            row = {
                **{
                    k: v
                    for k, v in row.items()
                    if k not in {"bounds", "usd_sha256", "pinned_recipe_sha256"}
                },
                "asset": recipe.relative_to(ROOT).as_posix(),
                "usd": actual.relative_to(ROOT).as_posix(),
            }
        wanted = (ROOT / row["usd"]).resolve()
        if actual != wanted:
            raise ValueError(
                f"{config.task_id}/{spec.entity_id}: expected {wanted}, selected {actual}; no fallback allowed"
            )
        if (
            row.get("usd_sha256")
            and hashlib.sha256(actual.read_bytes()).hexdigest() != row["usd_sha256"]
        ):
            raise ValueError(f"pinned source USD changed: {actual}")
        if (
            row.get("pinned_recipe_sha256")
            and hashlib.sha256((ROOT / row["asset"]).read_bytes()).hexdigest()
            != row["pinned_recipe_sha256"]
        ):
            raise ValueError(f"pinned source recipe changed: {row['asset']}")
        metadata = json.loads(actual.with_name("metadata.json").read_text())
        bounds = row.get("bounds") or metadata.get("geometry", metadata)
        portable_bounds = None
        if expected.get("asset_family") == "source_assets":
            import math

            low, high = bounds.get("bounds_min_m"), bounds.get("bounds_max_m")
            if (
                not isinstance(low, list)
                or not isinstance(high, list)
                or len(low) != 3
                or len(high) != 3
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in low + high)
                or any(a >= b for a, b in zip(low, high))
            ):
                raise ValueError(f"missing or invalid authored bounds: {actual}")
            portable_bounds = {"bounds_min_m": low, "bounds_max_m": high}
        selected.append(
            {
                **row,
                **({"bounds": portable_bounds} if portable_bounds is not None else {}),
                "absolute_usd": str(actual),
                "sha256": hashlib.sha256(actual.read_bytes()).hexdigest(),
                "recipe_sha256": hashlib.sha256((ROOT / row["asset"]).read_bytes()).hexdigest(),
                "metadata_sha256": hashlib.sha256(
                    actual.with_name("metadata.json").read_bytes()
                ).hexdigest(),
                "prim_path": spec.prim_path or "/World/Objects/" + spec.entity_id,
                "role": spec.role,
                "position_m": list(spec.position),
                "collision": collision_inventory(actual) if inspect_collisions else None,
            }
        )
    if not inspect_collisions and os.environ.get("RBENCH_EXPECTED_SELECTION"):
        expected_record = json.loads(Path(os.environ["RBENCH_EXPECTED_SELECTION"]).read_text())

        def identities(rows):
            return [{k: v for k, v in r.items() if k != "collision"} for r in rows]

        if (
            expected_record["task"] != config.task_id
            or expected_record["seed"] != seed
            or identities(expected_record["selected"]) != identities(selected)
        ):
            raise ValueError("pre-App asset/recipe/metadata identity differs from CPU preflight")
    return {
        "task": config.task_id,
        "seed": seed,
        "variant": VARIANT,
        "configuration": "task.yaml",
        "selection_verified": True,
        "context_sha256": acceptance_context(),
        "selected": selected,
        "physics": "not_run",
    }


def verify_loaded(world, record):
    """Check built reference provenance AND composed shapes/body APIs before stepping."""
    from pxr import UsdPhysics

    from rbench.env.scene.assets import asset_root

    actual = []
    for row in record["selected"]:
        obj = world.scene.objects[row["entity_id"]]
        declared = Path(obj.usd_asset["path"])
        source = declared if declared.is_absolute() else asset_root() / declared
        if source.resolve() != Path(row["absolute_usd"]).resolve():
            raise ValueError(f"built object source mismatch: {row['entity_id']}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("asset changed between preflight and scene build")
        for path, key in (
            (ROOT / row["asset"], "recipe_sha256"),
            (source.with_name("metadata.json"), "metadata_sha256"),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError("recipe/metadata changed during native startup")
        if row["collision"] is None:
            row["collision"] = collision_inventory(source)
        target = (
            world.entity_specs[row["entity_id"]].prim_path or "/World/Objects/" + row["entity_id"]
        )
        root_prim = world.sim.stage.GetPrimAtPath(target)
        if not root_prim or not any(
            spec.layer.realPath and Path(spec.layer.realPath).resolve() == source.resolve()
            for spec in root_prim.GetPrimStack()
        ):
            raise ValueError(f"expected USD absent from composed prim stack: {target}")
        loaded_colliders = []
        for shape in row["collision"]["shapes"]:
            if not shape["collision_enabled"]:
                continue
            prim = world.sim.stage.GetPrimAtPath(target + shape["path"].removeprefix("/Model"))
            if (
                not prim
                or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            ):
                raise ValueError(f"loaded collider missing: {row['entity_id']}/{shape['path']}")
            if shape["rigid_owner"]:
                owner = world.sim.stage.GetPrimAtPath(
                    target + shape["rigid_owner"].removeprefix("/Model")
                )
                if not owner or not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise ValueError(f"loaded moving body missing: {shape['rigid_owner']}")
            live_owner = prim
            while live_owner and not live_owner.HasAPI(UsdPhysics.RigidBodyAPI):
                live_owner = live_owner.GetParent()
            loaded_colliders.append(
                {
                    "path": str(prim.GetPath()),
                    "rigid_owner": str(live_owner.GetPath()) if live_owner else None,
                }
            )
        actual.append(
            {
                "entity_id": row["entity_id"],
                "source": str(source.resolve()),
                "prim_path": target,
                "loaded_colliders": loaded_colliders,
            }
        )
    return {
        "loaded_references_verified": True,
        "entities": actual,
        "limit": "USD APIs composed; actual PhysX cooking/contacts require runtime logs and observations",
    }


def handle_termination():
    def terminate(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}; closing evidence writers")

    signal.signal(signal.SIGTERM, terminate)


class ProbeVideo:
    """Streaming case video + synchronized JSONL; close even after a failed probe."""

    def __init__(self, folder, task, condition, *, seed=0, fps=25):
        from rbench.recording.writers import FrameRecorder

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.task, self.condition, self.seed, self.fps = task, condition, seed, fps
        self.writer = FrameRecorder(self.folder, fps=fps)
        self.events = (self.folder / "events.jsonl").open("x", buffering=1)
        self.next_time = 0.0
        self.started = None
        self.last = None
        self.error = None

    def capture(self, world, state=None, *, force=False, phase="physical_probe"):
        state = world.get_state() if state is None else state
        now = float(state["sim_time_s"])
        if not force and now + 1e-9 < self.next_time:
            return
        labels = (
            f"{self.task} | seed {self.seed} | {self.condition} | {phase}",
            f"simulation {now:.3f} s | task.yaml",
        )
        if not self.writer.submit(world.capture(), now, block=True, labels=labels):
            raise RuntimeError(f"video writer rejected frame: {self.writer.error}")
        self.events.write(
            json.dumps(
                {
                    "type": "state_frame",
                    "task": self.task,
                    "seed": self.seed,
                    "condition": self.condition,
                    "phase": phase,
                    "sim_time_s": now,
                    "truth": state,
                },
                allow_nan=False,
            )
            + "\n"
        )
        self.started = now if self.started is None else self.started
        self.last = now
        self.next_time = now + 1 / self.fps

    def close(self, error=None):
        self.error = error
        try:
            self.writer.close()
        finally:
            self.events.close()
            dump(
                self.folder / "result.json",
                {
                    "task": self.task,
                    "seed": self.seed,
                    "variant": VARIANT,
                    "condition": self.condition,
                    "video": "review.mp4",
                    "frame_count": self.writer.count,
                    "start_sim_time_s": self.started,
                    "end_sim_time_s": self.last,
                    "error": error or self.writer.error,
                    "scope": "isolated diagnostic, not robot/task success",
                    "human_review": "pending",
                },
            )
