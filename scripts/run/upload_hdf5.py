"""Plan or upload successful collect_hdf5 episodes without changing their HDF5 schema."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import h5py
import numpy as np

from rbench.recording.hdf5 import EpisodeLayout

SCHEMA = "rbench.expert.hdf5.v1"


def inspect_episode(path, *, require_eligible=True):
    """Validate small state/time arrays; do not load the RGB dataset into RAM."""
    path = Path(path).resolve()
    with h5py.File(path, "r") as data:
        if data.attrs.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported HDF5 schema: {path}")
        required = (
            ("complete", "valid", "success", "training_eligible")
            if require_eligible
            else ("complete",)
        )
        for key in required:
            if not data.attrs.get(key, False):
                raise ValueError(f"Episode is not eligible ({key}): {path}")
        config = json.loads(data.attrs["resolved_config_json"])
        result = json.loads(data.attrs["result_json"])
        task = config.get("task", {}).get("id") or result.get("task_id") or result.get("task")
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", task):
            raise ValueError(f"Missing or unsafe task ID: {path}")
        seed = int(data.attrs["seed"])
        if seed < 0:
            raise ValueError("Seed must be nonnegative")
        count = len(data["action"])
        if count < 1 or data["action"].shape != (count, 8):
            raise ValueError("Expected nonempty N x 8 absolute joint actions")
        for name in ("action", "observations/qpos"):
            if data[name].shape != (count, 8) or not np.isfinite(data[name][:]).all():
                raise ValueError(f"Invalid joint data: {name}")
        timestamps, next_times = data["timestamp"][:], data["next_timestamp"][:]
        if (
            timestamps.shape != (count,)
            or next_times.shape != (count,)
            or not np.isfinite(timestamps).all()
            or not np.isfinite(next_times).all()
            or np.any(np.diff(timestamps) <= 0)
            or np.any(next_times <= timestamps)
            or not np.allclose(next_times[:-1], timestamps[1:])
        ):
            raise ValueError("Invalid transition timestamps")
        if not np.isclose(data["final_observation/timestamp"][()], next_times[-1]):
            raise ValueError("Final observation does not match the last transition")
        for view in ("agentview", "wrist"):
            name = f"observations/images/{view}"
            image = data[name]
            if (
                image.ndim != 4
                or image.shape[0] != count
                or image.shape[-1] != 3
                or image.dtype != np.uint8
            ):
                raise ValueError(f"Invalid RGB dataset: {name}")
        datasets = {}
        data.visititems(
            lambda name, obj: (
                datasets.update({name: {"shape": list(obj.shape), "dtype": str(obj.dtype)}})
                if isinstance(obj, h5py.Dataset)
                else None
            )
        )
        environment = config.get("environment", {})
        scene_kind = environment.get("scene", {}).get("kind")
        scene = EpisodeLayout.scene_name(scene_kind)
        run = config.get("run", {})
        robot = environment.get("robot", {})
        main_image = data["observations/images/agentview"]
        metadata = {
            "schema": "rbench.hf.episode.v1",
            "hdf5_schema": SCHEMA,
            "task_id": task,
            "scene": scene,
            "scene_kind": scene_kind,
            "task_number": result.get("task_number"),
            "episode": None,  # Assigned from the remote task's existing episode indices.
            "seed": seed,
            "batch_id": result.get("batch_id"),
            "success": bool(data.attrs["success"]),
            "valid": bool(data.attrs["valid"]),
            "training_eligible": bool(data.attrs["training_eligible"]),
            "collection_mode": (
                f"{run['mode']} {config['policy']['kind']}"
                if run.get("mode") and config.get("policy", {}).get("kind")
                else result.get("collection_mode")
            ),
            "outcome": result.get("outcome"),
            "task_result": result.get("task_result"),
            # Never substitute the uploader's checkout or installed SDK versions.
            "code": result.get("code")
            or dict.fromkeys(("repository", "branch", "commit", "source_fingerprint_sha256")),
            "assets": {
                "actual_resolved_config": config.get("task"),
                "scene": environment.get("scene"),
                "preflight": result.get("assets", {}).get("preflight"),
                "recorded_usd_assets": result.get("usd_assets"),
            },
            "simulator": result.get("simulator") or dict.fromkeys(("native", "planner", "system")),
            "runtime_config": config,
            "frequencies_hz": {
                "physics": int(data.attrs["physics_hz"]),
                "joint_control": int(data.attrs["joint_control_hz"]),
                "action_interface": run.get("control_hz"),
                "camera": float(data.attrs["fps"]),
            },
            "sim_time_s": float(next_times[-1]),
            "wall_time_s": result.get("wall_time_s"),
            "transitions": count,
            "controls": len(data["control/timestamp"]) if "control/timestamp" in data else 0,
            "image": {
                "width": main_image.shape[2],
                "height": main_image.shape[1],
                "channels": "RGB uint8",
                "depth": False,
                "video_labels_in_hdf5": False,
            },
            "fields": {
                "timestamp": "observation capture simulation seconds",
                "next_timestamp": "next observation capture simulation seconds",
                "action": "7 absolute arm position setpoints rad + full finger gap m; last applied before next_timestamp",
                "observations_qpos": "7 measured arm positions rad + measured full finger gap m",
                "dense_control": "control/timestamp, control/action, control/gripper_closing_effort_n; frequency in frequencies_hz.joint_control",
                "image_alignment": "row i stores raw agentview and wrist RGB at timestamp[i]; final observation stored separately; use videos frame records for video alignment, not an assumed row index",
            },
            "gripper_mode": robot.get("gripper_mode"),
            "validation": {
                "passed": True,
                "scope": "upload packaging only; no video decoding or physics verification",
                "checks": {
                    "eligibility": bool(data.attrs["training_eligible"]),
                    "joint_arrays": True,
                    "transition_timestamps": True,
                    "rgb_shapes": True,
                },
            },
            "worker_evidence": result.get("worker_evidence"),
            "initial_settle_steps": int(data.attrs.get("initial_settle_steps", 0)),
            "initial_settle_s": float(data.attrs.get("initial_settle_s", 0)),
            "instruction": str(data.attrs["instruction"]),
            "datasets": datasets,
            "result": result,
            "missing_information_policy": "null means not recorded/verified; never inferred from upload-time environment",
        }
    files = {"trajectory.hdf5": path}
    for source, dest, frames in (
        ("review.mp4", "external.mp4", "frames.jsonl"),
        ("wrist.mp4", "wrist.mp4", "wrist_frames.jsonl"),
    ):
        video = (
            path.parent / f"videos/{dest}"
            if path.name == "trajectory.hdf5"
            else path.parent / source
        )
        if not video.is_file() or video.stat().st_size == 0:
            raise ValueError(f"Missing required review video: {video}")
        files[f"videos/{dest}"] = video
        records = path.parent / frames
        metadata.setdefault("videos", {})[source] = {
            "path": f"videos/{dest}",
            "size": None,
            "fps": None,
            "decoded_frames": None,
            "frames": [
                json.loads(line) for line in records.read_text().splitlines() if line.strip()
            ]
            if records.is_file()
            else None,
        }
    metadata["files"] = {}
    for destination, source in files.items():
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata["files"][destination] = {
            "sha256": digest,
            "bytes": source.stat().st_size,
            "local_source": source.name,
        }
    return metadata, files


def make_plan(source, remote_files):
    source = Path(source).resolve()
    paths = (
        [source]
        if source.is_file()
        else sorted([*source.rglob("episode.hdf5"), *source.rglob("trajectory.hdf5")])
    )
    if not paths:
        raise ValueError("No completed episode.hdf5 or trajectory.hdf5 files found")
    root = source.parent if source.is_file() else source
    counters, occupied, occupied_indices = {}, set(remote_files), set()
    for name in remote_files:
        match = re.match(
            r"dataset/([^/]+)/(laboratory|living_room|warehouse)/episode_(\d+)_seed_\d+/", name
        )
        if match:
            task, scene, index = match.group(1), match.group(2), int(match.group(3))
            counters[task, scene] = max(counters.get((task, scene), 0), index)
            occupied_indices.add((task, scene, index))
    entries, skipped = [], []
    for path in paths:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Episode symlink escapes source: {path}")
        try:
            metadata, files = inspect_episode(path)
        except (ValueError, KeyError, OSError) as error:
            skipped.append({"file": str(path), "reason": str(error)})
            continue
        if any(not file.resolve().is_relative_to(root) for file in files.values()):
            raise ValueError(f"Episode file symlink escapes source: {path}")
        task, seed = metadata["task_id"], metadata["seed"]
        scene = metadata["scene"]
        match = EpisodeLayout.EPISODE.fullmatch(path.parent.name)
        if path.name == "trajectory.hdf5":
            if (
                match is None
                or int(match[2]) != seed
                or path.parent.parent.name != scene
                or path.parent.parent.parent.name != task
            ):
                raise ValueError(
                    f"Dataset path disagrees with recorded task, scene or seed: {path}"
                )
            index = int(match[1])
            counters[task, scene] = max(counters.get((task, scene), 0), index)
        else:
            counters[task, scene] = counters.get((task, scene), 0) + 1
            index = counters[task, scene]
        prefix = f"dataset/{task}/{scene}/episode_{index:06d}_seed_{seed:06d}"
        if (task, scene, index) in occupied_indices or any(
            name.startswith(prefix + "/") for name in occupied
        ):
            raise ValueError(f"Remote episode already exists: {prefix}")
        metadata["episode"] = index
        occupied.add(prefix + "/trajectory.hdf5")
        occupied_indices.add((task, scene, index))
        entries.append(
            {"prefix": prefix, "metadata": metadata, "files": {k: str(v) for k, v in files.items()}}
        )
    return entries, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Dataset root, legacy collection directory, or one HDF5 episode"
    )
    parser.add_argument("--repo", default="RLinf/dataset")
    parser.add_argument(
        "--check-access",
        action="store_true",
        help="Check read/write authorization without modifying the repo",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload the validated plan; default only writes a local plan",
    )
    parser.add_argument("--plan", type=Path, default=Path("upload-plan.json"))
    args = parser.parse_args(argv)
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()  # HF_TOKEN or the server's existing HF login; never log credentials.
    if args.check_access:
        allowed = True
        for write in (False, True):
            try:
                api.auth_check(args.repo, repo_type="dataset", write=write)
                print(f"{'write' if write else 'read'}: allowed")
            except Exception as error:
                allowed = False
                print(
                    f"{'write' if write else 'read'}: denied/unavailable ({type(error).__name__})"
                )
        return 0 if allowed else 1
    if args.source is None:
        parser.error("--source is required unless --check-access is used")
    if args.plan.exists():
        parser.error("--plan already exists; use a new path to preserve the previous plan")
    if args.upload:
        api.auth_check(args.repo, repo_type="dataset", write=True)
    info = api.dataset_info(args.repo)
    remote = api.list_repo_files(args.repo, repo_type="dataset", revision=info.sha)
    entries, skipped = make_plan(args.source, remote)
    plan = {"repo": args.repo, "parent_commit": info.sha, "episodes": entries, "skipped": skipped}
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    args.plan.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    print(f"Eligible episodes: {len(entries)}; skipped: {len(skipped)}; plan: {args.plan}")
    if not entries:
        return 1
    if not args.upload:
        print("Dry run only. Re-run with --upload and a new --plan path after reviewing the plan.")
        return 0
    operations = []
    readme = args.source / "README.md" if args.source.is_dir() else None
    if readme is not None and readme.is_file() and "dataset/README.md" not in remote:
        operations.append(
            CommitOperationAdd(path_in_repo="dataset/README.md", path_or_fileobj=readme)
        )
    for entry in entries:
        operations.extend(
            CommitOperationAdd(path_in_repo=f"{entry['prefix']}/{name}", path_or_fileobj=path)
            for name, path in entry["files"].items()
        )
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{entry['prefix']}/metadata.json",
                path_or_fileobj=io.BytesIO(
                    (json.dumps(entry["metadata"], indent=2, ensure_ascii=False) + "\n").encode()
                ),
            )
        )
    # One atomic commit with a pinned parent: concurrent uploads must re-plan.
    commit = api.create_commit(
        repo_id=args.repo,
        repo_type="dataset",
        operations=operations,
        parent_commit=info.sha,
        commit_message=f"Add {len(entries)} validated RBench expert episodes",
    )
    print(commit.commit_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
