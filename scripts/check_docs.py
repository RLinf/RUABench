import ast
import re
import sys
import tempfile
from pathlib import Path

import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_task_pages(source, registered):
    pages = {p.stem for p in (source / "tasks").glob("*.md")}
    missing = set(registered) - pages
    assert not missing, f"Missing task documentation: {sorted(missing)}"
    for task_id in registered:
        text = (source / f"tasks/{task_id}.md").read_text(encoding="utf-8")
        assert re.findall(r"^配置标识：`([A-Z]+-[A-Z0-9-]+)`。$", text, re.MULTILINE) == [
            task_id
        ], task_id
        assert "## 验证情况与已知限制" in text, task_id


def main():
    from rbench.runner import load_task_definition, prepare_paths, resolve_episode
    from rbench.task.registry import create_task as create_task
    from rbench.task.registry import task_config_path as task_config_path
    from rbench.task.registry import tasks as tasks

    source = ROOT / "docs/source"
    registered = tasks()
    check_task_pages(source, registered)
    for task_id in registered:
        text = (source / f"tasks/{task_id}.md").read_text(encoding="utf-8")
        declaration = yaml.safe_load(task_config_path(task_id).read_text(encoding="utf-8"))
        assert all(f"`{name}`" in text for name in declaration.get("variants", {}))
    for task_id in registered:
        episode = resolve_episode(task_id)
        task = create_task(task_id, episode.task)
        task.sample_episode(episode.run.seed)
        assert task.scene_spec().entities
        assert OmegaConf.is_readonly(episode.task)

    example_count = 0
    original = task_config_path("C-TR-01")
    base = load_task_definition(original)
    with tempfile.TemporaryDirectory(prefix="rbench-docs-") as directory:
        path = Path(directory) / "task.yaml"
        pages = [
            source / f"configuration/{name}.md"
            for name in ("loading", "task", "capture", "execution")
        ]
        for page in pages:
            for block in re.findall(r"```yaml\n(.*?)\n```", page.read_text(encoding="utf-8"), re.S):
                data = yaml.safe_load(block)
                declaration = OmegaConf.create(base)
                if page.name == "capture.md" and "position_m" in data:
                    camera = Path(directory) / "camera.yaml"
                    camera.write_text(block, encoding="utf-8")
                    declaration.defaults.camera = str(camera)
                else:
                    if "defaults" in data:
                        data["defaults"] = {
                            key: str((original.parent / value).resolve())
                            for key, value in data["defaults"].items()
                        }
                    declaration = OmegaConf.merge(declaration, data)
                OmegaConf.save(declaration, path)
                episode = resolve_episode({"config": str(path)})
                assert episode.task_id == "C-TR-01"
                example_count += 1

        scene_blocks = re.findall(
            r"```yaml\n(.*?)\n```", (source / "assets/scenes.md").read_text(encoding="utf-8"), re.S
        )
        for block in scene_blocks:
            data = yaml.safe_load(block)
            if "instance" not in data:
                continue
            owner = ROOT / "assets/scenes/warehouse/configs/warehouse_backdrop.yaml"
            scene = prepare_paths(data, "scene", owner)
            declaration = OmegaConf.create(base)
            declaration.overrides.scene = scene
            OmegaConf.save(declaration, path)
            episode = resolve_episode({"config": str(path)})
            assert Path(episode.environment.scene.workcell_path).is_file()
            assert episode.environment.scene.imports[0].visual_only
            example_count += 1

        instance_source = task_config_path("W-U01")
        instance_base = load_task_definition(instance_source)
        target = next(e for e in instance_base["entities"] if e["entity_id"] == "plate")
        shared = (instance_source.parent / target["asset"]).resolve()
        before = shared.read_bytes()
        baseline = resolve_episode("W-U01")
        declaration = OmegaConf.create(instance_base)
        target = next(e for e in declaration.entities if e.entity_id == "plate")
        target.parameters = {**target.get("parameters", {}), "mass_kg": 0.08}
        OmegaConf.save(declaration, path)
        changed = resolve_episode({"config": str(path)})
        changed_entities = {entity.entity_id: entity for entity in changed.task.entities}
        baseline_entities = {entity.entity_id: entity for entity in baseline.task.entities}
        assert changed_entities["plate"].parameters.mass_kg == 0.08
        assert changed_entities["knife"] == baseline_entities["knife"]
        assert shared.read_bytes() == before

    signatures = {
        "task": [
            ("rbench/task/base.py", "BaseTask"),
            ("rbench/task/base.py", "TaskResetContext"),
        ],
        "world": [
            ("rbench/env/base.py", "BaseWorld"),
            ("rbench/runtime/environment.py", "RBenchEnvironment"),
        ],
        "scene": [("rbench/env/scene/scene_types.py", "SceneBuilder")],
        "expert": [
            ("rbench/experts/base.py", "Skill"),
            ("rbench/experts/sequence.py", "SkillSequence"),
        ],
        "motion": [("rbench/motion/executor.py", "MotionExecutor")],
        "recording": [
            ("rbench/recording/writers.py", "EpisodeRecorder"),
            ("rbench/recording/writers.py", "FrameRecorder"),
        ],
    }
    method_count = 0
    for page, classes in signatures.items():
        text = (source / f"api/{page}.md").read_text(encoding="utf-8")
        for module, name in classes:
            tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
            for method in cls.body:
                if not isinstance(method, ast.FunctionDef) or f"def {method.name}(" not in text:
                    continue
                suffix = f" -> {ast.unparse(method.returns)}" if method.returns else ""
                expected = f"def {method.name}({ast.unparse(method.args)}){suffix}: ..."
                assert expected in text, (page, expected)
                method_count += 1
    assert method_count >= 40

    python_count = 0
    for page in source.rglob("*.md"):
        for block in re.findall(r"```python\n(.*?)\n```", page.read_text(encoding="utf-8"), re.S):
            compile(block, str(page), "exec")
            python_count += 1
    assert not any(n.startswith(("isaaclab", "isaacsim", "omni.")) for n in sys.modules)
    print(
        f"PASS: {len(registered)} tasks, {example_count} YAML examples, {method_count} signatures, {python_count} Python blocks; Isaac not loaded"
    )


if __name__ == "__main__":
    main()
