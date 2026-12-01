"""Portable paths and collision-free readable names for offline asset tools."""

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path


def readable_name(path):
    path = Path(path)
    stem = re.sub(r"(?i)(?<![0-9a-f])[0-9a-f]{12,}(?![0-9a-f])", "", path.stem).strip("._- ")
    return path.with_name((stem or "resource") + path.suffix)


def unique_path(relative, used):
    relative = readable_name(relative)
    names = {str(p).casefold() for p in used}
    candidate, index = relative, 2
    while str(candidate).casefold() in names:
        candidate = relative.with_name(f"{relative.stem}_{index:02d}{relative.suffix}")
        index += 1
    return candidate


def mdl_root():
    explicit = os.environ.get("RBENCH_MDL_ROOT")
    candidates = (
        [Path(explicit)]
        if explicit
        else [
            Path(sys.prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages/isaacsim/kit/mdl/core",
            Path(sys.prefix) / "kit/mdl/core",
        ]
    )
    for root in candidates:
        if (root / "Base/OmniPBR.mdl").is_file():
            return root.resolve()
    raise FileNotFoundError(
        "MDL dependency needs an installed Isaac Sim SDK; set RBENCH_MDL_ROOT to kit/mdl/core"
    )


class RuntimeMaterials(Mapping):
    """Resolve SDK files only when a model actually needs a runtime material."""

    files = {
        "OmniPBR.mdl": "Base/OmniPBR.mdl",
        "OmniGlass.mdl": "Base/OmniGlass.mdl",
        "gltf/pbr.mdl": "mdl/gltf/pbr.mdl",
    }

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __contains__(self, key):
        return key in self.files

    def __getitem__(self, key):
        relative = self.files[key]
        path = mdl_root() / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        return path


def configure_paths(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not (root / "rbench").is_dir() or not (root / "assets").is_dir():
        raise ValueError("--root must name an RBench checkout")
    if output.is_relative_to(root):
        raise ValueError("--output must be outside the checkout")
    output.mkdir(parents=True, exist_ok=True)
    return root, output


def validate_manifest(items, root, *, existing_targets=False):
    root = Path(root).resolve()
    keys, targets, sources = set(), set(), []
    for item in items:
        key = item["key"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Manifest key must be a plain file-safe name")
        source, target = (root / item["source"]).resolve(), (root / item["target"]).resolve()
        if not source.is_relative_to(root) or not target.is_relative_to(root):
            raise ValueError("Manifest paths must remain inside --root")
        if not source.is_dir():
            raise FileNotFoundError(source)
        if source == target or source.is_relative_to(target) or target.is_relative_to(source):
            raise ValueError("Source and candidate must be separate directories")
        if key in keys or target in targets:
            raise ValueError("Duplicate manifest key or target")
        if existing_targets and not target.is_dir():
            raise FileNotFoundError(target)
        if not existing_targets and target.exists():
            raise FileExistsError(target)
        keys.add(key)
        targets.add(target)
        sources.append(source)
    if any(
        source.is_relative_to(target) or target.is_relative_to(source)
        for source in sources
        for target in targets
    ):
        raise ValueError("Candidate overlaps another source package")
    return items


def authoring_library(value, checkout):
    """Resolve an explicit staging tree without writing to production assets."""
    library = Path(value).resolve()
    checkout = Path(checkout).resolve()
    production = (checkout / "assets").resolve()
    output_assets = (library / "assets").resolve()
    if (
        library == checkout
        or library.is_relative_to(production)
        or production.is_relative_to(library)
        or output_assets.is_relative_to(production)
    ):
        raise ValueError("--library must be outside production assets and the checkout root")
    return library
