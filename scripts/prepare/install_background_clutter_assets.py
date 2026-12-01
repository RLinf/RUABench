"""Verify delivered assets, then optionally merge their warehouse registrations.

This tool never downloads files or constructs a missing base asset library.
Without --apply it performs read-only checks, including registry conflicts.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

MANIFEST = "rbench/task/config/shared/background_clutter_delivery.json"
REGISTRY = "assets/catalog/warehouse/registry.json"


def verify_and_install(root, manifest=None, *, apply=False, supplement=None):
    context = zipfile.ZipFile(supplement) if supplement is not None else nullcontext(None)
    with context as archive:
        return _verify_and_install(root, manifest, apply=apply, archive=archive)


def _safe_destination(root, name):
    path = root / name
    if any(p.is_symlink() for p in (path, *path.parents) if p != root.parent):
        raise ValueError(f"supplement destination contains a symlink: {name}")
    return path


def _verify_and_install(root, manifest=None, *, apply=False, archive=None):
    root = Path(root).resolve()
    manifest = Path(manifest) if manifest is not None else root / MANIFEST
    if not manifest.is_absolute():
        manifest = root / manifest
    delivery = json.loads(manifest.read_text())
    files = delivery.get("files")
    additions = delivery.get("registry_additions")
    if not isinstance(files, list) or not files or not isinstance(additions, dict):
        raise ValueError("manifest requires nonempty files and registry_additions mapping")
    seen, errors, records = set(), [], {}
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("invalid manifest file record")
        name, expected, size = item.get("path"), item.get("sha256"), item.get("bytes")
        if (
            not isinstance(name, str)
            or not name.startswith("assets/")
            or "\\" in name
            or any(p in {"", ".", ".."} for p in name.split("/"))
            or PurePosixPath(name).is_absolute()
            or name == REGISTRY
            or name in seen
            or not isinstance(expected, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None
            or type(size) is not int
            or size < 0
        ):
            raise ValueError(f"invalid or duplicate manifest file record: {name!r}")
        seen.add(name)
        records[name] = item
    supplied = {}
    if archive is not None:
        allowed = delivery.get("supplement_paths")
        if (
            not isinstance(allowed, list)
            or any(not isinstance(name, str) or name not in records for name in allowed)
            or len(set(allowed)) != len(allowed)
        ):
            raise ValueError("manifest requires valid supplement_paths")
        for info in archive.infolist():
            name = info.filename
            if name not in allowed or name in supplied:
                raise ValueError(f"unknown or duplicate supplement entry: {name}")
            mode = stat.S_IFMT(info.external_attr >> 16)
            if info.is_dir() or mode not in (0, stat.S_IFREG):
                raise ValueError(f"supplement entry must be a regular file: {name}")
            _safe_destination(root, name)
            item = records[name]
            if info.file_size != item["bytes"]:
                raise ValueError(f"supplement size mismatch: {name}")
            with archive.open(info) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != item["sha256"].lower():
                raise ValueError(f"supplement SHA256 mismatch: {name}")
            supplied[name] = info
    to_extract = []
    for name, item in records.items():
        path = root / name
        if not path.exists() and not path.is_symlink() and name in supplied:
            to_extract.append(name)
            continue
        try:
            actual_size = path.stat().st_size
            with path.open("rb") as stream:
                actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_size != item["bytes"] or actual_sha != item["sha256"].lower():
                errors.append(f"size or SHA256 mismatch: {name}")
        except OSError as exc:
            errors.append(f"unavailable file: {name}: {exc}")
    if errors:
        raise ValueError("asset verification failed:\n" + "\n".join(errors))

    registry = root / REGISTRY
    original = registry.read_bytes()  # The existing base registry is mandatory.
    document = json.loads(original)
    if not isinstance(document, dict) or not isinstance(document.get("assets"), dict):
        raise ValueError("existing registry requires an assets mapping")
    existing = document["assets"]
    for key, binding in additions.items():
        if not isinstance(key, str) or not key or not isinstance(binding, dict):
            raise ValueError("invalid registry addition")
        if key in existing and existing[key] != binding:
            raise ValueError(f"registry binding conflict: {key}")
    missing = {key: binding for key, binding in additions.items() if key not in existing}
    report = {"verified_files": len(files), "missing_bindings": len(missing), "applied": False}
    if archive is not None:
        report.update(
            supplement_files=len(supplied), missing_files=len(to_extract), extracted_files=0
        )
    if not apply:
        return report
    if registry.is_symlink() and missing:
        raise ValueError("refusing to replace a symlinked registry; use its owning asset root")

    # No destination is created until every payload and registry binding passed preflight.
    for name in to_extract:
        path = _safe_destination(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as destination, archive.open(supplied[name]) as source:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
    if archive is not None:
        report["extracted_files"] = len(to_extract)
        report["applied"] = bool(to_extract)
        # Recheck all on-disk files and bindings before changing the registry.
        _verify_and_install(root, manifest, apply=False)
    if not missing:
        return report
    document["assets"].update(missing)
    content = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode()
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=registry.name + ".pending-", dir=registry.parent, delete=False
        ) as stream:
            pending = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        pending.chmod(stat.S_IMODE(registry.stat().st_mode))
        if registry.read_bytes() != original:
            raise ValueError("registry changed during verification; retry against the new registry")
        # Exclusive creation generates a fresh backup; existing backups are never overwritten.
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=registry.name + ".backup-", dir=registry.parent, delete=False
        ) as backup:
            backup.write(original)
            backup.flush()
            os.fsync(backup.fileno())
            backup_path = Path(backup.name)
        os.replace(pending, registry)
        pending = None
        report.update(applied=True, backup=str(backup_path))
        return report
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--supplement", type=Path, help="Optional manifest-allowlisted asset ZIP")
    args = parser.parse_args()
    try:
        report = verify_and_install(
            args.root, args.manifest, apply=args.apply, supplement=args.supplement
        )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Asset installation refused: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
