"""Exact authored material changes for a renderer whose scene topology is unchanged."""

import os

import numpy as np


def _same_info(current, replacement, *, ignore=()):
    if current.__class__ is not replacement.__class__:
        return False
    fields = set(current.ListInfoKeys()) - set(ignore)
    return fields == set(replacement.ListInfoKeys()) - set(ignore) and all(
        current.GetInfo(name) == replacement.GetInfo(name) for name in fields
    )


def _same_properties(current, replacement, *, ignore=()):
    before = {prop.name: prop for prop in current.properties if prop.name not in ignore}
    after = {prop.name: prop for prop in replacement.properties if prop.name not in ignore}
    return before.keys() == after.keys() and all(
        _same_info(prop, after[name]) for name, prop in before.items()
    )


def _same_tree(current, replacement):
    children = list(current.nameChildren)
    new_children = list(replacement.nameChildren)
    return (
        _same_info(current, replacement)
        and _same_properties(current, replacement)
        and [prim.name for prim in children] == [prim.name for prim in new_children]
        and all(_same_tree(old, new) for old, new in zip(children, new_children))
    )


def apply_material_reload(destination, source, changed_paths, appearance_root):
    """Apply only verified direct material bindings and new authored shader networks."""
    from pxr import Sdf

    root = Sdf.Path(appearance_root)
    material_root = root.AppendChild("Materials")
    paths = {Sdf.Path(path) for path in changed_paths}
    if root not in paths or not paths - {root}:
        return False
    for path in (root, material_root):
        before, after = (layer.GetPrimAtPath(path) for layer in (destination, source))
        if not before or not after or not _same_info(before, after):
            return False
        if before.properties or after.properties:
            return False
        if path == root and not all(
            [child.path for child in prim.nameChildren] == [material_root]
            for prim in (before, after)
        ):
            return False
    old_materials = {prim.name: prim for prim in before.nameChildren}
    new_materials = {prim.name: prim for prim in after.nameChildren}
    existing_names = list(old_materials)
    names = list(new_materials)
    if names[: len(existing_names)] != existing_names or any(
        not _same_tree(prim, new_materials[name]) for name, prim in old_materials.items()
    ):
        return False
    copies = []
    for name in names[len(existing_names) :]:
        material = new_materials[name]
        if (
            material.typeName != "Material"
            or set(material.ListInfoKeys())
            - {
                "specifier",
                "typeName",
            }
            or not all(
                child.typeName == "Shader"
                and not child.nameChildren
                and not set(child.ListInfoKeys()) - {"specifier", "typeName"}
                for child in material.nameChildren
            )
        ):
            return False
        copies.append(material.path)
    for path in sorted(paths - {root}):
        if not path.IsPrimPath() or path.HasPrefix(root):
            return False
        before, after = (layer.GetPrimAtPath(path) for layer in (destination, source))
        if not before or not after or before.nameChildren or after.nameChildren:
            return False
        if not _same_info(before, after) or not _same_properties(
            before, after, ignore={"material:binding"}
        ):
            return False
        binding_path = path.AppendProperty("material:binding")
        previous, replacement = (
            layer.GetRelationshipAtPath(binding_path) for layer in (destination, source)
        )
        if (
            not previous
            or not replacement
            or not _same_info(previous, replacement, ignore={"targetPaths"})
        ):
            return False
        for relationship in (previous, replacement):
            target_paths = relationship.targetPathList
            targets = target_paths.explicitItems
            if not target_paths.isExplicit or len(targets) != 1:
                return False
            if targets[0].GetParentPath() != material_root or targets[0].name not in new_materials:
                return False
        if not _same_info(previous, replacement):
            copies.append(binding_path)
    with Sdf.ChangeBlock():
        return all(Sdf.CopySpec(source, path, destination, path) for path in copies)


def gpu_reload_lock_tag(config=None, render_gpu=None, device_roles=None):
    env_cfg = getattr(config, "environment", None)
    rendering_cfg = getattr(env_cfg, "rendering", None)
    gpu_id = getattr(rendering_cfg, "gpu_id", None)
    if gpu_id is None:
        gpu_id = render_gpu
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        devices = [item.strip() for item in visible.split(",") if item.strip()]
        if (
            not isinstance(gpu_id, (bool, np.bool_))
            and isinstance(gpu_id, (int, np.integer))
            and 0 <= gpu_id < len(devices)
        ):
            phys = devices[gpu_id]
            return f"gpu{phys}" if phys.isdigit() else phys.replace("/", "_")
        return visible.replace(",", "_").replace("/", "_")
    if not isinstance(gpu_id, (bool, np.bool_)) and isinstance(gpu_id, (int, np.integer)):
        return f"gpu{gpu_id}"
    renderer_role = (device_roles or {}).get("renderer")
    if isinstance(renderer_role, dict) and renderer_role.get("rtx_gpu_index") is not None:
        return f"gpu{renderer_role['rtx_gpu_index']}"
    return "default"
