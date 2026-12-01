"""Semantic and authored-layer comparisons for offline asset packaging."""

import hashlib
import math
import zipfile
from pathlib import Path

from pxr import Ar, Sdf, UsdGeom, UsdUtils


def content(path):
    if Ar.IsPackageRelativePath(str(path)):
        outer, inner = Ar.SplitPackageRelativePathOuter(str(path))
        with zipfile.ZipFile(outer) as z:
            return z.read(inner)
    return Path(path).read_bytes()


def sha(path):
    return hashlib.sha256(content(path)).hexdigest()


def value(v, *, runtime_paths=None, sha_aliases=None):
    def convert(x):
        return value(x, runtime_paths=runtime_paths, sha_aliases=sha_aliases)

    if isinstance(v, Sdf.AssetPath):
        if not v.path:
            return {"asset": ""}
        if not v.resolvedPath and runtime_paths is not None and v.path in runtime_paths:
            return {"runtime_mdl": v.path, "sha256": sha(runtime_paths[v.path])}
        if not v.resolvedPath:
            raise ValueError("unresolved asset attribute " + v.path)
        return {
            "asset_content_sha256": (sha_aliases or {}).get(str(v.resolvedPath))
            or sha(v.resolvedPath)
        }
    if isinstance(v, Sdf.Path):
        return str(v)
    if isinstance(v, dict):
        return {str(k): convert(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [convert(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, Sdf.ValueTypeName):
        return str(v)
    try:
        return [convert(x) for x in v]
    except TypeError:
        return str(v)


def snapshot(stage, *, runtime_paths=None, sha_aliases=None):
    def convert(x):
        return value(x, runtime_paths=runtime_paths, sha_aliases=sha_aliases)

    prims = {}
    for p in stage.TraverseAll():
        prims[str(p.GetPath())] = {
            "type": p.GetTypeName(),
            "apis": list(p.GetAppliedSchemas()),
            "active": p.IsActive(),
            "loaded": p.IsLoaded(),
            "defined": p.IsDefined(),
            "abstract": p.IsAbstract(),
            "instance": p.IsInstance(),
            "instanceable": p.IsInstanceable(),
            "instance_proxy": p.IsInstanceProxy(),
            "specifier": str(p.GetSpecifier()),
            "kind": p.GetKind() if hasattr(p, "GetKind") else p.GetMetadata("kind"),
            "variants": {
                n: {
                    "names": p.GetVariantSet(n).GetVariantNames(),
                    "selection": p.GetVariantSet(n).GetVariantSelection(),
                }
                for n in p.GetVariantSets().GetNames()
            },
            "attrs": {
                a.GetName(): {
                    "type": str(a.GetTypeName()),
                    "custom": a.IsCustom(),
                    "variability": str(a.GetVariability()),
                    "value": convert(a.Get()),
                    "samples": {str(t): convert(a.Get(t)) for t in a.GetTimeSamples()},
                    "connections": [str(x) for x in a.GetConnections()],
                    "metadata": {
                        k: convert(x)
                        for k, x in a.GetAllAuthoredMetadata().items()
                        if k not in {"default", "timeSamples", "connectionPaths"}
                    },
                }
                for a in p.GetAttributes()
            },
            "rels": {
                r.GetName(): {
                    "targets": [str(x) for x in r.GetTargets()],
                    "custom": r.IsCustom(),
                    "metadata": {
                        k: convert(x)
                        for k, x in r.GetAllAuthoredMetadata().items()
                        if k != "targetPaths"
                    },
                }
                for r in p.GetRelationships()
            },
        }
    return {
        "stage": {
            "defaultPrim": str(stage.GetDefaultPrim().GetPath()),
            "metersPerUnit": UsdGeom.GetStageMetersPerUnit(stage),
            "upAxis": UsdGeom.GetStageUpAxis(stage),
            "startTimeCode": stage.GetStartTimeCode(),
            "endTimeCode": stage.GetEndTimeCode(),
            "timeCodesPerSecond": stage.GetTimeCodesPerSecond(),
            "framesPerSecond": stage.GetFramesPerSecond(),
            "interpolation": str(stage.GetInterpolationType()),
            "loadRules": str(stage.GetLoadRules()),
            "populationMask": str(stage.GetPopulationMask()),
        },
        "prims": prims,
    }


def diff(a, b, path=""):
    if type(a) is not type(b):
        return [{"path": path, "before": str(a)[:200], "after": str(b)[:200]}]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(
                    {
                        "path": path + "/" + k,
                        "before": str(a.get(k))[:200],
                        "after": str(b.get(k))[:200],
                    }
                )
            else:
                out.extend(diff(a[k], b[k], path + "/" + k))
        return out
    if isinstance(a, list):
        if a == b:
            return []
        if len(a) != len(b):
            return [{"path": path, "before_length": len(a), "after_length": len(b)}]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff(x, y, path + "/" + str(i)))
            if len(out) > 100:
                return out
        return out
    return [] if a == b else [{"path": path, "before": str(a)[:200], "after": str(b)[:200]}]


def canonical_layer(layer, mapping):
    clone = Sdf.Layer.CreateAnonymous(".usda")
    clone.TransferContent(layer)

    def normalize(path):
        if not path:
            return path
        resolved = Sdf.ComputeAssetPathRelativeToLayer(layer, path)
        # For package paths preserve the package address produced by the resolver.
        resolved = str(Ar.GetResolver().Resolve(resolved)) or resolved
        key = str(Path(resolved).resolve()) if not Ar.IsPackageRelativePath(resolved) else resolved
        if key not in mapping:
            if Path(key).is_file() and Path(key).suffix.lower() not in {
                ".usd",
                ".usda",
                ".usdc",
                ".usdz",
            }:
                return "blob_" + sha(key)
            raise AssertionError(("unmapped USD path", layer.realPath, path, key))
        return mapping[key]

    UsdUtils.ModifyAssetPaths(clone, normalize, keepEmptyPathsInArrays=True)
    return clone.ExportToString()
