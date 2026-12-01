"""Version the leak display with stable surface optics and no hidden bottom."""

import argparse
import json
import shutil
from math import cos, pi, sin

import yaml
from pxr import Gf, Usd, UsdGeom

from scripts.build_assets.liquid_surface_display import remove_bottom
from scripts.build_assets.mixing_assets import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat-surface", action="store_true")
    args = parser.parse_args()
    source = ROOT / "assets/shared/effects/liquid_flow/leak" / ("v3" if args.flat_surface else "v2")
    target = source.parent / ("v4" if args.flat_surface else "v3")
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    if args.flat_surface:
        # A thin water surface needs no vertical rim. Explicit coplanar triangles
        # and normals avoid inferred smoothing across a highly flattened cylinder.
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/patch/geometry"))
        count = 64
        points = [Gf.Vec3f(0, 0, 0.0008)] + [
            Gf.Vec3f(0.01 * cos(2 * pi * i / count), 0.01 * sin(2 * pi * i / count), 0.0008)
            for i in range(count)
        ]
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([3] * count)
        mesh.CreateFaceVertexIndicesAttr(
            [index for i in range(count) for index in (0, i + 1, (i + 1) % count + 1)]
        )
        mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * (3 * count))
        mesh.SetNormalsInterpolation("faceVarying")
        mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
        uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        uv.Set([Gf.Vec2f(p[0] / 0.02 + 0.5, p[1] / 0.02 + 0.5) for p in points])
        uv.SetInterpolation("vertex")
        uv.BlockIndices()
    else:
        remove_bottom(stage, "patch")
    stage.GetRootLayer().Save()
    params = yaml.safe_load((target / "parameters.yaml").read_text())
    params["parameters"]["liquid_patch"]["surface_opacity"] = 0.35
    (target / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["surface_display"] = {
        "opacity": "constant while visible; depth and area still follow water volume",
        "geometry": (
            "coplanar triangulated top with explicit upward normals; no rim or bottom"
            if args.flat_surface
            else "single-sided surface without hidden bottom"
        ),
        "physics": "noncolliding display only; no process-state or collision changes",
    }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
