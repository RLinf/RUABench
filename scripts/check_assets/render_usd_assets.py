"""Render one current thumbnail per USD entrypoint with Isaac RTX, without physics/video."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/usd-thumbnails"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from rbench.env.session import configure_warp_cache, texture_cache_kit_args

    configure_warp_cache()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, kit_args=texture_cache_kit_args()).app
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux

    from rbench.env.scene.assets import asset_root, bind_reference
    from scripts.build_assets.package import write_json

    root = asset_root()
    rows = []
    try:
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, "Z")
        light = UsdLux.DomeLight.Define(stage, "/ThumbnailLight")
        light.CreateIntensityAttr(1200)
        camera = UsdGeom.Camera.Define(stage, "/ThumbnailCamera")
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.001, 1000))
        camera.CreateFocalLengthAttr(35)
        camera.CreateHorizontalApertureAttr(36)
        transform = UsdGeom.Xformable(camera).AddTransformOp()
        product = rep.create.render_product("/ThumbnailCamera", (320, 320))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        for i, manifest in enumerate(sorted(root.rglob("asset.json"))):
            if args.limit is not None and i >= args.limit:
                break
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            identity = manifest.parent.relative_to(root).as_posix()
            row = {"asset": identity}
            try:
                if i:
                    stage.RemovePrim(f"/ThumbnailAsset_{i - 1}")
                    app.update()
                prim = bind_reference(
                    stage,
                    f"/ThumbnailAsset_{i}",
                    manifest.parent / meta["usd"],
                    meta.get("source_prim"),
                )
                bbox = (
                    UsdGeom.BBoxCache(0, ["default", "render"], False, True)
                    .ComputeWorldBound(prim)
                    .ComputeAlignedRange()
                )
                center = (bbox.GetMin() + bbox.GetMax()) * 0.5
                radius = max((bbox.GetMax() - bbox.GetMin()).GetLength() * 0.5, 0.01)
                if not math.isfinite(radius):
                    raise ValueError("Nonfinite asset bounds")
                eye = center + Gf.Vec3d(1.8, -2.6, 1.7) * radius
                transform.Set(Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1)).GetInverse())
                # Invisible collision-only objects intentionally remain invisible in this appearance check.
                pixels = None
                for frame_index in range(100):
                    app.update()
                    data = rgb.get_data()
                    if frame_index >= 8 and isinstance(data, np.ndarray) and data.ndim == 3:
                        pixels = data[:, :, :3]
                        break
                if pixels is None:
                    raise RuntimeError("RTX produced no image")
                name = identity.replace("/", "__") + ".png"
                Image.fromarray(pixels).save(args.output / name)
                row.update(passed=True, image=name, pixel_range=int(np.ptp(pixels)))
            except Exception as error:
                row.update(passed=False, error=str(error))
            rows.append(row)
            write_json(args.output / "report.json", rows)
            print(f"THUMBNAIL {i + 1}: {identity} {row['passed']}", flush=True)
        rgb.detach([product])
        product.destroy()
    finally:
        app.close()
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
