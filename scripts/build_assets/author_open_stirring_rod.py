"""Adapt the CC-BY glass rod mesh from Basic Chemistry Lab Equipments."""

import json

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.tool_asset import TOOLS, package, part


def main():
    folder = TOOLS / "stirring_rod/variants/open_glass/v1"
    source = json.loads((folder / "source/glassrod-mesh.json").read_text())
    provenance = json.loads((folder / "source/glassrod-provenance.json").read_text())
    length, radius, mass = 0.230, 0.004, 0.026
    center_z, tip_z = -0.070, -0.185
    params = dict(
        parts=[
            part(
                "shaft",
                [radius, radius, length / 2],
                [0, 0, center_z],
                shape="cylinder",
                visible=False,
            )
        ],
        half_size=[radius, radius, abs(tip_z)],
        mass_kg=mass,
        center_of_mass_m=[0, 0, center_z],
        inertia_diagonal_kg_m2=[mass * (3 * radius**2 + length**2) / 12] * 2
        + [mass * radius**2 / 2],
        grasp_local_offset_m=[0, 0, 0.065],
        grasp_offset_m=0,
        place_offset_m=0.250,
    )
    metadata = dict(
        physics=dict(mass_kg=mass, collision="8 mm diameter, 230 mm long cylinder"),
        visual=dict(
            attributes=dict(design="straight_glass_rod", texture="frosted_glass", color="pale_gray")
        ),
        geometry=dict(
            frame="meters; +Z up; root 185 mm above lower tip",
            length_m=length,
            diameter_m=2 * radius,
            tip_local_m=[0, 0, tip_z],
        ),
        active=dict(
            grasp=dict(
                position_m=[0, 0, 0.065],
                frame="asset",
                consumer="Mirrored in parameters.grasp_local_offset_m; SceneObject grasp_position feeds expert grasp. This refers to the midpoint of finger-link origins, not finger-pad center.",
            )
        ),
        passive=dict(
            tip=dict(
                position_m=[0, 0, tip_z],
                frame="asset",
                consumer="Mirrored in task rod_tip_local_m; LaboratoryTask measured immersion/parking and expert stirring reference point consume that runtime configuration.",
            )
        ),
        source={
            **provenance,
            "local_mesh": "source/glassrod-mesh.json",
            "modifications": [
                "Retained source surfaces and 124 triangles; welded duplicated vertices, aligned to Z and scaled to 230 mm length",
                "Increased transverse diameter from 2.49 mm to 8 mm for robotic handling",
                "Moved root above lower tip by 185 mm; use opaque frosted-glass approximation to avoid RTX translucent depth artifacts",
                "Added cylindrical collision, physical mass/inertia and expert annotations",
            ],
        },
    )
    folder = package(
        "stirring_rod",
        "open_glass",
        params,
        "movable",
        metadata,
        "CC-BY-4.0",
        author_script="scripts/build_assets/author_open_stirring_rod.py",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    points = np.array(source["points"])
    points[:, :2] *= 2 * radius / max(source["dimensions_m"][:2])
    points[:, 2] += center_z
    # The glTF duplicates seam/cap vertices. Welding preserves the visible surface
    # but makes its 124 triangles a closed 64-vertex boundary for inspection.
    points, inverse = np.unique(np.round(points, 9), axis=0, return_inverse=True)
    indices = inverse[np.array(source["face_vertex_indices"])].tolist()
    mesh = UsdGeom.Mesh.Define(stage, "/Model/glass")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(source["face_vertex_counts"])
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    material = UsdShade.Material.Define(stage, "/Model/GlassMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/GlassMaterial/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.72, 0.86, 0.91))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.12)
    # Alpha-translucent RTX draws the shaft in front of opaque guide boards.
    # Keep depth-correct opaque frosted appearance; this is not optical transmission.
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    refresh_dependencies(folder / "asset.json")
    (folder / "ATTRIBUTION.md").write_text(
        "# Source attribution\n\nGlass rod from **Basic Chemistry Lab Equipments**, "
        "by **miqdadnaduthodi**, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        + provenance["source_url"]
        + "\n\nRetrieved via the official Objaverse mirror. "
        "Source surfaces retained with duplicate seam vertices welded; dimensions, opaque frosted material, origin, collision and annotations adapted. "
        "See metadata.json for exact modifications. This rod is not an ArtVIP asset.\n"
    )
    print(folder)


if __name__ == "__main__":
    main()
