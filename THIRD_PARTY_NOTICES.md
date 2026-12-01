# Third-party notices

The scientific reactor equations are retained from historical RBench commit 686b72550c8922656440f9aa0796cbc388635f4a's NumPy-only PC-Gym selection: CSTR, photo-production, consecutive batch reactions and crystallization. Upstream PC-Gym commit d26cbc0690024efef488dc6a304d37654934e525, source src/pcgym/model_classes.py, is licensed under MIT; see [PC_GYM_LICENSE.txt](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/shared/provenance/licenses/PC_GYM_LICENSE.txt). RBench's timed integration, laboratory parameters, device/measurement delays, physical button recipes and quality thresholds retain copyright 2026 The RPent Authors and Apache-2.0. These development settings are not calibrated laboratory recipes. Source paths and hashes are retained in the external batch08 source archive and locally archived batch provenance.

RBench retains its Apache-2.0 source license and contributor history. The original MuJoCo implementation remains in the repository history; this branch no longer installs MuJoCo or robosuite as runtime dependencies.

The reduced heating, bonding, cooling, thermal handling and incubation models and their visual mappings are adapted from this repository's historical commit `686b72550c8922656440f9aa0796cbc388635f4a`, copyright 2026 The RPent Authors, Apache-2.0. Source hashes and declared physical adaptations are retained in locally archived batch provenance.

- **robosuite 1.5.2**: the historical source scene export contains textures and a compiled pedestal mesh, now moved to the external source archive. Their upstream license is retained in [ROBOSUITE_LICENSE.txt](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/shared/provenance/licenses/ROBOSUITE_LICENSE.txt). The [source layout notes](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/shared/provenance/README.md) describe the files and transformation.
- **NVIDIA Isaac Sim / Isaac Lab**: external runtime and robot USD assets. Runtime packages are external; the Panda asset and its dependencies are now included under `assets/models/robots/panda/v1/` with upstream provenance.
- **RoboDojo**: rendering settings are referenced at commit `726e9aabfaa642203722eb126f5eaf0f37f3e1ad`. The conveyor visual is downloaded from the [RoboDojo dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) at the revision in [robodojo_conveyor.json](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/shared/provenance/robodojo_conveyor.json). The dataset page labels itself Apache-2.0; RoboDojo's repository README separately states non-commercial research terms. The asset stays in an external cache and is not vendored or redistributed by this branch.
- **Poly Haven HDR**: `brown_photostudio_02_4k.hdr` by Sergej Majboroda / Poly Haven is used by the RoboDojo reference scene and provided by the locked Hugging Face asset release under CC0-1.0. Source: https://polyhaven.com/a/brown_photostudio_02 . Download: https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/brown_photostudio_02_4k.hdr .

Raw episode videos, simulator caches, downloaded assets, and logs are excluded from Git. Historical HTML summaries and batch provenance are archived outside the repository; asset inclusion and licensing are described in the sections below. Asset provenance and any conversion or replacement used in a comparison must be recorded with that run.

The seeded window rules, pixel glyphs and functional rule-task geometry are adapted from historical commit `686b72550c8922656440f9aa0796cbc388635f4a`, copyright 2026 The RPent Authors, Apache-2.0. Source hashes, seed fixtures and physical adaptations are recorded in locally archived batch provenance.

Rolling cylinders, gravity routing and catching recipes, seeded branch choices and pixel labels are adapted from historical commit `686b72550c8922656440f9aa0796cbc388635f4a`, copyright 2026 The RPent Authors, Apache-2.0. Source hashes, explicit inertia and control adaptations are recorded in locally archived batch provenance.

The reduced filling, dosing, leakage and paper absorption models, rectangular cup geometry and functional liquid-task assets are adapted from historical commit `686b72550c8922656440f9aa0796cbc388635f4a`, copyright 2026 The RPent Authors, Apache-2.0. Source hashes, formula fixtures and control/rendering adaptations are recorded in locally archived batch provenance. They are reduced process models, not calibrated fluid simulations.

The bowl, wrench, screwdriver and keyed L part/recess compound descriptions in per-object assets/models/*/*/model.json (component_templates.assembly) and assembly layout/evaluator adaptations derive from commit 686b72550c8922656440f9aa0796cbc388635f4a, copyright 2026 The RPent Authors, Apache-2.0. Original source hashes remain in the external source archive; the runtime catalogue retains source paths and commit provenance. Primitive shape dimensions and numeric colors are retained; renderer materials and contact solvers are not claimed equivalent.


Seal-frame, closing-lid, latch, hook, stamp and open-mug collision recipes retain the same historical RBench source and Apache-2.0 author notice. `scripts/prepare_ycb_mug.py` retains the original author notice. The external YCB Object and Model Set 025_mug mesh and texture are licensed CC BY 4.0 according to [YCB's dataset index](https://ycb-benchmarks.s3.amazonaws.com/index.html); citation: Calli et al., YCB Object and Model Set, 2015. The source task's mesh scaling and translation are preserved, followed by pure visual USD conversion; source normals, UV and texture are retained. MuJoCo Phong shininess/specular to USDPreviewSurface is an approximate material mapping. Source/converted hashes, license URLs and adaptation details stay in external PROVENANCE.json/VISUAL.json and each run's visual asset manifest. No YCB mesh or texture is vendored.

Dynamic-order board/cover, rod/channel and catch-assembly adaptations retain historical RBench commit 686b72550c8922656440f9aa0796cbc388635f4a, copyright 2026 The RPent Authors, Apache-2.0. Shared source/catch_* recipes reuse the accepted W-U05 functional cup/ball/release geometry and explicit physical parameters; source hashes and control adaptations are recorded in the asset catalog and batch11 provenance. Primitive material mapping is not claimed lossless across renderers.

Multi-axis track motion, tray/turntable/support recipes and handle-pick grading retain historical RBench commit 686b72550c8922656440f9aa0796cbc388635f4a, copyright 2026 The RPent Authors, Apache-2.0. Source hashes and explicit two 1mg virtual-link/Panda-control adaptations are recorded in batch12 provenance. YCB025_mug remains externally cached under its existing CC BY4.0 notice.


## MuJoCo Menagerie Panda visual assets

The current warehouse package includes Franka Panda visual meshes from Google DeepMind MuJoCo Menagerie, commit `4d038b3feae26ec82b46a4d586379114012a8ac7`, under Apache-2.0. Source: https://github.com/google-deepmind/mujoco_menagerie/tree/4d038b3feae26ec82b46a4d586379114012a8ac7/franka_emika_panda . The original LICENSE and kinematic XML are preserved in the robot bundle. RBench bakes a review pose from the source transforms; native Isaac runtime uses the locally included Isaac Panda articulation.

## Warehouse PBR and environment lighting

The current warehouse package preserves the source warehouse textures and includes ambientCG Metal012 roughness, metalness and OpenGL normal maps by Lennart Demes (CC0-1.0), verified against the main-branch source manifest. The original metal base color remains unchanged. Brown Photostudio 02 1K and 4K HDR by Sergej Majboroda / Poly Haven are included under CC0. Runtime rendering now selects the 4K file; existing scene manifests retain their original 1K references, and imported scene lights are disabled at runtime. Sources: https://ambientcg.com/view?id=Metal012 and https://polyhaven.com/a/brown_photostudio_02 . Source URLs, licensing and provenance are stored in assets/shared/provenance/warehouse_pbr.json and the current asset manifests.


## RoboDojo models used by tasks 59, 61, 67 and 76

Selected original USDZ packages and metadata are retained in the corresponding model family designs/robodojo directories. Source: https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/Assets/Object/RoboDojo. The dataset card declares Apache-2.0; its downloaded copy is assets/shared/sources/robodojo/DATASET_CARD.md. Embedded notices (including NVIDIA vMaterials MDL notices) remain inside the unmodified USDZ files. Coordinate, size, rigid-body ownership and task contact adaptations are authored in separate asset.usd wrappers. The tower target preserves the RED instruction by tinting the source wood texture; the three button caps preserve red/green/blue task cues. No other source texture recoloring or randomization is applied.

## ArtVIP basket used by BASKET-RECOVER-01

- Source: https://huggingface.co/datasets/X-Humanoid/ArtVIP/tree/main/Articulated_objects/household_items/basket/basket_23
- Upstream dataset card declares Apache-2.0; the downloaded card is retained in `assets/shared/sources/artvip/DATASET_CARD.md`. Original contributor notices remain applicable.
- Independent variant: `assets/models/containers/recovery_basket/variants/artvip_white_open/v2/`. The original visual and texture are retained at uniform half scale; handles and world anchors are deactivated. A single dynamic root and CPU-compatible convex decomposition are authored in the wrapper. Original shared repository assets are not rewritten.


## Task 61 additional open-source candidates

- ArtVIP `Shopping basket_03`: https://huggingface.co/datasets/X-Humanoid/ArtVIP/tree/main/Articulated_objects/household_items/basket/Shopping%20basket_03 . Original body/texture retained at uniform 0.6 scale in the independent `recovery_green` variant; handles and world anchor disabled.
- RoboDojo `Clutter/ball/00001` and `Rigid/sphere/00000`: original visuals/materials retained in `recovery_baseball` and `recovery_sphere`; independent analytic collision spheres use the task dimensions.
- RoboDojo `Rigid/bottle/00041` (juice) and `00025` (tea): source archives, original UV/materials and provenance retained under `soda_bottle/designs/robodojo`; independent wrappers fit the basket.
- RoboDojo dataset: https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo . Source revision and adaptation details are recorded in the asset manifests. The original dataset cards remain in `assets/shared/sources/`; no additional rights are asserted here.

## Task 77 and 79 category-preserving asset replacements

The slotted steel spatula is "Spatula" by Matthew (Sketchfab 19e30338a2524d7ea38ea6f1226bd6f2); the single electric hotplate is "Diner Hotplate" by Mick Chambers (205b0376773047c49811701339f37197); the yellow safety helmet is "Safety Helmet" by Hovo Muradyan (f9c17905f17a45d885442ebace25a66f). These sources use CC BY 4.0 and were obtained through the AllenAI Objaverse mirror. The white porcelain dinner plate is Google Scanned Objects' "Threshold Dinner Plate Square Rim White Porcelain", copyright Google LLC, CC BY 4.0, obtained from a dataset mirror. Author, source URL, original files, coordinate normalization, and adaptations are retained in each family designs directory.

Adaptations include USD conversion, unit normalization, instance-independent collision geometry, a tapered working edge on the spatula, and restoration of the helmet material's source metallic coefficient. Original source models remain unchanged. The existing separately moving griddle button and nodding figure retain their prior provenance and license records.


Additional Task 77 model candidates are "Simple Spatula" by Blender3D (bc5b0e14e5454d1db4bfc5f8027bde6f), "Wooden Spatula" by BlackCube (beb8fb21d45745298c557bd2600c2c4f), "Electric Stove" by Red Fox / nokillnando (a677f2ffcae74d3db6fe68ebef89a11b), and "Induction Stove" by Yash.Chandra (1bfda949b22e43a59096aa83f0d3d121). All four source pages declare CC BY 4.0; original files, source metadata, and attribution are retained under each family designs directory. Materials and UVs are preserved. The source spatula leading edges are adapted together with their collision meshes; imported geometry is not a guarantee of native grasp or task success.

The fitted helmet variant bakes a uniform 0.9 scale and a -90 degree Z rotation into the source meshes and colliders. The nodding figure keeps its source visual mesh and uses its cranial convex hull for contact. The thermal pancake variant derives a browning mask from the existing face textures; the task changes material color from its simplified per-face thermal state.


The alternative industrial orange helmet is "Hard hat" by Naira (Sketchfab a1328e74b0f44b4284af05eb2aa5cfb6), CC BY 4.0, obtained through the AllenAI Objaverse mirror. Its source shell, separate inner support band, textures and attribution are retained. The normalized variant uses a 110 mm shell width and +X forward convention; native fit and manipulation evidence are recorded separately.


The industrial helmet adaptation additionally includes two visible rigid crown-suspension straps. Their dimensions, crown profile and collision construction are recorded in designs/industrial_orange/suspension_web.json. These straps are an RBench functional adaptation, not part of Naira's source model. The source shell and original inner band are retained without local remeshing; the added straps use a separate dark textile material.

### Poly Haven wooden open utensil rack

Source: https://polyhaven.com/a/katana_stand_01
Author: Rico Cilliers. License: CC0-1.0 (https://polyhaven.com/license).
The original wooden display rack is adapted as a narrow utensil-neck support. Visual and collision geometry share the recorded scale/translation; original UVs and diffuse, roughness and normal textures are retained. Raw source files are preserved in the family designs archive.


## Task 42 laboratory assets

| Asset | Original source and license | Adaptation and retained source records |
| --- | --- | --- |
| Straight laboratory cup | **X-Humanoid ArtVIP**, revision `d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e`; Apache-2.0 as declared by its [dataset card](https://huggingface.co/datasets/X-Humanoid/ArtVIP) | Extracted `Articulated_objects/lab_items/small_instrument/localized_titration/model_localized_titration.usd`, prim `/root/E_body_3/E_part2_12/P_29f291cc24960cd9`. Preserved the wall mesh and applied 1.25× uniform scaling; added the missing base, collision sectors, project glass and liquid visualization. [Source and modifications](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/models/tools/beaker/variants/artvip_straight/v1/source/README.md); original extracted USD and dataset card remain beside it. Original external MDL materials are not runtime dependencies. |
| Glass stirring rod | **Basic Chemistry Lab Equipments** by **miqdadnaduthodi**, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original work](https://sketchfab.com/3d-models/basic-chemistry-lab-equipments-5236a6461b554ab1ba18399a1b101774); [official Objaverse distribution](https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-124/5236a6461b554ab1ba18399a1b101774.glb) | Node `Cylinder.008_Material.003_0`. Retained 124 source triangles, welded duplicate vertices, aligned to Z, scaled to 230 mm length and widened from the resulting 2.49 mm diameter to 8 mm. Adapted origin, material, mass, collision and expert points. The material is an opaque frosted approximation, not measured optical glass. [Attribution](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/models/tools/stirring_rod/variants/open_glass/v1/ATTRIBUTION.md); original GLB and author/license API record remain in its `source/` directory. This rod is not an ArtVIP asset. |
| Wooden five-hole rack | Independently authored RBench geometry and procedural wood texture, under the repository Apache-2.0 license | The [conventional wooden-rack reference](https://keen101.wordpress.com/tag/diy-chemistry/) informed appearance only. No model, texture or image from that site is redistributed and no license for those files is claimed. |

The cup and rod licenses apply to their respective source-derived assets; the repository's Apache-2.0 license does not replace the rod's CC BY attribution obligations. Current modifications, annotations and acceptance scope are recorded in each asset's `metadata.json` and the [task 42 guide](docs/source/tasks/l_mix_01.md).


## ChemLab-derived foam-task apparatus

`foam_manual_reactor` and `foam_manual_display` contain adapted geometry from
**ChemLab-Assets**, by Zirui Song, Jiadong Zhang, Jiahao Zhang, Xiaosong Ma,
Xiaojun Chang and Xiuying Chen (2026), dataset release 1.4.0, revision
`a6c006f921c9bee62f5585dd7f769163a7f51573`.
Source: https://huggingface.co/datasets/MBZUAI/ChemLab-Assets/tree/a6c006f921c9bee62f5585dd7f769163a7f51573/assets/basic40_batch02/t4_measure/metrohm_914 .
The dataset assets are licensed under **Creative Commons Attribution–NonCommercial
4.0 International**, https://creativecommons.org/licenses/by-nc/4.0/
(legal code: https://creativecommons.org/licenses/by-nc/4.0/legalcode).

RBench converts, scales and reorients the imported geometry, reuses the immersed
probe, adapts the instrument enclosure, replaces its display with a DO readout,
removes unused control keys and adds task-specific supports, collisions and
materials. Per-bundle metadata retains the source revision, digest and specific
adaptations. The repository's source-code license does not supersede this asset
license. The syringe and stand are locally authored geometry; linked manufacturer
illustrations are apparatus references rather than redistributed models.


## LabUtopia-derived carbonation beakers

The five `carbonation_beaker` profiles reuse beaker geometry from
[LabUtopia](https://github.com/Rui-li023/LabUtopia), revision
`8df72784265c375a327ffa3f0a0cf8c676f229a7`, source
`assets/chemistry_lab/lab_003/lab_003.usd`, prim
`/World/target_beaker/mesh`. The asset remains under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
RBench reuses its existing extracted profiles, calibrates their dimensions,
400 mL cavity volumes and graduations, recesses the external bottom and authors
materials, collision and process visuals. The repository source-code license
does not replace this asset license. Pinned source hashes and adaptations are in
[the beaker source record](https://huggingface.co/datasets/EDuoLong/Rondo/blob/d5e91b08092543172614b445a2017f3abfd922ee/assets/models/containers/carbonation_beaker/designs/source.json).
Manufacturer references inform vessel proportions; no manufacturer imagery or
branded model is redistributed.

## Face-down tiles and covered sorting boxes

The additional W-U15 tray shapes use the already-ingested ArtVIP `Letter disk` and `Storage box01` models. Their source revision, original file hashes, selected prim and declared Apache-2.0 license remain in each tray package's `designs/source_asset.json`. The original three-place carrier attribution remains in `designs/carrier_asset.json`. Complete source tray meshes and collision pieces are fitted to the existing carrier; unused source visual joints are disabled.

W-U17's current independent lids are actual EmbodiedGen image-to-3D outputs. Retained generation records identify the generator revision, backend, seed, reference hash and affine calibration. EmbodiedGen's code is identified as Apache-2.0 and TRELLIS code as MIT in the retained source notices; these code-license statements do not relicense generated output. The approved reference image and portable generation record remain in the base lid package; raw generated meshes remain in the external generation archive.

The empty and solid decoy boxes derive from the existing length-channel carrier. Their current outer shell is the original RoboDojo basket USDZ; embedded notices and material dependencies remain unchanged. Historical inner-channel generation records are retained separately from the current shell attribution. Appearance-only variants preserve source identity in `designs/base_asset.json`; they change diffuse color without replacing source geometry or physics. No additional rights are asserted.


## Steak task runtime packages

PANCAKE-FLIP-01 retains the model, texture, author and generation records shipped in each active package's SOURCE.json or designs/SOURCE.json. See docs/source/tasks/steak_assets.md for the five runtime packages and twelve existing distractor packages. Derived geometry metadata does not override licenses of nested source textures or meshes. Removed spatula variants retain their original attribution and license texts under assets/models/tools/spatula/designs/archive; these records are not active runtime candidates. Generated-output provenance is preserved without inferring an output license from the generation service's software license.

## ChemLab background props

Five laboratory background models derive from [MBZUAI/ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets), revision `3b67020dcccb22e60be3235f32b39d03da5959ab`. Model/data license: **CC-BY-NC-4.0**, separate from the upstream code license. Adaptations include USD conversion, a rigid closed-bottle assembly and material-only color references. Source models, original notices and license texts are preserved beside the assets under `assets/models/laboratory/chemlab_*`. These components retain their noncommercial license and are not relicensed under this repository’s Apache-2.0 license.
