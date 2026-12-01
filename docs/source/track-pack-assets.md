---
orphan: true
---

# Preparing TRACK-PACK containment assets

Run this from a repository checkout with its Python dependencies and `usd-core`
installed (`pip install -e '.[usd]'`). This is an offline preparation command:
it does not download assets, run the simulator, or publish to the asset dataset.

Install the normal source asset library first, including source USD layers,
meshes, textures, and package metadata. Then run:

```bash
python -m scripts.build_assets.prepare_track_packing --asset-root /path/to/assets --check
python -m scripts.build_assets.prepare_track_packing --asset-root /path/to/assets --report packing-assets.json
python -m scripts.build_assets.prepare_track_packing --asset-root /path/to/assets --check
```

The command reads all eight obstacle slots from TRACK-CLEAR's checked-in
configuration, including low obstacles that may optionally be packed. Their
current candidate pool contains 19 distinct source models. It prepares the corresponding `_packing/v1` packages required
by TRACK-PACK; it does not narrow or resample the task's asset pool.

All source dependencies are checked, and the existing
`build_track_packing_geometry.build_one` builder measures the visible source
mesh's convex hull in a disposable directory. Existing packages are checked
against that measurement, their original parameters, and their USD source
reference. Only absent packages are installed. A damaged, incomplete, or
different existing package causes an error before installation; the command
does not overwrite or repair it. `--check` writes no asset files and exits
nonzero when a required package is missing. `--report` records each package's
status and the source file hashes.

Missing source files must be installed from the asset library before retrying.
Only runtime material modules explicitly declared by the original package
(for example `gltf/pbr.mdl`) may remain unresolved by offline USD tools. Missing
mesh layers are errors. Existing source geometry, collision settings, masses,
and task instructions are unchanged.

At asset dataset revision `c461306f13e4aed78609b7b11bc72276890c9d19`, seven of the
original eleven high-object measured derivatives were absent upstream. This local preparation
entry closes that installation gap without requiring a temporary ZIP or an
external publication. Keep the generated packages with the matching source
asset installation; the repository does not include the large source assets.
Successful preparation verifies asset measurement and installation, not
physical task completion or expert feasibility.
