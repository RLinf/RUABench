# Project planning models

`fr3_sharpa.yaml` contains the reviewed kinematic configuration and collision
spheres for the pinned FR3/Wave01 composition. SDK robot names such as the
existing Panda model continue to resolve through cuRobo; this model is loaded
by its absolute YAML path and resolves assets relative to that YAML.

## Install the source asset and derive its URDF

Run from the repository root. Fetching needs GitHub CLI and network access;
URDF export needs `pxr`, NumPy, SciPy and PyYAML (the asset Python environment).

```bash
python -m scripts.build_assets.fetch_fr3_sharpa \
  --destination assets/models/robots/fr3_sharpa/v2
python -m scripts.build_assets.compose_fr3_sharpa \
  --asset-directory assets/models/robots/fr3_sharpa/v2
python -m scripts.build_assets.build_fr3_sharpa_planner \
  --asset-directory assets/models/robots/fr3_sharpa/v2 --urdf-only
```

The fetch command verifies the NVIDIA Isaac Sim 5.1 FR3 source layers and the
pinned Wave01 hand. The compose command removes the stock gripper and attaches
Wave01 at the actual FR3 flange. The final command derives all 29 joint frames
and their actual limits from that composition. It checks zero-pose FK against the composed USD
and does not rewrite the versioned planner YAML.

To regenerate the planning model for review, supply the fitted spheres from the
source checkout and write the generated YAML to a separate path:

```bash
python -m scripts.build_assets.build_fr3_sharpa_planner \
  --asset-directory assets/models/robots/fr3_sharpa/v2 \
  --sphere-cover scripts/build_assets/fr3_sharpa_sphere_fit.json \
  --config-output outputs/fr3_sharpa_planner.yaml
```

The arm is NVIDIA Isaac Sim 5.1 `FrankaRobotics/FrankaFR3/fr3.usd`, identified by
SHA-256 in the fetch script and `UPSTREAM.json`. Its source meshes, inertias and
conservative native joint limits are preserved. This is not the old Panda arm
that was mislabeled FR3 in the earlier upstream composition.

The hand bundle source revision is `45993d432ae58a9f3dd05dc2ff3c6e16eb39198f` in
`Winniechen2002/Embodied-Playground`. Its included Sharpa component is pinned to
`6eea427eb24189519f32b9f21674cd534d3f973c` in
`sharpa-robotics/sharpa-urdf-usd-xml`. Preserve the downloaded `UPSTREAM.json`,
licenses and third-party notices. Sharpa's component license does not establish
redistribution rights for every component of the assembled robot.

## Planning contract

- Seven arm joints are optimized. The 22 actual measured hand joints are locked
  for each planning request; names, finiteness and available joint limits are
  validated, and kinematic transforms are refreshed when the hand state changes.
- During that seven-axis path, the locked hand is one rigid composite. Internal
  hand-to-hand distances cannot change, so those sphere pairs are excluded from
  arm planning. Hand-to-arm and hand-to-world checks remain, subject to ordinary
  fixed-link and directly connected-link exclusions. Physics retains the source
  collision meshes and finger self-collision.
- This is not a planner for simultaneous finger motion. The hand must remain at
  the requested configuration while executing a planned arm trajectory. A new
  hand configuration requires a new plan.
- MorphIt spheres approximate the original collision meshes. They are not a
  mathematically complete conservative cover. Per-body sampled fit metrics are
  in `scripts/build_assets/fr3_sharpa_sphere_fit.json`; neither a sphere check nor
  this validation is a guarantee against all physical contact. Both sphere buffers
  are zero in this model. No global negative buffer or blanket robot self-collision
  disable is used.

## Validation performed

The complete `CuroboBackend` initialized in 28.55 seconds on an RTX 3090, with
self-collision enabled. A +0.03 rad joint-1 goal produced a verified 0.4 second,
21-point trajectory for both an open hand and an index finger bent at PIP=0.30,
DIP=0.15 rad. The second request changed the fixed kinematic transforms (maximum
matrix-entry delta 0.29552), verifying that hand geometry was refreshed. The
validation used an empty external collision world to isolate the robot model;
it does not certify grasping, task completion or all possible hand postures.

The exporter also agrees with the USD joint equations over 50 sampled complete
29-joint vectors: maximum translation error 7.97e-12 m, rotation error 3.07e-11 rad.
The native source has rotated joint frames; the exported URDF transforms axes
into the child-link frame instead of copying the USD axis label literally.

The Wave01 thumb CMC has a collision-free virtual link between palm and thumb
metacarpal. The composition filters only that mechanical-neighbor pair, whose
source convex hulls overlap by 2.17 mm at rest. Other physical hand self-contact
and hand/environment contact remain enabled.
