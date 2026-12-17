"""Seeded faucet and parcel layout with tabletop and water-clearance checks."""


def sample_faucet_layout(
    entities,
    spec,
    seed,
    timeout_s,
    rate,
    *,
    FaucetLeakTask,
    Random,
    cos,
    hypot,
    isfinite,
    radians,
    replace,
    sin,
    tabletop_region,
):
    base = {entity.entity_id: entity for entity in entities}
    radii = tuple(float(r) for r in spec["parcel_radii_m"])
    if len(radii) != 2:
        raise ValueError("Faucet layout requires near/far parcel radii")
    jitter = float(spec["station_jitter_y_m"])
    arc_jitter = float(spec["arc_jitter_deg"])
    pad_jitter = float(spec["pad_jitter_xy_m"])
    margin = float(spec["dry_margin_m"])
    if not all(isfinite(value) for value in (*radii, jitter, arc_jitter, pad_jitter, margin)):
        raise ValueError("Faucet layout bounds must be finite")
    if not (0.08 <= radii[0] <= 0.12 < 0.13 <= radii[1] <= 0.16) or not 0 <= jitter <= 0.025:
        raise ValueError("Faucet layout radius/edge translation exceeds its bounded domain")
    if not 0 <= arc_jitter <= 5 or not 0 <= pad_jitter <= 0.02 or margin < 0.025:
        raise ValueError("Faucet layout angular/pad bounds or dry margin are invalid")
    anchors = list(spec["station_y_m"])
    if len(anchors) != 2 or not (-0.32 <= anchors[0] <= -0.24 and 0.18 <= anchors[1] <= 0.30):
        raise ValueError("Faucet stations require the bounded screen-left/screen-right lanes")
    # Camera forward is -X, up is +Z, hence screen-right is world +Y.
    rng = Random(f"{seed}:D-LEAK-02/layout/v1")
    side = rng.randrange(2)
    faucet = base["valve"]
    anchor_y = anchors[side] + rng.uniform(-jitter, jitter)
    delta_y = anchor_y - faucet.position[1]
    origin = (faucet.position[0] + 0.26, anchor_y + 0.08, 1.2)
    # The non-mirrored spout points +Y. On the right lane use separated
    # inner/outer arcs so neither pickup is squeezed under its overhang.
    # Both lanes retain the same near/far radii.
    nominal_angles = (150, 85) if side == 0 else (90, -125)
    angles = [radians(angle + rng.uniform(-arc_jitter, arc_jitter)) for angle in nominal_angles]
    # Translate the faucet unchanged: no mirrored hose, hinge axis, or mesh.
    sign = 1 if side == 0 else -1
    parcel_positions = [
        (origin[0] + radius * cos(a), origin[1] + sign * radius * sin(a))
        for radius, a in zip(radii, angles, strict=True)
    ]
    swap = bool(rng.randrange(2))
    if swap:
        parcel_positions.reverse()
    positions = {"valve": (faucet.position[0], anchor_y, faucet.position[2])}
    for name, position in zip(("work0", "work1"), parcel_positions, strict=True):
        positions[name] = (*position, base[name].position[2])
    pad_y = (-0.16, 0.05) if side == 0 else (0.20, -0.01)
    for name, y in zip(("dest0", "dest1"), pad_y, strict=True):
        positions[name] = (
            -0.26 + rng.uniform(-pad_jitter, pad_jitter),
            y + rng.uniform(-pad_jitter, pad_jitter),
            base[name].position[2],
        )
    result = tuple(
        replace(entity, position=positions[entity.entity_id])
        if entity.entity_id in positions
        else entity
        for entity in entities
    )
    sampled = {entity.entity_id: entity for entity in result}
    table_low, table_high = FaucetLeakTask._footprint(base["catchsite"])
    # Full package/pad footprints must remain on the tabletop, not just origins.
    mount = next(p for p in faucet.parameters["fixed_parts"] if p["name"] == "mount_block")
    mount_center = (faucet.position[0] + mount["position"][0], anchor_y + mount["position"][1])
    mount_box = (
        tuple(mount_center[i] - mount["half_size"][i] for i in (0, 1)),
        tuple(mount_center[i] + mount["half_size"][i] for i in (0, 1)),
    )
    tabletop = tabletop_region(table_low, table_high)
    boxes = [mount_box]
    for name in ("work0", "work1", "dest0", "dest1"):
        box = FaucetLeakTask._footprint(sampled[name])
        if not tabletop.contains_points(box):
            raise ValueError("Faucet layout puts a work footprint outside tabletop margins")
        if any(
            all(box[0][i] < other[1][i] + 0.015 and box[1][i] > other[0][i] - 0.015 for i in (0, 1))
            for other in boxes
        ):
            raise ValueError("Faucet layout work footprints overlap")
        boxes.append(box)
    dry_radius = FaucetLeakTask.maximum_pool_radius(timeout_s, rate)
    pad_clearance, parcel_clearance = {}, {}
    for name in ("dest0", "dest1"):
        distance = FaucetLeakTask._distance_to_box(origin, FaucetLeakTask._footprint(sampled[name]))
        pad_clearance[name] = distance - dry_radius
        if distance < dry_radius + margin:
            raise ValueError("Receiving pad intersects conservative whole-episode water footprint")
        # Scoring allows the center anywhere on its pad, with 1 mm contact
        # tolerance. Expand that entire region by the parcel's bounding
        # sphere to bound every allowed tilted/yawed footprint.
        parcel = sampled["work0" if name == "dest0" else "work1"]
        pad = sampled[name]
        parcel_extent = hypot(*parcel.parameters["half_size"]) + 0.001
        expanded = tuple(pad.parameters["half_size"][i] + parcel_extent for i in (0, 1))
        delivered_box = (
            tuple(pad.position[i] - expanded[i] for i in (0, 1)),
            tuple(pad.position[i] + expanded[i] for i in (0, 1)),
        )
        # Pads themselves stay on the tabletop (checked above). A stable
        # parcel may overhang them; its whole envelope need not retain an
        # artificial table-edge margin to count as placed.
        # Initial pad/parcel separation from the faucet was also checked
        # above. The union of hypothetical delivered poses may approach a
        # fixture; actual collisions exclude penetration at runtime.
        clearance = FaucetLeakTask._distance_to_box(origin, delivered_box) - dry_radius
        parcel_clearance[name] = clearance
        if clearance < margin:
            raise ValueError("Allowed delivered parcel footprint is not outside the water bound")
    # Base feet stay supported. Hose's below-table turn deliberately remains
    # outside the X=-0.4 tabletop edge; Y-only relocation preserves that geometry.
    for dx in (-0.048, 0.048):
        for dy in (-0.04, 0.04):
            if not (
                table_low[0] + 0.02 <= faucet.position[0] + dx <= table_high[0] - 0.02
                and table_low[1] + 0.02 <= anchor_y + dy <= table_high[1] - 0.02
            ):
                raise ValueError("Faucet feet leave tabletop support")
    record = dict(
        version=1,
        seed=seed,
        station="screen_left" if side == 0 else "screen_right",
        station_delta_y_m=delta_y,
        parcel_radii_m=list(radii),
        near_parcel_id="work1" if swap else "work0",
        far_parcel_id="work0" if swap else "work1",
        arc_angles_rad=angles,
        parcel_identity_swapped=swap,
        flow_origin_m=list(origin),
        positions_m={k: list(v) for k, v in positions.items()},
        maximum_pool_radius_m=dry_radius,
        pad_edge_clearance_m=pad_clearance,
        delivered_parcel_clearance_m=parcel_clearance,
        rng_stream="D-LEAK-02/layout/v1",
    )
    return result, record
