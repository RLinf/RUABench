"""Foam vessel visual commands and cached dissolved-oxygen meter compositing."""


def build_meter_cache_entry(self, rgb, instance_ids, labels, *, np):
    part_to_ids = {}
    for key, path in labels.items():
        if not isinstance(path, str) or not path.startswith(self.root_path):
            continue
        part = path[len(self.root_path) :].split("/", 1)[0]
        if part in self.parts:
            part_to_ids.setdefault(part, []).append(int(key))
    if not part_to_ids:
        return None
    visible_ids = [item for ids_list in part_to_ids.values() for item in ids_list]
    visible_mask = np.isin(instance_ids, visible_ids)
    ys, xs = np.nonzero(visible_mask)
    if ys.size == 0:
        return None
    height, width = instance_ids.shape
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(height, int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(width, int(xs.max()) + 3)
    ids_roi = instance_ids[y0:y1, x0:x1]
    visible_roi = visible_mask[y0:y1, x0:x1]
    ref_rgb = rgb[y0:y1, x0:x1].astype(np.int16).copy()
    part_masks = {
        part: np.isin(ids_roi, ids_list)
        for part, ids_list in part_to_ids.items()
        if part != "screen"
    }
    return (y0, y1, x0, x1, visible_roi, part_masks, ref_rgb)


def apply_cached_meter(self, rgb, entry, *, _DISPLAY_OCCLUSION_TOLERANCE, cv2, np):
    if entry is None or not self.active_parts:
        return
    y0, y1, x0, x1, visible_roi, part_masks, ref_rgb = entry
    cache_key = (id(entry), self.active_parts)
    alpha = self._alpha_cache.get(cache_key)
    if alpha is None:
        segment_mask = np.zeros(visible_roi.shape, dtype=np.float32)
        has_active = False
        for part in self.active_parts:
            mask = part_masks.get(part)
            if mask is not None:
                segment_mask[mask] = 1.0
                has_active = True
        if not has_active:
            return
        # Soften glyph edges while leaving foreground occluders untouched.
        alpha = cv2.GaussianBlur(segment_mask, (3, 3), 0.35)
        alpha[~visible_roi] = 0
        if len(self._alpha_cache) >= 256:
            self._alpha_cache.clear()
        self._alpha_cache[cache_key] = alpha
    roi = rgb[y0:y1, x0:x1]
    unoccluded = np.max(np.abs(roi.astype(np.int16) - ref_rgb), axis=-1) <= (
        _DISPLAY_OCCLUSION_TOLERANCE
    )
    changed = (alpha > 0) & unoccluded
    if not np.any(changed):
        return
    roi[changed] = (
        np.rint(
            roi[changed].astype(np.float32) * (1 - alpha[changed, None] * (1 - self.color_ratio))
        )
        .clip(0, 255)
        .astype(np.uint8)
    )


def foam_vessel_visual_commands(self, *, VisualCommand, _DISPLAY_BACKGROUND, _DISPLAY_FOREGROUND):
    commands = []
    c = self.model.config
    process = self.model.process
    specs = self._visual_specs
    reactor = specs["reactor"]["parameters"]
    parts = {p["name"]: p for p in reactor.get("parts", ())}
    visual = reactor.get("foam_visual", {})
    geometry = reactor.get("foam_geometry", {})
    original_surface = self._liquid["surface_z_m"]
    surface = original_surface
    area = geometry.get(
        "liquid_surface_area_m2", visual.get("liquid_area_m2", 0.009503317777109125)
    )
    surface += self.model.metered_ml * 1e-6 / area
    height = max(0.0001, min(c.exhaust_height_mm + 5, process.foam_mm) / 1000)
    body = geometry.get("foam_body_part", visual.get("body_part", "foam_body"))
    if body in parts:
        p = parts[body]
        base_height = visual.get("body_base_height_m", 2 * p["half_size"][2])
        commands.append(
            VisualCommand(
                "reactor",
                body,
                scale=(1, 1, height / base_height),
                translation=(p["position"][0], p["position"][1], surface + height / 2),
            )
        )
    for item in geometry.get("beads", visual.get("bubble_parts", ())):
        name = item["name"]
        p = parts[name]
        z = surface + height + item.get("surface_offset_m", -0.0015)
        commands.append(
            VisualCommand("reactor", name, translation=(p["position"][0], p["position"][1], z))
        )
    # An actual liquid addition moves the liquid surface by its real volume.
    added_liquid = geometry.get("added_liquid_part", "foam_added_liquid")
    if added_liquid in parts:
        p = parts[added_liquid]
        base_height = 2 * p["half_size"][2]
        added_height = self.model.metered_ml * 1e-6 / area
        commands.append(
            VisualCommand(
                "reactor",
                added_liquid,
                scale=(1, 1, max(1e-5, added_height / base_height)),
                translation=(
                    p["position"][0],
                    p["position"][1],
                    original_surface + added_height / 2,
                ),
                opacity=geometry.get("liquid_opacity", 0.9) if added_height > 0 else 0.0,
            )
        )
    panel_id = next(name for name in ("foam_meter", "culture_lamp", "instrument") if name in specs)
    panel_parts = {p["name"] for p in specs[panel_id]["parameters"].get("parts", ())}
    number = f"{max(0, min(999, round(process.displayed_do_percent * 10))):03d}"
    if getattr(self, "_display_number", None) is None:
        # Neutral segment surfaces keep numeric changes out of DLAA scene history.
        for index in range(3):
            for segment in "abcdefg":
                name = f"do_digit{index}_{segment}"
                if name in panel_parts:
                    commands.append(
                        VisualCommand(
                            panel_id,
                            name,
                            color=_DISPLAY_BACKGROUND,
                            scale=(1.05, 1.5, 1) if segment in "adg" else (1.5, 1, 1),
                            opacity=1.0,
                            roughness=1.0,
                        )
                    )
        if "screen" in panel_parts:
            commands.append(
                VisualCommand(panel_id, "screen", color=_DISPLAY_BACKGROUND, roughness=1.0)
            )
        if "do_decimal" in panel_parts:
            commands.append(
                VisualCommand(
                    panel_id,
                    "do_decimal",
                    scale=(1.4, 1.4, 1),
                    color=_DISPLAY_FOREGROUND,
                    roughness=1.0,
                )
            )
    self._display_number = number
    if "busy_lamp" in panel_parts:
        commands.append(
            VisualCommand(
                panel_id,
                "busy_lamp",
                color=(0.95, 0.55, 0.08) if self.model.busy else (0.09, 0.11, 0.10),
            )
        )
    return tuple(commands)
