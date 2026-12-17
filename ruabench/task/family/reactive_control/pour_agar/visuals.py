"""Agar, dish and monitor visual updates for the dexterous Petri task."""


def petri_visual_commands(self, *, force_full, VisualCommand, _SEVEN_SEG, pi, sqrt):
    m = self.model
    cmds: list[VisualCommand] = []
    last = self._last_visuals

    def _emit(entity_id: str, part_id: str, state_key: tuple, cmd_fn):
        key = (entity_id, part_id)
        if force_full or last.get(key) != state_key:
            last[key] = state_key
            cmds.append(cmd_fn())

    # 1. Conical Erlenmeyer flask interior agar height & gelation visual transition
    vol_frac = max(0.0, min(1.0, m.bottle_volume_ml / max(m.bottle_initial_ml, 1e-6)))
    agar_h = max(0.001, 0.052 * (vol_frac**0.78))
    gel_blend = 1.0 if m.solidified else max(0.0, min(1.0, (48.0 - m.agar_temp_c) / 3.0))
    bottle_key = (round(agar_h, 4), round(gel_blend, 3), vol_frac > 0.01)
    if force_full or last.get((self._bottle_id, "BottleAgar")) != bottle_key:
        last[(self._bottle_id, "BottleAgar")] = bottle_key
        bottle_rgb = (
            0.98 * (1.0 - gel_blend) + 0.86 * gel_blend,
            0.54 * (1.0 - gel_blend) + 0.72 * gel_blend,
            0.04 * (1.0 - gel_blend) + 0.36 * gel_blend,
        )
        bottle_em = (
            0.24 * (1.0 - gel_blend),
            0.09 * (1.0 - gel_blend),
            0.005 * (1.0 - gel_blend),
        )
        cmds.append(
            VisualCommand(
                self._bottle_id,
                "BottleAgar",
                color=bottle_rgb,
                emissive_color=bottle_em,
                opacity=(0.94 + 0.04 * gel_blend) if vol_frac > 0.01 else 0.0,
                roughness=0.14 + 0.56 * gel_blend,
                translation=(0.0, 0.0, 0.004),
                scale=(1.0, 1.0, agar_h),
            )
        )

    # 2. Rising translucent amber agar discs in the 3 petri dishes
    for i, did in enumerate(self._dish_ids):
        vol = m.dish_volumes_ml[i]
        if vol > 0.15:
            depth = max(0.0006, min(0.012, m.dish_liquid_depth_m(i)))
            _emit(
                did,
                "AgarLiquid",
                ("on", round(depth, 4)),
                lambda did=did, depth=depth: VisualCommand(
                    did,
                    "AgarLiquid",
                    color=(0.95, 0.56, 0.07),
                    emissive_color=(0.16, 0.065, 0.005),
                    opacity=0.88,
                    translation=(0.0, 0.0, m.dish_floor_z_local_m + depth * 0.5),
                    scale=(1.0, 1.0, depth),
                ),
            )
        else:
            _emit(
                did,
                "AgarLiquid",
                ("off",),
                lambda did=did: VisualCommand(
                    did,
                    "AgarLiquid",
                    opacity=0.0,
                    translation=(0.0, 0.0, m.dish_floor_z_local_m),
                    scale=(1.0, 1.0, 0.0002),
                ),
            )

    # 3. Translucent amber pouring stream & 6 animated falling droplets + spill patch
    pouring = m.flow_ml_s > 0.08
    if pouring:
        start, end = m.stream_start, m.stream_end
        length = max(0.003, start[2] - end[2])
        width_scale = max(0.7, min(1.30, sqrt(max(m.flow_ml_s, 0.1) / 15.0)))
        s_tr = (
            0.5 * (start[0] + end[0]),
            0.5 * (start[1] + end[1]),
            0.5 * (start[2] + end[2]),
        )
        _emit(
            self._flow_display_id,
            "Stream",
            (
                "on",
                round(s_tr[0], 4),
                round(s_tr[1], 4),
                round(s_tr[2], 4),
                round(width_scale, 3),
                round(length, 4),
            ),
            lambda s_tr=s_tr, width_scale=width_scale, length=length: VisualCommand(
                self._flow_display_id,
                "Stream",
                translation=s_tr,
                scale=(width_scale, width_scale, length),
                opacity=0.84,
            ),
        )
        for j in range(6):
            frac = (m.time_s * 3.4 + j / 6.0) % 1.0
            d_tr = (
                start[0] + (end[0] - start[0]) * frac,
                start[1] + (end[1] - start[1]) * frac,
                start[2] + (end[2] - start[2]) * frac,
            )
            _emit(
                self._flow_display_id,
                f"Drop{j}",
                ("on", round(d_tr[0], 4), round(d_tr[1], 4), round(d_tr[2], 4)),
                lambda j=j, d_tr=d_tr: VisualCommand(
                    self._flow_display_id,
                    f"Drop{j}",
                    translation=d_tr,
                    opacity=0.92,
                ),
            )
    else:
        _emit(
            self._flow_display_id,
            "Stream",
            ("off",),
            lambda: VisualCommand(
                self._flow_display_id,
                "Stream",
                translation=(0.0, 0.0, 0.85),
                scale=(0.7, 0.7, 0.003),
                opacity=0.0,
            ),
        )
        for j in range(6):
            _emit(
                self._flow_display_id,
                f"Drop{j}",
                ("off",),
                lambda j=j: VisualCommand(
                    self._flow_display_id,
                    f"Drop{j}",
                    translation=(0.0, 0.0, 0.85),
                    opacity=0.0,
                ),
            )

    if m.spill_ml > 0.05:
        spill_r = max(0.005, sqrt(m.spill_ml * 1e-6 / (0.0015 * pi)))
        _emit(
            self._flow_display_id,
            "SpillPatch",
            (
                "on",
                round(spill_r, 4),
                round(m.spill_xyz[0], 4),
                round(m.spill_xyz[1], 4),
                round(m.spill_xyz[2], 4),
            ),
            lambda spill_r=spill_r: VisualCommand(
                self._flow_display_id,
                "SpillPatch",
                translation=m.spill_xyz,
                scale=(spill_r / 0.010, spill_r / 0.010, 1.0),
                opacity=0.78,
            ),
        )
    else:
        _emit(
            self._flow_display_id,
            "SpillPatch",
            ("off",),
            lambda: VisualCommand(
                self._flow_display_id,
                "SpillPatch",
                opacity=0.0,
            ),
        )

    # 4. Crisp Lab Agar Thermal Monitor (live 7-seg XX.X C, 10-bar gauge, 3 plate LEDs)
    temp = max(0.0, min(99.9, m.agar_temp_c))
    digits_str = f"{temp:04.1f}".replace(".", "")
    if temp <= m.gelation_temp_c:
        lit_rgb = (1.0, 0.14, 0.10)
    elif temp < 48.5:
        lit_rgb = (1.0, 0.42, 0.06)
    elif temp < 52.5:
        lit_rgb = (1.0, 0.74, 0.08)
    else:
        lit_rgb = (0.10, 0.96, 0.50)
    off_rgb = (0.012, 0.016, 0.020)

    for d_idx, ch in enumerate(digits_str):
        active_segs = _SEVEN_SEG[int(ch)]
        for sname in "abcdefg":
            on = sname in active_segs
            part = f"digit{d_idx}_{sname}"
            _emit(
                self._monitor_id,
                part,
                (on, lit_rgb if on else off_rgb),
                lambda part=part, on=on, lit_rgb=lit_rgb: VisualCommand(
                    self._monitor_id,
                    part,
                    color=lit_rgb if on else off_rgb,
                    emissive_color=lit_rgb if on else (0.0, 0.0, 0.0),
                    opacity=1.0 if on else 0.0,
                    roughness=0.22 if on else 0.95,
                ),
            )
    _emit(
        self._monitor_id,
        "decimal_pt",
        (lit_rgb,),
        lambda lit_rgb=lit_rgb: VisualCommand(
            self._monitor_id,
            "decimal_pt",
            color=lit_rgb,
            emissive_color=lit_rgb,
            opacity=1.0,
        ),
    )

    # 10 thermal margin bars covering 45.0 C -> 65.0 C (2.0 C per bar)
    for i in range(10):
        bar_thresh = m.gelation_temp_c + (i + 0.5) * 2.0
        on = temp >= bar_thresh and not m.solidified
        if i < 2:
            bar_rgb = (1.0, 0.24, 0.10)
        elif i < 5:
            bar_rgb = (1.0, 0.72, 0.08)
        else:
            bar_rgb = (0.10, 0.96, 0.50)
        part = f"bar{i}"
        _emit(
            self._monitor_id,
            part,
            (on, bar_rgb if on else off_rgb),
            lambda part=part, on=on, bar_rgb=bar_rgb: VisualCommand(
                self._monitor_id,
                part,
                color=bar_rgb if on else off_rgb,
                emissive_color=bar_rgb if on else (0.0, 0.0, 0.0),
                opacity=1.0 if on else 0.25,
                roughness=0.22 if on else 0.95,
            ),
        )

    # 3 plate status LED bars (crisp saturated diffuse + balanced emissive for instant RTX color flip)
    for i in range(len(self._dish_ids)):
        if m.failure and not (m.dish_filled[i] and m.lid_closed[i]):
            ind_rgb = (0.98, 0.14, 0.10)
            ind_em = (0.48, 0.06, 0.04)
            is_on = True
        elif m.dish_filled[i] and m.lid_closed[i]:
            ind_rgb = (0.04, 0.95, 0.36)
            ind_em = (0.02, 0.48, 0.18)
            is_on = True
        elif m.lid_open_slit[i] or m.active_pour_dish == i or m.dish_volumes_ml[i] > 0.2:
            ind_rgb = (0.98, 0.64, 0.04)
            ind_em = (0.36, 0.22, 0.01)
            is_on = True
        else:
            ind_rgb = off_rgb
            ind_em = (0.0, 0.0, 0.0)
            is_on = False
        part = f"dish_ind_{i}"
        _emit(
            self._monitor_id,
            part,
            (is_on, ind_rgb, ind_em),
            lambda part=part, is_on=is_on, ind_rgb=ind_rgb, ind_em=ind_em: VisualCommand(
                self._monitor_id,
                part,
                color=ind_rgb,
                emissive_color=ind_em,
                opacity=1.0 if is_on else 0.28,
                roughness=0.35 if is_on else 0.95,
            ),
        )

    return tuple(cmds)
