"""CPU/Warp wrench adapters for scene rigid bodies."""

from math import isfinite

import numpy as np

from ruabench.env.scene.objects.geometry import immutable_numeric_rows

_F32_MAX = float(np.finfo(np.float32).max)


def _resolve_warp_context():
    """Return (inspectable, context_or_None) for safe Warp tape inspection across Warp versions."""
    try:
        import warp as wp
    except ImportError:
        return True, None
    wp_ctx = getattr(wp, "context", None)
    if wp_ctx is None or not hasattr(wp_ctx, "runtime"):
        wp_src = getattr(wp, "_src", None)
        wp_ctx = getattr(wp_src, "context", None)
        if wp_ctx is None and wp_src is not None:
            try:
                from warp._src import context as fallback_context
            except (ImportError, AttributeError):
                wp_ctx = None
            else:
                wp_ctx = fallback_context
    if wp_ctx is None or not hasattr(wp_ctx, "runtime"):
        return False, None
    wp_rt = wp_ctx.runtime
    if wp_rt is not None and not hasattr(wp_rt, "tape"):
        return False, None
    return True, wp_ctx


def _warp_tape_inactive(wp_ctx):
    if wp_ctx is None:
        return True
    wp_rt = getattr(wp_ctx, "runtime", None)
    if wp_rt is None:
        return True
    if not hasattr(wp_rt, "tape"):
        return False
    return wp_rt.tape is None


def apply_cpu_wrench(obj, force_n, torque_nm):
    """Apply one body's world wrench directly into a CPU WrenchComposer buffer."""
    composer = getattr(obj.body, "instantaneous_wrench_composer", None)
    if composer is None:
        return False
    cached = getattr(obj, "_cpu_wrench_command", None)
    if cached is not None and cached["composer"] is composer:
        if not _warp_tape_inactive(cached["wp_context"]):
            return False
        if not immutable_numeric_rows((force_n, torque_nm), 3):
            return False
        try:
            fx, fy, fz = float(force_n[0]), float(force_n[1]), float(force_n[2])
            tx, ty, tz = float(torque_nm[0]), float(torque_nm[1]), float(torque_nm[2])
            if (
                not isfinite(fx)
                or not isfinite(fy)
                or not isfinite(fz)
                or not isfinite(tx)
                or not isfinite(ty)
                or not isfinite(tz)
                or abs(fx) > _F32_MAX
                or abs(fy) > _F32_MAX
                or abs(fz) > _F32_MAX
                or abs(tx) > _F32_MAX
                or abs(ty) > _F32_MAX
                or abs(tz) > _F32_MAX
            ):
                return False
        except OverflowError:
            return False
        env_idx = cached["env_idx"]
        num_envs = cached["num_envs"]
    else:
        import torch

        obj._cpu_wrench_command = cached = None
        num_envs = getattr(composer, "num_envs", None)
        if (
            str(getattr(composer, "device", None)) != "cpu"
            or isinstance(num_envs, (bool, np.bool_))
            or not isinstance(num_envs, (int, np.integer))
            or num_envs < 1
            or getattr(composer, "num_bodies", None) != 1
            or not immutable_numeric_rows((force_n, torque_nm), 3)
        ):
            return False
        tape_ok, wp_ctx = _resolve_warp_context()
        if not tape_ok or not _warp_tape_inactive(wp_ctx):
            return False
        try:
            fx, fy, fz = float(force_n[0]), float(force_n[1]), float(force_n[2])
            tx, ty, tz = float(torque_nm[0]), float(torque_nm[1]), float(torque_nm[2])
            if any(not isfinite(v) or abs(v) > _F32_MAX for v in (fx, fy, fz, tx, ty, tz)):
                return False
        except OverflowError:
            return False
        env_ids = obj.body_env_ids
        if env_ids is None:
            if num_envs != 1:
                return False
            env_idx = 0
        else:
            if (
                not isinstance(env_ids, torch.Tensor)
                or env_ids.device.type != "cpu"
                or env_ids.shape != (1,)
            ):
                return False
            env_idx = int(env_ids[0].item())
            if not 0 <= env_idx < num_envs:
                return False
        force_t = getattr(composer, "composed_force_as_torch", None)
        torque_t = getattr(composer, "composed_torque_as_torch", None)
        if (
            not isinstance(force_t, torch.Tensor)
            or not isinstance(torque_t, torch.Tensor)
            or force_t.device.type != "cpu"
            or torque_t.device.type != "cpu"
            or force_t.dtype != torch.float32
            or torque_t.dtype != torch.float32
            or force_t.shape != (num_envs, 1, 3)
            or torque_t.shape != (num_envs, 1, 3)
        ):
            return False
        get_quat = getattr(composer, "_get_link_quaternion_fn", None)
        if not callable(get_quat):
            return False
        cached = obj._cpu_wrench_command = {
            "composer": composer,
            "force_np": force_t.numpy(),
            "torque_np": torque_t.numpy(),
            "get_quat": get_quat,
            "env_idx": env_idx,
            "num_envs": num_envs,
            "wp_context": wp_ctx,
        }
        obj._cpu_wrench_fast = (
            composer,
            wp_ctx,
            cached["force_np"][env_idx, 0],
            cached["torque_np"][env_idx, 0],
        )

    rot = getattr(obj, "_substep_rot", None)
    if rot is not None:
        r0, r1, r2 = rot[0], rot[1], rot[2]
        r00, r01, r02 = r0[0], r0[1], r0[2]
        r10, r11, r12 = r1[0], r1[1], r1[2]
        r20, r21, r22 = r2[0], r2[1], r2[2]
    else:
        fast_cache = getattr(obj.body, "_ruabench_fast_cache", None)
        if fast_cache is not None:
            rot = fast_cache[0][5][fast_cache[1][obj.body_index]]
            r0, r1, r2 = rot[0], rot[1], rot[2]
            r00, r01, r02 = r0[0], r0[1], r0[2]
            r10, r11, r12 = r1[0], r1[1], r1[2]
            r20, r21, r22 = r2[0], r2[1], r2[2]
        else:
            state_cache = getattr(obj.body, "_ruabench_state_cache", None)
            if state_cache is not None:
                q_row = state_cache[2][obj.body_index]
                w, x, y, z = float(q_row[0]), float(q_row[1]), float(q_row[2]), float(q_row[3])
            else:
                import torch

                quaternions = cached["get_quat"]()
                if (
                    not isinstance(quaternions, torch.Tensor)
                    or quaternions.device.type != "cpu"
                    or quaternions.dtype != torch.float32
                    or quaternions.requires_grad
                    or quaternions.shape != (num_envs, 1, 4)
                ):
                    return False
                q_np = quaternions.numpy()
                w = float(q_np[env_idx, 0, 0])
                x = float(q_np[env_idx, 0, 1])
                y = float(q_np[env_idx, 0, 2])
                z = float(q_np[env_idx, 0, 3])
            norm2 = w * w + x * x + y * y + z * z
            if norm2 <= 1e-24:
                return False
            s = 2.0 / norm2
            r00 = 1.0 - s * (y * y + z * z)
            r01 = s * (x * y - z * w)
            r02 = s * (x * z + y * w)
            r10 = s * (x * y + z * w)
            r11 = 1.0 - s * (x * x + z * z)
            r12 = s * (y * z - x * w)
            r20 = s * (x * z - y * w)
            r21 = s * (y * z + x * w)
            r22 = 1.0 - s * (x * x + y * y)
    # Body-frame wrench = R(q)^T @ world_vector (exact equivalent of wp.quat_rotate_inv).
    f_dst = cached["force_np"][env_idx, 0]
    f_dst[0] = r00 * fx + r10 * fy + r20 * fz
    f_dst[1] = r01 * fx + r11 * fy + r21 * fz
    f_dst[2] = r02 * fx + r12 * fy + r22 * fz
    t_dst = cached["torque_np"][env_idx, 0]
    t_dst[0] = r00 * tx + r10 * ty + r20 * tz
    t_dst[1] = r01 * tx + r11 * ty + r21 * tz
    t_dst[2] = r02 * tx + r12 * ty + r22 * tz
    composer._active = True
    return True


def apply_cpu_wrench_fast(obj, fx, fy, fz, tx, ty, tz):
    """Zero-validation fast path for finite wrenches already checked by apply_devices."""
    fast_cmd = obj._cpu_wrench_fast
    if fast_cmd is None:
        return False
    composer, wp_ctx, f_dst, t_dst = fast_cmd
    body = obj.body
    if body.instantaneous_wrench_composer is not composer:
        return False
    if wp_ctx is not None:
        wp_rt = getattr(wp_ctx, "runtime", None)
        if wp_rt is not None and (not hasattr(wp_rt, "tape") or wp_rt.tape is not None):
            return False
    rot = getattr(obj, "_substep_rot", None)
    if rot is None:
        fast_cache = body._ruabench_fast_cache
        if fast_cache is None:
            return False
        rot = fast_cache[0][5][fast_cache[1][obj.body_index]]
    if (
        abs(fx) > _F32_MAX
        or abs(fy) > _F32_MAX
        or abs(fz) > _F32_MAX
        or abs(tx) > _F32_MAX
        or abs(ty) > _F32_MAX
        or abs(tz) > _F32_MAX
    ):
        return False
    r0, r1, r2 = rot[0], rot[1], rot[2]
    f_dst[0] = r0[0] * fx + r1[0] * fy + r2[0] * fz
    f_dst[1] = r0[1] * fx + r1[1] * fy + r2[1] * fz
    f_dst[2] = r0[2] * fx + r1[2] * fy + r2[2] * fz
    t_dst[0] = r0[0] * tx + r1[0] * ty + r2[0] * tz
    t_dst[1] = r0[1] * tx + r1[1] * ty + r2[1] * tz
    t_dst[2] = r0[2] * tx + r1[2] * ty + r2[2] * tz
    composer._active = True
    return True
