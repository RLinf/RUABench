// CPU rigid-body rotations and hand geometry (-fno-fast-math -ffp-contract=off).
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <new>
#include <cstdint>

namespace {

struct Owned {
    PyObject* ptr;
    explicit Owned(PyObject* p = nullptr) : ptr(p) {}
    Owned(const Owned&) = delete;
    ~Owned() { Py_XDECREF(ptr); }
    PyObject* release() {
        PyObject* out = ptr;
        ptr = nullptr;
        return out;
    }
};

struct BufGuard {
    Py_buffer view{};
    bool active = false;
    ~BufGuard() {
        if (active) PyBuffer_Release(&view);
    }
    bool acquire_2d(PyObject* obj, char expected_fmt, Py_ssize_t expected_cols) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return false;
        active = true;
        if (view.ndim != 2 || (expected_cols >= 0 && view.shape[1] != expected_cols) || !view.format ||
            view.format[0] != expected_fmt || view.format[1] != '\0' ||
            view.itemsize != (expected_fmt == 'f' ? sizeof(float) : sizeof(double)) ||
            reinterpret_cast<std::uintptr_t>(view.buf) % view.itemsize != 0) {
            PyErr_SetString(PyExc_ValueError, "unexpected 2D buffer shape or dtype");
            return false;
        }
        return true;
    }
};

// Keep the NumPy operation order. COM and extent reductions stay in NumPy because
// einsum can use a different summation order on different CPU architectures.
PyObject* rigid_rotations(PyObject*, PyObject* args) {
    PyObject *transforms, *out;
    if (!PyArg_ParseTuple(args, "OO:rigid_rotations", &transforms, &out)) return nullptr;
    BufGuard tf, rotations;
    if (!tf.acquire_2d(transforms, 'f', 7)) return nullptr;
    if (PyObject_GetBuffer(out, &rotations.view,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE) < 0) {
        return nullptr;
    }
    rotations.active = true;
    const Py_ssize_t n = tf.view.shape[0];
    const auto& buffer = rotations.view;
    if (buffer.ndim != 3 || buffer.shape[0] != n || buffer.shape[1] != 3 ||
        buffer.shape[2] != 3 || !buffer.format || buffer.format[0] != 'd' ||
        buffer.format[1] != '\0' || buffer.itemsize != sizeof(double) ||
        reinterpret_cast<std::uintptr_t>(buffer.buf) % alignof(double) != 0) {
        PyErr_SetString(PyExc_ValueError, "rotations must be a float64 (N, 3, 3) buffer");
        return nullptr;
    }

    const auto* t = static_cast<const float*>(tf.view.buf);
    auto* r = static_cast<double*>(buffer.buf);
    for (Py_ssize_t i = 0; i < n; ++i, t += 7, r += 9) {
        const double x = t[3], y = t[4], z = t[5], w = t[6];
        const double norm_sq = w * w + x * x + y * y + z * z;
        // Let NumPy apply its configured error policy to degenerate quaternions.
        if (norm_sq == 0.0 || !std::isfinite(norm_sq)) Py_RETURN_FALSE;
        const double s = 2.0 / norm_sq;
        const double xx = s * x * x, yy = s * y * y, zz = s * z * z;
        const double xy = s * x * y, xz = s * x * z, yz = s * y * z;
        const double wx = s * w * x, wy = s * w * y, wz = s * w * z;

        r[0] = 1.0 - (yy + zz);
        r[1] = xy - wz;
        r[2] = xz + wy;
        r[3] = xy + wz;
        r[4] = 1.0 - (xx + zz);
        r[5] = yz - wx;
        r[6] = xz - wy;
        r[7] = yz + wx;
        r[8] = 1.0 - (xx + yy);
    }
    Py_RETURN_TRUE;
}

inline double hypot_vec(const double* vals, int count) {
    double max_v = 0.0;
    for (int i = 0; i < count; ++i) {
        double a = std::fabs(vals[i]);
        if (std::isnan(a)) return a;
        if (a > max_v) max_v = a;
    }
    if (std::isinf(max_v) || max_v == 0.0) return max_v;
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        double r = vals[i] / max_v;
        sum += r * r;
    }
    return max_v * std::sqrt(sum);
}

inline PyObject* round4_py(PyObject* round_fn, PyObject* four_obj, double v) {
    PyObject* py_v = PyFloat_FromDouble(v);
    if (!py_v) return nullptr;
    PyObject* args[2] = {py_v, four_obj};
    PyObject* out = PyObject_Vectorcall(round_fn, args, 2, nullptr);
    Py_DECREF(py_v);
    return out;
}

inline PyObject* make_round4_list3(PyObject* round_fn, PyObject* four_obj, const double v[3]) {
    PyObject* lst = PyList_New(3);
    if (!lst) return nullptr;
    for (int i = 0; i < 3; ++i) {
        PyObject* item = round4_py(round_fn, four_obj, v[i]);
        if (!item) {
            Py_DECREF(lst);
            return nullptr;
        }
        PyList_SET_ITEM(lst, i, item);
    }
    return lst;
}

inline bool dict_set_steal(PyObject* d, const char* key, PyObject* val) {
    if (!val) return false;
    int rc = PyDict_SetItemString(d, key, val);
    Py_DECREF(val);
    return rc == 0;
}

// Bit-exact C++17 replacement for RobotStateReads._dexterous_hand_geometry().
// Uses exact Python rotation_matrix() op-order and Python builtin round(..., 4) via Vectorcall.
PyObject* dexterous_hand_geometry(PyObject*, PyObject* args) {
    PyObject *poses_o, *digits_o, *tip_keys_o, *indices_o, *offsets_o, *radii_o;
    int thumb_pos_idx = -1, index_pos_idx = -1, middle_pos_idx = -1, has_middle = 0;
    PyObject *hand_pos_o, *hand_quat_o, *round_fn;
    int use_link6_axes = 0;
    if (!PyArg_ParseTuple(
            args,
            "OOOOOOiiiiOOiO:dexterous_hand_geometry",
            &poses_o,
            &digits_o,
            &tip_keys_o,
            &indices_o,
            &offsets_o,
            &radii_o,
            &thumb_pos_idx,
            &index_pos_idx,
            &middle_pos_idx,
            &has_middle,
            &hand_pos_o,
            &hand_quat_o,
            &use_link6_axes,
            &round_fn)) {
        return nullptr;
    }

    BufGuard poses_g, offsets_g, radii_g;
    if (!poses_g.acquire_2d(poses_o, 'f', 7)) return nullptr;
    if (!offsets_g.acquire_2d(offsets_o, 'd', 3)) return nullptr;
    if (PyObject_GetBuffer(radii_o, &radii_g.view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        return nullptr;
    }
    radii_g.active = true;
    if (radii_g.view.ndim != 1 || !radii_g.view.format || radii_g.view.format[0] != 'd') {
        PyErr_SetString(PyExc_ValueError, "radii must be 1D float64");
        return nullptr;
    }
    const Py_ssize_t n_links = poses_g.view.shape[0];
    const Py_ssize_t m = offsets_g.view.shape[0];
    if (m <= 0 || m > 16 || radii_g.view.shape[0] != m ||
        !PyTuple_CheckExact(digits_o) || PyTuple_GET_SIZE(digits_o) != m ||
        !PyTuple_CheckExact(tip_keys_o) || PyTuple_GET_SIZE(tip_keys_o) != m ||
        !PyTuple_CheckExact(indices_o) || PyTuple_GET_SIZE(indices_o) != m) {
        PyErr_SetString(PyExc_ValueError, "tip specification shape mismatch");
        return nullptr;
    }
    if (thumb_pos_idx < 0 || thumb_pos_idx >= m || index_pos_idx < 0 || index_pos_idx >= m ||
        middle_pos_idx < 0 || middle_pos_idx >= m) {
        PyErr_SetString(PyExc_ValueError, "invalid finger index");
        return nullptr;
    }

    Owned hand_pos_seq(PySequence_Fast(hand_pos_o, "hand_pos must be a sequence"));
    if (!hand_pos_seq.ptr || PySequence_Fast_GET_SIZE(hand_pos_seq.ptr) != 3) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "hand_pos must have 3 elements");
        return nullptr;
    }
    double hand_pos[3];
    for (int i = 0; i < 3; ++i) {
        hand_pos[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(hand_pos_seq.ptr, i));
        if (hand_pos[i] == -1.0 && PyErr_Occurred()) return nullptr;
    }

    const float* poses = static_cast<const float*>(poses_g.view.buf);
    const double* offsets = static_cast<const double*>(offsets_g.view.buf);
    const double* radii = static_cast<const double*>(radii_g.view.buf);

    double tips[16][3];
    int lowest_k = -1;
    double lowest_surf_z = INFINITY;

    for (Py_ssize_t k = 0; k < m; ++k) {
        Py_ssize_t link_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(indices_o, k));
        if (link_idx < 0 || link_idx >= n_links) {
            PyErr_SetString(PyExc_IndexError, "link index out of range");
            return nullptr;
        }
        const float* p = poses + link_idx * 7;
        double px = static_cast<double>(p[0]);
        double py = static_cast<double>(p[1]);
        double pz = static_cast<double>(p[2]);
        const double x = static_cast<double>(p[3]);
        const double y = static_cast<double>(p[4]);
        const double z = static_cast<double>(p[5]);
        const double w = static_cast<double>(p[6]);
        const double ox = offsets[k * 3 + 0];
        const double oy = offsets[k * 3 + 1];
        const double oz = offsets[k * 3 + 2];
        if (ox != 0.0 || oy != 0.0 || oz != 0.0) {
            const double q4[4] = {w, x, y, z};
            const double qn = hypot_vec(q4, 4);
            if (qn > 1e-9 && std::isfinite(qn)) {
                const double scale = 2.0 / (((w * w + x * x) + y * y) + z * z);
                const double r00 = 1.0 - scale * (y * y + z * z);
                const double r01 = scale * (x * y - z * w);
                const double r02 = scale * (x * z + y * w);
                const double r10 = scale * (x * y + z * w);
                const double r11 = 1.0 - scale * (x * x + z * z);
                const double r12 = scale * (y * z - x * w);
                const double r20 = scale * (x * z - y * w);
                const double r21 = scale * (y * z + x * w);
                const double r22 = 1.0 - scale * (x * x + y * y);
                px += (r00 * ox + r01 * oy) + r02 * oz;
                py += (r10 * ox + r11 * oy) + r12 * oz;
                pz += (r20 * ox + r21 * oy) + r22 * oz;
            }
        }
        tips[k][0] = px;
        tips[k][1] = py;
        tips[k][2] = pz;
        const double surf_z = pz - radii[k];
        if (lowest_k < 0 || surf_z < lowest_surf_z) {
            lowest_k = static_cast<int>(k);
            lowest_surf_z = surf_z;
        }
    }

    const double* thumb = tips[thumb_pos_idx];
    const double* index = tips[index_pos_idx];
    const double* middle = tips[middle_pos_idx];
    const double r_thumb = radii[thumb_pos_idx];
    const double r_index = radii[index_pos_idx];
    const double r_middle = radii[middle_pos_idx];

    double opposed_tip[3], pinch_center[3], pinch_offset[3], jaw_vec[3], jaw_dir[3];
    for (int i = 0; i < 3; ++i) {
        opposed_tip[i] = 0.5 * (index[i] + middle[i]);
        pinch_center[i] = 0.5 * (thumb[i] + opposed_tip[i]);
        pinch_offset[i] = pinch_center[i] - hand_pos[i];
        jaw_vec[i] = opposed_tip[i] - thumb[i];
    }
    const double r_opposed = 0.5 * (r_index + r_middle);
    const double center_dist = hypot_vec(jaw_vec, 3);
    if (center_dist > 1e-6) {
        jaw_dir[0] = jaw_vec[0] / center_dist;
        jaw_dir[1] = jaw_vec[1] / center_dist;
        jaw_dir[2] = jaw_vec[2] / center_dist;
    } else {
        jaw_dir[0] = jaw_dir[1] = jaw_dir[2] = 0.0;
    }
    const double diff_ap = center_dist - (r_thumb + r_opposed);
    const double aperture = diff_ap > 0.0 ? diff_ap : 0.0;

    Owned four_obj(PyLong_FromLong(4));
    Owned out(PyDict_New());
    if (!four_obj.ptr || !out.ptr) return nullptr;

    if (!dict_set_steal(out.ptr, "frame", PyUnicode_FromString("world"))) return nullptr;
    if (!dict_set_steal(out.ptr, "pinch_center_m", make_round4_list3(round_fn, four_obj.ptr, pinch_center))) return nullptr;
    if (!dict_set_steal(out.ptr, "pinch_offset_from_tool_m", make_round4_list3(round_fn, four_obj.ptr, pinch_offset))) return nullptr;

    for (Py_ssize_t k = 0; k < m; ++k) {
        PyObject* tip_lst = make_round4_list3(round_fn, four_obj.ptr, tips[k]);
        if (!tip_lst) return nullptr;
        int rc = PyDict_SetItem(out.ptr, PyTuple_GET_ITEM(tip_keys_o, k), tip_lst);
        Py_DECREF(tip_lst);
        if (rc < 0) return nullptr;
    }
    if (!has_middle) {
        if (!dict_set_steal(out.ptr, "middle_tip_m", make_round4_list3(round_fn, four_obj.ptr, index))) return nullptr;
    }

    if (PyDict_SetItemString(out.ptr, "lowest_tip_name", PyTuple_GET_ITEM(digits_o, lowest_k)) < 0) {
        return nullptr;
    }
    if (!dict_set_steal(out.ptr, "lowest_tip_m", make_round4_list3(round_fn, four_obj.ptr, tips[lowest_k]))) return nullptr;
    if (!dict_set_steal(out.ptr, "lowest_surface_z_m", round4_py(round_fn, four_obj.ptr, lowest_surf_z))) return nullptr;
    if (!dict_set_steal(out.ptr, "pinch_aperture_m", round4_py(round_fn, four_obj.ptr, aperture))) return nullptr;
    if (!dict_set_steal(out.ptr, "jaw_dir_world", make_round4_list3(round_fn, four_obj.ptr, jaw_dir))) return nullptr;

    if (hand_quat_o != Py_None) {
        Owned hq_seq(PySequence_Fast(hand_quat_o, "hand_quat must be a sequence"));
        if (!hq_seq.ptr) return nullptr;
        if (PySequence_Fast_GET_SIZE(hq_seq.ptr) == 4) {
            double q[4];
            for (int i = 0; i < 4; ++i) {
                q[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(hq_seq.ptr, i));
                if (q[i] == -1.0 && PyErr_Occurred()) return nullptr;
            }
            const double qn = hypot_vec(q, 4);
            if (qn > 1e-9 && std::isfinite(qn)) {
                const double w = q[0], x = q[1], y = q[2], z = q[3];
                const double scale = 2.0 / (((w * w + x * x) + y * y) + z * z);
                const double r00 = 1.0 - scale * (y * y + z * z);
                const double r01 = scale * (x * y - z * w);
                const double r02 = scale * (x * z + y * w);
                const double r10 = scale * (x * y + z * w);
                const double r11 = 1.0 - scale * (x * x + z * z);
                const double r12 = scale * (y * z - x * w);
                const double r20 = scale * (x * z - y * w);
                const double r21 = scale * (y * z + x * w);
                const double r22 = 1.0 - scale * (x * x + y * y);
                const double x_axis[3] = {r00, r10, r20};
                double y_axis[3] = {r01, r11, r21};
                const double z_axis[3] = {r02, r12, r22};
                double palm_dir[3], finger_dir[3];
                if (use_link6_axes) {
                    palm_dir[0] = -z_axis[0];
                    palm_dir[1] = -z_axis[1];
                    palm_dir[2] = -z_axis[2];
                    finger_dir[0] = x_axis[0];
                    finger_dir[1] = x_axis[1];
                    finger_dir[2] = x_axis[2];
                } else {
                    palm_dir[0] = x_axis[0];
                    palm_dir[1] = x_axis[1];
                    palm_dir[2] = x_axis[2];
                    finger_dir[0] = z_axis[0];
                    finger_dir[1] = z_axis[1];
                    finger_dir[2] = z_axis[2];
                }
                const double dot =
                    (y_axis[0] * (thumb[0] - index[0]) + y_axis[1] * (thumb[1] - index[1])) +
                    y_axis[2] * (thumb[2] - index[2]);
                if (dot < 0.0) {
                    y_axis[0] = -y_axis[0];
                    y_axis[1] = -y_axis[1];
                    y_axis[2] = -y_axis[2];
                }
                if (!dict_set_steal(out.ptr, "palm_normal_world", make_round4_list3(round_fn, four_obj.ptr, palm_dir))) return nullptr;
                if (!dict_set_steal(out.ptr, "finger_dir_world", make_round4_list3(round_fn, four_obj.ptr, finger_dir))) return nullptr;
                if (!dict_set_steal(out.ptr, "thumb_dir_world", make_round4_list3(round_fn, four_obj.ptr, y_axis))) return nullptr;
            }
        }
    }

    return out.release();
}

// Each link stores its parent, joint index (-1 for fixed), joint axis, 3x4
// origin and a local bounding ball. Row zero is the world-to-base transform.
PyObject* swept_link_bounds(PyObject*, PyObject* args) {
    PyObject *links, *samples, *out;
    if (!PyArg_ParseTuple(args, "OOO:swept_link_bounds", &links, &samples, &out)) return nullptr;
    BufGuard tree, q, bounds;
    if (!tree.acquire_2d(links, 'd', 21) || !q.acquire_2d(samples, 'd', -1) ||
        !bounds.acquire_2d(out, 'd', 6)) return nullptr;
    const auto n = tree.view.shape[0];
    const auto width = q.view.shape[1];
    if (n < 1 || q.view.shape[0] < 1 || width < 1 || bounds.view.readonly ||
        bounds.view.shape[0] != n) {
        PyErr_SetString(PyExc_ValueError, "expected a nonempty tree, samples and writable link bounds");
        return nullptr;
    }
    const auto* rows = static_cast<const double*>(tree.view.buf);
    const auto* angles = static_cast<const double*>(q.view.buf);
    auto* result = static_cast<double*>(bounds.view.buf);
    std::unique_ptr<double[]> poses(new (std::nothrow) double[12 * n]);
    if (!poses) return PyErr_NoMemory();
    for (Py_ssize_t k = 0; k < q.view.shape[0]; ++k, angles += width) {
        for (Py_ssize_t i = 0; i < n; ++i) {
            const auto* row = rows + 21 * i;
            const double parent = row[0], joint = row[1];
            if (!(parent >= (i ? 0 : -1) && parent < i && parent == std::floor(parent) &&
                  joint >= -1 && joint < width && joint == std::floor(joint))) {
                PyErr_SetString(PyExc_ValueError, "invalid link parent or joint index");
                return nullptr;
            }
            const auto* origin = row + 5;
            double* pose = poses.get() + 12 * i;
            if (!i) {
                std::copy_n(origin, 12, pose);
            } else {
                const auto* base = poses.get() + 12 * static_cast<Py_ssize_t>(parent);
                for (int r = 0; r < 12; r += 4) {
                    for (int c = 0; c < 4; ++c) {
                        pose[r+c] = base[r] * origin[c] + base[r+1] * origin[c+4] +
                                    base[r+2] * origin[c+8] + (c == 3 ? base[r+3] : 0.0);
                    }
                }
            }
            if (joint >= 0) {
                const double norm = std::sqrt(row[2]*row[2] + row[3]*row[3] + row[4]*row[4]);
                if (!(norm > 0)) Py_RETURN_FALSE;
                const double x = row[2]/norm, y = row[3]/norm, z = row[4]/norm;
                const double angle = norm * angles[static_cast<Py_ssize_t>(joint)];
                const double c = std::cos(angle), s = std::sin(angle);
                for (int r = 0; r < 12; r += 4) {
                    const double a = pose[r], b = pose[r+1], d = pose[r+2];
                    const double dot = (a*x + b*y + d*z) * (1-c);
                    pose[r]   = c*a + s*(b*z - d*y) + dot*x;
                    pose[r+1] = c*b + s*(d*x - a*z) + dot*y;
                    pose[r+2] = c*d + s*(a*y - b*x) + dot*z;
                }
            }
            for (int r = 0; r < 3; ++r) {
                const auto* t = pose + 4 * r;
                const double p = t[0]*row[17] + t[1]*row[18] + t[2]*row[19] + t[3];
                if (!std::isfinite(p)) Py_RETURN_FALSE;
                // Enlarge the broad phase for floating-point rotation roundoff.
                const double radius = row[20] + 1e-10;
                auto* b = result + 6 * i;
                b[r] = k ? std::min(b[r], p - radius) : p - radius;
                b[r+3] = k ? std::max(b[r+3], p + radius) : p + radius;
            }
        }
    }
    Py_RETURN_TRUE;
}

}  // namespace

static PyMethodDef methods[] = {
    {"swept_link_bounds", swept_link_bounds, METH_VARARGS, nullptr},
    {"rigid_rotations", rigid_rotations, METH_VARARGS, nullptr},
    {"dexterous_hand_geometry", dexterous_hand_geometry, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef spec = {
    PyModuleDef_HEAD_INIT, "_fast_kinematics", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__fast_kinematics(void) {
    return PyModule_Create(&spec);
}
