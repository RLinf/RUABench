// Bit-exact C++17 CPU contact norm and peak accumulator (-fno-fast-math -ffp-contract=off).
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>

namespace {

struct BufGuard {
    Py_buffer view{};
    bool active = false;
    ~BufGuard() {
        if (active) PyBuffer_Release(&view);
    }
    bool acquire(PyObject* obj, int flags) {
        if (PyObject_GetBuffer(obj, &view, flags) < 0) return false;
        active = true;
        return true;
    }
};

// Match contiguous float32 reductions, including the tail of a finger group.
static float pairwise_sum_f32(const float* p, Py_ssize_t n) {
    if (n < 8) {
        float value = -0.0f;
        for (Py_ssize_t i = 0; i < n; ++i) value += p[i];
        return value;
    }
    if (n > 128) {
        const Py_ssize_t split = (n / 2) & ~Py_ssize_t(7);
        return pairwise_sum_f32(p, split) + pairwise_sum_f32(p + split, n - split);
    }
    float lanes[8];
    for (int k = 0; k < 8; ++k) lanes[k] = p[k];
    Py_ssize_t i = 8;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) lanes[k] += p[i+k];
    }
    float value = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < n; ++i) value += p[i];
    return value;
}

// NumPy uses these native PEP 3118 formats for the arrays read by the kernels.
bool buffer_type(const Py_buffer& view, char code, Py_ssize_t bytes) {
    return view.format && view.format[0] == code && !view.format[1] &&
           view.itemsize == bytes && reinterpret_cast<uintptr_t>(view.buf) % bytes == 0;
}

bool valid_supports(Py_ssize_t filters, Py_ssize_t robot_count,
                    PyObject* names, PyObject* indices) {
    if (robot_count < 0 || robot_count > filters) {
        PyErr_SetString(PyExc_ValueError, "robot_filter_count out of range");
        return false;
    }
    if (!PyTuple_Check(names) || !PyTuple_Check(indices) ||
        PyTuple_GET_SIZE(names) != PyTuple_GET_SIZE(indices)) {
        PyErr_SetString(PyExc_TypeError, "support names and indices must be matching tuples");
        return false;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(names); ++i) {
        PyObject* group = PyTuple_GET_ITEM(indices, i);
        if (!PyUnicode_Check(PyTuple_GET_ITEM(names, i)) || !PyTuple_Check(group)) {
            PyErr_SetString(PyExc_TypeError, "expected a support name and tuple of filter indices");
            return false;
        }
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(group); ++j) {
            const Py_ssize_t index = PyLong_AsSsize_t(PyTuple_GET_ITEM(group, j));
            if (index < 0 || index >= filters) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_IndexError, "support filter out of range");
                return false;
            }
        }
    }
    return true;
}

bool set_dict_float(PyObject* dict, PyObject* key, double value) {
    PyObject* number = PyFloat_FromDouble(value);
    if (!number) return false;
    int rc = PyDict_SetItem(dict, key, number);
    Py_DECREF(number);
    return rc == 0;
}

// Use the same compensated sum as Python's contact reader. std::hypot can differ by an ULP.
bool set_magnitude(PyObject* dict, PyObject* key, double x, double y, double z) {
    if (x == 0.0 && y == 0.0 && z == 0.0) return set_dict_float(dict, key, 0.0);
    static PyObject* hypot = nullptr;
    if (!hypot) {
        PyObject* math = PyImport_ImportModule("math");
        if (!math) return false;
        hypot = PyObject_GetAttrString(math, "hypot");
        Py_DECREF(math);
        if (!hypot) return false;
    }
    PyObject* magnitude = PyObject_CallFunction(hypot, "ddd", x, y, z);
    if (!magnitude) return false;
    int rc = PyDict_SetItem(dict, key, magnitude);
    Py_DECREF(magnitude);
    return rc == 0;
}

inline PyObject* make_tuple3_d(double a, double b, double c);

// Optional (finger_count, ((arm, left, right), ...), preferred_arm).
// Validate the whole batch before touching pose caches or indexing the row.
bool valid_grippers(PyObject* layout, Py_ssize_t available) {
    if (!layout) return true;
    PyObject *size, *pairs, *preferred;
    if (!PyArg_ParseTuple(layout, "O!O!O", &PyLong_Type, &size, &PyTuple_Type, &pairs, &preferred))
        return false;
    const Py_ssize_t count = PyLong_AsSsize_t(size);
    if (count < 2 || count % 2 || count > available ||
        (preferred != Py_None && !PyUnicode_Check(preferred))) {
        PyErr_SetString(PyExc_ValueError, "invalid gripper layout");
        return false;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(pairs); ++i) {
        PyObject *arm, *left, *right;
        if (!PyArg_ParseTuple(PyTuple_GET_ITEM(pairs, i), "UO!O!", &arm,
                              &PyLong_Type, &left, &PyLong_Type, &right)) return false;
        const Py_ssize_t l = PyLong_AsSsize_t(left), r = PyLong_AsSsize_t(right);
        if (l < 0 || r < 0 || l >= count || r >= count || l == r) {
            PyErr_SetString(PyExc_IndexError, "gripper filter out of range");
            return false;
        }
    }
    return true;
}

// A missing sensor has no hand data. A live sensor with no nonzero filters
// still has a net force and must expose its zero-valued supports.
struct ContactFields {
    PyObject* hand = nullptr;
    PyObject* support = nullptr;
    PyObject* support_n = nullptr;
    PyObject* by_arm = nullptr;
    PyObject* owners = nullptr;
    PyObject* owner = Py_None;  // borrowed from the layout
    bool grasped = false;

    int publish(PyObject* state) const {
        if (!by_arm) return 0;
        static PyObject* k_by_arm = PyUnicode_InternFromString("contact_force_by_arm_n");
        static PyObject* k_owners = PyUnicode_InternFromString("grasped_by_arms");
        static PyObject* k_owner = PyUnicode_InternFromString("grasped_by");
        return PyDict_SetItem(state, k_by_arm, by_arm) |
               PyDict_SetItem(state, k_owners, owners) |
               PyDict_SetItem(state, k_owner, owner);
    }

    ~ContactFields() {
        Py_XDECREF(by_arm);
        Py_XDECREF(owners);
        Py_XDECREF(hand);
        Py_XDECREF(support);
        Py_XDECREF(support_n);
    }

    bool fill(const float* mat, const float* norms, const float* net, Py_ssize_t filters,
              Py_ssize_t robot_count, PyObject* names, PyObject* indices,
              bool with_magnitudes, PyObject* layout = nullptr) {
        if (!valid_supports(filters, robot_count, names, indices)) return false;
        hand = net ? PyDict_New() : Py_NewRef(Py_None);
        support = PyDict_New();
        if (with_magnitudes) support_n = PyDict_New();
        if (!hand || !support || (with_magnitudes && !support_n)) return false;
        if (!net) return true;

        static PyObject* k_left = PyUnicode_InternFromString("left_finger_n");
        static PyObject* k_right = PyUnicode_InternFromString("right_finger_n");
        static PyObject* k_net = PyUnicode_InternFromString("net_contact_n");
        static PyObject* k_robot = PyUnicode_InternFromString("robot_n");
        const auto force = [norms](Py_ssize_t i) -> double { return norms ? norms[i] : 0.0; };
        double left = force(0), right = force(1);
        double total = left + right;
        if (layout) {
            Py_ssize_t count = PyLong_AsSsize_t(PyTuple_GET_ITEM(layout, 0));
            PyObject* pairs = PyTuple_GET_ITEM(layout, 1);
            PyObject* preferred = PyTuple_GET_ITEM(layout, 2);
            for (Py_ssize_t i = 2; i < count; i += 2) {
                const double l = force(i), r = force(i + 1);
                total += l + r;
                if (std::min(l, r) > std::min(left, right)) {
                    left = l;
                    right = r;
                }
            }
            if (with_magnitudes && PyTuple_GET_SIZE(pairs)) {
                by_arm = PyDict_New();
                owners = PyList_New(0);
                if (!by_arm || !owners) return false;
            }
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(pairs); ++i) {
                PyObject* pair = PyTuple_GET_ITEM(pairs, i);
                PyObject* arm = PyTuple_GET_ITEM(pair, 0);
                const double l = force(PyLong_AsSsize_t(PyTuple_GET_ITEM(pair, 1)));
                const double r = force(PyLong_AsSsize_t(PyTuple_GET_ITEM(pair, 2)));
                const bool selected = preferred != Py_None && PyUnicode_Compare(arm, preferred) == 0;
                if (selected) {
                    left = l;
                    right = r;
                }
                if (!by_arm) continue;
                PyObject* row = PyDict_New();
                if (!row) return false;
                bool ok = set_dict_float(row, k_left, l) && set_dict_float(row, k_right, r) &&
                          PyDict_SetItem(by_arm, arm, row) == 0;
                Py_DECREF(row);
                if (!ok) return false;
                if (std::min(l, r) > 0.1) {
                    if (PyList_Append(owners, arm) < 0) return false;
                    if (selected || owner == Py_None) owner = arm;
                }
            }
        }
        grasped = owners ? PyList_GET_SIZE(owners) > 0 : std::min(left, right) > 0.1;
        if (!set_dict_float(hand, k_left, left) || !set_dict_float(hand, k_right, right) ||
            !set_magnitude(hand, k_net, net[0], net[1], net[2])) return false;
        if (robot_count) {
            const float extra = norms ? pairwise_sum_f32(norms + (filters - robot_count), robot_count) : 0.0f;
            if (!set_dict_float(hand, k_robot, total + extra)) return false;
        }

        static PyObject* zero = make_tuple3_d(0.0, 0.0, 0.0);
        if (!zero) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(names); ++i) {
            PyObject* name = PyTuple_GET_ITEM(names, i);
            PyObject* group = PyTuple_GET_ITEM(indices, i);
            double x = 0.0, y = 0.0, z = 0.0;
            bool touched = false;
            for (Py_ssize_t j = 0; norms && j < PyTuple_GET_SIZE(group); ++j) {
                const Py_ssize_t index = PyLong_AsSsize_t(PyTuple_GET_ITEM(group, j));
                if (norms[index] == 0.0f) continue;
                touched = true;
                const float* v = mat + index * 3;
                if (PyTuple_GET_SIZE(group) == 1) {
                    x = v[0]; y = v[1]; z = v[2];
                } else {
                    x += v[0]; y += v[1]; z += v[2];
                }
            }
            PyObject* force = touched ? make_tuple3_d(x, y, z) : Py_NewRef(zero);
            if (!force) return false;
            int rc = PyDict_SetItem(support, name, force);
            Py_DECREF(force);
            if (rc < 0 || (with_magnitudes && !set_magnitude(support_n, name, x, y, z))) return false;
        }
        return true;
    }

    bool read(PyObject* matrix, PyObject* norms, PyObject* net, Py_ssize_t robot_count,
              PyObject* names, PyObject* indices, bool zero_only, bool with_magnitudes, PyObject* layout) {
        if (with_magnitudes && matrix == Py_None && norms == Py_None && net == Py_None)
            return fill(nullptr, nullptr, nullptr, 0, robot_count, names, indices, true);
        BufGuard mat_g, net_g, norms_g;
        if (!mat_g.acquire(matrix, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
            !net_g.acquire(net, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) return false;
        if (mat_g.view.ndim != 2 || mat_g.view.shape[1] != 3 || mat_g.view.shape[0] < 2 ||
            !buffer_type(mat_g.view, 'f', 4) || net_g.view.ndim != 1 || net_g.view.shape[0] != 3 ||
            !buffer_type(net_g.view, 'f', 4)) {
            PyErr_SetString(PyExc_ValueError, "expected float32 matrix (F >= 2, 3) and net (3,)");
            return false;
        }
        const Py_ssize_t filters = mat_g.view.shape[0];
        if (robot_count < 0 || robot_count > filters) {
            PyErr_SetString(PyExc_ValueError, "robot_filter_count out of range");
            return false;
        }
        if (!valid_grippers(layout, filters - robot_count)) return false;
        const float* mat = static_cast<const float*>(mat_g.view.buf);
        const float* values = nullptr;
        std::unique_ptr<float[]> scratch;
        if (norms != Py_None) {
            if (!norms_g.acquire(norms, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) return false;
            if (norms_g.view.ndim != 1 || norms_g.view.shape[0] != filters ||
                !buffer_type(norms_g.view, 'f', 4) || zero_only) {
                PyErr_SetString(PyExc_ValueError, "invalid row_norms buffer or zero_only flag");
                return false;
            }
            values = static_cast<const float*>(norms_g.view.buf);
        } else if (!zero_only) {
            scratch.reset(new (std::nothrow) float[filters]);
            if (!scratch) {
                PyErr_NoMemory();
                return false;
            }
            for (Py_ssize_t i = 0; i < filters; ++i) {
                const float* v = mat + i * 3;
                scratch[i] = std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]);
            }
            values = scratch.get();
        }
        return fill(mat, values, static_cast<const float*>(net_g.view.buf), filters,
                    robot_count, names, indices, with_magnitudes, layout);
    }
};

PyObject* read_substep_contact_row(PyObject*, PyObject* args) {
    PyObject *matrix, *norms, *net, *names, *indices, *layout = nullptr;
    Py_ssize_t robot_count;
    if (!PyArg_ParseTuple(args, "OOOnOO|O:read_substep_contact_row",
                          &matrix, &norms, &net, &robot_count, &names, &indices, &layout)) return nullptr;
    ContactFields contact;
    if (!contact.read(matrix, norms, net, robot_count, names, indices, false, false, layout)) return nullptr;
    return PyTuple_Pack(2, contact.hand, contact.support);
}

// Bit-exact single-pass tactile force reduction and peak tracking (-fno-fast-math -ffp-contract=off).
// Matches RobotStateReads._read_tactile_forces_w() + record_tactile_step() for CPU instant sensors.
// Args:
//   net_row:        float32 (B, 3) C-contiguous
//   mat_row:        float32 (B, F, 3) C-contiguous or None
//   self_sign:      double (cast to float32 matching NumPy 1.26 scalar*f32)
//   link_indices:   int32   (L,) C-contiguous
//   group_indices:  int32   (L,) C-contiguous (values in [0, G))
//   link_peaks:     float64 (L,) writable C-contiguous
//   group_peaks:    float64 (G,) writable C-contiguous
//   out_forces:     float64 (L, 3) writable C-contiguous
//   cur_peak_total: double
// Returns: (any_nonzero: bool, new_peak_total: double)
PyObject* tactile_step_reduce(PyObject*, PyObject* args) {
    PyObject *net_o, *mat_o, *lidx_o, *gidx_o, *lpeaks_o, *gpeaks_o, *out_o;
    double self_sign_d = -1.0;
    double cur_peak_total = 0.0;
    if (!PyArg_ParseTuple(
            args,
            "OOdOOOOOd:tactile_step_reduce",
            &net_o, &mat_o, &self_sign_d, &lidx_o, &gidx_o,
            &lpeaks_o, &gpeaks_o, &out_o, &cur_peak_total)) {
        return nullptr;
    }

    BufGuard net_g, mat_g, lidx_g, gidx_g, lp_g, gp_g, out_g;
    if (!net_g.acquire(net_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
        !lidx_g.acquire(lidx_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
        !gidx_g.acquire(gidx_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
        !lp_g.acquire(lpeaks_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !gp_g.acquire(gpeaks_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !out_g.acquire(out_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT)) {
        return nullptr;
    }
    if (net_g.view.ndim != 2 || net_g.view.shape[1] != 3 || !buffer_type(net_g.view, 'f', 4) ||
        lidx_g.view.ndim != 1 || !buffer_type(lidx_g.view, 'i', 4) ||
        gidx_g.view.ndim != 1 || !buffer_type(gidx_g.view, 'i', 4) ||
        lp_g.view.ndim != 1 || !buffer_type(lp_g.view, 'd', 8) ||
        gp_g.view.ndim != 1 || !buffer_type(gp_g.view, 'd', 8) ||
        out_g.view.ndim != 2 || out_g.view.shape[1] != 3 || !buffer_type(out_g.view, 'd', 8)) {
        PyErr_SetString(PyExc_ValueError, "invalid tactile buffer shapes or dtypes");
        return nullptr;
    }
    const Py_ssize_t B = net_g.view.shape[0];
    const Py_ssize_t L = lidx_g.view.shape[0];
    const Py_ssize_t G = gp_g.view.shape[0];
    if (gidx_g.view.shape[0] != L || lp_g.view.shape[0] != L || out_g.view.shape[0] != L) {
        PyErr_SetString(PyExc_ValueError, "tactile buffer length mismatch");
        return nullptr;
    }

    const float* mat = nullptr;
    Py_ssize_t F = 0;
    if (mat_o != Py_None) {
        if (!mat_g.acquire(mat_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
            return nullptr;
        }
        if (mat_g.view.ndim != 3 || mat_g.view.shape[0] != B || mat_g.view.shape[2] != 3 ||
            !buffer_type(mat_g.view, 'f', 4)) {
            PyErr_SetString(PyExc_ValueError, "invalid tactile contact matrix shape or dtype");
            return nullptr;
        }
        mat = static_cast<const float*>(mat_g.view.buf);
        F = mat_g.view.shape[1];
    }

    const float* net = static_cast<const float*>(net_g.view.buf);
    const int32_t* lidx = static_cast<const int32_t*>(lidx_g.view.buf);
    const int32_t* gidx = static_cast<const int32_t*>(gidx_g.view.buf);
    double* link_peaks = static_cast<double*>(lp_g.view.buf);
    double* group_peaks = static_cast<double*>(gp_g.view.buf);
    double* out_forces = static_cast<double*>(out_g.view.buf);

    double group_cur_stack[64];
    std::unique_ptr<double[]> group_cur_heap;
    double* group_cur = group_cur_stack;
    if (G > 64) {
        group_cur_heap.reset(new (std::nothrow) double[G]());
        if (!group_cur_heap) return PyErr_NoMemory();
        group_cur = group_cur_heap.get();
    } else {
        for (Py_ssize_t g = 0; g < G; ++g) group_cur[g] = 0.0;
    }
    for (Py_ssize_t i = 0; i < L; ++i) {
        if (lidx[i] < 0 || lidx[i] >= B || gidx[i] < 0 || gidx[i] >= G) {
            PyErr_SetString(PyExc_IndexError, "tactile link or group index out of range");
            return nullptr;
        }
    }

    const float sign_f = static_cast<float>(self_sign_d);
    bool any_nz = false;
    double total_n = 0.0;

    for (Py_ssize_t i = 0; i < L; ++i) {
        const int32_t b = lidx[i];
        const int32_t g = gidx[i];
        const float* nr = net + static_cast<Py_ssize_t>(b) * 3;
        float fx_f = nr[0];
        float fy_f = nr[1];
        float fz_f = nr[2];
        if (mat != nullptr && F > 0) {
            const float* mr = mat + static_cast<Py_ssize_t>(b) * F * 3;
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            for (Py_ssize_t f = 0; f < F; ++f) {
                sx += mr[f * 3 + 0];
                sy += mr[f * 3 + 1];
                sz += mr[f * 3 + 2];
            }
            fx_f = fx_f + sign_f * sx;
            fy_f = fy_f + sign_f * sy;
            fz_f = fz_f + sign_f * sz;
        }
        double fx = static_cast<double>(fx_f);
        double fy = static_cast<double>(fy_f);
        double fz = static_cast<double>(fz_f);
        if (fx == 0.0 && fy == 0.0 && fz == 0.0) {
            out_forces[i * 3 + 0] = 0.0;
            out_forces[i * 3 + 1] = 0.0;
            out_forces[i * 3 + 2] = 0.0;
            continue;
        }
        if (!(std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz))) {
            fx = fy = fz = 0.0;
        } else if ((fx * fx + fy * fy + fz * fz) < 1e-8) {
            fx = fy = fz = 0.0;
        }
        out_forces[i * 3 + 0] = fx;
        out_forces[i * 3 + 1] = fy;
        out_forces[i * 3 + 2] = fz;
        if (fx != 0.0 || fy != 0.0 || fz != 0.0) {
            any_nz = true;
            double mag = std::sqrt(fx * fx + fy * fy + fz * fz);
            if (!std::isfinite(mag)) mag = 0.0;
            total_n += mag;
            if (mag > link_peaks[i]) link_peaks[i] = mag;
            group_cur[g] += mag;
        }
    }

    if (any_nz) {
        if (total_n > cur_peak_total) cur_peak_total = total_n;
        for (Py_ssize_t g = 0; g < G; ++g) {
            if (group_cur[g] > group_peaks[g]) group_peaks[g] = group_cur[g];
        }
    }

    return Py_BuildValue("(Od)", any_nz ? Py_True : Py_False, cur_peak_total);
}

// Persistent-buffer single-pass CPU substep contact accumulator + multi-support peak folder.
// Eliminates per-window torch.from_numpy(.copy()), per-substep PyTorch multi-support folding,
// and per-substep Python/torch wrappers (-fno-fast-math -ffp-contract=off).
// Args:
//   raw_mat:         float32 (R, F, 3) C-contiguous
//   raw_net:         float32 (R, 3)    C-contiguous
//   mat_norm:        float32 (R, F)    writable C-contiguous
//   row_nz:          uint8   (R,)      writable C-contiguous
//   peak_mat:        float32 (R, F)    writable C-contiguous
//   peak_net:        float32 (R,)      writable C-contiguous
//   peak_hand:       float32 (R,)      writable C-contiguous
//   peak_robot:      float32 (R,)      writable C-contiguous
//   uniform_hand:    int (>= 0)
//   uniform_robot:   int (>= 0 if has_extra_robot else -1)
//   has_extra_robot: int (0/1)
//   flags:           uint8   (4,) writable [has_pmat, has_pnet, has_phand, has_probot]
//   multi_row:       int32   (M,) C-contiguous or None
//   multi_off:       int32   (M+1,) C-contiguous or None
//   multi_fidx:      int32   (K,) C-contiguous or None
//   multi_peak:      float32 (M,) writable C-contiguous or None
//   multi_valid:     uint8   (M,) writable C-contiguous or None
// Returns: has_mat (bool)
PyObject* accumulate_cpu_contacts_fast(PyObject*, PyObject* args) {
    PyObject *raw_mat_o, *raw_net_o, *mat_norm_o, *row_nz_o;
    PyObject *peak_mat_o, *peak_net_o, *peak_hand_o, *peak_robot_o, *flags_o;
    int uniform_hand = 0, uniform_robot = -1, has_extra_robot = 0;
    PyObject *mrow_o = Py_None, *moff_o = Py_None, *mfidx_o = Py_None;
    PyObject *mpeak_o = Py_None, *mvalid_o = Py_None;
    if (!PyArg_ParseTuple(
            args,
            "OOOOOOOOiiiO|OOOOO:accumulate_cpu_contacts_fast",
            &raw_mat_o, &raw_net_o, &mat_norm_o, &row_nz_o,
            &peak_mat_o, &peak_net_o, &peak_hand_o, &peak_robot_o,
            &uniform_hand, &uniform_robot, &has_extra_robot, &flags_o,
            &mrow_o, &moff_o, &mfidx_o, &mpeak_o, &mvalid_o)) {
        return nullptr;
    }

    BufGuard mat_g, net_g, norm_g, nz_g, pmat_g, pnet_g, phand_g, probot_g, flg_g;
    BufGuard mrow_g, moff_g, mfidx_g, mpeak_g, mvalid_g;
    if (!mat_g.acquire(raw_mat_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
        !net_g.acquire(raw_net_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
        !norm_g.acquire(mat_norm_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !nz_g.acquire(row_nz_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !pmat_g.acquire(peak_mat_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !pnet_g.acquire(peak_net_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !phand_g.acquire(peak_hand_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !probot_g.acquire(peak_robot_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
        !flg_g.acquire(flags_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT)) {
        return nullptr;
    }
    if (mat_g.view.ndim != 3 || mat_g.view.shape[2] != 3 || !buffer_type(mat_g.view, 'f', 4) ||
        net_g.view.ndim != 2 || net_g.view.shape[1] != 3 || !buffer_type(net_g.view, 'f', 4) ||
        norm_g.view.ndim != 2 || !buffer_type(norm_g.view, 'f', 4) ||
        nz_g.view.ndim != 1 || !buffer_type(nz_g.view, 'B', 1) ||
        pmat_g.view.ndim != 2 || !buffer_type(pmat_g.view, 'f', 4) ||
        pnet_g.view.ndim != 1 || !buffer_type(pnet_g.view, 'f', 4) ||
        phand_g.view.ndim != 1 || !buffer_type(phand_g.view, 'f', 4) ||
        probot_g.view.ndim != 1 || !buffer_type(probot_g.view, 'f', 4) ||
        flg_g.view.ndim != 1 || flg_g.view.shape[0] != 4 || !buffer_type(flg_g.view, 'B', 1)) {
        PyErr_SetString(PyExc_ValueError, "invalid fast contact buffer shapes or dtypes");
        return nullptr;
    }
    const Py_ssize_t R = mat_g.view.shape[0];
    const Py_ssize_t F = mat_g.view.shape[1];
    if (net_g.view.shape[0] != R || norm_g.view.shape[0] != R || norm_g.view.shape[1] != F ||
        nz_g.view.shape[0] != R || pmat_g.view.shape[0] != R || pmat_g.view.shape[1] != F ||
        pnet_g.view.shape[0] != R || phand_g.view.shape[0] != R || probot_g.view.shape[0] != R) {
        PyErr_SetString(PyExc_ValueError, "fast contact dimension mismatch");
        return nullptr;
    }
    if (uniform_hand < 0 || uniform_hand > F || (has_extra_robot != 0 && has_extra_robot != 1) ||
        (has_extra_robot ? (uniform_robot < 0 || uniform_robot > F) : uniform_robot != -1)) {
        PyErr_SetString(PyExc_ValueError, "uniform_hand/uniform_robot out of range");
        return nullptr;
    }

    const int32_t *mrow = nullptr, *moff = nullptr, *mfidx = nullptr;
    float* mpeak = nullptr;
    uint8_t* mvalid = nullptr;
    Py_ssize_t M = 0, K = 0;
    if ((mrow_o == Py_None) != (moff_o == Py_None) ||
        (mrow_o == Py_None) != (mfidx_o == Py_None) ||
        (mrow_o == Py_None) != (mpeak_o == Py_None) ||
        (mrow_o == Py_None) != (mvalid_o == Py_None)) {
        PyErr_SetString(PyExc_ValueError, "expected all five multi-support buffers or none");
        return nullptr;
    }
    if (mrow_o != Py_None) {
        if (!mrow_g.acquire(mrow_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
            !moff_g.acquire(moff_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
            !mfidx_g.acquire(mfidx_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
            !mpeak_g.acquire(mpeak_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) ||
            !mvalid_g.acquire(mvalid_o, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT)) {
            return nullptr;
        }
        M = mrow_g.view.ndim == 1 ? mrow_g.view.shape[0] : 0;
        K = mfidx_g.view.ndim == 1 ? mfidx_g.view.shape[0] : 0;
        if (mrow_g.view.ndim != 1 || !buffer_type(mrow_g.view, 'i', 4) ||
            moff_g.view.ndim != 1 || !buffer_type(moff_g.view, 'i', 4) || moff_g.view.shape[0] != M + 1 ||
            mfidx_g.view.ndim != 1 || !buffer_type(mfidx_g.view, 'i', 4) ||
            mpeak_g.view.ndim != 1 || !buffer_type(mpeak_g.view, 'f', 4) || mpeak_g.view.shape[0] != M ||
            mvalid_g.view.ndim != 1 || !buffer_type(mvalid_g.view, 'B', 1) || mvalid_g.view.shape[0] != M) {
            PyErr_SetString(PyExc_ValueError, "invalid multi-support buffer shapes");
            return nullptr;
        }
        mrow = static_cast<const int32_t*>(mrow_g.view.buf);
        moff = static_cast<const int32_t*>(moff_g.view.buf);
        mfidx = static_cast<const int32_t*>(mfidx_g.view.buf);
        mpeak = static_cast<float*>(mpeak_g.view.buf);
        mvalid = static_cast<uint8_t*>(mvalid_g.view.buf);
        if (moff[0] != 0 || moff[M] != K) {
            PyErr_SetString(PyExc_IndexError, "multi-support offsets must cover all filter indices");
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < M; ++i) {
            if (mrow[i] < 0 || mrow[i] >= R || moff[i] > moff[i + 1]) {
                PyErr_SetString(PyExc_IndexError, "invalid multi-support row or offset");
                return nullptr;
            }
        }
        for (Py_ssize_t i = 0; i < K; ++i) {
            if (mfidx[i] < 0 || mfidx[i] >= F) {
                PyErr_SetString(PyExc_IndexError, "multi-support filter index out of range");
                return nullptr;
            }
        }
    }

    const float* mat = static_cast<const float*>(mat_g.view.buf);
    const float* net = static_cast<const float*>(net_g.view.buf);
    float* mat_norm = static_cast<float*>(norm_g.view.buf);
    uint8_t* row_nz = static_cast<uint8_t*>(nz_g.view.buf);
    float* peak_mat = static_cast<float*>(pmat_g.view.buf);
    float* peak_net = static_cast<float*>(pnet_g.view.buf);
    float* peak_hand = static_cast<float*>(phand_g.view.buf);
    float* peak_robot = static_cast<float*>(probot_g.view.buf);
    uint8_t* flags = static_cast<uint8_t*>(flg_g.view.buf);

    bool has_mat = false;
    bool has_net = false;
    bool hand_any = false;
    bool extra_any = false;
    const Py_ssize_t extra_start = (uniform_robot > 0) ? (F - uniform_robot) : F;

    // Pass 1: net force squared + contact norms
    float net_sq_stack[64];
    std::unique_ptr<float[]> net_sq_heap;
    float* net_sq_tmp = net_sq_stack;
    if (R > 64) {
        net_sq_heap.reset(new (std::nothrow) float[R]);
        if (!net_sq_heap) return PyErr_NoMemory();
        net_sq_tmp = net_sq_heap.get();
    }

    for (Py_ssize_t r = 0; r < R; ++r) {
        const float fx = net[r * 3 + 0];
        const float fy = net[r * 3 + 1];
        const float fz = net[r * 3 + 2];
        const float nsq = (fx * fx + fy * fy) + fz * fz;
        net_sq_tmp[r] = nsq;
        if (nsq != 0.0f) has_net = true;

        const float* mr = mat + r * F * 3;
        float* nr = mat_norm + r * F;
        uint8_t rnz = 0;
        for (Py_ssize_t f = 0; f < F; ++f) {
            const float x = mr[f * 3 + 0];
            const float y = mr[f * 3 + 1];
            const float z = mr[f * 3 + 2];
            if (x == 0.0f && y == 0.0f && z == 0.0f) {
                nr[f] = 0.0f;
            } else {
                const float sq = (x * x + y * y) + z * z;
                const float nrm = std::sqrt(sq);
                nr[f] = nrm;
                if (sq != 0.0f) {
                    rnz = 1;
                    if (f < uniform_hand) hand_any = true;
                    if (has_extra_robot && uniform_robot > 0 && f >= extra_start) extra_any = true;
                }
            }
        }
        row_nz[r] = rnz;
        if (rnz) has_mat = true;
    }

    if (has_net) {
        if (!flags[1]) {
            for (Py_ssize_t r = 0; r < R; ++r) peak_net[r] = net_sq_tmp[r];
            flags[1] = 1;
        } else {
            for (Py_ssize_t r = 0; r < R; ++r) {
                const float v = net_sq_tmp[r];
                if (v > peak_net[r] || std::isnan(v)) peak_net[r] = v;
            }
        }
    }

    if (has_mat) {
        if (!flags[0]) {
            const Py_ssize_t total = R * F;
            for (Py_ssize_t i = 0; i < total; ++i) peak_mat[i] = mat_norm[i];
            flags[0] = 1;
        } else {
            for (Py_ssize_t r = 0; r < R; ++r) {
                if (!row_nz[r]) continue;
                const float* nr = mat_norm + r * F;
                float* pmr = peak_mat + r * F;
                for (Py_ssize_t f = 0; f < F; ++f) {
                    const float val = nr[f];
                    if (val > pmr[f] || std::isnan(val)) pmr[f] = val;
                }
            }
        }

        if (hand_any || extra_any) {
            const bool init_hand = !flags[2];
            const bool init_robot = has_extra_robot && !flags[3];
            for (Py_ssize_t r = 0; r < R; ++r) {
                const float* nr = mat_norm + r * F;
                const float hsum = (uniform_hand > 0) ? pairwise_sum_f32(nr, uniform_hand) : 0.0f;
                if (init_hand) {
                    peak_hand[r] = hsum;
                } else if (hsum > peak_hand[r] || std::isnan(hsum)) {
                    peak_hand[r] = hsum;
                }
                if (has_extra_robot) {
                    float rsum = hsum;
                    if (extra_any && uniform_robot > 0) {
                        rsum += pairwise_sum_f32(nr + extra_start, uniform_robot);
                    }
                    if (init_robot) {
                        peak_robot[r] = rsum;
                    } else if (rsum > peak_robot[r] || std::isnan(rsum)) {
                        peak_robot[r] = rsum;
                    }
                }
            }
            flags[2] = 1;
            if (has_extra_robot) flags[3] = 1;
        }

        if (M > 0) {
            for (Py_ssize_t m = 0; m < M; ++m) {
                const int32_t r = mrow[m];
                if (r < 0 || r >= R || !row_nz[r]) continue;
                const int32_t s0 = moff[m];
                const int32_t s1 = moff[m + 1];
                if (s0 < 0 || s1 < s0 || s1 > K) {
                    PyErr_SetString(PyExc_IndexError, "multi-support CSR offset out of range");
                    return nullptr;
                }
                const float* mr = mat + static_cast<Py_ssize_t>(r) * F * 3;
                float vx = 0.0f, vy = 0.0f, vz = 0.0f;
                for (int32_t p = s0; p < s1; ++p) {
                    const Py_ssize_t fi = mfidx[p];
                    if (fi < 0 || fi >= F) {
                        PyErr_SetString(PyExc_IndexError, "multi-support filter index out of range");
                        return nullptr;
                    }
                    vx += mr[fi * 3 + 0];
                    vy += mr[fi * 3 + 1];
                    vz += mr[fi * 3 + 2];
                }
                const float sup_sq = (vx * vx + vy * vy) + vz * vz;
                if (!mvalid[m]) {
                    mpeak[m] = sup_sq;
                    mvalid[m] = 1;
                } else if (sup_sq > mpeak[m] || std::isnan(sup_sq)) {
                    mpeak[m] = sup_sq;
                }
            }
        }
    }

    return PyBool_FromLong(has_mat ? 1 : 0);
}

// Fused C++17 substep entity state builder (-fno-fast-math -ffp-contract=off).
// Combines contact reduction, grasped check, support_contact_n, extents, floor_z,
// and interned-key state dict assembly in one C++ call with 0-ULP bit-exact parity.
PyObject* build_substep_state_fast(PyObject*, PyObject* args) {
    PyObject *kin_o, *half_o;
    int floor_mode = 0;
    double floor_param = 0.0;
    PyObject *row_mat_o, *row_norms_o, *raw_net_o;
    Py_ssize_t robot_filter_count = 0;
    PyObject *support_names_o, *support_indices_o;
    PyObject* layout = nullptr;
    int zero_only = 0;
    if (!PyArg_ParseTuple(
            args,
            "OOidOOOnOOi|O:build_substep_state_fast",
            &kin_o, &half_o, &floor_mode, &floor_param,
            &row_mat_o, &row_norms_o, &raw_net_o,
            &robot_filter_count, &support_names_o, &support_indices_o, &zero_only, &layout)) {
        return nullptr;
    }
    if (!PyTuple_Check(kin_o) || PyTuple_GET_SIZE(kin_o) != 5 || !PyTuple_Check(half_o)) {
        PyErr_SetString(PyExc_TypeError, "kin must be 5-tuple and half must be tuple");
        return nullptr;
    }

    static PyObject* k_position = PyUnicode_InternFromString("position");
    static PyObject* k_orientation = PyUnicode_InternFromString("orientation_wxyz");
    static PyObject* k_rotation = PyUnicode_InternFromString("rotation");
    static PyObject* k_velocity = PyUnicode_InternFromString("velocity");
    static PyObject* k_ang_vel = PyUnicode_InternFromString("angular_velocity");
    static PyObject* k_half_size = PyUnicode_InternFromString("half_size");
    static PyObject* k_grasped = PyUnicode_InternFromString("grasped");
    static PyObject* k_contact_force_n = PyUnicode_InternFromString("contact_force_n");
    static PyObject* k_support_contact_n = PyUnicode_InternFromString("support_contact_n");
    static PyObject* k_support_contact_force_w = PyUnicode_InternFromString("support_contact_force_w");
    static PyObject* k_extents = PyUnicode_InternFromString("extents");
    static PyObject* k_floor_z = PyUnicode_InternFromString("floor_z");
    ContactFields contact;
    if (!contact.read(row_mat_o, row_norms_o, raw_net_o, robot_filter_count,
                      support_names_o, support_indices_o, zero_only, true, layout)) return nullptr;

    PyObject* pos_o = PyTuple_GET_ITEM(kin_o, 0);
    PyObject* ori_o = PyTuple_GET_ITEM(kin_o, 1);
    PyObject* rot_o = PyTuple_GET_ITEM(kin_o, 2);
    PyObject* vel_o = PyTuple_GET_ITEM(kin_o, 3);
    PyObject* ang_o = PyTuple_GET_ITEM(kin_o, 4);

    auto is_vec3 = [](PyObject* v) {
        return (PyTuple_Check(v) || PyList_Check(v)) && PySequence_Fast_GET_SIZE(v) == 3;
    };
    if (!is_vec3(pos_o) || !is_vec3(rot_o) || !is_vec3(PySequence_Fast_GET_ITEM(rot_o, 0)) ||
        !is_vec3(PySequence_Fast_GET_ITEM(rot_o, 1)) || !is_vec3(PySequence_Fast_GET_ITEM(rot_o, 2))) {
        PyErr_SetString(PyExc_ValueError, "expected a 3-vector position and 3x3 rotation");
        return nullptr;
    }
    PyObject* state = PyDict_New();
    if (!state) {
        return nullptr;
    }
    int rc = 0;
    rc |= PyDict_SetItem(state, k_position, pos_o);
    rc |= PyDict_SetItem(state, k_orientation, ori_o);
    rc |= PyDict_SetItem(state, k_rotation, rot_o);
    rc |= PyDict_SetItem(state, k_velocity, vel_o);
    rc |= PyDict_SetItem(state, k_ang_vel, ang_o);
    rc |= PyDict_SetItem(state, k_half_size, half_o);
    rc |= PyDict_SetItem(state, k_grasped, contact.grasped ? Py_True : Py_False);
    rc |= PyDict_SetItem(state, k_contact_force_n, contact.hand);
    rc |= contact.publish(state);
    rc |= PyDict_SetItem(state, k_support_contact_n, contact.support_n);
    rc |= PyDict_SetItem(state, k_support_contact_force_w, contact.support);
    if (rc != 0) {
        Py_DECREF(state);
        return nullptr;
    }

    if (PyTuple_GET_SIZE(half_o) == 3) {
        const double h0 = PyFloat_AsDouble(PyTuple_GET_ITEM(half_o, 0));
        const double h1 = PyFloat_AsDouble(PyTuple_GET_ITEM(half_o, 1));
        const double h2 = PyFloat_AsDouble(PyTuple_GET_ITEM(half_o, 2));
        PyObject* ext = PyTuple_New(3);
        if (!ext) {
            Py_DECREF(state);
            return nullptr;
        }
        for (Py_ssize_t r = 0; r < 3; ++r) {
            PyObject* row = PySequence_Fast_GET_ITEM(rot_o, r);
            const double a0 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(row, 0));
            const double a1 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(row, 1));
            const double a2 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(row, 2));
            const double e = (std::fabs(a0) * h0 + std::fabs(a1) * h1) + std::fabs(a2) * h2;
            PyTuple_SET_ITEM(ext, r, PyFloat_FromDouble(e));
        }
        int erc = PyDict_SetItem(state, k_extents, ext);
        Py_DECREF(ext);
        if (erc != 0) {
            Py_DECREF(state);
            return nullptr;
        }
    }

    if (floor_mode == 1 || floor_mode == 2) {
        const double pz = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(pos_o, 2));
        double fz = 0.0;
        if (floor_mode == 1) {
            PyObject* r2 = PySequence_Fast_GET_ITEM(rot_o, 2);
            const double r22 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(r2, 2));
            fz = pz + r22 * floor_param;
        } else {
            fz = pz + floor_param;
        }
        if (!set_dict_float(state, k_floor_z, fz)) {
            Py_DECREF(state);
            return nullptr;
        }
    }

    if (PyErr_Occurred()) {
        Py_DECREF(state);
        return nullptr;
    }
    return state;
}

inline PyObject* make_tuple3_d(double a, double b, double c) {
    PyObject* tup = PyTuple_New(3);
    if (!tup) return nullptr;
    PyObject* pa = PyFloat_FromDouble(a);
    PyObject* pb = PyFloat_FromDouble(b);
    PyObject* pc = PyFloat_FromDouble(c);
    if (!pa || !pb || !pc) {
        Py_XDECREF(pa);
        Py_XDECREF(pb);
        Py_XDECREF(pc);
        Py_DECREF(tup);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, pa);
    PyTuple_SET_ITEM(tup, 1, pb);
    PyTuple_SET_ITEM(tup, 2, pc);
    return tup;
}

inline PyObject* make_tuple4_d(double a, double b, double c, double d) {
    PyObject* tup = PyTuple_New(4);
    if (!tup) return nullptr;
    PyObject* pa = PyFloat_FromDouble(a);
    PyObject* pb = PyFloat_FromDouble(b);
    PyObject* pc = PyFloat_FromDouble(c);
    PyObject* pd = PyFloat_FromDouble(d);
    if (!pa || !pb || !pc || !pd) {
        Py_XDECREF(pa);
        Py_XDECREF(pb);
        Py_XDECREF(pc);
        Py_XDECREF(pd);
        Py_DECREF(tup);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, pa);
    PyTuple_SET_ITEM(tup, 1, pb);
    PyTuple_SET_ITEM(tup, 2, pc);
    PyTuple_SET_ITEM(tup, 3, pd);
    return tup;
}

inline PyObject* make_list3_d(double a, double b, double c) {
    PyObject* lst = PyList_New(3);
    if (!lst) return nullptr;
    PyObject* pa = PyFloat_FromDouble(a);
    PyObject* pb = PyFloat_FromDouble(b);
    PyObject* pc = PyFloat_FromDouble(c);
    if (!pa || !pb || !pc) {
        Py_XDECREF(pa);
        Py_XDECREF(pb);
        Py_XDECREF(pc);
        Py_DECREF(lst);
        return nullptr;
    }
    PyList_SET_ITEM(lst, 0, pa);
    PyList_SET_ITEM(lst, 1, pb);
    PyList_SET_ITEM(lst, 2, pc);
    return lst;
}

struct LiveViewCache {
    PyObject* live_obj = nullptr;
    Py_buffer mat_view{};
    Py_buffer net_view{};
    Py_buffer norms_view{};
    bool mat_active = false;
    bool net_active = false;
    bool norms_active = false;
    const float* mat_ptr = nullptr;
    const float* net_ptr = nullptr;
    const float* norms_ptr = nullptr;
    Py_ssize_t R = 0;
    Py_ssize_t F = 0;

    void release() {
        if (mat_active) {
            PyBuffer_Release(&mat_view);
            mat_active = false;
        }
        if (net_active) {
            PyBuffer_Release(&net_view);
            net_active = false;
        }
        if (norms_active) {
            PyBuffer_Release(&norms_view);
            norms_active = false;
        }
        live_obj = nullptr;
        mat_ptr = nullptr;
        net_ptr = nullptr;
        norms_ptr = nullptr;
        R = 0;
        F = 0;
    }

    ~LiveViewCache() {
        release();
    }

    // Returns: 1 = ready, 0 = not live / fallback cleanly to Python, -1 = Python exception set
    int bind(PyObject* live_o) {
        if (live_o == live_obj) return 1;
        release();
        if (!PyList_Check(live_o) || PyList_GET_SIZE(live_o) < 7) return 0;
        int valid = PyObject_IsTrue(PyList_GET_ITEM(live_o, 0));
        if (valid < 0) return -1;
        if (valid == 0) return 0;
        PyObject* m_o = PyList_GET_ITEM(live_o, 4);
        PyObject* n_o = PyList_GET_ITEM(live_o, 5);
        PyObject* mn_o = PyList_GET_ITEM(live_o, 6);
        if (m_o == Py_None || n_o == Py_None) return 0;

        if (PyObject_GetBuffer(n_o, &net_view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
            PyErr_Clear();
            return 0;
        }
        net_active = true;
        if (net_view.ndim != 2 || net_view.shape[1] != 3 || !buffer_type(net_view, 'f', 4)) {
            release();
            return 0;
        }
        R = net_view.shape[0];
        net_ptr = static_cast<const float*>(net_view.buf);

        if (PyObject_GetBuffer(m_o, &mat_view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
            PyErr_Clear();
            release();
            return 0;
        }
        mat_active = true;
        if (mat_view.ndim != 3 || mat_view.shape[0] != R || mat_view.shape[2] != 3 ||
            !buffer_type(mat_view, 'f', 4) || mat_view.shape[1] < 2) {
            release();
            return 0;
        }
        F = mat_view.shape[1];
        mat_ptr = static_cast<const float*>(mat_view.buf);
        if (mn_o == Py_None) {
            live_obj = live_o;
            return 1;
        }
        if (PyObject_GetBuffer(mn_o, &norms_view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
            PyErr_Clear();
            release();
            return 0;
        }
        norms_active = true;
        if (norms_view.ndim != 2 || norms_view.shape[0] != R || norms_view.shape[1] != F ||
            !buffer_type(norms_view, 'f', 4)) {
            release();
            return 0;
        }
        norms_ptr = static_cast<const float*>(norms_view.buf);
        live_obj = live_o;
        return 1;
    }
};

// Fused C++17 multi-entity substep state builder (-fno-fast-math -ffp-contract=off).
// Combines read_live_scene_rows + per-entity build_substep_state_fast + Hinge/Slider
// joint reads + translate_entity_state into one C++ call with 0-ULP bit-exact parity.
// Returns entities dict on success, or None if any live contact view is unavailable (clean fallback).
PyObject* build_substep_entities_batch_fast(PyObject*, PyObject* args) {
    PyObject *tf_o, *vel_o, *specs_o;
    int has_offset = 0;
    double ox = 0.0, oy = 0.0, oz = 0.0;
    if (!PyArg_ParseTuple(
            args,
            "OOOi|ddd:build_substep_entities_batch_fast",
            &tf_o, &vel_o, &specs_o, &has_offset, &ox, &oy, &oz)) {
        return nullptr;
    }
    if (!PyTuple_Check(specs_o)) {
        PyErr_SetString(PyExc_TypeError, "dyn_specs must be a tuple");
        return nullptr;
    }

    BufGuard tf_g, vel_g;
    if (!tf_g.acquire(tf_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) ||
        !vel_g.acquire(vel_o, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
        return nullptr;
    }
    if (tf_g.view.ndim != 2 || tf_g.view.shape[1] != 7 || !buffer_type(tf_g.view, 'f', 4) ||
        vel_g.view.ndim != 2 || vel_g.view.shape[1] != 6 || !buffer_type(vel_g.view, 'f', 4) ||
        tf_g.view.shape[0] != vel_g.view.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "invalid tf/vel float32 buffers");
        return nullptr;
    }
    const Py_ssize_t n_rows = tf_g.view.shape[0];
    const float* tf = static_cast<const float*>(tf_g.view.buf);
    const float* vel = static_cast<const float*>(vel_g.view.buf);

    static PyObject* k_position = PyUnicode_InternFromString("position");
    static PyObject* k_orientation = PyUnicode_InternFromString("orientation_wxyz");
    static PyObject* k_rotation = PyUnicode_InternFromString("rotation");
    static PyObject* k_velocity = PyUnicode_InternFromString("velocity");
    static PyObject* k_ang_vel = PyUnicode_InternFromString("angular_velocity");
    static PyObject* k_half_size = PyUnicode_InternFromString("half_size");
    static PyObject* k_grasped = PyUnicode_InternFromString("grasped");
    static PyObject* k_contact_force_n = PyUnicode_InternFromString("contact_force_n");
    static PyObject* k_support_contact_n = PyUnicode_InternFromString("support_contact_n");
    static PyObject* k_support_contact_force_w = PyUnicode_InternFromString("support_contact_force_w");
    static PyObject* k_extents = PyUnicode_InternFromString("extents");
    static PyObject* k_floor_z = PyUnicode_InternFromString("floor_z");
    static PyObject* k_last_substep_pos = PyUnicode_InternFromString("_last_substep_pos");
    static PyObject* k_substep_rot = PyUnicode_InternFromString("_substep_rot");
    const Py_ssize_t n_specs = PyTuple_GET_SIZE(specs_o);
    LiveViewCache live_cache;

    // Pass 0: validate all spec shapes, body_row bounds, and live contact buffers BEFORE
    // mutating any object attribute (_last_substep_pos/_substep_rot) so None fallback has zero side effects.
    for (Py_ssize_t si = 0; si < n_specs; ++si) {
        PyObject* spec = PyTuple_GET_ITEM(specs_o, si);
        if (!PyTuple_Check(spec) || (PyTuple_GET_SIZE(spec) != 13 && PyTuple_GET_SIZE(spec) != 14)) {
            PyErr_SetString(PyExc_TypeError, "each dyn_spec must have 13 or 14 fields");
            return nullptr;
        }
        const Py_ssize_t body_row = PyLong_AsSsize_t(PyTuple_GET_ITEM(spec, 2));
        if (body_row < 0 || body_row >= n_rows) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_IndexError, "body_row out of range");
            return nullptr;
        }
        const Py_ssize_t robot_count = PyLong_AsSsize_t(PyTuple_GET_ITEM(spec, 8));
        if (PyErr_Occurred()) return nullptr;
        PyObject* half = PyTuple_GET_ITEM(spec, 3);
        PyObject* field = PyTuple_GET_ITEM(spec, 11);
        PyObject* params = PyTuple_GET_ITEM(spec, 12);
        if (!PyUnicode_Check(PyTuple_GET_ITEM(spec, 0)) || !PyTuple_Check(half) ||
            (field == Py_None ? params != Py_None :
             (!PyUnicode_Check(field) || !PyTuple_Check(params) ||
              PyTuple_GET_SIZE(params) != (PyUnicode_CompareWithASCIIString(field, "angle_rad") == 0 ? 7 : 6)))) {
            PyErr_SetString(PyExc_TypeError, "invalid entity name, half-size or joint parameters");
            return nullptr;
        }
        const float* quat = tf + body_row * 7 + 3;
        if (quat[0] == 0 && quat[1] == 0 && quat[2] == 0 && quat[3] == 0) {
            PyErr_SetString(PyExc_ZeroDivisionError, "zero rotation quaternion");
            return nullptr;
        }
        PyObject* live_o = PyTuple_GET_ITEM(spec, 6);
        if (live_o != Py_None) {
            const Py_ssize_t contact_row = PyLong_AsSsize_t(PyTuple_GET_ITEM(spec, 7));
            if (PyErr_Occurred()) return nullptr;
            int brc = live_cache.bind(live_o);
            if (brc < 0) return nullptr;
            if (brc == 0 || contact_row < 0 || contact_row >= live_cache.R) {
                Py_RETURN_NONE;
            }
        }
        if (!valid_supports(live_o == Py_None ? 0 : live_cache.F, robot_count,
                            PyTuple_GET_ITEM(spec, 9), PyTuple_GET_ITEM(spec, 10))) return nullptr;
        if (PyTuple_GET_SIZE(spec) == 14 &&
            !valid_grippers(PyTuple_GET_ITEM(spec, 13), (live_o == Py_None ? 0 : live_cache.F) - robot_count))
            return nullptr;
    }

    PyObject* entities = PyDict_New();
    if (!entities) return nullptr;

    for (Py_ssize_t si = 0; si < n_specs; ++si) {
        PyObject* spec = PyTuple_GET_ITEM(specs_o, si);
        PyObject* name_o = PyTuple_GET_ITEM(spec, 0);
        PyObject* obj_o = PyTuple_GET_ITEM(spec, 1);
        const Py_ssize_t body_row = PyLong_AsSsize_t(PyTuple_GET_ITEM(spec, 2));
        PyObject* half_o = PyTuple_GET_ITEM(spec, 3);
        const int floor_mode = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(spec, 4)));
        const double floor_param = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 5));
        PyObject* live_o = PyTuple_GET_ITEM(spec, 6);
        const Py_ssize_t contact_row = PyLong_AsSsize_t(PyTuple_GET_ITEM(spec, 7));
        const Py_ssize_t robot_filter_count = PyLong_AsSsize_t(PyTuple_GET_ITEM(spec, 8));
        PyObject* support_names_o = PyTuple_GET_ITEM(spec, 9);
        PyObject* support_indices_o = PyTuple_GET_ITEM(spec, 10);
        PyObject* joint_field_o = PyTuple_GET_ITEM(spec, 11);
        PyObject* joint_params_o = PyTuple_GET_ITEM(spec, 12);
        if (PyErr_Occurred()) {
            Py_DECREF(entities);
            return nullptr;
        }

        // 1. Bind live contact buffer (already validated in Pass 0).
        if (live_o != Py_None) {
            int brc = live_cache.bind(live_o);
            if (brc < 0) {
                Py_DECREF(entities);
                return nullptr;
            }
            if (brc == 0 || contact_row < 0 || contact_row >= live_cache.R) {
                Py_DECREF(entities);
                Py_RETURN_NONE;
            }
        }

        // 2. Decode the batched world pose using geometry.rotation_matrix arithmetic.
        const float* t = tf + body_row * 7;
        const float* v = vel + body_row * 6;
        const double px = static_cast<double>(t[0]);
        const double py = static_cast<double>(t[1]);
        const double pz = static_cast<double>(t[2]);
        const double qx = static_cast<double>(t[3]);
        const double qy = static_cast<double>(t[4]);
        const double qz = static_cast<double>(t[5]);
        const double qw = static_cast<double>(t[6]);
        const double scale = 2.0 / (((qw * qw + qx * qx) + qy * qy) + qz * qz);
        const double r00 = 1.0 - scale * (qy * qy + qz * qz);
        const double r01 = scale * (qx * qy - qz * qw);
        const double r02 = scale * (qx * qz + qy * qw);
        const double r10 = scale * (qx * qy + qz * qw);
        const double r11 = 1.0 - scale * (qx * qx + qz * qz);
        const double r12 = scale * (qy * qz - qx * qw);
        const double r20 = scale * (qx * qz - qy * qw);
        const double r21 = scale * (qy * qz + qx * qw);
        const double r22 = 1.0 - scale * (qx * qx + qy * qy);

        PyObject* world_pos = make_tuple3_d(px, py, pz);
        PyObject* ori = make_tuple4_d(qw, qx, qy, qz);
        PyObject* rt0 = make_tuple3_d(r00, r01, r02);
        PyObject* rt1 = make_tuple3_d(r10, r11, r12);
        PyObject* rt2 = make_tuple3_d(r20, r21, r22);
        PyObject* rot = PyTuple_New(3);
        PyObject* lin = make_tuple3_d(static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2]));
        PyObject* ang = make_tuple3_d(static_cast<double>(v[3]), static_cast<double>(v[4]), static_cast<double>(v[5]));
        if (!world_pos || !ori || !rt0 || !rt1 || !rt2 || !rot || !lin || !ang) {
            Py_XDECREF(world_pos);
            Py_XDECREF(ori);
            Py_XDECREF(rt0);
            Py_XDECREF(rt1);
            Py_XDECREF(rt2);
            Py_XDECREF(rot);
            Py_XDECREF(lin);
            Py_XDECREF(ang);
            Py_DECREF(entities);
            return nullptr;
        }
        PyTuple_SET_ITEM(rot, 0, rt0);
        PyTuple_SET_ITEM(rot, 1, rt1);
        PyTuple_SET_ITEM(rot, 2, rt2);

        if (obj_o != Py_None) {
            if (PyObject_SetAttr(obj_o, k_last_substep_pos, world_pos) < 0 ||
                PyObject_SetAttr(obj_o, k_substep_rot, rot) < 0) {
                Py_DECREF(world_pos);
                Py_DECREF(ori);
                Py_DECREF(rot);
                Py_DECREF(lin);
                Py_DECREF(ang);
                Py_DECREF(entities);
                return nullptr;
            }
        }

        PyObject* state_pos = nullptr;
        if (has_offset) {
            state_pos = make_list3_d(px - ox, py - oy, pz - oz);
            Py_DECREF(world_pos);
            if (!state_pos) {
                Py_DECREF(ori);
                Py_DECREF(rot);
                Py_DECREF(lin);
                Py_DECREF(ang);
                Py_DECREF(entities);
                return nullptr;
            }
        } else {
            state_pos = world_pos;
        }

        // 3. Build the same contact fields as a single substep read.
        ContactFields contact;
        const bool live = live_o != Py_None;
        const Py_ssize_t filters = live ? live_cache.F : 0;
        const Py_ssize_t start = contact_row * filters;
        if (!contact.fill(live ? live_cache.mat_ptr + start * 3 : nullptr,
                          live && live_cache.norms_ptr ? live_cache.norms_ptr + start : nullptr,
                          live ? live_cache.net_ptr + contact_row * 3 : nullptr, filters,
                          robot_filter_count, support_names_o, support_indices_o, true,
                          PyTuple_GET_SIZE(spec) == 14 ? PyTuple_GET_ITEM(spec, 13) : nullptr)) {
            Py_DECREF(state_pos);
            Py_DECREF(ori);
            Py_DECREF(rot);
            Py_DECREF(lin);
            Py_DECREF(ang);
            Py_DECREF(entities);
            return nullptr;
        }

        // 4. Assemble entity state dict.
        PyObject* state = PyDict_New();
        if (!state) {
            Py_DECREF(state_pos);
            Py_DECREF(ori);
            Py_DECREF(rot);
            Py_DECREF(lin);
            Py_DECREF(ang);
            Py_DECREF(entities);
            return nullptr;
        }
        int rc = 0;
        rc |= PyDict_SetItem(state, k_position, state_pos);
        rc |= PyDict_SetItem(state, k_orientation, ori);
        rc |= PyDict_SetItem(state, k_rotation, rot);
        rc |= PyDict_SetItem(state, k_velocity, lin);
        rc |= PyDict_SetItem(state, k_ang_vel, ang);
        rc |= PyDict_SetItem(state, k_half_size, half_o);
        rc |= PyDict_SetItem(state, k_grasped, contact.grasped ? Py_True : Py_False);
        rc |= PyDict_SetItem(state, k_contact_force_n, contact.hand);
        rc |= contact.publish(state);
        rc |= PyDict_SetItem(state, k_support_contact_n, contact.support_n);
        rc |= PyDict_SetItem(state, k_support_contact_force_w, contact.support);
        Py_DECREF(state_pos);
        Py_DECREF(ori);
        Py_DECREF(rot);
        Py_DECREF(lin);
        Py_DECREF(ang);
        if (rc != 0) {
            Py_DECREF(state);
            Py_DECREF(entities);
            return nullptr;
        }

        if (PyTuple_Check(half_o) && PyTuple_GET_SIZE(half_o) == 3) {
            const double h0 = PyFloat_AsDouble(PyTuple_GET_ITEM(half_o, 0));
            const double h1 = PyFloat_AsDouble(PyTuple_GET_ITEM(half_o, 1));
            const double h2 = PyFloat_AsDouble(PyTuple_GET_ITEM(half_o, 2));
            const double e0 = (std::fabs(r00) * h0 + std::fabs(r01) * h1) + std::fabs(r02) * h2;
            const double e1 = (std::fabs(r10) * h0 + std::fabs(r11) * h1) + std::fabs(r12) * h2;
            const double e2 = (std::fabs(r20) * h0 + std::fabs(r21) * h1) + std::fabs(r22) * h2;
            PyObject* ext = make_tuple3_d(e0, e1, e2);
            if (!ext) {
                Py_DECREF(state);
                Py_DECREF(entities);
                return nullptr;
            }
            int erc = PyDict_SetItem(state, k_extents, ext);
            Py_DECREF(ext);
            if (erc != 0) {
                Py_DECREF(state);
                Py_DECREF(entities);
                return nullptr;
            }
        }

        if (floor_mode == 1 || floor_mode == 2) {
            double fz = (floor_mode == 1) ? (pz + r22 * floor_param) : (pz + floor_param);
            if (has_offset) fz = fz - oz;
            if (!set_dict_float(state, k_floor_z, fz)) {
                Py_DECREF(state);
                Py_DECREF(entities);
                return nullptr;
            }
        }

        if (joint_field_o != Py_None && joint_params_o != Py_None && PyTuple_Check(joint_params_o)) {
            const Py_ssize_t np = PyTuple_GET_SIZE(joint_params_o);
            double jval = 0.0;
            if (np == 7) {
                const double iw = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 0));
                const double ix = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 1));
                const double iy = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 2));
                const double iz = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 3));
                const double ax = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 4));
                const double ay = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 5));
                const double az = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 6));
                double rw = ((qw * iw - qx * ix) - qy * iy) - qz * iz;
                double rx = ((qw * ix + qx * iw) + qy * iz) - qz * iy;
                double ry = ((qw * iy - qx * iz) + qy * iw) + qz * ix;
                double rz = ((qw * iz + qx * iy) - qy * ix) + qz * iw;
                if (rw < 0.0) {
                    rw = -rw;
                    rx = -rx;
                    ry = -ry;
                    rz = -rz;
                }
                jval = 2.0 * std::atan2((rx * ax + ry * ay) + rz * az, rw);
            } else if (np == 6) {
                const double spx = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 0));
                const double spy = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 1));
                const double spz = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 2));
                const double ax = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 3));
                const double ay = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 4));
                const double az = PyFloat_AsDouble(PyTuple_GET_ITEM(joint_params_o, 5));
                jval = ((px - spx) * ax + (py - spy) * ay) + (pz - spz) * az;
            }
            if (PyErr_Occurred() || !set_dict_float(state, joint_field_o, jval)) {
                Py_DECREF(state);
                Py_DECREF(entities);
                return nullptr;
            }
        }

        int drc = PyErr_Occurred() ? -1 : PyDict_SetItem(entities, name_o, state);
        Py_DECREF(state);
        if (drc < 0) {
            Py_DECREF(entities);
            return nullptr;
        }
    }

    return entities;
}

}  // namespace

static PyMethodDef methods[] = {
    {"accumulate_cpu_contacts_fast", accumulate_cpu_contacts_fast, METH_VARARGS, nullptr},
    {"read_substep_contact_row", read_substep_contact_row, METH_VARARGS, nullptr},
    {"build_substep_state_fast", build_substep_state_fast, METH_VARARGS, nullptr},
    {"build_substep_entities_batch_fast", build_substep_entities_batch_fast, METH_VARARGS, nullptr},
    {"tactile_step_reduce", tactile_step_reduce, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef spec = {
    PyModuleDef_HEAD_INIT, "_fast_contacts", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__fast_contacts(void) {
    PyObject* module = PyModule_Create(&spec);
    if (module && PyModule_AddIntConstant(module, "gripper_layout", 1) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
