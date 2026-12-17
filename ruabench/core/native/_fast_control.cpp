// Bit-exact C++17 implicit actuator PD kernel (-fno-fast-math -ffp-contract=off).
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <limits>

namespace {

struct Buffer2D {
    Py_buffer view{};
    bool active = false;
    const float* rptr = nullptr;
    float* wptr = nullptr;
    Py_ssize_t rows = 0;
    Py_ssize_t cols = 0;
    Py_ssize_t row_stride_elems = 0;

    ~Buffer2D() {
        if (active) PyBuffer_Release(&view);
    }

    bool acquire(PyObject* obj, bool writable) {
        int flags = PyBUF_STRIDES | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(obj, &view, flags) < 0) return false;
        active = true;
        if (view.itemsize != sizeof(float) || !view.format || view.format[0] != 'f') {
            PyErr_SetString(PyExc_TypeError, "expected float32 buffer");
            return false;
        }
        if (view.ndim == 1) {
            if (view.strides[0] != sizeof(float)) {
                PyErr_SetString(PyExc_ValueError, "1D buffer must be contiguous");
                return false;
            }
            rows = 1;
            cols = view.shape[0];
            row_stride_elems = cols;
        } else if (view.ndim == 2) {
            if (view.strides[1] != sizeof(float) || (view.strides[0] % sizeof(float)) != 0) {
                PyErr_SetString(PyExc_ValueError, "2D buffer must be inner-contiguous");
                return false;
            }
            rows = view.shape[0];
            cols = view.shape[1];
            row_stride_elems = view.strides[0] / static_cast<Py_ssize_t>(sizeof(float));
        } else {
            PyErr_SetString(PyExc_ValueError, "expected 1D or 2D float32 buffer");
            return false;
        }
        rptr = static_cast<const float*>(view.buf);
        wptr = writable ? static_cast<float*>(view.buf) : nullptr;
        return true;
    }
};

inline float clip_exact(float val, float lim) {
    float neg_lim = -lim;
    if (std::isnan(val) || std::isnan(lim)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float clipped = (val < neg_lim) ? neg_lim : val;
    clipped = (clipped > lim) ? lim : clipped;
    return clipped;
}

PyObject* apply_implicit_pd(PyObject*, PyObject* args) {
    PyObject* objs[15];
    if (!PyArg_ParseTuple(
            args,
            "OOOOOOOOOOOOOOO:apply_implicit_pd",
            &objs[0], &objs[1], &objs[2], &objs[3], &objs[4],
            &objs[5], &objs[6], &objs[7], &objs[8], &objs[9],
            &objs[10], &objs[11], &objs[12], &objs[13], &objs[14])) {
        return nullptr;
    }
    // Inputs: 0:stiff, 1:jpt, 2:jp, 3:damp, 4:jvt, 5:jv, 6:jet, 7:lim, 14:vlim
    // Outputs: 8:spt, 9:svt, 10:set, 11:ct, 12:at, 13:svl
    Buffer2D b[15];
    static constexpr bool kWritable[15] = {
        false, false, false, false, false, false, false, false,
        true, true, true, true, true, true, false
    };
    for (int i = 0; i < 15; ++i) {
        if (!b[i].acquire(objs[i], kWritable[i])) return nullptr;
    }
    const Py_ssize_t rows = b[0].rows;
    const Py_ssize_t cols = b[0].cols;
    for (int i = 1; i < 15; ++i) {
        if (b[i].rows != rows || b[i].cols != cols) {
            PyErr_SetString(PyExc_ValueError, "all PD buffers must have identical shape");
            return nullptr;
        }
    }

    for (Py_ssize_t r = 0; r < rows; ++r) {
        const float* stiff = b[0].rptr + r * b[0].row_stride_elems;
        const float* jpt   = b[1].rptr + r * b[1].row_stride_elems;
        const float* jp    = b[2].rptr + r * b[2].row_stride_elems;
        const float* damp  = b[3].rptr + r * b[3].row_stride_elems;
        const float* jvt   = b[4].rptr + r * b[4].row_stride_elems;
        const float* jv    = b[5].rptr + r * b[5].row_stride_elems;
        const float* jet   = b[6].rptr + r * b[6].row_stride_elems;
        const float* lim   = b[7].rptr + r * b[7].row_stride_elems;
        float* spt         = b[8].wptr + r * b[8].row_stride_elems;
        float* svt         = b[9].wptr + r * b[9].row_stride_elems;
        float* set_out     = b[10].wptr + r * b[10].row_stride_elems;
        float* ct          = b[11].wptr + r * b[11].row_stride_elems;
        float* at          = b[12].wptr + r * b[12].row_stride_elems;
        float* svl         = b[13].wptr + r * b[13].row_stride_elems;
        const float* vlim  = b[14].rptr + r * b[14].row_stride_elems;

        for (Py_ssize_t c = 0; c < cols; ++c) {
            const float pos_err = jpt[c] - jp[c];
            const float p_term = stiff[c] * pos_err;
            const float vel_err = jvt[c] - jv[c];
            const float d_term = damp[c] * vel_err;
            const float ct_val = (p_term + d_term) + jet[c];
            ct[c] = ct_val;
            at[c] = clip_exact(ct_val, lim[c]);
            spt[c] = jpt[c];
            svt[c] = jvt[c];
            set_out[c] = jet[c];
            svl[c] = vlim[c];
        }
    }
    Py_RETURN_NONE;
}

}  // namespace

static PyMethodDef methods[] = {
    {"apply_implicit_pd", apply_implicit_pd, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef spec = {
    PyModuleDef_HEAD_INIT, "_fast_control", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__fast_control(void) {
    return PyModule_Create(&spec);
}
