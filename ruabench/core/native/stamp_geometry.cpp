// Optional projection kernel for W-U08. Keep contact, ink and scoring rules in Python.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
struct Fallback {};

// Restrict direct indexing to the plain containers produced by the simulator.
// Arrays, config objects and custom numeric types keep Python's own arithmetic.
PyObject* at(PyObject* values, Py_ssize_t index) {
    if (PyList_CheckExact(values) && index < PyList_GET_SIZE(values))
        return PyList_GET_ITEM(values, index);
    if (PyTuple_CheckExact(values) && index < PyTuple_GET_SIZE(values))
        return PyTuple_GET_ITEM(values, index);
    throw Fallback{};
}

double number(PyObject* values, int index) {
    PyObject* value = at(values, index);
    if (PyFloat_CheckExact(value) && std::isfinite(PyFloat_AS_DOUBLE(value)))
        return PyFloat_AS_DOUBLE(value);
    if (PyLong_CheckExact(value)) {
        // Some layouts use integer zeros for the velocity or the target origin.
        const double x = PyLong_AsDouble(value);
        if (PyErr_Occurred() || std::abs(x) > 9007199254740991.0) throw Fallback{};
        return x;
    }
    throw Fallback{};
}

struct Vec {
    double x, y, z;
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
};

Vec vector3(PyObject* value) {
    return {number(value, 0), number(value, 1), number(value, 2)};
}

PyObject* project(PyObject*, PyObject* args) {
    PyObject *rotation, *position, *velocity, *stamp_rotation, *geometry, *xy, *size;
    double c, s;
    if (!PyArg_ParseTuple(args, "OOOOOOOdd", &rotation, &position, &velocity,
                          &stamp_rotation, &geometry, &xy, &size, &c, &s))
        return nullptr;

    try {
        const Vec a = vector3(at(rotation, 0));
        const Vec b = vector3(at(rotation, 1));
        const Vec d = vector3(at(rotation, 2));
        // Match relative() in CPython 3.11, including its left-to-right summation.
        const auto local = [&](Vec p) -> Vec {
            return {0.0 + a.x * p.x + b.x * p.y + d.x * p.z,
                    0.0 + a.y * p.x + b.y * p.y + d.y * p.z,
                    0.0 + a.z * p.x + b.z * p.y + d.z * p.z};
        };
        const Vec origin = vector3(position);
        const Vec center = local(vector3(at(geometry, 1)) - origin);
        PyObject* corners = at(geometry, 2);
        if (!(PyList_CheckExact(corners) || PyTuple_CheckExact(corners)) ||
            PySequence_Size(corners) != 4)
            throw Fallback{};
        const double cx = number(xy, 0), cy = number(xy, 1);
        const double w = number(size, 0) / 2, h = number(size, 1) / 2;
        Vec q[4];
        double margin = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 4; ++i) {
            q[i] = local(vector3(at(corners, i)) - origin);
            const double dx = q[i].x - cx, dy = q[i].y - cy;
            const double mx = w - std::abs(c * dx + s * dy);
            const double my = h - std::abs(-s * dx + c * dy);
            if (!std::isfinite(mx) || !std::isfinite(my)) throw Fallback{};
            margin = std::min(std::min(margin, mx), my);
        }
        const Vec normal = local({number(at(stamp_rotation, 0), 2),
                                  number(at(stamp_rotation, 1), 2),
                                  number(at(stamp_rotation, 2), 2)});
        const Vec axis = local(vector3(at(geometry, 3)));
        const Vec v = local(vector3(at(geometry, 4)) - vector3(velocity));
        return Py_BuildValue("([ddd][[dd][dd][dd][dd]]dd[dd][dd])",
                             center.x, center.y, center.z, q[0].x, q[0].y, q[1].x, q[1].y,
                             q[2].x, q[2].y, q[3].x, q[3].y, margin, normal.z,
                             axis.x, axis.y, v.x, v.y);
    } catch (Fallback&) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
}

PyMethodDef methods[] = {
    {"project", project, METH_VARARGS, "Project the stamp into paper coordinates."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "stamp_geometry_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit_stamp_geometry_native() { return PyModule_Create(&module); }
