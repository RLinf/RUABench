// Copy plain snapshots. Custom objects defer to the Python copy protocol.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

namespace {
inline bool leaf(PyObject* v) {
    return PyFloat_CheckExact(v) || PyLong_CheckExact(v) || PyUnicode_CheckExact(v) ||
           v == Py_None || PyBool_Check(v) || PyBytes_CheckExact(v);
}

class Owned {
public:
    PyObject* ptr;
    explicit Owned(PyObject* p) : ptr(p) {}
    Owned(const Owned&) = delete;
    ~Owned() { Py_XDECREF(ptr); }
    PyObject* release() { auto* out = ptr; ptr = nullptr; return out; }
};

PyObject* clone(PyObject* obj, PyObject* memo, unsigned depth) {
    if (leaf(obj)) return Py_NewRef(obj);
    if (depth == 0) return nullptr;
    const bool dict = PyDict_CheckExact(obj);
    const bool list = PyList_CheckExact(obj);
    if (!dict && !list && !PyTuple_CheckExact(obj)) return nullptr;
    Owned key(PyLong_FromVoidPtr(obj));
    if (!key.ptr) return nullptr;
    if (PyObject* cached = PyDict_GetItemWithError(memo, key.ptr)) return Py_NewRef(cached);
    if (PyErr_Occurred()) return nullptr;
    if (dict) {
        Owned result(PyDict_New());
        if (!result.ptr || PyDict_SetItem(memo, key.ptr, result.ptr) < 0) return nullptr;
        Py_ssize_t i = 0;
        PyObject *k, *v;
        while (PyDict_Next(obj, &i, &k, &v)) {
            if (!leaf(k)) return nullptr;
            if (leaf(v)) {
                if (PyDict_SetItem(result.ptr, k, v) < 0) return nullptr;
            } else {
                Owned value(clone(v,memo,depth-1));
                if (!value.ptr || PyDict_SetItem(result.ptr,k,value.ptr) < 0) return nullptr;
            }
        }
        return result.release();
    }
    if (list) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        Owned result(PyList_GetSlice(obj,0,n));
        if (!result.ptr || PyDict_SetItem(memo,key.ptr,result.ptr)<0) return nullptr;
        for (Py_ssize_t i=0; i<n; ++i) {
            PyObject* child = PyList_GET_ITEM(obj,i);
            if (leaf(child)) continue;
            Owned v(clone(child,memo,depth-1));
            if (!v.ptr || PyList_SetItem(result.ptr,i,v.release())<0) return nullptr;
        }
        return result.release();
    }
    Py_ssize_t n = PyTuple_GET_SIZE(obj);
    Owned tup(PyTuple_New(n));
    if (!tup.ptr) return nullptr;
    bool changed=false;
    for (Py_ssize_t i=0; i<n; ++i) {
        PyObject* child=PyTuple_GET_ITEM(obj,i);
        PyObject* v=clone(child,memo,depth-1);
        if (!v) return nullptr;
        changed |= v!=child;
        PyTuple_SET_ITEM(tup.ptr,i,v);
    }
    if (!changed) return Py_NewRef(obj);
    if (PyObject* cached=PyDict_GetItemWithError(memo,key.ptr)) return Py_NewRef(cached);
    if (PyErr_Occurred() || PyDict_SetItem(memo,key.ptr,tup.ptr)<0) return nullptr;
    return tup.release();
}
PyObject* copy_plain(PyObject*,PyObject* obj) {
    Owned memo(PyDict_New());
    if (!memo.ptr) return nullptr;
    PyObject* result=clone(obj,memo.ptr,100);
    if (result || PyErr_Occurred()) return result;
    Py_RETURN_NOTIMPLEMENTED;
}
}
static PyMethodDef methods[]={{"copy_plain",copy_plain,METH_O,nullptr},{nullptr,nullptr,0,nullptr}};
static PyModuleDef spec={PyModuleDef_HEAD_INIT,"_fast_state",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__fast_state(void) {return PyModule_Create(&spec);}
