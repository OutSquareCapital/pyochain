use derive_more::{AsRef, From};
use pyo3::{PyTypeInfo, ffi, prelude::*, types::PyIterator};

use crate::{abc, iterators::NextOk};
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.iterator",frozen, generic, extends=abc::PyoIterator)]
pub struct Iter(Py<PyIterator>);
#[pymethods]
impl Iter {
    fn __iter__(&self, py: Python<'_>) -> Py<PyIterator> {
        self.0.clone_ref(py)
    }
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        self.0.clone_ref(py).into_bound(py).next().transpose()
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = Self::type_object(py).name()?;
        let inner_repr = self.as_ref().bind(py).repr()?;
        Ok(format!("{name}({inner_repr})"))
    }
}

// TODO: check if it aligns with `last` logic, AND if it is faster than pyo3 `PyIterator::next()`
#[allow(dead_code)]
pub struct PyUnsafeIterator<'py> {
    py: Python<'py>,
    ptr: *mut ffi::PyObject,
    next: ffi::iternextfunc,
}
#[allow(dead_code)]
impl<'py> PyUnsafeIterator<'py> {
    #[inline(always)]
    pub fn new(iter: &Bound<'py, PyIterator>) -> Self {
        let ptr = iter.as_ptr();

        Self {
            py: iter.py(),
            ptr,
            next: unsafe { (*(*ptr).ob_type).tp_iternext.unwrap_unchecked() },
        }
    }
}
impl<'py> Iterator for PyUnsafeIterator<'py> {
    type Item = PyResult<Bound<'py, PyAny>>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        unsafe {
            let item = (self.next)(self.ptr);

            if item.is_null() {
                if ffi::PyErr_Occurred().is_null() {
                    return None;
                }

                if ffi::PyErr_ExceptionMatches(ffi::PyExc_StopIteration) != 0 {
                    ffi::PyErr_Clear();
                    return None;
                }

                return Some(Err(PyErr::fetch(self.py)));
            }

            Some(Ok(Bound::from_owned_ptr(self.py, item)))
        }
    }
}
