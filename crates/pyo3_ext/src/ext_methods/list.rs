use pyo3::{
    BoundObject, IntoPyObjectExt, ffi, intern,
    prelude::*,
    types::{PyAny, PyDict, PyList},
};
use tap::prelude::*;

use crate::ext_methods::copy_method;
pub trait PyListExtMethods<'py>: Sized {
    fn clear(&self) -> ();
    fn copy(&self) -> PyResult<Self>;
    fn extend<O: IntoPyObject<'py>>(&self, iterable: O) -> PyResult<()>;
    fn last(&self) -> PyResult<Bound<'py, PyAny>>;
    fn pop(&self, index: usize) -> PyResult<Bound<'py, PyAny>>;
    fn sort_by(&self, key: &Bound<'_, PyAny>, reverse: bool) -> PyResult<()>;
}
impl<'py> PyListExtMethods<'py> for Bound<'py, PyList> {
    fn copy(&self) -> PyResult<Self> {
        copy_method(self)
    }
    fn pop(&self, index: usize) -> PyResult<Bound<'py, PyAny>> {
        let v = self.get_item(index)?;
        self.del_item(index)?;
        Ok(v)
    }
    fn clear(&self) {
        unsafe { ffi::PyList_Clear(self.as_ptr()) };
    }

    fn extend<O: IntoPyObject<'py>>(&self, iterable: O) -> PyResult<()> {
        let py = self.py();
        let out = iterable
            .into_pyobject_or_pyerr(py)?
            .as_borrowed()
            .as_ptr()
            .pipe(|iterable| unsafe { ffi::PyList_Extend(self.as_ptr(), iterable) });
        match out {
            0 => Ok(()),
            -1 => Err(PyErr::fetch(py)),
            _ => unreachable!(),
        }
    }
    fn last(&self) -> PyResult<Bound<'py, PyAny>> {
        self.as_any().get_item(-1)
    }

    fn sort_by(&self, key: &Bound<'_, PyAny>, reverse: bool) -> PyResult<()> {
        let py = self.py();
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "key"), key)?;
        // Micro-optimization: Don't add an entry to the kwargs dict if reverse is false, since the default value is false.
        if reverse {
            kwargs.set_item(intern!(py, "reverse"), true)?;
        }
        self.call_method(intern!(py, "sort"), (), Some(&kwargs))?;
        Ok(())
    }
}
