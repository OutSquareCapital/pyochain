use pyo3::{
    PyTypeInfo, ffi, intern,
    prelude::*,
    types::{PyInt, PyIterator},
};

use crate::{
    ext_methods::enums::BoundedEnum, pylibs::registery, pyobject_native_type_named,
    types::false_and_write,
};
/// Type representing the `collections.deque` class.
#[repr(transparent)]
pub struct PyDeque(PyAny);
pyobject_native_type_named!(PyDeque);
unsafe impl PyTypeInfo for PyDeque {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::DEQUE.type_object_raw(py)
    }
    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        object
            .is_instance(&Self::type_object(object.py()).into_any())
            .unwrap_or_else(|err| false_and_write(err, object))
    }
}

impl PyDeque {
    #[inline]
    pub fn new<'py>(
        iterable: impl IntoPyObject<'py>,
        maxlen: Option<Bound<'py, PyInt>>,
    ) -> PyResult<Bound<'py, Self>> {
        Self::type_object(maxlen.py())
            .call1((iterable, maxlen))
            .map(|x| unsafe { x.cast_into_unchecked::<Self>() })
    }
}
pub trait PyDequeMethods<'py> {
    fn append(&self, x: Bound<'_, PyAny>) -> PyResult<()>;
    fn append_left(&self, x: Bound<'_, PyAny>) -> PyResult<()>;
    fn extend(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()>;
    fn clear(&self) -> PyResult<()>;
    fn extend_left(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()>;
    fn rotate(&self, n: isize) -> PyResult<()>;
    fn insert(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()>;
    fn pop(&self) -> PyResult<Bound<'py, PyAny>>;
    fn remove(&self, value: Bound<'_, PyAny>) -> PyResult<()>;
    fn reversed(&self) -> PyResult<Bound<'py, PyIterator>>;
}
impl<'py> PyDequeMethods<'py> for Bound<'py, PyDeque> {
    fn append(&self, x: Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "append"), (x,))?;
        Ok(())
    }

    fn append_left(&self, x: Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "appendleft"), (x,))?;
        Ok(())
    }

    fn extend(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "extend"), (iterable,))?;
        Ok(())
    }

    fn clear(&self) -> PyResult<()> {
        self.call_method0(intern!(self.py(), "clear"))?;
        Ok(())
    }

    fn extend_left(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "extendleft"), (iterable,))?;
        Ok(())
    }

    fn rotate(&self, n: isize) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "rotate"), (n,))?;
        Ok(())
    }

    fn insert(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "insert"), (index, value))?;
        Ok(())
    }
    fn pop(&self) -> PyResult<Bound<'py, PyAny>> {
        self.call_method0(intern!(self.py(), "pop"))
    }
    fn remove(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(value.py(), "remove"), (value,))?;
        Ok(())
    }
    fn reversed(&self) -> PyResult<Bound<'py, PyIterator>> {
        self.call_method0(intern!(self.py(), "__reversed__"))
            .map(|x| unsafe { x.cast_into_unchecked::<PyIterator>() })
    }
}
