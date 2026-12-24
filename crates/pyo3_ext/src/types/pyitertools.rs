use derive_more::{Deref, DerefMut};
use pyo3::{
    PyTypeInfo, ffi,
    prelude::*,
    types::{PyInt, PyIterator},
};
use tap::Pipe;

use crate::{pylibs::registery, pyobject_native_type_named, types::false_and_write};
/// Type representing the `itertools.repeat` iterator.
#[derive(Deref, DerefMut)]
#[repr(transparent)]
pub struct PyRepeat(PyIterator);
pyobject_native_type_named!(PyRepeat);
unsafe impl PyTypeInfo for PyRepeat {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::itertools::REPEAT.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        object
            .is_instance(&Self::type_object(object.py()).into_any())
            .unwrap_or_else(|err| false_and_write(err, object))
    }
}
impl PyRepeat {
    #[inline(always)]
    pub fn new<'py>(
        obj: &Bound<'py, PyAny>,
        n: Option<&Bound<'py, PyInt>>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = obj.py();
        Self::type_object(py)
            .pipe(|func| match n {
                Some(n) => func.call1((obj, n)),
                None => func.call1((obj,)),
            })
            .map(|obj| unsafe { obj.cast_into_unchecked::<Self>() })
    }
}
