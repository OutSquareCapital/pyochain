use crate::{pylibs::abc, types};
use pyo3::{
    PyClass, PyTypeInfo,
    exceptions::PyTypeError,
    ffi,
    prelude::*,
    types::{PyIterator, PyType},
};

/// All ABCs have a `register` method that can be used to register a type as a virtual subclass of the ABC.\
/// This trait factorize the implementation for all ABCs.\
/// The behaviour is strictly identical to what's already available for `pyo3::types::PySequence` for example.
pub trait ABCMethods<'py>: PyTypeInfo {
    fn register<T: PyTypeInfo>(py: Python<'_>) -> PyResult<()> {
        abc::register(&Self::type_object(py), &T::type_object(py))
    }
}

impl ABCMethods<'_> for types::PyMutableSequence {}
impl ABCMethods<'_> for types::PyAbstractSet {}
impl ABCMethods<'_> for types::PyIterable {}
impl ABCMethods<'_> for types::PyMutableSet {}
impl ABCMethods<'_> for PyIterator {}
impl ABCMethods<'_> for types::PyMappingView {}
impl ABCMethods<'_> for types::PySized {}
impl ABCMethods<'_> for types::PyContainer {}
impl ABCMethods<'_> for types::PyCollection {}
impl ABCMethods<'_> for types::PyReversible {}
impl ABCMethods<'_> for types::PyMutableMapping {}
impl ABCMethods<'_> for types::PyKeysView {}
impl ABCMethods<'_> for types::PyValuesView {}
impl ABCMethods<'_> for types::PyItemsView {}
pub trait VirtualSubclass: PyClass {
    /// Switch `Self` to the `ABCMeta` metaclass. Idempotent.
    ///
    /// Pyo3 classes can't use the `ABCMeta` metaclass (<https://github.com/PyO3/pyo3/issues/5958>),
    /// so this is done after the fact.\
    /// Afterwards, `Self` can be used with [`ABCMethods::register`], and `isinstance`/`issubclass` against `Self`
    /// also follow the registrations of its real subclasses.
    ///
    /// # Constraint
    /// Call it only once every pyclass that extends `Self` has been created:
    /// creating one afterwards warns on Python 3.13 and fails on 3.14+.
    ///
    /// # Errors
    /// `TypeError` if the metaclass of `Self` is neither `type` nor `ABCMeta`.
    fn into_abc(py: Python<'_>) -> PyResult<()> {
        let cls = Self::type_object(py);
        let meta = abc::meta(py);
        let current = cls.get_type();
        // First call for `Self`: pyo3 created it with `type` as metaclass, which only looks at the MRO.
        if current.is(PyType::type_object(py)) {
            // Replace the metaclass in place (what the `Py_SET_TYPE` C macro does).
            // Sound because `ABCMeta` has the same memory layout as `type`.
            // `type` is immortal, so the old metaclass needs no decref.
            unsafe {
                ffi::Py_INCREF(meta.as_ptr());
                (*cls.as_ptr()).ob_type = meta.as_type_ptr();
            }
            // What `ABCMeta.__new__` would have done at class creation: registry, caches, `__abstractmethods__`.
            abc::init(&cls)
        // Already switched by a previous call.
        } else if current.is(meta) {
            Ok(())
        } else {
            let msg = format!("{} metaclass is neither `type` nor `ABCMeta`", cls.name()?);
            Err(PyTypeError::new_err(msg))
        }
    }
}
