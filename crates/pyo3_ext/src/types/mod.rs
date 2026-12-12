use crate::{pylibs::registery, pyobject_native_type_named};
use either::Either;
mod deque;
pub mod pyitertools;
pub use deque::{PyDeque, PyDequeMethods};
use pyo3::{
    PyClass, PyTypeCheck, PyTypeInfo, ffi, intern,
    prelude::*,
    pyclass::boolean_struct,
    types::{
        PyDict, PyDictItems, PyDictKeys, PyDictValues, PyFrozenSet, PyInt, PyList,
        PyNotImplemented, PySet, PySlice,
    },
};
/// Return type from python comparison dunders, returning either `T` in case of success, or `NotImplemented`.
pub type PyCmpOut<'py, T> = PyResult<Either<T, Bound<'py, PyNotImplemented>>>;
pub type BoundedEither<'py, T, U> = Either<Bound<'py, T>, Bound<'py, U>>;
/// <https://docs.python.org/3/c-api/unicode.html#c.PyUnicode_1BYTE_DATA>
pub enum UnicodeByteKind {
    One = 1,
    Two = 2,
    Four = 4,
}

/// Type representing the `typing.SupportsIndex` protocol.
#[repr(transparent)]
pub struct PySupportsIndex(PyAny);
pyobject_native_type_named!(PySupportsIndex);
unsafe impl PyTypeInfo for PySupportsIndex {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::typing::SUPPORTS_INDEX.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        let py = object.py();
        object
            .hasattr(intern!(py, "__index__"))
            .unwrap_or_else(|err| false_and_write(err, object))
            || object
                .is_instance(&Self::type_object(py).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
#[repr(transparent)]
pub struct PyMappingView(PyAny);
pyobject_native_type_named!(PyMappingView);
unsafe impl PyTypeInfo for PyMappingView {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::MAPPING_VIEW.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        let py = object.py();
        PyDictItems::is_type_of(object)
            || PyDictKeys::is_type_of(object)
            || object
                .is_instance(&Self::type_object(py).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}

#[repr(transparent)]
pub struct PyMutableMapping(PyAny);
pyobject_native_type_named!(PyMutableMapping);
unsafe impl PyTypeInfo for PyMutableMapping {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::MUTABLE_MAPPING.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PyDict::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}

#[repr(transparent)]
pub struct PyKeysView(PyAny);
pyobject_native_type_named!(PyKeysView);
unsafe impl PyTypeInfo for PyKeysView {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::KEYS_VIEW.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PyDictKeys::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
/// Key-value pair type from a Python `Mapping`
pub type DictItem<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);
pub trait ItemsViewMethods<'py> {
    fn iter(&self) -> impl Iterator<Item = PyResult<DictItem<'py>>>;
}
impl<'py> ItemsViewMethods<'py> for Bound<'py, PyItemsView> {
    fn iter(&self) -> impl Iterator<Item = PyResult<DictItem<'py>>> {
        self.try_iter()
            .expect("an ItemsView should always be iterable")
            .map(|iter| iter?.extract::<DictItem>())
    }
}
#[repr(transparent)]
pub struct PyValuesView(PyAny);
pyobject_native_type_named!(PyValuesView);
unsafe impl PyTypeInfo for PyValuesView {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::VALUES_VIEW.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PyDictValues::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}

#[repr(transparent)]
pub struct PyItemsView(PyAny);
pyobject_native_type_named!(PyItemsView);
unsafe impl PyTypeInfo for PyItemsView {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::ITEMS_VIEW.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PyDictItems::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
pub trait PySupportsIndexMethods<'py> {
    fn index(&self) -> PyResult<Bound<'py, PyInt>>;
}
impl<'py> PySupportsIndexMethods<'py> for Bound<'py, PySupportsIndex> {
    fn index(&self) -> PyResult<Bound<'py, PyInt>> {
        self.call_method0(intern!(self.py(), "__index__"))
            .map(|x| unsafe { x.cast_into_unchecked::<PyInt>() })
    }
}
/// Type representing the `collections.abc.Iterable` abstract base class.
#[repr(transparent)]
pub struct PyIterable(PyAny);
pyobject_native_type_named!(PyIterable);
unsafe impl PyTypeInfo for PyIterable {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::ITERABLE.type_object_raw(py)
    }
    // NOTE: Even if `PySequence_Check` won't return always return `True` on `isinstance(x, Iterable)` (e.g for `__getitem__`-only objects),\
    // not using it here would mean runtime errors on objects that are perfectly valid when calling `try_iter()` on them.
    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        unsafe { (*(*object.as_ptr()).ob_type).tp_iter }.is_some()
            || unsafe { ffi::PySequence_Check(object.as_ptr()) != 0 }
    }
}
#[repr(transparent)]
pub struct PySized(PyAny);
pyobject_native_type_named!(PySized);
unsafe impl PyTypeInfo for PySized {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::SIZED.type_object_raw(py)
    }
    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        let py = object.py();
        object
            .hasattr(intern!(py, "__len__"))
            .unwrap_or_else(|err| false_and_write(err, object))
            || object
                .is_instance(&Self::type_object(py).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
#[repr(transparent)]
pub struct PyContainer(PyAny);
pyobject_native_type_named!(PyContainer);
unsafe impl PyTypeInfo for PyContainer {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::CONTAINER.type_object_raw(py)
    }
    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        let py = object.py();
        object
            .hasattr(intern!(py, "__contains__"))
            .unwrap_or_else(|err| false_and_write(err, object))
            || object
                .is_instance(&Self::type_object(py).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}

#[repr(transparent)]
pub struct PyCollection(PyAny);
pyobject_native_type_named!(PyCollection);
unsafe impl PyTypeInfo for PyCollection {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::COLLECTION.type_object_raw(py)
    }
    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        object
            .is_instance(&Self::type_object(object.py()).into_any())
            .unwrap_or_else(|err| false_and_write(err, object))
    }
}

#[repr(transparent)]
pub struct PyReversible(PyAny);
pyobject_native_type_named!(PyReversible);
unsafe impl PyTypeInfo for PyReversible {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::REVERSIBLE.type_object_raw(py)
    }
    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        object
            .hasattr(intern!(object.py(), "__reversed__"))
            .unwrap_or_else(|err| false_and_write(err, object))
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
/// Type representing the `collections.abc.MutableSequence` abstract base class.
#[repr(transparent)]
pub struct PyMutableSequence(PyAny);
pyobject_native_type_named!(PyMutableSequence);
unsafe impl PyTypeInfo for PyMutableSequence {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::MUTABLE_SEQUENCE.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PyList::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
pub trait PyMutableSequenceMethods<'py> {
    fn set_slice_with_step(
        &self,
        start: isize,
        stop: isize,
        step: isize,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()>;
}
impl<'py> PyMutableSequenceMethods<'py> for Bound<'py, PyMutableSequence> {
    fn set_slice_with_step(
        &self,
        start: isize,
        stop: isize,
        step: isize,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let py = value.py();

        let slice = PySlice::new(py, start, stop, step);
        self.set_item(&slice, value)
    }
}
/// Type representing the `collections.abc.Set` abstract base class.
#[repr(transparent)]
pub struct PyAbstractSet(PyAny);
pyobject_native_type_named!(PyAbstractSet);
unsafe impl PyTypeInfo for PyAbstractSet {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::SET.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PySet::is_type_of(object)
            || PyFrozenSet::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
/// Type representing the `collections.abc.Set` abstract base class.
#[repr(transparent)]
pub struct PyMutableSet(PyAny);
pyobject_native_type_named!(PyMutableSet);
unsafe impl PyTypeInfo for PyMutableSet {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::MUTABLE_SET.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        PySet::is_type_of(object)
            || object
                .is_instance(&Self::type_object(object.py()).into_any())
                .unwrap_or_else(|err| false_and_write(err, object))
    }
}
/// Methods that are supposed to be implemented by subclasses of `collections.abc.MutableSet`.
pub trait PyMutableSetMethods<'py> {
    fn add(&self, value: &Bound<'_, PyAny>) -> PyResult<()>;
    fn discard(&self, value: &Bound<'_, PyAny>) -> PyResult<()>;
}
impl PyMutableSetMethods<'_> for Bound<'_, PyMutableSet> {
    fn add(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "add"), (value,))?;
        Ok(())
    }
    fn discard(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "discard"), (value,))?;
        Ok(())
    }
}

/// Type representing the `collections.abc.Set` abstract base class.
#[repr(transparent)]
pub struct PySupportsItems(PyAny);
pyobject_native_type_named!(PySupportsItems);
unsafe impl PyTypeInfo for PySupportsItems {
    #[inline]
    fn type_object_raw(py: Python<'_>) -> *mut ffi::PyTypeObject {
        registery::collections::abc::SUPPORTS_ITEMS.type_object_raw(py)
    }

    #[inline]
    fn is_type_of(object: &Bound<'_, PyAny>) -> bool {
        object
            .hasattr(intern!(object.py(), "items"))
            .unwrap_or_else(|err| false_and_write(err, object))
    }
}

pub trait PySupportsItemsMethods<'py> {
    fn items(&self) -> PyResult<Bound<'py, PyAbstractSet>>;
}
impl<'py> PySupportsItemsMethods<'py> for Bound<'py, PySupportsItems> {
    fn items(&self) -> PyResult<Bound<'py, PyAbstractSet>> {
        self.call_method0(intern!(self.py(), "items"))
            .and_then(|x| x.cast_into::<PyAbstractSet>().map_err(Into::into))
    }
}
pub(super) fn false_and_write(err: PyErr, object: &Bound<'_, PyAny>) -> bool {
    err.write_unraisable(object.py(), Some(object));
    false
}
/// Trait alias for pyclasses that are `safe`, i.e Frozen + Send + Sync + `PyTypeCheck`.
pub trait PyFrozenClass:
    Send + Sync + PyClass<Frozen = boolean_struct::True> + PyTypeCheck
{
}
impl<T> PyFrozenClass for T where
    T: Send + Sync + PyClass<Frozen = boolean_struct::True> + PyTypeCheck
{
}
