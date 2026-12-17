use std::hint::unreachable_unchecked;

use derive_new::new;
use pyo3::{
    IntoPyObjectExt, PyTypeInfo,
    call::PyCallArgs,
    exceptions::PyKeyError,
    ffi, intern,
    prelude::*,
    sync::critical_section,
    types::{PyDict, PyDictItems, PyDictKeys, PyDictValues, PyMapping, PyTuple},
};

use crate::ext_methods::exceptions::KeyErrorExt;

pub trait PyDictExtConstructors: PyTypeInfo {
    fn from_keys<'py, T: PyTypeInfo>(keys: &Bound<'py, T>) -> PyResult<Bound<'py, Self>>;
    fn from_keys_with_default<'py, T: PyTypeInfo>(
        keys: &Bound<'py, T>,
        value: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>>;
    fn from_mapping<'py>(mapping: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>>;
}
impl PyDictExtConstructors for PyDict {
    fn from_keys<'py, T: PyTypeInfo>(keys: &Bound<'py, T>) -> PyResult<Bound<'py, Self>> {
        fromkeys(keys.py(), (keys,))
    }
    fn from_keys_with_default<'py, T: PyTypeInfo>(
        keys: &Bound<'py, T>,
        value: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        fromkeys(keys.py(), (keys, value))
    }
    fn from_mapping<'py>(mapping: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let dict = PyDict::new(mapping.py());
        dict.update(mapping).map(|()| dict)
    }
}
#[inline(always)]
fn fromkeys<'py, A: PyCallArgs<'py>>(py: Python<'py>, args: A) -> PyResult<Bound<'py, PyDict>> {
    PyDict::type_object(py)
        .call_method1(intern!(py, "fromkeys"), args)
        .map(|x| unsafe { x.cast_into_unchecked::<PyDict>() })
}
#[allow(unused)]
pub trait PyDictExtMethods<'py>: Sized {
    /// Return a view of the dictionnary items, just like calling `dict.items()` in Python
    fn items_view(&self) -> Bound<'py, PyDictItems>;
    /// Return a view of the dictionnary keys, just like calling `dict.keys()` in Python
    fn keys_view(&self) -> Bound<'py, PyDictKeys>;
    /// Return a view of the dictionnary values, just like calling `dict.values()` in Python
    fn values_view(&self) -> Bound<'py, PyDictValues>;
    /// Remove *key* from the dictionary, and optionally return the removed value.\
    /// Do not raise `KeyError` if the *key* is missing (unlike calling `.call_method1("pop", key)`).\
    /// If the *key* is present, set *result to a new reference to the removed value if result is not NULL, and return `Some(value)`.\
    /// If the *key* is missing, return `None`.
    fn try_pop(&self, key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>>;
    /// Remove *key* from the dictionary, and return the removed value.\
    /// Raise `KeyError` if the *key* is missing, just like python's `dict.pop(key)` method.\
    #[inline]
    fn pop(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.try_pop(key)?.ok_or_else(|| PyKeyError::missing(key))
    }
    fn popitem(&self) -> PyResult<Bound<'py, PyTuple>>;
    fn update_from_sequence<T>(&self, seq: &Bound<'py, T>) -> PyResult<()>;
    /// Insert the item into the dict, returning whether its key was newly inserted.
    fn insert<K: IntoPyObject<'py>, V: IntoPyObject<'py>>(
        &self,
        key: K,
        value: V,
    ) -> PyResult<bool>;
    fn iter_keys(&self) -> DictKeys<'py>;
    fn get_item_or_err<K: IntoPyObject<'py>>(&self, key: K) -> PyResult<Bound<'py, PyAny>>;
}
impl<'py> PyDictExtMethods<'py> for Bound<'py, PyDict> {
    fn items_view(&self) -> Bound<'py, PyDictItems> {
        unsafe {
            self.call_method0(intern!(self.py(), "items"))
                .unwrap_unchecked()
                .cast_into_unchecked::<PyDictItems>()
        }
    }
    fn keys_view(&self) -> Bound<'py, PyDictKeys> {
        unsafe {
            self.call_method0(intern!(self.py(), "keys"))
                .unwrap_unchecked()
                .cast_into_unchecked::<PyDictKeys>()
        }
    }
    fn values_view(&self) -> Bound<'py, PyDictValues> {
        unsafe {
            self.call_method0(intern!(self.py(), "values"))
                .unwrap_unchecked()
                .cast_into_unchecked::<PyDictValues>()
        }
    }
    #[inline]
    fn try_pop(&self, key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let mut result = core::ptr::null_mut();
        match unsafe { ffi::PyDict_Pop(self.as_ptr(), key.as_ptr(), &raw mut result) } {
            1 => Ok(Some(unsafe { Bound::from_owned_ptr(self.py(), result) })),
            0 => Ok(None),
            -1 => Err(PyErr::fetch(self.py())),
            _ => unsafe { unreachable_unchecked() },
        }
    }
    fn popitem(&self) -> PyResult<Bound<'py, PyTuple>> {
        self.call_method0(intern!(self.py(), "popitem"))
            .map(|x| unsafe { x.cast_into_unchecked::<PyTuple>() })
    }

    fn update_from_sequence<T>(&self, seq: &Bound<'py, T>) -> PyResult<()> {
        match unsafe { ffi::PyDict_MergeFromSeq2(self.as_ptr(), seq.as_ptr(), 1) } {
            0 => Ok(()),
            // Return code is -1 here, hence error
            _ => Err(PyErr::fetch(seq.py())),
        }
    }
    fn insert<K: IntoPyObject<'py>, V: IntoPyObject<'py>>(
        &self,
        key: K,
        value: V,
    ) -> PyResult<bool> {
        let len = self.len();
        self.set_item(key, value)?;
        Ok(self.len() > len)
    }
    fn iter_keys(&self) -> DictKeys<'py> {
        DictKeys::new(self.clone(), self.len())
    }
    #[inline(always)]
    fn get_item_or_err<K: IntoPyObject<'py>>(&self, key: K) -> PyResult<Bound<'py, PyAny>> {
        match self.get_item(&key) {
            Ok(Some(value)) => Ok(value),
            Ok(None) => key.into_py_any(self.py()).and_then(PyKeyError::new_err),
            Err(e) => Err(e),
        }
    }
}
#[derive(new)]
pub struct DictKeys<'py> {
    dict: Bound<'py, PyDict>,
    #[new(default)]
    pos: ffi::Py_ssize_t,
    remaining: usize,
}
impl<'py> Iterator for DictKeys<'py> {
    type Item = Bound<'py, PyAny>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        critical_section::with_critical_section(&self.dict, || {
            let mut key = core::ptr::null_mut();
            match unsafe {
                ffi::PyDict_Next(
                    self.dict.as_ptr(),
                    &raw mut self.pos,
                    &raw mut key,
                    core::ptr::null_mut(),
                )
            } {
                1 => Some(unsafe { Bound::from_borrowed_ptr(self.dict.py(), key) }),
                0 => None,
                _ => unsafe { unreachable_unchecked() },
            }
        })
        .inspect(|_| self.remaining = self.remaining.saturating_sub(1))
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, None)
    }
}
