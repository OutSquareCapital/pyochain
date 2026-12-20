use pyo3::{
    exceptions::PyKeyError,
    prelude::*,
    types::{PyDict, PyMapping},
};
use pyo3_ext::prelude::*;
use std::borrow::Borrow;
use tap::prelude::*;

use crate::{
    core::Inner,
    errors,
    extend::IntoDict,
    item::KeyFunc,
    pyclasses::CollectionLocked,
    table::{Entry, PyHashTable},
    types::{Dict, Pair},
};

pub trait DictLocked: CollectionLocked<T = PyHashTable<Py<PyAny>>> {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().read(value.py()).data.contains(value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref().copy(py).conv::<Self>().init().into_bound(py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().get_item(key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let slf = self.as_ref();
        let mut inner = slf.write(key.py());
        inner.data.pop(key)?;
        inner.list.remove(slf.func.call_on(key)?.borrow(), key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let slf = self.as_ref();
        let entry = Entry::try_from((key, value))?;
        let mut inner = slf.write(py);
        if let Some(key) = inner.data.insert(py, entry)? {
            slf.func
                .val_to_item(key)
                .and_then(|item| inner.list.append(py, item))?;
        }
        Ok(())
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let new = self.as_ref().copy(py);
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(py, &new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let slf = self.as_ref();
        let new = Dict::new(slf.func.clone_ref(py), Inner::empty());
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(py, &new)?;
        slf.read(py)
            .data
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(py, &new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        self.as_ref().write(py).clear();
    }
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let slf = self.as_ref();
        let mut inner = slf.write(py);
        inner
            .data
            .try_pop(key)?
            .map(|out| {
                inner.list.remove(slf.func.call_on(key)?.borrow(), key)?;
                PyResult::Ok(out.into_bound(py))
            })
            .transpose()?
            .or(default)
            .ok_or_else(|| PyKeyError::missing(key))
    }
    fn popitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let mut inner = self.as_ref().write(py);
        if inner.data.is_empty() {
            let msg = "popitem(): dictionary is empty";
            Err(PyKeyError::new_err(msg))
        } else {
            let key = inner.list.pop(py, index)?;
            let value = inner.data.pop(&key)?.into_bound(py);
            Ok((key, value))
        }
    }
    fn peekitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let inner = self.as_ref().read(py);
        let key = inner
            .list
            .get_item(py, index)
            .ok_or_else(errors::out_of_range)?;
        inner.data.get(&key).map(|value| (key, value))
    }
    fn setdefault<'py>(
        &self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = key.py();
        let slf = self.as_ref();
        let entry = default
            .unwrap_or_else(|| py.None().into_bound(py))
            .pipe(|default| Entry::try_from((key, default)))?;
        let mut inner = slf.write(py);
        let (new_key, value) = inner.data.set_default(py, entry)?;
        if let Some(key) = new_key {
            slf.func
                .val_to_item(key)
                .and_then(|item| inner.list.append(py, item))?;
        }
        Ok(Some(value))
    }
    fn update(
        &self,
        m: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        IntoDict::try_new::<Self>(m, kwargs)?.extend_into(m.py(), self.as_ref())
    }
}
impl<T: CollectionLocked<T = PyHashTable<Py<PyAny>>>> DictLocked for T {}
