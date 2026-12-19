use pyo3::{
    exceptions::PyKeyError,
    prelude::*,
    types::{PyDict, PyMapping},
};
use pyo3_ext::prelude::*;
use std::borrow::Borrow;
use tap::prelude::*;

use crate::{
    RawList, errors,
    extend::IntoDict,
    item::KeyFunc,
    pyclasses::CollectionLocked,
    types::{Dict, Pair},
};

pub trait DictLocked: CollectionLocked<T = Py<PyDict>> {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().data.bind(value.py()).contains(value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref().copy(py)?.conv::<Self>().init().into_bound(py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().get_item(key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let slf = self.as_ref();
        let mut list = slf.write(py);
        slf.data.bind(py).as_any().del_item(key)?;
        list.remove(slf.func.call_on(key)?.borrow(), key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let slf = self.as_ref();
        let mut list = slf.write(py);
        if slf.data.bind(py).insert(&key, value)? {
            slf.func
                .val_to_item(key)
                .and_then(|item| list.append(py, item))?;
        }
        Ok(())
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let new = self.as_ref().copy(py)?;
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(&new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let slf = self.as_ref();
        let new = Dict::new(
            slf.func.clone_ref(py),
            RawList::new(),
            PyDict::new_empty(py),
        );
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(&new)?;
        slf.data
            .bind(py)
            .clone()
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(&new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        self.as_ref().data.bind(py).clear();
        self.as_ref().write(py).clear();
    }
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let slf = self.as_ref();
        slf.data
            .bind(py)
            .try_pop(key)?
            .map(|out| {
                slf.write(py).remove(slf.func.call_on(key)?.borrow(), key)?;
                PyResult::Ok(out)
            })
            .transpose()?
            .or(default)
            .ok_or_else(|| PyKeyError::missing(key))
    }
    fn popitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let slf = self.as_ref();
        let mut list = slf.write(py);
        if slf.data.bind(py).is_empty() {
            let msg = "popitem(): dictionary is empty";
            Err(PyKeyError::new_err(msg))
        } else {
            let key = list.pop(py, index)?;
            let value = slf.data.bind(py).pop(&key)?;
            Ok((key, value))
        }
    }
    fn peekitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let slf = self.as_ref();
        let key = slf
            .read(py)
            .get_item(py, index)
            .ok_or_else(errors::out_of_range)?;
        slf.get_item(&key).map(|value| (key, value))
    }
    fn setdefault<'py>(
        &self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = key.py();
        let slf = self.as_ref();
        let mut list = slf.write(py);
        let (inserted, value) = slf.data.bind(py).set_default_with_result(&key, default)?;
        if inserted {
            slf.func
                .val_to_item(key)
                .and_then(|item| list.append(py, item))?;
        }
        Ok(Some(value))
    }
    fn update(
        &self,
        m: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        IntoDict::try_new::<Self>(m, kwargs)?.extend_into(self.as_ref())
    }
}
impl<T: CollectionLocked<T = Py<PyDict>>> DictLocked for T {}
