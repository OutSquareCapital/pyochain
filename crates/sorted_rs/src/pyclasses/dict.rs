use pyo3::{
    exceptions::PyKeyError,
    prelude::*,
    types::{PyDict, PyMapping},
};
use pyo3_ext::prelude::*;
use tap::prelude::*;

use crate::{
    errors,
    extend::IntoDict,
    pyclasses::CollectionLocked,
    table::{Entry, PyHashTable},
    types::{Dict, Pair},
};

pub trait DictLocked: CollectionLocked<T = Dict<<Self as CollectionLocked>::C>> {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.read(value.py()).data.contains(value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read(py).copy(py).conv::<Self>().init().into_bound(py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.read(key.py()).get_item(key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut slf = self.write(key.py());
        slf.data.pop(key)?;
        slf.list.remove(key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let mut slf = self.write(py);
        if let Some(key) = slf.data.insert(py, Entry::try_from((key, value))?)? {
            slf.list.append(key)?;
        }
        Ok(())
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let mut new = self.read(py).copy(py);
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(py, &mut new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let slf = self.read(py);
        let mut new = Dict::new(slf.list.new_empty(py), PyHashTable::new());
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(py, &mut new)?;
        slf.data
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(py, &mut new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        let mut slf = self.write(py);
        slf.data.clear();
        slf.list.clear();
    }
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let mut slf = self.write(py);
        slf.data
            .try_pop(key)?
            .map(|out| {
                slf.list.remove(key)?;
                PyResult::Ok(out.into_bound(py))
            })
            .transpose()?
            .or(default)
            .ok_or_else(|| PyKeyError::missing(key))
    }
    fn popitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let mut slf = self.write(py);
        if slf.data.is_empty() {
            let msg = "popitem(): dictionary is empty";
            Err(PyKeyError::new_err(msg))
        } else {
            let key = slf.list.pop(py, index)?;
            let value = slf.data.pop(&key)?.into_bound(py);
            Ok((key, value))
        }
    }
    fn peekitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let slf = self.read(py);
        let key = slf
            .list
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
        let mut slf = self.write(py);
        let (new_key, value) = default
            .unwrap_or_else(|| py.None().into_bound(py))
            .pipe(|default| Entry::try_from((key, default)))
            .and_then(|entry| slf.data.set_default(py, entry))?;
        if let Some(key) = new_key {
            slf.list.append(key)?;
        }
        Ok(Some(value))
    }
    fn update(
        &self,
        m: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let py = m.py();
        IntoDict::try_new::<Self>(m, kwargs)?.extend_into(py, &mut self.write(py))
    }
}
impl<T: CollectionLocked<T = Dict<<T as CollectionLocked>::C>>> DictLocked for T {}
