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
    types::{Dict, Pair},
};

pub trait DictLocked: CollectionLocked<T = Dict<<Self as CollectionLocked>::C>> {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = value.py();
        self.read(py).data.bind(py).contains(value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read(py).copy(py)?.conv::<Self>().init().into_bound(py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.read(key.py()).get_item(key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut slf = self.write(key.py());
        slf.data.bind(key.py()).as_any().del_item(key)?;
        slf.list.remove(key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let mut slf = self.write(py);
        if slf.data.bind(py).insert(&key, value)? {
            slf.list.append(key)?;
        }
        Ok(())
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let mut new = self.read(py).copy(value.py())?;
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(&mut new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let slf = self.read(py);
        let mut new = slf.list.new_empty(py).into_collection::<PyDict>(py);
        IntoDict::to_dict::<Self>(value)?
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(&mut new)?;
        slf.data
            .bind(py)
            .clone()
            .pipe(Some)
            .conv::<IntoDict>()
            .extend_into(&mut new)?;
        new.conv::<Self>().init().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        let mut slf = self.write(py);
        slf.data.bind(py).clear();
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
            .bind(py)
            .try_pop(key)?
            .map(|out| {
                slf.list.remove(key)?;
                PyResult::Ok(out)
            })
            .transpose()?
            .or(default)
            .ok_or_else(|| key.clone().unbind())
            .map_err(PyKeyError::new_err)
    }
    fn popitem<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let mut slf = self.write(py);
        if slf.data.bind(py).is_empty() {
            let msg = "popitem(): dictionary is empty";
            Err(PyKeyError::new_err(msg))
        } else {
            let key = slf.list.pop(py, index)?;
            let value = slf.data.bind(py).pop(&key)?;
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
        let (inserted, value) = slf.data.bind(py).set_default_with_result(&key, default)?;
        if inserted {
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
        IntoDict::try_new::<Self>(m, kwargs)?.extend_into(&mut self.write(py))
    }
}
impl<T: CollectionLocked<T = Dict<<T as CollectionLocked>::C>>> DictLocked for T {}
