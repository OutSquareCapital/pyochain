use itertools::Itertools;
use pyo3::{
    exceptions::PyKeyError,
    prelude::*,
    types::{PyDict, PyMapping},
};
use pyo3_ext::prelude::*;
use pyo3_ext::types::DictItem;
use pyochain_macros::{try_cast, try_cast_into};
use tap::prelude::*;

use crate::{
    ChunksByVal, List,
    chunks::Chunks,
    errors,
    list_update::IntoList,
    types::{Dict, Pair},
};

impl Dict<ChunksByVal> {
    #[must_use]
    pub fn empty(py: Python<'_>) -> Self {
        Self::new(List::default(), PyDict::new(py).unbind())
    }
    pub fn from_keys<'py>(
        iterable: &Bound<'py, PyAny>,
        value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let py = iterable.py();
        let value = value.unwrap_or_else(|| py.None().into_bound(py));
        iterable
            .try_iter()?
            .map(|key| Ok((key?, value.clone())))
            .pipe(|v| Self::empty(py).copy_from_iter(py, v))
    }
}
impl<C: Chunks> Dict<C> {
    pub fn or(&self, value: &Bound<'_, PyMapping>) -> PyResult<Self> {
        let py = value.py();
        let dict = self.data.bind(py).as_any();
        self.chunks
            .values()
            .iter()
            .map(|x| x.clone_ref(py).into_bound(py))
            .map(|key| dict.get_item(&key).map(|value| (key, value)))
            .chain(value.items_view()?.iter())
            .pipe(|x| self.copy_from_iter(py, x))
    }

    pub fn ror(&self, value: &Bound<'_, PyMapping>) -> PyResult<Self> {
        let py = value.py();
        let dict = self.data.bind(py).as_any();
        value
            .items_view()?
            .iter()
            .chain(
                self.chunks
                    .values()
                    .iter()
                    .map(|x| x.clone_ref(py).into_bound(py))
                    .map(|key| dict.get_item(&key).map(|value| (key, value))),
            )
            .pipe(|x| self.copy_from_iter(py, x))
    }
    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        Self::new(self.list.clone_ref(py), self.data.bind(py).copy()?.unbind()).pipe(Ok)
    }
    pub fn get_item<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(key.py()).as_any().get_item(key)
    }
    pub fn set_item(&mut self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = key.py();
        let dict = self.data.bind(py);
        if !dict.contains(&key)? {
            self.list.append(key.clone())?;
        }
        dict.set_item(key, value)
    }
    pub fn peekitem<'py>(
        &mut self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let key = self
            .list
            .get_item(py, index)
            .ok_or_else(errors::out_of_range)?;
        self.get_item(&key).map(|value| (key, value))
    }
    pub fn setdefault<'py>(
        &mut self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = key.py();
        let dict = self.data.bind(py);
        if dict.contains(&key)? {
            dict.as_any().get_item(&key).map(Some)
        } else {
            dict.set_item(&key, &default)?;
            self.list.append(key)?;
            Ok(default)
        }
    }
    pub fn contains(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.data.bind(value.py()).contains(value)
    }
    pub fn clear(&mut self, py: Python<'_>) {
        self.data.bind(py).clear();
        self.list.clear();
    }
    pub fn copy_from_iter<'py, I: IntoIterator<Item = PyResult<DictItem<'py>>>>(
        &self,
        py: Python<'py>,
        v: I,
    ) -> PyResult<Self> {
        let inner = PyDict::new(py);
        v.into_iter()
            .map(|res| {
                res.and_then(|(key, value)| {
                    // A key already in the dict only has its value replaced: keep each key once.
                    let len = inner.len();
                    inner.set_item(&key, &value)?;
                    (inner.len() > len).then(|| key.unbind()).pipe(Ok)
                })
            })
            .flatten_ok()
            .collect::<PyResult<Vec<_>>>()?
            .conv::<IntoList>()
            .into_new_list(py, &self.list)
            .map(|list| Self::new(list, inner.unbind()))
    }

    pub fn del_item(&mut self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        self.data.bind(key.py()).as_any().del_item(key)?;
        self.list.remove(key)
    }
    pub fn popitem<'py>(
        &mut self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<Pair<Bound<'py, PyAny>>> {
        let dict = self.data.bind(py);
        if dict.is_empty() {
            let msg = "popitem(): dictionary is empty";
            Err(PyKeyError::new_err(msg))
        } else {
            let key = self.list.pop(py, index)?;
            let value = dict.pop_or_err(&key).into_pyresult()?;
            Ok((key, value))
        }
    }
    pub fn pop<'py>(
        &mut self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let dict = self.data.bind(py);
        if dict.contains(key)? {
            self.list.remove(key)?;
            dict.pop_or_err(key).into_pyresult()
        } else {
            default.ok_or_else(|| PyKeyError::new_err(key.to_string()))
        }
    }
    #[inline]
    pub fn update(
        &mut self,
        m: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let py = m.py();
        let inner = self.data.bind(py);
        if inner.is_empty() {
            try_cast! {
                    match m {
                        Some(CaseExact::PyDict(d)) => inner.update(d.as_mapping())?,
                        Some(Case::PyMapping(m)) => inner.update(m)?,
                        Some(iterable) => inner.update_from_sequence(&iterable)?,
                        None => {}
                }
            }
            if let Some(kw) = kwargs {
                inner.update(kw.as_mapping())?;
            }
            inner
                .keys()
                .iter_py()
                .unbind()
                .conv::<IntoList>()
                .extend_into(py, &mut self.list)
        } else {
            let pairs = try_cast_into! {
                match (m, kwargs) {
                    (Some(CaseExact::PyDict(d)), None) => d,
                    (Some(CaseExact::PyDict(d)), Some(kw)) => {
                        let d = d.copy()?;
                        d.update(kw.as_mapping())?;
                        d
                    }
                    (Some(Case::PyMapping(m)), None) => PyDict::from_mapping(m)?,
                    (Some(Case::PyMapping(m)), Some(kw)) => {
                        let d = PyDict::from_mapping(m)?;
                        d.update(kw.as_mapping())?;
                        d
                    }
                    (Some(iterable), Some(kw)) => {
                        let d = PyDict::from_sequence(&iterable)?;
                        d.update(kw.as_mapping())?;
                        d
                    }
                    (Some(iterable), None) => PyDict::from_sequence(&iterable)?,
                    (None, Some(kw)) => kw,
                    (None, None) => PyDict::new(py),
                }
            };
            if (10 * pairs.len()) > inner.len() {
                inner.update(pairs.as_mapping())?;
                self.list.clear();
                inner
                    .keys()
                    .iter_py()
                    .unbind()
                    .conv::<IntoList>()
                    .extend_into(py, &mut self.list)
            } else {
                pairs.keys_view().iter_py().try_for_each(|key| {
                    let k = key?;
                    let new = pairs.as_any().get_item(&k)?;
                    self.set_item(k, new)
                })
            }
        }
    }
}
