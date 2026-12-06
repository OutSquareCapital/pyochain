use crate::{
    abc,
    collections::sorted::{
        SortedItemsView, SortedKeysView, SortedValuesView,
        views::{
            PySortedViewMethods, SortedByKeyItemsView, SortedByKeyKeysView, SortedByKeyValuesView,
        },
    },
};
use derive_more::Deref;
use parking_lot::RwLock;
use pyo3::{
    prelude::*,
    types::{PyDict, PyMapping},
};
use pyo3_ext::prelude::*;
use pyochain_macros::py_abc;
use sorted_rs::{ChunksByKey, ChunksByVal, pyclasses::DictLocked, types};
use tap::prelude::*;

#[derive(Deref)]
#[pyclass(module = "pyochain.collections._sorted", frozen, generic, extends= abc::PyoMutableMapping, mapping)]
pub struct SortedDict(pub(super) RwLock<types::Dict<ChunksByVal>>);

#[pymethods]
impl SortedDict {
    #[new]
    #[pyo3(signature = (iterable=None, **kwargs))]
    fn py_new(
        iterable: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let mut dict = types::Dict::<ChunksByVal>::empty(iterable.py());
        dict.update(iterable, kwargs)?;
        dict.conv::<Self>().init().pipe(Ok)
    }
}
impl SortedDictMethods for SortedDict {
    type IView = SortedItemsView;
    type KView = SortedKeysView;
    type VView = SortedValuesView;
}
#[derive(Deref)]
#[pyclass(module = "pyochain.collections._sorted", frozen, generic, extends = abc::PyoMutableMapping, mapping)]

pub struct SortedKeyDict(pub(super) RwLock<types::Dict<ChunksByKey>>);

#[pymethods]
impl SortedKeyDict {
    #[new]
    #[pyo3(signature = (key, iterable=None, / , **kwargs))]
    fn py_new(
        key: Bound<'_, PyAny>,
        iterable: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = key.py();
        let mut dict = key
            .unbind()
            .pipe(ChunksByKey::new)
            .pipe(types::ListOfKeys::new)
            .pipe(|list| types::Dict::new(list, PyDict::new(py).unbind()));
        dict.update(iterable, kwargs)?;
        dict.conv::<Self>().init().pipe(Ok)
    }
}
impl SortedDictMethods for SortedKeyDict {
    type IView = SortedByKeyItemsView;
    type KView = SortedByKeyKeysView;
    type VView = SortedByKeyValuesView;
}

#[py_abc(SortedDict, SortedKeyDict)]
pub(super) trait SortedDictMethods: DictLocked {
    type KView: PySortedViewMethods + From<Py<Self>>;
    type VView: PySortedViewMethods + From<Py<Self>>;
    type IView: PySortedViewMethods + From<Py<Self>>;
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        DictLocked::__contains__(self, value)
    }
    #[getter]
    fn get_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        DictLocked::get_dict(self, py)
    }
    fn keys(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self::KView>> {
        let py = slf.py();
        slf.unbind().conv::<Self::KView>().into_bound(py)
    }
    fn items(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self::IView>> {
        let py = slf.py();
        slf.unbind().conv::<Self::IView>().into_bound(py)
    }
    fn values(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self::VView>> {
        let py = slf.py();
        slf.unbind().conv::<Self::VView>().into_bound(py)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        DictLocked::copy(self, py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        DictLocked::__getitem__(self, key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        DictLocked::__delitem__(self, key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        DictLocked::__setitem__(self, key, value)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        DictLocked::copy(self, py)
    }
    fn __ior__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        DictLocked::update(self, Some(other), None)
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        DictLocked::__or__(self, value)
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        DictLocked::__ror__(self, value)
    }
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        DictLocked::clear(self, py)
    }
    #[staticmethod]
    #[pyo3(signature = (iterable, value = None, /))]
    fn from_keys<'py>(
        iterable: &Bound<'py, PyAny>,
        value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, SortedDict>> {
        types::Dict::<ChunksByVal>::from_keys(iterable, value)?
            .conv::<SortedDict>()
            .into_bound(iterable.py())
    }
    #[pyo3(signature = (key, default=None))]
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        DictLocked::pop(self, key, default)
    }
    #[pyo3(signature = (index = -1))]
    fn popitem<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        DictLocked::popitem(self, py, index)
    }
    #[pyo3(signature = (index = -1))]
    fn peekitem<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        DictLocked::peekitem(self, py, index)
    }
    #[pyo3(signature = (key, default = None, /))]
    fn setdefault<'py>(
        &self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        DictLocked::setdefault(self, key, default)
    }
    #[pyo3(signature = (m = None, /, **kwargs))]
    fn update(
        &self,
        m: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        DictLocked::update(self, m, kwargs)
    }
}
