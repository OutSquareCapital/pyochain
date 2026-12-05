use crate::{abc, collections::sorted::core::ObjOrVec};
use parking_lot::RwLock;
use pyo3::prelude::*;
use pyo3_ext::{prelude::*, types::PyCmpOut};
use pyochain_macros::py_abc;
use sorted_rs::{
    ChunksByKey, ListLocked,
    types::{self, IntoIndex, SeqOrAny},
};
use std_tools::prelude::*;
use tap::prelude::*;
#[pyclass(module = "pyochain.collections._sorted", frozen, generic, extends = abc::PyoMutableSequence, sequence)]
pub struct SortedList(pub(super) RwLock<types::ListOfVals>);

#[pymethods]
impl SortedList {
    #[new]
    #[pyo3(signature = (iterable = None))]
    fn py_new(iterable: Option<Bound<'_, PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        let data = Self::from(types::ListOfVals::default());
        if let Some(values) = iterable {
            ListLocked::extend(&data, &values)?;
        }
        data.init().pipe(Ok)
    }
}

#[pyclass(module = "pyochain.collections._sorted", frozen, generic, extends = abc::PyoMutableSequence, sequence)]
pub struct SortedKeyList(pub(super) RwLock<types::ListOfKeys>);

#[pymethods]
impl SortedKeyList {
    #[new]
    #[pyo3(signature = (key, iterable = None, /))]
    fn py_new(
        key: Bound<'_, PyAny>,
        iterable: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let slf = key
            .unbind()
            .pipe(ChunksByKey::new)
            .pipe(types::ListOfKeys::new)
            .conv::<Self>();
        if let Some(iterable) = iterable {
            ListLocked::extend(&slf, &iterable)?;
        }
        slf.init().pipe(Ok)
    }
}
#[py_abc(SortedList, SortedKeyList)]
pub(super) trait SortedListMethods: ListLocked {
    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        ListLocked::__add__(self, other)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        ListLocked::__copy__(self, py)
    }
    fn __eq__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<bool, 'py> {
        ListLocked::__eq__(self, other)
    }

    fn __ne__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<bool, 'py> {
        ListLocked::__ne__(self, other)
    }

    fn __lt__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<bool, 'py> {
        ListLocked::__lt__(self, other)
    }

    fn __gt__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<bool, 'py> {
        ListLocked::__gt__(self, other)
    }

    fn __le__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<bool, 'py> {
        ListLocked::__le__(self, other)
    }

    fn __ge__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<bool, 'py> {
        ListLocked::__ge__(self, other)
    }

    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        ListLocked::__delitem__(self, index)
    }

    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> ObjOrVec<'py> {
        ListLocked::__getitem__(self, index).and_then_left(Bound::try_into_py)
    }
    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        ListLocked::__radd__(self, other)
    }
    fn __rmul__<'py>(&self, py: Python<'py>, num: usize) -> PyResult<Bound<'py, Self>> {
        ListLocked::__rmul__(self, py, num)
    }
    fn __setitem__(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::__setitem__(self, index, value)
    }

    fn __iadd__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::__iadd__(self, other)
    }
    fn __mul__<'py>(&self, py: Python<'py>, num: usize) -> PyResult<Bound<'py, Self>> {
        ListLocked::__mul__(self, py, num)
    }
    fn __imul__(&self, py: Python<'_>, num: usize) -> PyResult<()> {
        ListLocked::__imul__(self, py, num)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        ListLocked::__contains__(self, value)
    }
    fn append(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::append(self, value)
    }
    fn clear(&self) -> PyResult<()> {
        ListLocked::clear(self)
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<usize> {
        ListLocked::count(self, value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        ListLocked::copy(self, py)
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::discard(self, value)
    }
    fn extend(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::extend(self, iterable)
    }
    fn insert(&self, index: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::insert(self, index, value)
    }
    #[pyo3(signature = (index = -1))]
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        ListLocked::pop(self, py, index)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        ListLocked::remove(self, value)
    }
    fn reverse(&self) -> PyResult<()> {
        ListLocked::reverse(self)
    }
}
