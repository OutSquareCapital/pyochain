use either::Either;
use pyo3::{
    basic::CompareOp,
    exceptions::PyNotImplementedError,
    prelude::*,
    types::{PyNotImplemented, PySequence},
};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use tap::prelude::*;

use crate::{
    IntoList, List,
    get_item::Getter,
    pyclasses::CollectionLocked,
    types::{IndexOut, IntoIndex},
};

pub trait ListLocked: CollectionLocked<T = List<<Self as CollectionLocked>::C>> {
    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        other
            .pipe(IntoList::try_new::<Self>)?
            .concat_into(py, &*self.read(py))?
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        let py = index.py();
        Getter::new(index).del_from_list(&mut *self.write(py))
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.read(index.py()).get_item_or_slice(index)
    }
    fn __setitem__(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write(value.py()).set_item(index, value)
    }
    fn __mul__<'py>(&self, num: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = num.py();
        self.read(py).mul(num)?.conv::<Self>().init().into_bound(py)
    }
    fn __imul__(&self, num: Bound<'_, PyAny>) -> PyResult<()> {
        self.write(num.py()).imul(num)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.read(value.py()).contains(value)
    }
    fn append(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write(value.py()).append(value)
    }
    fn cmp<'py>(&self, other: &Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = other.py();
        other.cast::<PySequence>().ok().map_or_else(
            || PyNotImplemented::from_cmp(py),
            |seq| self.read(py).cmp(seq, op).map(Either::Left),
        )
    }
    fn clear(&self, py: Python<'_>) {
        self.write(py).clear();
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<usize> {
        self.read(value.py()).count(&value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read(py)
            .clone_ref(py)
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write(value.py()).discard(&value)
    }
    fn extend(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = iterable.py();
        iterable
            .pipe(IntoList::try_new::<Self>)?
            .extend_into(py, &mut self.write(py))
    }
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        self.write(py).pop(py, index)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write(value.py()).remove(value)
    }
    fn reverse(&self) -> PyResult<()> {
        let msg = "use ``sl.rev()`` instead";
        Err(PyNotImplementedError::new_err(msg))
    }
}
impl<T: CollectionLocked<T = List<<T as CollectionLocked>::C>>> ListLocked for T {}
