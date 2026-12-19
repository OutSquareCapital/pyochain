use either::Either;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyNotImplemented, PySet},
};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use tap::prelude::*;

use crate::{
    SetOp, SetPred,
    extend::IntoSet,
    item::KeyFunc,
    pyclasses::CollectionLocked,
    types::{IndexOut, IntoIndex},
};

pub trait SetLocked: CollectionLocked<T = Py<PySet>> {
    #[inline(always)]
    fn comp<'py>(&self, value: Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = value.py();
        match IntoSet::try_new::<Self>(&value)? {
            Some(pyset) => self
                .as_ref()
                .data
                .bind(py)
                .rich_compare_bool(&*pyset, op)
                .map(Either::Left),
            None => PyNotImplemented::from_cmp(py),
        }
    }
    #[inline]
    fn op<'py>(&self, other: Bound<'py, PyAny>, op: SetOp) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        IntoSet::new::<Self>(other)?
            .op(self.as_ref(), op)?
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    #[inline]
    fn op_mut(&self, other: Bound<'_, PyAny>, op: SetOp) -> PyResult<()> {
        IntoSet::new::<Self>(other)?.op_mut(self.as_ref(), op)
    }
    #[inline]
    fn op_pred(&self, other: Bound<'_, PyAny>, op: SetPred) -> PyResult<bool> {
        IntoSet::new::<Self>(other)?.pred(self.as_ref(), op)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().data.bind(value.py()).contains(value)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.as_ref().read(index.py()).get_item_or_slice(index)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        self.as_ref().del_item_or_slice(index)
    }
    fn add(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let slf = self.as_ref();
        let mut list = slf.write(py);
        match slf.data.bind(py).insert(&value) {
            Ok(true) => slf
                .func
                .val_to_item(value)
                .and_then(|item| list.append(py, item)),
            Ok(false) => Ok(()),
            Err(e) => Err(e),
        }
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().discard(&value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref().copy(py)?.conv::<Self>().init().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        self.as_ref().clear(py);
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        self.as_ref().count(value)
    }
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().pop(py, index)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().remove(value)
    }
}
impl<T: CollectionLocked<T = Py<PySet>>> SetLocked for T {}
