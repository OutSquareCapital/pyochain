use either::Either;
use pyo3::{basic::CompareOp, prelude::*, types::PyNotImplemented};
use pyo3_ext::{
    prelude::*,
    types::{PyAbstractSet, PyCmpOut},
};
use tap::prelude::*;

use crate::{
    SetOp, SetPred,
    extend::IntoSet,
    pyclasses::CollectionLocked,
    types::{IndexOut, IntoIndex, Set},
};

pub trait SetLocked: CollectionLocked<T = Set<<Self as CollectionLocked>::C>> {
    #[inline(always)]
    fn comp<'py>(&self, value: &Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = value.py();
        match IntoSet::try_new::<Self>(value)? {
            Some(pyset) => self
                .read(py)
                .data
                .bind(py)
                .rich_compare_bool(&*pyset, op)
                .map(Either::Left),
            None if value.is_instance_of::<PyAbstractSet>() => self
                .read(py)
                .data
                .bind(py)
                .rich_compare_bool(value, op)
                .map(Either::Left),
            None => PyNotImplemented::from_cmp(py),
        }
    }
    #[inline]
    fn op<'py>(&self, other: Bound<'py, PyAny>, op: SetOp) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        IntoSet::new::<Self>(other)?
            .op(&self.read(py), op)?
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    #[inline]
    fn op_mut(&self, other: Bound<'_, PyAny>, op: SetOp) -> PyResult<()> {
        let py = other.py();
        IntoSet::new::<Self>(other)?.op_mut(&mut self.write(py), op)
    }
    #[inline]
    fn op_pred(&self, other: Bound<'_, PyAny>, op: SetPred) -> PyResult<bool> {
        let py = other.py();
        IntoSet::new::<Self>(other)?.pred(&self.read(py), op)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = value.py();
        self.read(py).data.bind(py).contains(value)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.read(index.py()).list.get_item_or_slice(index)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        self.write(index.py()).del_item_or_slice(index)
    }
    fn add(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let mut slf = self.write(value.py());
        match slf.data.bind(value.py()).insert(&value) {
            Ok(true) => slf.list.append(value),
            Ok(false) => Ok(()),
            Err(e) => Err(e),
        }
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write(value.py()).discard(&value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read(py).copy(py)?.conv::<Self>().init().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        self.write(py).clear(py);
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        self.read(value.py()).count(value)
    }
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        self.write(py).pop(py, index)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write(value.py()).remove(value)
    }
}
impl<T: CollectionLocked<T = Set<<T as CollectionLocked>::C>>> SetLocked for T {}
