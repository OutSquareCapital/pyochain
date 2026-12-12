use either::Either;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyBool, PyFrozenSet, PyNotImplemented, PySet},
};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use pyochain_macros::try_cast_into;
use tap::prelude::*;

use crate::{
    IntoList, SetOp, SetPred,
    pyclasses::CollectionLocked,
    set::Args,
    types::{IndexOut, IntoIndex, Set},
};

pub trait SetLocked: CollectionLocked<T = Set<<Self as CollectionLocked>::C>> {
    #[inline(always)]
    fn comp<'py>(&self, value: Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = value.py();
        let set = self.read(py).data.clone_ref(py).into_bound(py);
        try_cast_into! {
            match value {
                CaseExact::Self(sorted) if std::ptr::eq(sorted.get(), self) => {
                    op.on_identity().pipe(Either::Left).pipe(Ok)
                }
                CaseExact::Self(sorted) => set
                    .rich_compare_bool(sorted.get().read(py).data.bind(py), op)
                    .map(Either::Left),
                Case::PySet(pyset) | Case::PyFrozenSet(pyset) => set.rich_compare_bool(pyset, op).map(Either::Left),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }
    #[inline]
    fn op<'py>(&self, other: Bound<'py, PyAny>, op: SetOp) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let other_set = Args::new(self, other);
        let slf = self.read(py);
        op.call(slf.data.bind(py), other_set)
            .and_then(|values| {
                values
                    .iter()
                    .map(Bound::unbind)
                    .collect::<Vec<_>>()
                    .conv::<IntoList>()
                    .into_new_list(py, &slf.list)
                    .map(|list| Set::<Self::C>::new(list, values.unbind()))
            })?
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    #[inline]
    fn op_mut(&self, other: Bound<'_, PyAny>, op: SetOp) -> PyResult<()> {
        let py = other.py();
        let args = Args::new(self, other);
        let mut slf = self.write(py);
        let set = &slf.data.clone_ref(py).into_bound(py);
        op.call_mut(set, args)?;
        slf.list.clear();
        set.iter_py()
            .unbind()
            .conv::<IntoList>()
            .extend_into(py, &mut slf.list)
    }
    #[inline]
    fn map_pred<'py>(&self, other: Bound<'py, PyAny>, op: SetPred) -> PyResult<Bound<'py, PyBool>> {
        let py = other.py();
        let args = Args::new(self, other);
        op.call(self.read(py).data.bind(py), args)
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
        self.write(value.py()).add(value)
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
