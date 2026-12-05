use either::Either;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyBool, PyNotImplemented, PySet, PyTuple},
};
use pyo3_ext::{
    prelude::*,
    types::{FromCmp, PyCmpOut},
};
use pyochain_macros::try_cast_into;
use tap::prelude::*;

use crate::{
    IntoList, SetOp, SetPred,
    pyclasses::CollectionLocked,
    set::{Args, IntoArgs},
    types::{IndexOut, IntoIndex, Set},
};

pub trait SetLocked: CollectionLocked<T = Set<<Self as CollectionLocked>::C>> {
    #[inline(always)]
    fn comp<'py>(&self, value: Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = value.py();
        let slf = self.read()?.get_set(py);
        try_cast_into! {
            match value {
                CaseExact::Self(sorted) if std::ptr::eq(sorted.get(), self) => {
                    op.on_identity().pipe(Either::Left).pipe(Ok)
                }
                CaseExact::Self(sorted) => slf
                    .rich_compare_bool(sorted.get().read()?.data.bind(py), op)
                    .map(Either::Left),
                Case::PySet(pyset) => slf.rich_compare_bool(pyset, op).map(Either::Left),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }
    #[inline]
    fn op<'py, T>(&self, other: Bound<'py, T>, op: SetOp) -> PyResult<Bound<'py, Self>>
    where
        for<'a> Args<'py>: TryFrom<IntoArgs<'a, 'py, Self, T>, Error = PyErr>,
    {
        let py = other.py();
        let other_set = IntoArgs::new(self, other).try_conv::<Args<'py>>()?;
        let slf = self.read()?;
        op.call(slf.data.bind(py), other_set)
            .and_then(|x| slf.wrap(x))?
            .conv::<Self>()
            .into_bound(py)
    }
    #[inline]
    fn op_mut<'py, T>(&self, other: Bound<'py, T>, op: SetOp) -> PyResult<()>
    where
        for<'a> Args<'py>: TryFrom<IntoArgs<'a, 'py, Self, T>, Error = PyErr>,
    {
        let py = other.py();
        let args = IntoArgs::new(self, other).try_conv::<Args<'_>>()?;
        let mut slf = self.write()?;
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
        let args = IntoArgs::new(self, other).try_conv::<Args<'py>>()?;
        op.call(self.read()?.data.bind(py), args)
    }
    #[inline(always)]
    fn get_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        self.read()?.get_set(py).pipe(Ok)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.get_set(value.py())?.contains(value)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.read()?.list.get_item_or_slice(index)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        self.write()?.del_item_or_slice(index)
    }
    fn __eq__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.comp(other, CompareOp::Eq)
    }
    fn __ne__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.comp(other, CompareOp::Ne)
    }
    fn __lt__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.comp(other, CompareOp::Lt)
    }
    fn __gt__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.comp(other, CompareOp::Gt)
    }
    fn __le__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.comp(other, CompareOp::Le)
    }
    fn __ge__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.comp(other, CompareOp::Ge)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.copy(py)
    }
    fn __sub__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.op(other, SetOp::Difference)
    }
    fn __isub__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.op_mut(other, SetOp::Difference)
    }
    fn __and__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.op(other, SetOp::Intersection)
    }
    fn __rand__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.__and__(other)
    }
    fn __iand__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.op_mut(other, SetOp::Intersection)
    }
    fn __ior__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.op_mut(other, SetOp::Union)
    }
    fn __or__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.op(other, SetOp::Union)
    }
    fn __ror__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.__or__(other)
    }
    fn __xor__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.symmetric_difference(other)
    }
    fn __rxor__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.symmetric_difference(other)
    }
    fn __ixor__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.symmetric_difference_update(other)
    }
    fn add(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.add(value)
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.discard(&value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read()?.copy(py)?.conv::<Self>().into_bound(py)
    }
    fn is_disjoint<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBool>> {
        self.map_pred(other, SetPred::Disjoint)
    }
    fn is_subset<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBool>> {
        self.map_pred(other, SetPred::Subset)
    }
    fn is_superset<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBool>> {
        self.map_pred(other, SetPred::Superset)
    }
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.write().map(|mut x| x.clear(py))
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        self.read()?.count(value)
    }
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        self.write()?.pop(py, index)
    }
    fn difference<'py>(&self, iterables: Bound<'py, PyTuple>) -> PyResult<Bound<'py, Self>> {
        self.op(iterables, SetOp::Difference)
    }
    fn difference_update(&self, iterables: Bound<'_, PyTuple>) -> PyResult<()> {
        self.op_mut(iterables, SetOp::Difference)
    }
    fn intersection<'py>(&self, iterables: Bound<'py, PyTuple>) -> PyResult<Bound<'py, Self>> {
        self.op(iterables, SetOp::Intersection)
    }
    fn intersection_update(&self, iterables: Bound<'_, PyTuple>) -> PyResult<()> {
        self.op_mut(iterables, SetOp::Intersection)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.remove(value)
    }
    fn symmetric_difference<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.op(other, SetOp::SymmetricDifference)
    }
    fn symmetric_difference_update(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.op_mut(other, SetOp::SymmetricDifference)
    }
    fn union<'py>(&self, iterables: Bound<'py, PyTuple>) -> PyResult<Bound<'py, Self>> {
        self.op(iterables, SetOp::Union)
    }
    fn update(&self, iterables: Bound<'_, PyTuple>) -> PyResult<()> {
        self.op_mut(iterables, SetOp::Union)
    }
}
impl<T: CollectionLocked<T = Set<<T as CollectionLocked>::C>>> SetLocked for T {}
