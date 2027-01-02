use pyo3::{basic::CompareOp, prelude::*};

use super::core::ObjOrVec;
use crate::{abc, traits::IntoWrapper};
use parking_lot::RwLock;
use pyo3_ext::types::PyCmpOut;
use pyochain_macros::py_abc;
use sorted_rs::{
    ChunksByKey, ChunksByVal, SetOp, SetPred,
    pyclasses::SetLocked,
    types::{self, IntoIndex},
};
use std_tools::prelude::*;
#[pyclass(module = "pyochain.collections.sorted", frozen, generic, extends = abc::PyoMutableSet, sequence)]
pub struct SortedSet(pub(super) RwLock<types::Set<ChunksByVal>>);
#[pymethods]
impl SortedSet {
    #[new]
    #[pyo3(signature = (iterable = None, /))]
    pub fn py_new(iterable: Option<&Bound<'_, PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        types::Set::<ChunksByVal>::try_new::<Self>((), iterable)
    }
}
#[pyclass(module = "pyochain.collections.sorted", frozen, generic, extends = abc::PyoMutableSet, sequence)]
pub struct SortedKeySet(pub(super) RwLock<types::Set<ChunksByKey>>);
#[pymethods]
impl SortedKeySet {
    #[new]
    #[pyo3(signature = (key, iterable = None, /))]
    fn py_new(
        key: Bound<'_, PyAny>,
        iterable: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        types::Set::<ChunksByKey>::try_new::<Self>(key.unbind(), iterable)
    }
}
#[py_abc(SortedSet, SortedKeySet)]
pub(super) trait SortedSetMethods: SetLocked {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        SetLocked::__contains__(self, value)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> ObjOrVec<'py> {
        SetLocked::__getitem__(self, index).and_then_left(Bound::into_wrapper)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        SetLocked::__delitem__(self, index)
    }
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Eq)
    }
    fn __ne__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Ne)
    }
    fn __lt__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Lt)
    }
    fn __gt__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Gt)
    }
    fn __le__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Le)
    }
    fn __ge__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Ge)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        SetLocked::copy(self, py)
    }
    fn __sub__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.difference(other)
    }
    fn __rsub__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::ReverseDifference)
    }
    fn __isub__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.difference_update(other)
    }
    fn __and__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.intersection(other)
    }
    fn __rand__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.intersection(other)
    }
    fn __iand__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.intersection_update(other)
    }
    fn __ior__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.update(other)
    }
    fn __or__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.union(other)
    }
    fn __ror__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.union(other)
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
        SetLocked::add(self, value)
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::discard(self, value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        SetLocked::copy(self, py)
    }
    #[pyo3(signature = (other, /))]
    fn is_disjoint(&self, other: Bound<'_, PyAny>) -> PyResult<bool> {
        SetLocked::op_pred(self, other, SetPred::Disjoint)
    }
    #[pyo3(signature = (other, /))]
    fn is_subset(&self, other: Bound<'_, PyAny>) -> PyResult<bool> {
        SetLocked::op_pred(self, other, SetPred::Subset)
    }
    #[pyo3(signature = (other, /))]
    fn is_superset(&self, other: Bound<'_, PyAny>) -> PyResult<bool> {
        SetLocked::op_pred(self, other, SetPred::Superset)
    }
    fn clear(&self, py: Python<'_>) {
        SetLocked::clear(self, py);
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        SetLocked::count(self, value)
    }
    #[pyo3(signature = (index = -1))]
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        SetLocked::pop(self, py, index)
    }
    #[pyo3(signature = (other, /))]
    fn difference<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Difference)
    }
    #[pyo3(signature = (other, /))]
    fn difference_update(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::Difference)
    }
    #[pyo3(signature = (other, /))]
    fn intersection<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Intersection)
    }
    #[pyo3(signature = (other, /))]
    fn intersection_update(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::Intersection)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::remove(self, value)
    }
    #[pyo3(signature = (other, /))]
    fn symmetric_difference<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::SymmetricDifference)
    }
    #[pyo3(signature = (other, /))]
    fn symmetric_difference_update(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::SymmetricDifference)
    }
    #[pyo3(signature = (iterable, /))]
    fn union<'py>(&self, iterable: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, iterable, SetOp::Union)
    }
    #[pyo3(signature = (iterable, /))]
    fn update(&self, iterable: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, iterable, SetOp::Union)
    }
}
