use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyBool, PySet, PyTuple},
};

use super::core::ObjOrVec;
use crate::abc;
use parking_lot::RwLock;
use pyo3_ext::{prelude::*, types::PyCmpOut};
use pyochain_macros::py_abc;
use sorted_rs::{
    ChunksByKey, ChunksByVal, SetOp, SetPred,
    pyclasses::SetLocked,
    types::{self, IntoIndex},
};
use std_tools::prelude::ResultExt;
use tap::prelude::*;
#[pyclass(module = "pyochain.collections._sorted", frozen, generic, extends = abc::PyoMutableSet)]
pub struct SortedSet(pub(super) RwLock<types::Set<ChunksByVal>>);
#[pymethods]
impl SortedSet {
    #[new]
    #[pyo3(signature = (iterable = None, /))]
    pub fn py_new(iterable: Option<Bound<'_, PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        types::Set::<ChunksByVal>::build(iterable)?
            .conv::<Self>()
            .init()
            .pipe(Ok)
    }
}
#[pyclass(module = "pyochain.collections._sorted", frozen, generic, extends = abc::PyoMutableSet)]
pub struct SortedKeySet(pub(super) RwLock<types::Set<ChunksByKey>>);
#[pymethods]
impl SortedKeySet {
    #[new]
    #[pyo3(signature = (key, iterable = None, /))]
    fn py_new(
        key: Bound<'_, PyAny>,
        iterable: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        types::Set::<ChunksByKey>::build(key, iterable)?
            .conv::<Self>()
            .init()
            .pipe(Ok)
    }
}
#[py_abc(SortedSet, SortedKeySet)]
pub(super) trait SortedSetMethods: SetLocked {
    #[getter]
    #[inline(always)]
    fn get_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        SetLocked::get_set(self, py)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        SetLocked::__contains__(self, value)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> ObjOrVec<'py> {
        SetLocked::__getitem__(self, index).and_then_left(Bound::try_into_py)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        SetLocked::__delitem__(self, index)
    }
    fn __eq__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Eq)
    }
    fn __ne__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Ne)
    }
    fn __lt__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Lt)
    }
    fn __gt__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Gt)
    }
    fn __le__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Le)
    }
    fn __ge__<'py>(&self, other: Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        SetLocked::comp(self, other, CompareOp::Ge)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        SetLocked::copy(self, py)
    }
    fn __sub__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Difference)
    }
    fn __isub__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::Difference)
    }
    fn __and__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Intersection)
    }
    fn __rand__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Intersection)
    }
    fn __iand__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::Intersection)
    }
    fn __ior__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::Union)
    }
    fn __or__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Union)
    }
    fn __ror__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::Union)
    }
    fn __xor__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::SymmetricDifference)
    }
    fn __rxor__<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::SymmetricDifference)
    }
    fn __ixor__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::SymmetricDifference)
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
    fn is_disjoint<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBool>> {
        SetLocked::map_pred(self, other, SetPred::Disjoint)
    }
    fn is_subset<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBool>> {
        SetLocked::map_pred(self, other, SetPred::Subset)
    }
    fn is_superset<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBool>> {
        SetLocked::map_pred(self, other, SetPred::Superset)
    }
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        SetLocked::clear(self, py)
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        SetLocked::count(self, value)
    }
    #[pyo3(signature = (index = -1))]
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        SetLocked::pop(self, py, index)
    }
    #[pyo3(signature = (*iterables))]
    fn difference<'py>(&self, iterables: Bound<'py, PyTuple>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, iterables, SetOp::Difference)
    }
    #[pyo3(signature = (*iterables))]
    fn difference_update(&self, iterables: Bound<'_, PyTuple>) -> PyResult<()> {
        SetLocked::op_mut(self, iterables, SetOp::Difference)
    }
    #[pyo3(signature = (*iterables))]
    fn intersection<'py>(&self, iterables: Bound<'py, PyTuple>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, iterables, SetOp::Intersection)
    }
    #[pyo3(signature = (*iterables))]
    fn intersection_update(&self, iterables: Bound<'_, PyTuple>) -> PyResult<()> {
        SetLocked::op_mut(self, iterables, SetOp::Intersection)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::remove(self, value)
    }
    fn symmetric_difference<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, other, SetOp::SymmetricDifference)
    }
    fn symmetric_difference_update(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        SetLocked::op_mut(self, other, SetOp::SymmetricDifference)
    }
    #[pyo3(signature= (*iterables))]
    fn union<'py>(&self, iterables: Bound<'py, PyTuple>) -> PyResult<Bound<'py, Self>> {
        SetLocked::op(self, iterables, SetOp::Union)
    }
    #[pyo3(signature = (*iterables))]
    fn update(&self, iterables: Bound<'_, PyTuple>) -> PyResult<()> {
        SetLocked::op_mut(self, iterables, SetOp::Union)
    }
}
