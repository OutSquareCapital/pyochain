use crate::{
    chunks::Chunks,
    extend::IntoList,
    get_item::Getter,
    pyclasses::SetLocked,
    types::{IntoIndex, Set},
};
use pyo3::{
    prelude::*,
    types::{PyBool, PySet},
};
use pyo3_ext::prelude::*;
use tap::prelude::*;
impl<C: Chunks> Set<C> {
    pub fn get_set<'py>(&self, py: Python<'py>) -> Bound<'py, PySet> {
        self.data.clone_ref(py).into_bound(py)
    }
    pub(super) fn wrap(&self, values: Bound<'_, PySet>) -> PyResult<Self> {
        let py = values.py();
        let list = values
            .iter()
            .map(Bound::unbind)
            .collect::<Vec<_>>()
            .conv::<IntoList>()
            .into_new_list(py, &self.list)?;
        Self::new(list, values.unbind()).pipe(Ok)
    }
    pub fn clear(&mut self, py: Python<'_>) {
        self.list.clear();
        self.data.bind(py).clear();
    }
    pub fn add(&mut self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let set = self.data.bind(value.py());
        match set.contains(&value) {
            Ok(true) => Ok(()),
            Ok(false) => {
                set.add(&value)?;
                self.append(value)
            }
            Err(e) => Err(e),
        }
    }
    pub fn del_item_or_slice(&mut self, index: IntoIndex<'_>) -> PyResult<()> {
        Getter::new(index).del_from_set(self)
    }
    pub fn discard(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let set = self.data.bind(value.py());
        match set.contains(value) {
            Ok(true) => {
                set.remove(value)?;
                self.list.remove(value)
            }
            Ok(false) => Ok(()),
            Err(err) => Err(err),
        }
    }
    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        self.data
            .bind(py)
            .copy()
            .map(|data| Self::new(self.list.clone_ref(py), data.unbind()))
    }
    pub fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        match self.data.bind(value.py()).contains(value) {
            Ok(true) => Ok(1),
            Ok(false) => Ok(0),
            Err(e) => Err(e),
        }
    }

    pub fn pop<'py>(&mut self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let value = self.list.pop(py, index)?;
        self.data.bind(py).remove(&value)?;
        Ok(value)
    }
    pub fn remove(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.data.bind(value.py()).remove(value)?;
        self.list.remove(value)
    }
}
#[derive(Clone, Copy)]
pub enum SetPred {
    Subset,
    Superset,
    Disjoint,
}
impl SetPred {
    #[inline(always)]
    pub(super) fn call<'py>(
        self,
        set: &Bound<'py, PySet>,
        other: Args<'py>,
    ) -> PyResult<Bound<'py, PyBool>> {
        match (self, other) {
            (Self::Subset | Self::Superset, Args::Slf) => {
                Ok(PyBool::new(set.py(), true).to_owned())
            }
            (Self::Disjoint, Args::Slf) => Ok(PyBool::new(set.py(), set.is_empty()).to_owned()),
            (Self::Subset, Args::Any(other)) => set.issubset(other),
            (Self::Superset, Args::Any(other)) => set.issuperset(other),
            (Self::Disjoint, Args::Any(other)) => set.isdisjoint(other),
        }
    }
}
pub enum Args<'py> {
    /// An identity reference between the two sets used as operands
    Slf,
    /// Any other type of argument.
    Any(Bound<'py, PyAny>),
}

impl<'py> Args<'py> {
    #[inline(always)]
    pub fn new<C: SetLocked>(pyref: &C, obj: Bound<'py, PyAny>) -> Self {
        let py = obj.py();
        match obj.cast_exact::<C>().ok().map(Bound::get) {
            Some(other) if std::ptr::eq(other, pyref) => Self::Slf,
            Some(other) => Self::Any(other.read(py).get_set(py).into_any()),
            None => Self::Any(obj),
        }
    }
}
#[derive(Clone, Copy)]
pub enum SetOp {
    Difference,
    Intersection,
    Union,
    SymmetricDifference,
    ReverseDifference,
}
impl SetOp {
    #[inline(always)]
    pub fn call<'py>(
        self,
        set: &Bound<'py, PySet>,
        other: Args<'py>,
    ) -> PyResult<Bound<'py, PySet>> {
        match (self, other) {
            (Self::Union | Self::Intersection, Args::Slf) => set.copy(),
            (Self::Difference | Self::SymmetricDifference | Self::ReverseDifference, Args::Slf) => {
                PySet::empty(set.py())
            }
            (Self::Difference, Args::Any(any)) => set.difference(any),
            (Self::ReverseDifference, Args::Any(any)) => {
                any.try_into_py::<PySet>()?.difference_fast(set)
            }
            (Self::Intersection, Args::Any(any)) => set.intersection(any),
            (Self::Union, Args::Any(any)) => set.union(any),
            (Self::SymmetricDifference, Args::Any(any)) => set.symmetric_difference(any),
        }
    }
    #[inline(always)]
    pub fn call_mut<'py>(self, set: &Bound<'py, PySet>, other: Args<'py>) -> PyResult<()> {
        match (self, other) {
            (Self::Union | Self::Intersection, Args::Slf) => Ok(()),
            (Self::Difference | Self::SymmetricDifference, Args::Slf) => {
                set.clear();
                Ok(())
            }
            (Self::Difference, Args::Any(any)) => set.difference_update(any),
            (Self::Intersection, Args::Any(any)) => set.intersection_update(any),
            (Self::Union, Args::Any(any)) => set.update(any),
            (Self::SymmetricDifference, Args::Any(any)) => set.symmetric_difference_update(any),
            (Self::ReverseDifference, _) => unreachable!(),
        }
    }
}
