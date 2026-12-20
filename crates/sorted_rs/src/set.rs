use crate::{
    chunks::Chunks,
    get_item::Getter,
    item::KeyFunc,
    types::{IntoIndex, Set},
};
use pyo3::{basic::CompareOp, prelude::*};
use std::borrow::Borrow;
impl<C: Chunks> Set<C> {
    pub fn clear(&self, py: Python<'_>) {
        self.write(py).clear();
    }
    pub fn del_item_or_slice(&self, index: IntoIndex<'_>) -> PyResult<()> {
        Getter::new(index).del_from_set(self)
    }
    pub fn discard(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut inner = self.write(value.py());
        match inner.data.try_pop(value) {
            Ok(Some(())) => inner.list.remove(self.func.call_on(value)?.borrow(), value),
            Ok(None) => Ok(()),
            Err(err) => Err(err),
        }
    }
    #[must_use]
    pub fn copy(&self, py: Python<'_>) -> Self {
        Self::new(self.func.clone_ref(py), self.read(py).clone_ref(py))
    }
    pub fn count(&self, value: &Bound<'_, PyAny>) -> PyResult<isize> {
        match self.read(value.py()).data.contains(value) {
            Ok(true) => Ok(1),
            Ok(false) => Ok(0),
            Err(e) => Err(e),
        }
    }

    pub fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let mut inner = self.write(py);
        let value = inner.list.pop(py, index)?;
        inner.data.pop(&value)?;
        Ok(value)
    }
    pub fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut inner = self.write(value.py());
        inner.data.pop(value)?;
        inner.list.remove(self.func.call_on(value)?.borrow(), value)
    }
}
#[derive(Clone, Copy)]
pub enum SetPred {
    Subset,
    Superset,
    Disjoint,
    Cmp(CompareOp),
}
#[derive(Clone, Copy)]
pub enum SetOp {
    Difference,
    Intersection,
    Union,
    SymmetricDifference,
    ReverseDifference,
}
