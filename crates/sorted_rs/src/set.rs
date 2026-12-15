use crate::{
    chunks::Chunks,
    get_item::Getter,
    types::{IntoIndex, Set},
};
use pyo3::prelude::*;
use pyo3_ext::prelude::*;
impl<C: Chunks> Set<C> {
    pub fn clear(&mut self, py: Python<'_>) {
        self.list.clear();
        self.data.bind(py).clear();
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
#[derive(Clone, Copy)]
pub enum SetOp {
    Difference,
    Intersection,
    Union,
    SymmetricDifference,
    ReverseDifference,
}
