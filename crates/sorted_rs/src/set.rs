use crate::{
    chunks::Chunks,
    get_item::Getter,
    item::KeyFunc,
    types::{IntoIndex, Set},
};
use pyo3::prelude::*;
use pyo3_ext::prelude::*;
use std::borrow::Borrow;
impl<C: Chunks> Set<C> {
    pub fn clear(&self, py: Python<'_>) {
        self.write(py).clear();
        self.data.bind(py).clear();
    }
    pub fn del_item_or_slice(&self, index: IntoIndex<'_>) -> PyResult<()> {
        Getter::new(index).del_from_set(self)
    }
    pub fn discard(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match self.data.bind(value.py()).discard(value) {
            Ok(true) => self
                .write(value.py())
                .remove(self.func.call_on(value)?.borrow(), value),
            Ok(false) => Ok(()),
            Err(err) => Err(err),
        }
    }
    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        self.data.bind(py).copy().map(|data| {
            Self::new(
                self.func.clone_ref(py),
                self.read(py).clone_ref(py),
                data.unbind(),
            )
        })
    }
    pub fn count(&self, value: Bound<'_, PyAny>) -> PyResult<isize> {
        match self.data.bind(value.py()).contains(value) {
            Ok(true) => Ok(1),
            Ok(false) => Ok(0),
            Err(e) => Err(e),
        }
    }

    pub fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let value = self.write(py).pop(py, index)?;
        self.data.bind(py).remove(&value)?;
        Ok(value)
    }
    pub fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.data.bind(value.py()).remove(value)?;
        self.write(value.py())
            .remove(self.func.call_on(value)?.borrow(), value)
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
