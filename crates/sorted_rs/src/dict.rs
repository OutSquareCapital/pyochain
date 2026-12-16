use pyo3::prelude::*;

use crate::{chunks::Chunks, types::Dict};
impl<C: Chunks> Dict<C> {
    #[must_use]
    pub fn copy(&self, py: Python<'_>) -> Self {
        Self::new(self.list.clone_ref(py), self.data.clone())
    }
    pub fn get_item<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.data.get(key)
    }
}
