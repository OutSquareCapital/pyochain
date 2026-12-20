use pyo3::prelude::*;

use crate::{chunks::Chunks, item::KeyFunc, types::Dict};
impl<C: Chunks> Dict<C> {
    #[must_use]
    pub fn copy(&self, py: Python<'_>) -> Self {
        Self::new(self.func.clone_ref(py), self.read(py).clone_ref(py))
    }
    pub fn get_item<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.read(key.py()).data.get(key)
    }
}
