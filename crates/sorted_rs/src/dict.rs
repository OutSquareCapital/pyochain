use pyo3::prelude::*;
use tap::prelude::*;

use crate::{chunks::Chunks, types::Dict};
impl<C: Chunks> Dict<C> {
    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        Self::new(self.list.clone_ref(py), self.data.bind(py).copy()?.unbind()).pipe(Ok)
    }
    pub fn get_item<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(key.py()).as_any().get_item(key)
    }
}
