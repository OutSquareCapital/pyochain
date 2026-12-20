use pyo3::prelude::*;
use pyo3_ext::prelude::*;
use tap::prelude::*;

use crate::{chunks::Chunks, item::KeyFunc, types::Dict};
impl<C: Chunks> Dict<C> {
    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        Self::new(
            self.func.clone_ref(py),
            self.read(py).clone_ref(py),
            self.data.bind(py).copy()?.unbind(),
        )
        .pipe(Ok)
    }
    pub fn get_item<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(key.py()).get_item_or_err(key)
    }
}
