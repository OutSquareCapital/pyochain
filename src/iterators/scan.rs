use derive_more::Constructor;
use pyo3::{prelude::*, types::PyIterator};

use crate::option::PySome;
#[derive(Constructor)]
#[pyclass(module = "pyochain.iterator")]
pub struct Scan {
    iter: Py<PyIterator>,
    initial: Py<PyAny>,
    func: Py<PyAny>,
}
#[pymethods]
impl Scan {
    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        match slf.iter.clone_ref(py).into_bound(py).next() {
            None => Ok(None),
            Some(result) => slf
                .func
                .bind(py)
                .call1((slf.initial.clone_ref(py), result?))?
                .cast_exact::<PySome>()
                .ok()
                .map(|some| {
                    let next_state = some.get().value.clone_ref(py);
                    slf.initial = next_state.clone_ref(py);
                    Ok(next_state)
                })
                .transpose(),
        }
    }
}
