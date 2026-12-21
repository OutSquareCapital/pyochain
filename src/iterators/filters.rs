use derive_more::Constructor;
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyIterator, PyTuple},
};
use std_tools::prelude::TryIterator;

use crate::option::PySome;

#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct FilterStar {
    iter: Py<PyIterator>,
    predicate: Py<PyAny>,
}

#[pymethods]
impl FilterStar {
    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let predicate = self.predicate.bind(py);
        self.iter
            .clone_ref(py)
            .into_bound(py)
            .map(|res| {
                res?.cast_into_exact::<PyTuple>()
                    .map_err(|_| PyTypeError::new_err("Expected a tuple from the iterator"))
            })
            .try_find_map(|res| {
                let tup = res?;
                match predicate.call1(&tup)?.is_truthy() {
                    Ok(true) => Ok(Some(tup)),
                    Ok(false) => Ok(None),
                    Err(e) => Err(e),
                }
            })
    }
}

#[derive(Constructor)]
#[pyclass(frozen, module = "pyochain._iterators")]
pub struct FilterMap {
    iter: Py<PyIterator>,
    func: Py<PyAny>,
}
#[pymethods]
impl FilterMap {
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let func = self.func.bind(py);
        self.iter.clone_ref(py).into_bound(py).try_find_map(|item| {
            func.call1((item?,)).map(|res| {
                res.cast_into_exact::<PySome>()
                    .ok()
                    .map(|some| some.get().value.clone_ref(py))
            })
        })
    }
}
#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct FilterMapStar {
    iter: Py<PyIterator>,
    func: Py<PyAny>,
}
#[pymethods]
impl FilterMapStar {
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let func = self.func.bind(py);
        self.iter.clone_ref(py).into_bound(py).try_find_map(|item| {
            func.call1(item?.cast_exact::<PyTuple>()?).map(|res| {
                res.cast_into_exact::<PySome>()
                    .ok()
                    .map(|some| some.get().value.clone_ref(py))
            })
        })
    }
}
