use derive_more::Constructor;
use pyo3::{
    prelude::*,
    types::{PyIterator, PyTuple},
};
use pyo3_ext::prelude::CollectBoundIterator;
use smallvec::SmallVec;
use tap::Pipe;

use crate::option::PySome;
#[pyclass(frozen, module = "pyochain._iterators")]
pub struct MapJuxt {
    iterator: Py<PyIterator>,
    funcs: SmallVec<[Py<PyAny>; 8]>,
}
#[pymethods]
impl MapJuxt {
    #[new]
    #[pyo3(signature = (iterator, *funcs))]
    pub fn new(iterator: Py<PyIterator>, funcs: &Bound<'_, PyTuple>) -> Self {
        funcs
            .iter()
            .map(Bound::unbind)
            .collect::<SmallVec<[_; 8]>>()
            .pipe(|funcs| Self { iterator, funcs })
    }
    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        // NOTE: We could use `.next().transpose()` here, but since we then end again with a `Result` it seem better to match once explicitly.
        match self.iterator.clone_ref(py).into_bound(py).next() {
            Some(Ok(item)) => self
                .funcs
                .iter()
                .map(|func| func.bind(py).call1((&item,)))
                .try_collect_bound(py)
                .map(Some),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }
}
#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct MapWhile {
    iter: Py<PyIterator>,
    func: Py<PyAny>,
}
#[pymethods]
impl MapWhile {
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        // NOTE: It's better to "manually" match here instead of a chain of `transpose()` and `map` calls, since we need to return early on `None` and `Err` cases.
        match self.iter.clone_ref(py).into_bound(py).next() {
            None => Ok(None),
            Some(Err(e)) => Err(e),
            Some(Ok(item)) => self
                .func
                .bind(py)
                .call1((item,))?
                .cast_exact::<PySome>()
                .ok()
                .map(|some| some.get().value.clone_ref(py))
                .pipe(Ok),
        }
    }
}
