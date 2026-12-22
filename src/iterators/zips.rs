use pyo3::{
    prelude::*,
    types::{PyIterator, PyTuple},
};
use pyo3_ext::prelude::*;

use crate::iterators::NextOk;

#[pyclass(module = "pyochain.iterator", frozen)]
pub struct ZipLongest(pub Py<PyIterator>);
#[pymethods]
impl ZipLongest {
    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.0
            .clone_ref(py)
            .into_bound(py)
            .next()
            .transpose()?
            // SAFETY: we know the passed `PyIterator` is from `itertools::zip_longest`, which yields tuples, so we can safely cast the result to a `PyTuple`
            .map(|item| {
                unsafe { item.cast_into_unchecked::<PyTuple>() }
                    .into_iter()
                    .map(crate::option::functions::new_option)
                    .collect_pytuple(py)
            })
            .transpose()
    }
}
#[pyclass(module = "pyochain.iterator", frozen)]
pub struct Unzip {
    iterator: Py<PyIterator>,
    n: usize,
}
#[pymethods]
impl Unzip {
    #[new]
    pub fn new(data: &Bound<'_, PyTuple>, n: usize) -> Self {
        let iterator = unsafe {
            data.get_item_unchecked(n)
                .cast_into_unchecked::<PyIterator>()
        }
        .unbind();
        Self { iterator, n }
    }
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        self.iterator
            .clone_ref(py)
            .into_bound(py)
            .next()
            .transpose()?
            .map(|item| unsafe { item.cast_into_unchecked::<PyTuple>() }.get_item(self.n))
            .transpose()
    }
}
