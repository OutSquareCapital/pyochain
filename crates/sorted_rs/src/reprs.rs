use std::fmt::Display;

use crate::{chunks::Chunks, core::Inner, table::PyHashTable};
use pyo3::{prelude::*, types::PyList};
use pyo3_ext::prelude::CollectBoundIterator;

pub trait PyRepr: Sized + Send + Sync {
    fn items_repr<C: Chunks>(inner: &Inner<C, Self>, py: Python<'_>) -> PyResult<impl Display> {
        inner
            .list
            .chunks
            .values()
            .iter()
            .collect_bound::<PyList>(py)?
            .repr()
    }
}

impl PyRepr for () {}
impl PyRepr for PyHashTable<()> {}
impl PyRepr for PyHashTable<Py<PyAny>> {
    fn items_repr<C: Chunks>(inner: &Inner<C, Self>, py: Python<'_>) -> PyResult<impl Display> {
        inner
            .list
            .chunks
            .values()
            .iter()
            .map(|x| x.bind(py))
            .map(|key| {
                inner
                    .data
                    .get(key)
                    .and_then(|value| Ok((key.repr()?, value.repr()?)))
                    .map(|(k, v)| format!("{k}: {v}"))
            })
            .collect::<PyResult<Vec<_>>>()
            .map(|v| v.join(", "))
            .map(|s| format!("{{{s}}}"))
    }
}
