use std::fmt::Display;

use crate::{Collection, chunks::Chunks};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PySet},
};
use pyo3_ext::prelude::CollectBoundIterator;

pub trait PyRepr: Sized {
    fn items_repr<C: Chunks>(
        collection: &Collection<C, Self>,
        py: Python<'_>,
    ) -> PyResult<impl Display> {
        collection
            .read(py)
            .chunks
            .values()
            .iter()
            .collect_bound::<PyList>(py)?
            .repr()
    }
}

impl PyRepr for () {}
impl PyRepr for Py<PySet> {}
impl PyRepr for Py<PyDict> {
    fn items_repr<C: Chunks>(
        collection: &Collection<C, Self>,
        py: Python<'_>,
    ) -> PyResult<impl Display> {
        let dict = collection.data.bind(py).as_any();
        collection
            .read(py)
            .chunks
            .values()
            .iter()
            .map(|x| x.bind(py))
            .map(|key| {
                dict.get_item(key)
                    .and_then(|value| Ok((key.repr()?, value.repr()?)))
                    .map(|(k, v)| format!("{k}: {v}"))
            })
            .collect::<PyResult<Vec<_>>>()
            .map(|v| v.join(", "))
            .map(|s| format!("{{{s}}}"))
    }
}
