use std::fmt::Display;

use crate::{
    chunks::Chunks,
    item::KeyFunc,
    list::List,
    types::{Dict, Set},
};
use pyo3::{PyTypeInfo, prelude::*, types::PyList};
use pyo3_ext::prelude::CollectBoundIterator;

pub trait PyRepr<C: Chunks>: AsRef<List<C>> {
    fn repr<T: PyTypeInfo>(&self, py: Python<'_>) -> PyResult<String> {
        let name = T::type_object(py).name()?;
        let values = self.items_repr(py)?;
        match self.as_ref().func.key_repr(py) {
            Ok(Some(key)) => Ok(format!("{name}({key}, {values})")),
            Ok(None) => Ok(format!("{name}({values})")),
            Err(e) => Err(e),
        }
    }
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref()
            .chunks
            .values()
            .iter()
            .collect_bound::<PyList>(py)
            .map(Bound::into_any)
    }
    fn items_repr(&self, py: Python<'_>) -> PyResult<impl Display> {
        self.items(py)?.repr()
    }
}

impl<C: Chunks> PyRepr<C> for List<C> {}
impl<C: Chunks> PyRepr<C> for Set<C> {}
impl<C: Chunks> PyRepr<C> for Dict<C> {
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.data.clone_ref(py).into_bound(py).into_any())
    }
    fn items_repr(&self, py: Python<'_>) -> PyResult<impl Display> {
        let dict = self.data.bind(py).as_any();
        self.list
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
