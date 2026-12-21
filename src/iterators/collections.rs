use derive_more::Constructor;
use pyo3::{
    exceptions::PyIndexError,
    prelude::*,
    types::{PyIterator, PySequence},
};

use crate::iterators::NextOk;
#[pyclass(module = "pyochain._iterators", generic)]
pub struct SequenceIterator {
    i: usize,
    sequence: Py<PySequence>,
}
impl<T> From<T> for SequenceIterator
where
    T: Into<Py<PySequence>>,
{
    fn from(sequence: T) -> Self {
        Self {
            i: 0,
            sequence: sequence.into(),
        }
    }
}
#[pymethods]
impl SequenceIterator {
    fn __next__<'py>(&'py mut self, py: Python<'py>) -> NextOk<'py> {
        let v = self.sequence.bind(py).get_item(self.i);
        match v {
            Ok(value) => {
                self.i += 1;
                Ok(Some(value))
            }
            Err(err) if err.is_instance_of::<PyIndexError>(py) => Ok(None),
            Err(err) => Err(err),
        }
    }
}
#[pyclass(module = "pyochain._iterators", generic)]
pub struct SequenceReverseIterator {
    iterator: std::iter::Rev<std::ops::Range<usize>>,
    sequence: Py<PySequence>,
}
#[pymethods]
impl SequenceReverseIterator {
    #[new]
    pub fn new(sequence: Bound<'_, PySequence>) -> PyResult<Self> {
        let iterator = (0..sequence.len()?).rev();
        Ok(Self {
            sequence: sequence.unbind(),
            iterator,
        })
    }
    fn __next__<'py>(&'py mut self, py: Python<'py>) -> NextOk<'py> {
        self.iterator
            .next()
            .map(|i| self.sequence.bind(py).get_item(i))
            .transpose()
    }
}
#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators", generic)]
pub struct ValuesViewIterator {
    iterator: Py<PyIterator>,
    mapping: Py<PyAny>,
}
impl TryFrom<Bound<'_, PyAny>> for ValuesViewIterator {
    type Error = PyErr;
    fn try_from(mapping: Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(mapping.try_iter()?.unbind(), mapping.unbind()))
    }
}
#[pymethods]
impl ValuesViewIterator {
    #[new]
    fn py_new(mapping: Bound<'_, PyAny>) -> PyResult<Self> {
        mapping.try_into()
    }

    fn __next__<'py>(&'py mut self, py: Python<'py>) -> NextOk<'py> {
        self.iterator
            .clone_ref(py)
            .into_bound(py)
            .next()
            .map(|key| self.mapping.bind(py).get_item(&key?))
            .transpose()
    }
}
#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators", generic)]
pub struct ItemsViewIterator {
    iterator: Py<PyIterator>,
    mapping: Py<PyAny>,
}

impl TryFrom<Bound<'_, PyAny>> for ItemsViewIterator {
    type Error = PyErr;
    fn try_from(mapping: Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::new(mapping.try_iter()?.unbind(), mapping.unbind()))
    }
}
#[pymethods]
impl ItemsViewIterator {
    #[new]
    fn py_new(mapping: Bound<'_, PyAny>) -> PyResult<Self> {
        mapping.try_into()
    }

    fn __next__<'py>(
        &'py mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        self.iterator
            .clone_ref(py)
            .into_bound(py)
            .next()
            .transpose()?
            .map(|key| {
                let v = self.mapping.bind(py).get_item(&key)?;
                Ok((key, v))
            })
            .transpose()
    }
}
