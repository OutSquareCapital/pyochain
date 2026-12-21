use derive_new::new;
use pyo3::{
    prelude::*,
    types::{PyIterator, PySet},
};
use tap::Pipe;

use crate::iterators::NextOk;

/// TODO: speed is 0.76x compared to the Cython implementation.
/// Saved in `.benchmarks/unique_cy`
#[derive(new)]
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct UniqueIdentity {
    #[new(into)]
    iter: Py<PyIterator>,
    seen: Py<PySet>,
}

impl TryFrom<Bound<'_, PyIterator>> for UniqueIdentity {
    type Error = PyErr;
    fn try_from(data: Bound<'_, PyIterator>) -> PyResult<Self> {
        let py = data.py();
        Self {
            iter: data.unbind(),
            seen: PySet::empty(py)?.unbind(),
        }
        .pipe(Ok)
    }
}

#[pymethods]
impl UniqueIdentity {
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        let mut iter = self.iter.clone_ref(py).into_bound(py);
        let seen = self.seen.bind(py);

        loop {
            match iter.next() {
                None => return Ok(None),
                Some(result) => {
                    let item = result?;
                    if seen.contains(&item)? {
                        continue;
                    }
                    seen.add(&item)?;
                    return Ok(Some(item));
                }
            }
        }
    }
}
/// TODO: speed is 0.95x compared to the Cython implementation.
/// Saved in `.benchmarks/unique_cy`
#[derive(new)]
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct UniqueKey {
    inner: UniqueIdentity,
    #[new(into)]
    key: Py<PyAny>,
}

#[pymethods]
impl UniqueKey {
    #[new]
    pub fn try_new(data: Bound<'_, PyIterator>, key: Bound<'_, PyAny>) -> PyResult<Self> {
        Self::new(UniqueIdentity::try_from(data)?, key).pipe(Ok)
    }
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        let mut iter = self.inner.iter.clone_ref(py).into_bound(py);
        let key = self.key.bind(py);
        let seen = self.inner.seen.bind(py);

        loop {
            match iter.next() {
                None => return Ok(None),
                Some(result) => {
                    let item = result?;
                    let tag = key.call1((&item,))?;
                    if seen.contains(&tag)? {
                        continue;
                    }
                    seen.add(&tag)?;
                    return Ok(Some(item));
                }
            }
        }
    }
}
