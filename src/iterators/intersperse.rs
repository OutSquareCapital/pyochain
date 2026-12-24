use pyo3::{prelude::*, types::PyIterator};
use tap::prelude::*;
/// TODO: speed is 0.44x compared to the Cython implementation.
/// Saved in `.benchmarks/intersperse_cy`
/// Cytoolz median time in us:
/// 256 elements: 10.6
/// 1024 elements: 37.3
/// 4096 elements: 127.7
#[pyclass(module = "pyochain.iterator")]
pub struct Intersperse {
    data: Py<PyIterator>,
    element: Py<PyAny>,
    val: Option<Py<PyAny>>,
    must_process: bool,
}

#[pymethods]
impl Intersperse {
    #[new]
    pub fn new(mut data: Bound<'_, PyIterator>, element: Py<PyAny>) -> PyResult<Self> {
        let (val, must_process) = match data.next() {
            None => (None, true),
            Some(item) => (Some(item?.unbind()), false),
        };
        Self {
            data: data.unbind(),
            element,
            val,
            must_process,
        }
        .pipe(Ok)
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        if slf.must_process {
            match slf.data.clone_ref(py).into_bound(py).next() {
                None => Ok(None),
                Some(item) => {
                    slf.val = Some(item?.unbind());
                    slf.must_process = false;
                    Ok(Some(slf.element.clone_ref(py)))
                }
            }
        } else {
            slf.must_process = true;
            slf.val.as_ref().map(|v| v.clone_ref(py)).pipe(Ok)
        }
    }
}
