use derive_new::new;
use pyo3::{IntoPyObjectExt, exceptions::PyTypeError, prelude::*, types::PyIterator};
use pyochain_macros::try_cast;
use tap::Pipe;

use crate::{
    abc,
    iterators::NextOk,
    option::{PyNull, PySome},
    result::{PyoErr, PyoOk},
};

#[derive(new)]
#[pyclass(module = "pyochain.iterators",generic, extends=abc::PyoIterator)]
pub struct Peekable {
    #[new(into)]
    iterator: Py<PyIterator>,
    #[new(default)]
    peeked: Option<Py<PyAny>>,
}
#[pymethods]
impl Peekable {
    fn __next__<'py>(&mut self, py: Python<'py>) -> NextOk<'py> {
        self.peeked.take().map_or_else(
            || {
                self.iterator
                    .clone_ref(py)
                    .into_bound(py)
                    .next()
                    .transpose()
            },
            |value| Ok(Some(value.into_bound(py))),
        )
    }

    fn __bool__(&mut self, py: Python<'_>) -> PyResult<bool> {
        self.peek(py)?
            .bind(py)
            .is_exact_instance_of::<PySome>()
            .pipe(Ok)
    }

    fn peek(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.peeked.is_none() {
            self.peeked = self
                .iterator
                .clone_ref(py)
                .into_bound(py)
                .next()
                .transpose()?
                .map(Bound::unbind);
        }

        self.peeked.as_ref().map(|x| x.clone_ref(py)).map_or_else(
            || PyNull::get(py).into_py_any(py),
            |x| PySome::new(x).into_py_any(py),
        )
    }

    fn next_if(&mut self, func: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = func.py();
        match self.__next__(py)? {
            Some(matched) if func.call1((&matched,))?.is_truthy()? => {
                matched.unbind().pipe(PySome::new).into_py_any(py)
            }
            other => {
                self.peeked = other.map(Bound::unbind);
                PyNull::get(py).into_py_any(py)
            }
        }
    }

    fn next_if_eq(&mut self, expected: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = expected.py();
        match self.__next__(py)? {
            Some(nxt) if nxt.eq(expected)? => nxt.unbind().pipe(PySome::new).into_py_any(py),
            other => {
                self.peeked = other.map(Bound::unbind);
                PyNull::get(py).into_py_any(py)
            }
        }
    }

    fn next_if_map(&mut self, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = f.py();
        self.__next__(py)?.map_or_else(
            || PyNull::get(py).into_py_any(py),
            |item| {
                let call_result = f.call1((&item,))?;
                try_cast! {
                    match call_result {
                        CaseExact::PyoOk(some) => some
                            .get()
                            .value
                            .clone_ref(py)
                            .pipe(PySome::new)
                            .into_py_any(py),
                        CaseExact::PyoErr(err) => {
                            self.peeked = err.get().error.clone_ref(py).pipe(Some);
                            PyNull::get(py).into_py_any(py)
                        }
                        other => {
                            let msg = format!("Expected a `pyochain.PyoResult`, got {other:?}");
                            Err(PyTypeError::new_err(msg))
                        }
                    }
                }
            },
        )
    }
}
