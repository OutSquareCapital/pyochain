use crate::{
    abc::PyoIterator,
    iterators,
    option::{none::PyNull, some::PySome},
};
use either::Either;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyNone, PyNotImplemented},
};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use pyochain_macros::{py_abc, try_cast};
use tap::prelude::*;

/// Exception raised when unwrapping fails on Option types
#[pyclass(module = "pyochain.option",frozen, extends = PyValueError)]
pub struct OptionUnwrapError;

#[pymethods]
impl OptionUnwrapError {
    #[new]
    fn new(_exc_arg: &Bound<'_, PyAny>) -> Self {
        OptionUnwrapError
    }
}

/// Option[T] - Generic Option type with Some and None variants for Python typing
#[pyclass(module = "pyochain.option", frozen, name = "Option", generic)]
pub struct PyochainOption;

#[pyclass(module = "pyochain.option", frozen, name = "OptionType", generic)]
pub struct PyochainOptionType;
#[py_abc(PySome, PyNull)]
trait OptionMethods {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool>;
    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "Option instances cannot be used in boolean contexts for implicit `Some|None` value checking. Use is_some() or is_none() instead.",
        ))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize>;
    fn is_some(&self) -> bool;

    fn is_none(&self) -> bool;

    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny>;
    #[pyo3(name = "iter")]
    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>>;
}
impl OptionMethods for PySome {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = other.py();
        try_cast! {
            match other {
                CaseExact::PySome(some) => self.value.bind(py).eq(&some.get().value).map(Either::Left),
                CaseExact::PyNull(_) => Ok(Either::Left(false)),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        tuple!(
            0_u8.into_pyobject(py)?.into_any(),
            self.value.clone_ref(py).into_bound(py).into_any(),
        )?
        .hash()
    }
    fn is_some(&self) -> bool {
        true
    }

    fn is_none(&self) -> bool {
        false
    }

    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
        let py = default.py();
        self.value.clone_ref(py).into_bound(py)
    }

    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>> {
        self.value
            .clone_ref(py)
            .into_bound(py)
            .pipe(iterators::once)
            .map(Bound::into_super)
    }
}
impl OptionMethods for PyNull {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        try_cast! {
            match other {
                CaseExact::PyNull(_) | CaseExact::PyNone(_) => Ok(Either::Left(true)),
                CaseExact::PySome(_) => Ok(Either::Left(false)),
                _ => PyNotImplemented::from_cmp(other.py()),
            }
        }
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyNone::get(py).as_any().hash()
    }

    fn is_some(&self) -> bool {
        false
    }

    fn is_none(&self) -> bool {
        true
    }

    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
        default
    }

    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>> {
        iterators::empty(py).map(Bound::into_super)
    }
}
