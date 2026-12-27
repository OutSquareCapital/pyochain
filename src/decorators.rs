use crate::result::catch;
use derive_more::Constructor;
use derive_new::new;
use pyderive::*;
use pyo3::{
    PyClass, intern,
    prelude::*,
    types::{PyDict, PyTuple},
};
use pyo3_ext::{args::CallConcat, prelude::InitializerExt, pylibs};
use pyochain_macros::py_abc;
use tap::Pipe;

#[derive(Constructor)]
#[pyclass(module = "pyochain.decorators", frozen, generic, name = "Catch")]
pub struct PyoCatch(Py<PyTuple>);

#[pymethods]
impl PyoCatch {
    #[new]
    #[pyo3(signature = (*exceptions))]
    fn py_new(exceptions: Bound<'_, PyTuple>) -> Self {
        Self::new(exceptions.unbind())
    }
}

#[derive(PyNew)]
#[pyclass(module = "pyochain.decorators", frozen, generic, name = "Into")]
pub struct PyoInto {
    func: Py<PyAny>,
}

#[derive(Constructor)]
#[pyclass(module = "pyochain.decorators", frozen, generic, name = "From")]
pub struct PyoFrom {
    conv: Py<PyAny>,
    args: Py<PyTuple>,
    kwargs: Option<Py<PyDict>>,
}

#[pymethods]
impl PyoFrom {
    #[new]
    #[pyo3(signature = (conv, /, *args, **kwargs))]
    fn py_new(
        conv: Bound<'_, PyAny>,
        args: Bound<'_, PyTuple>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> Self {
        Self::new(conv.unbind(), args.unbind(), kwargs.map(Bound::unbind))
    }
}

#[py_abc(PyoCatch, PyoInto, PyoFrom)]
trait Decorator: PyClass {
    type Output: PyClass + Into<PyClassInitializer<Self::Output>>;
    #[skip]
    fn decorate(&self, f: &Bound<'_, PyAny>) -> Self::Output;
    fn __call__<'py>(&self, f: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.decorate(f)
            .into_bound(f.py())?
            .as_any()
            .pipe(|wrapper| pylibs::functools::update_wrapper(wrapper, f))
    }
}

impl Decorator for PyoCatch {
    type Output = CatchFn;
    fn decorate(&self, f: &Bound<'_, PyAny>) -> CatchFn {
        CatchFn::new(f.clone(), self.0.clone_ref(f.py()))
    }
}

impl Decorator for PyoInto {
    type Output = IntoFn;
    fn decorate(&self, f: &Bound<'_, PyAny>) -> IntoFn {
        IntoFn::new(f.clone(), self.func.clone_ref(f.py()))
    }
}

impl Decorator for PyoFrom {
    type Output = FromFn;
    fn decorate(&self, f: &Bound<'_, PyAny>) -> FromFn {
        let py = f.py();
        FromFn::new(
            f.clone(),
            self.conv.clone_ref(py),
            self.args.clone_ref(py),
            self.kwargs.as_ref().map(|kwargs| kwargs.clone_ref(py)),
        )
    }
}

#[derive(new)]
#[pyclass(module = "pyochain.decorators", frozen, dict)]
struct CatchFn {
    #[new(into)]
    f: Py<PyAny>,
    exceptions: Py<PyTuple>,
}

#[pymethods]
impl CatchFn {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = args.py();
        self.f
            .bind(py)
            .call(args, kwargs)
            .pipe(|res| catch(res, self.exceptions.bind(py)))
    }
}

#[derive(new)]
#[pyclass(module = "pyochain.decorators", frozen, dict)]
struct IntoFn {
    #[new(into)]
    f: Py<PyAny>,
    func: Py<PyAny>,
}

#[pymethods]
impl IntoFn {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = args.py();
        self.f
            .bind(py)
            .call(args, kwargs)
            .and_then(|value| self.func.bind(py).call1((value,)))
    }
}

#[derive(new)]
#[pyclass(module = "pyochain.decorators", frozen, dict)]
struct FromFn {
    #[new(into)]
    f: Py<PyAny>,
    conv: Py<PyAny>,
    args: Py<PyTuple>,
    kwargs: Option<Py<PyDict>>,
}

#[pymethods]
impl FromFn {
    #[pyo3(signature = (value, /, *args, **kwargs))]
    fn __call__<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = value.py();
        self.conv
            .bind(py)
            .call_concat(
                (value, self.args.bind(py)),
                self.kwargs.as_ref().map(|kwargs| kwargs.bind(py)),
            )
            .and_then(|value| self.f.bind(py).call_concat((&value, args), kwargs))
    }
}

#[py_abc(CatchFn, IntoFn, FromFn)]
trait Decorated: PyClass {
    #[allow(unused_variables)]
    fn __get__<'py>(
        slf: &Bound<'py, Self>,
        instance: Option<&Bound<'py, PyAny>>,
        owner: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        instance
            .map(|instance| pylibs::types::bind_method(slf.as_any(), instance))
            .transpose()?
            .unwrap_or_else(|| slf.as_any().clone())
            .pipe(Ok)
    }
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.as_any().getattr(intern!(slf.py(), "__qualname__"))
    }
}
