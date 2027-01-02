use derive_more::Constructor;
use pyo3::{
    prelude::*,
    types::{PyDict, PyInt, PyIterator, PyTuple},
};
use tap::prelude::*;

use crate::{
    abc::PyoIterator,
    constructors::Args,
    iterators::{NextOk, wrappers::Iter},
    option::PySome,
    traits::IntoWrapper,
};
use pyo3_ext::{prelude::*, pylibs, types::pyitertools};
#[pyfunction(signature = (*elements))]
pub fn new(elements: Bound<'_, PyTuple>) -> PyResult<Bound<'_, Iter>> {
    let py = elements.py();
    match Args::<Iter>::from(elements) {
        Args::Value(elem) => tuple!(elem)?.iter_py(),
        Args::Same(slf) => slf.get().as_ref().clone_ref(py).into_bound(py),
        Args::Iterable(it) => it.try_iter()?,
        Args::Empty(tuple) | Args::Multiple(tuple) => tuple.iter_py(),
    }
    .unbind()
    .conv::<Iter>()
    .init()
    .into_bound(py)
}
#[pyfunction(signature = (iterable, /))]
pub fn from_iter<'py>(iterable: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Iter>> {
    iterable.try_iter().and_then(Bound::into_wrapper)
}
#[pyfunction(signature = (*elements))]
pub fn of<'py>(elements: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, Iter>> {
    elements.iter_py().into_wrapper()
}
#[pyfunction]
pub fn once(value: Bound<'_, PyAny>) -> PyResult<Bound<'_, Iter>> {
    tuple!(value)?.iter_py().into_wrapper()
}
#[pyfunction(signature = (func, *args, **kwargs))]
pub fn once_with<'py>(
    func: Bound<'py, PyAny>,
    args: Bound<'_, PyTuple>,
    kwargs: Option<Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyoIterator>> {
    let py = func.py();
    OnceWith::new(func, args, kwargs).pipe(|x| PyoIterator::from_pyclass(x, py))
}
#[pyfunction(signature = (f, *args, **kwargs))]
pub fn from_fn<'py>(
    f: Bound<'py, PyAny>,
    args: Bound<'_, PyTuple>,
    kwargs: Option<Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyoIterator>> {
    let py = f.py();
    FromFn::new(f.unbind(), args, kwargs).pipe(|x| PyoIterator::from_pyclass(x, py))
}
#[pyfunction(signature = (obj, n=None))]
pub fn repeat<'py>(
    obj: &Bound<'py, PyAny>,
    n: Option<&Bound<'py, PyInt>>,
) -> PyResult<Bound<'py, PyoIterator>> {
    pyitertools::PyRepeat::new(obj, n)
        .map(|x| unsafe { x.cast_into_unchecked::<PyIterator>() })
        .and_then(Bound::into_wrapper::<Iter>)
        .map(Bound::into_super)
}
#[pyfunction]
pub fn successors<'py>(
    first: Bound<'py, PyAny>,
    succ: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyoIterator>> {
    let py = first.py();
    Successors::new(first.unbind(), succ.unbind()).pipe(|x| PyoIterator::from_pyclass(x, py))
}
#[pyfunction(signature = (start=0, step=1))]
pub fn from_count(py: Python<'_>, start: isize, step: isize) -> PyResult<Bound<'_, Iter>> {
    pylibs::iter::count(py, start, step)?
        .into_inner()
        .into_wrapper()
}
#[pyfunction]
pub fn empty(py: Python<'_>) -> PyResult<Bound<'_, Iter>> {
    PyTuple::empty(py).iter_py().into_wrapper()
}
#[derive(Constructor)]
#[pyclass(module = "pyochain.iterator")]
pub struct Successors {
    current: Py<PyAny>,
    succ: Py<PyAny>,
}
#[pymethods]
impl Successors {
    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        slf.current
            .clone_ref(py)
            .bind(py)
            .cast_exact::<PySome>()
            .ok()
            .map(|some| {
                let unwrapped = some.get().value.clone_ref(py);
                slf.current = slf.succ.bind(py).call1((unwrapped.bind(py),))?.unbind();
                Ok(unwrapped)
            })
            .transpose()
    }
}

#[pyclass(module = "pyochain.iterator")]
pub struct OnceWith {
    func: Py<PyAny>,
    args: Py<PyTuple>,
    kwargs: Option<Py<PyDict>>,
    yielded: bool,
}
#[pymethods]
impl OnceWith {
    #[new]
    #[pyo3(signature = (func, *args, **kwargs))]
    pub fn new(
        func: Bound<'_, PyAny>,
        args: Bound<'_, PyTuple>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> Self {
        Self {
            func: func.unbind(),
            args: args.unbind(),
            kwargs: kwargs.map(Bound::unbind),
            yielded: false,
        }
    }
    fn __next__(mut slf: PyRefMut<'_, Self>) -> NextOk<'_> {
        if slf.yielded {
            Ok(None)
        } else {
            slf.yielded = true;
            let py = slf.py();
            let args = slf.args.bind(py);
            let kwargs = slf.kwargs.as_ref().map(|k| k.bind(py));
            slf.func.bind(py).call(args, kwargs).map(Some)
        }
    }
}

//TODO: Looking back at it, it would be better to avoid blindly make it `rust-compliant`, and instead make it a decorator to wrap generators.
#[pyclass(module = "pyochain.iterator", frozen)]
pub struct FromFn {
    func: Py<PyAny>,
    strategy: FromFnStrategy,
}
#[pymethods]
impl FromFn {
    #[pyo3(signature = (func, *args, **kwargs))]
    #[new]
    pub fn new(
        func: Py<PyAny>,
        args: Bound<'_, PyTuple>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> Self {
        Self {
            func,
            strategy: FromFnStrategy::new(args, kwargs),
        }
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let py_fn = self.func.bind(py);
        self.strategy.call(py_fn).map(|res| {
            res.cast_into_exact::<PySome>()
                .ok()
                .map(|some| some.get().value.clone_ref(py))
        })
    }
}

enum FromFnStrategy {
    NoArgs,
    HasArgs(Py<PyTuple>),
    HasKwargs(Py<PyDict>),
    HasBoth(Py<PyTuple>, Py<PyDict>),
}
impl FromFnStrategy {
    fn new(args: Bound<'_, PyTuple>, kwargs: Option<Bound<'_, PyDict>>) -> Self {
        match (args.is_empty(), kwargs) {
            (true, None) => Self::NoArgs,
            (false, None) => Self::HasArgs(args.unbind()),
            (true, Some(kwargs)) => Self::HasKwargs(kwargs.unbind()),
            (false, Some(kwargs)) => Self::HasBoth(args.unbind(), kwargs.unbind()),
        }
    }
    #[inline(always)]
    fn call<'py>(&self, func: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = func.py();
        match self {
            Self::NoArgs => func.call0(),
            Self::HasArgs(args) => func.call1(args.bind(py)),
            Self::HasKwargs(kwargs) => func.call((), Some(kwargs.bind(py))),
            Self::HasBoth(args, kwargs) => func.call(args.bind(py), Some(kwargs.bind(py))),
        }
    }
}
