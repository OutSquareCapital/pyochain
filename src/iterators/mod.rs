pub mod collections;
pub mod window;
use crate::{
    abc,
    option::{PySome, functions},
};
pub mod filters;
pub mod maps;
mod peekable;
mod position;
pub mod sequences;
mod tail;
pub mod unique;
use derive_more::{AsRef, Constructor, From};
pub use peekable::Peekable;
pub use position::WithPosition;
use pyo3::{
    PyTypeInfo, ffi,
    prelude::*,
    types::{PyAny, PyDict, PyIterator, PyTuple},
};
use pyo3_ext::prelude::*;
pub use tail::Tail;
use tap::prelude::*;

type NextOk<'py> = PyResult<Option<Bound<'py, PyAny>>>;
/// TODO: speed is 0.44x compared to the Cython implementation.
/// Saved in `.benchmarks/intersperse_cy`
/// Cytoolz median time in us:
/// 256 elements: 10.6
/// 1024 elements: 37.3
/// 4096 elements: 127.7
#[pyclass(module = "pyochain._iterators")]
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

#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators")]
pub struct Scan {
    iter: Py<PyIterator>,
    initial: Py<PyAny>,
    func: Py<PyAny>,
}
#[pymethods]
impl Scan {
    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let py = slf.py();
        match slf.iter.clone_ref(py).into_bound(py).next() {
            None => Ok(None),
            Some(result) => slf
                .func
                .bind(py)
                .call1((slf.initial.clone_ref(py), result?))?
                .cast_exact::<PySome>()
                .ok()
                .map(|some| {
                    let next_state = some.get().value.clone_ref(py);
                    slf.initial = next_state.clone_ref(py);
                    Ok(next_state)
                })
                .transpose(),
        }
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
//TODO: Looking back at it, it would be better to avoid blindly make it `rust-compliant`, and instead make it a decorator to wrap generators.
#[pyclass(module = "pyochain._iterators", frozen)]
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

#[derive(Constructor)]
#[pyclass(module = "pyochain._iterators")]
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
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct ZipLongest(pub Py<PyIterator>);
#[pymethods]
impl ZipLongest {
    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let mut iter = self.0.clone_ref(py).into_bound(py);
        match iter.next() {
            None => Ok(None),
            Some(Err(e)) => Err(e),
            Some(Ok(item)) => {
                // SAFETY: we know the passed `PyIterator` is from `itertools::zip_longest`, which yields tuples, so we can safely cast the result to a `PyTuple`
                unsafe { item.cast_into_unchecked::<PyTuple>() }
                    .into_iter()
                    .map(functions::new_option)
                    .collect_pytuple(py)
                    .map(Some)
            }
        }
    }
}
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct Unzip {
    iterator: Py<PyIterator>,
    n: usize,
}
#[pymethods]
impl Unzip {
    #[new]
    pub fn new(data: &Bound<'_, PyTuple>, n: usize) -> Self {
        let iterator = unsafe {
            data.get_item_unchecked(n)
                .cast_into_unchecked::<PyIterator>()
        }
        .unbind();
        Self { iterator, n }
    }
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        match self.iterator.clone_ref(py).into_bound(py).next() {
            Some(Ok(item)) => unsafe { item.cast_into_unchecked::<PyTuple>() }
                .get_item(self.n)
                .map(Some),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }
}
#[pyclass(module = "pyochain._iterators", frozen)]
pub struct GroupBy(pub Py<PyIterator>);
#[pymethods]
impl GroupBy {
    fn __next__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, Iter>)>> {
        self.0
            .clone_ref(py)
            .into_bound(py)
            .next()
            .map_or(Ok(None), |item| unsafe {
                item.map(|x| x.cast_into_unchecked::<PyTuple>())
                    .map(|tup| {
                        let key = tup.get_item_unchecked(0);
                        let group = tup
                            .get_item_unchecked(1)
                            .try_iter()
                            .unwrap()
                            .try_into_py()
                            .unwrap();
                        (key, group)
                    })
                    .map(Some)
            })
    }
}
#[pyclass(module = "pyochain._iterators")]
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

#[derive(From, AsRef)]
#[pyclass(module = "pyochain.iterators",frozen, generic, extends=abc::PyoIterator)]
pub struct Iter(Py<PyIterator>);
impl Iter {
    pub fn empty(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        PyTuple::empty(py).iter_py().try_into_py()
    }
}
#[pymethods]
impl Iter {
    fn __iter__(&self, py: Python<'_>) -> Py<PyIterator> {
        self.as_ref().clone_ref(py)
    }

    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        self.as_ref()
            .clone_ref(py)
            .into_bound(py)
            .next()
            .transpose()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = Self::type_object(py).name()?;
        let inner_repr = self.as_ref().bind(py).repr()?;
        Ok(format!("{name}({inner_repr})"))
    }
}

// TODO: check if it aligns with `last` logic, AND if it is faster than pyo3 `PyIterator::next()`
#[allow(dead_code)]
pub struct PyUnsafeIterator<'py> {
    py: Python<'py>,
    ptr: *mut ffi::PyObject,
    next: ffi::iternextfunc,
}
#[allow(dead_code)]
impl<'py> PyUnsafeIterator<'py> {
    #[inline(always)]
    pub fn new(iter: &Bound<'py, PyIterator>) -> Self {
        let ptr = iter.as_ptr();

        Self {
            py: iter.py(),
            ptr,
            next: unsafe { (*(*ptr).ob_type).tp_iternext.unwrap_unchecked() },
        }
    }
}
impl<'py> Iterator for PyUnsafeIterator<'py> {
    type Item = PyResult<Bound<'py, PyAny>>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        unsafe {
            let item = (self.next)(self.ptr);

            if item.is_null() {
                if ffi::PyErr_Occurred().is_null() {
                    return None;
                }

                if ffi::PyErr_ExceptionMatches(ffi::PyExc_StopIteration) != 0 {
                    ffi::PyErr_Clear();
                    return None;
                }

                return Some(Err(PyErr::fetch(self.py)));
            }

            Some(Ok(Bound::from_owned_ptr(self.py, item)))
        }
    }
}
