use derive_more::Constructor;
use parking_lot::{Mutex, MutexGuard};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyIterator, PyTuple},
};
use pyo3_ext::prelude::*;
use smallvec::SmallVec;
use std_tools::prelude::*;
use tap::Pipe;

use crate::{abc, iterators::NextOk};
type WindowVec = SmallVec<[Py<PyAny>; 64]>;

pub fn new<const STARRED: bool>(
    mut iter: Bound<'_, PyIterator>,
    length: usize,
    func: Py<PyAny>,
) -> PyResult<Bound<'_, abc::PyoIterator>> {
    let py = iter.py();
    let inner_window = || {
        iter.py()
            .None()
            .into_any()
            .pipe(Ok)
            .pipe(std::iter::once)
            .chain(iter.by_ref().map(|item| item.map(Bound::unbind)))
            .take(length)
            .collect::<PyResult<WindowVec>>()
            .map(Mutex::new)
            .map(|prev| InnerWindow::new(iter.unbind(), prev, func))
    };
    match (STARRED, length) {
        (_, 0) => {
            let msg = "Window length must be greater than 0";
            Err(PyValueError::new_err(msg))
        }
        (false, _) => inner_window()
            .map(MapWindow)?
            .init()
            .into_bound(py)
            .map(Bound::into_super),
        (true, _) if length > 8 && length < 64 => inner_window()
            .map(MapWindowStarMedium)?
            .init()
            .into_bound(py)
            .map(Bound::into_super),
        (true, _) => inner_window()
            .map(MapWindowStar)?
            .init()
            .into_bound(py)
            .map(Bound::into_super),
    }
}

#[derive(Constructor)]
struct InnerWindow {
    iter: Py<PyIterator>,
    prev: Mutex<WindowVec>,
    func: Py<PyAny>,
}
impl InnerWindow {
    fn get_vec(&self) -> MutexGuard<'_, WindowVec> {
        self.prev.lock()
    }
    #[inline]
    fn as_tuple<'py>(&self, py: Python<'py>, item: Py<PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let mut vec = self.get_vec();
        move_window(&mut vec, item);
        vec.iter().collect_pytuple(py)
    }
    #[inline]
    fn next<'py>(&self, py: Python<'py>) -> Option<PyResult<Bound<'py, PyAny>>> {
        self.iter.clone_ref(py).into_bound(py).next()
    }
}
fn move_window(vec: &mut WindowVec, item: Py<PyAny>) {
    vec.rotate_left(1);
    let last = vec.len() - 1;
    vec[last] = item;
}
///TODO: It's actually slower than cytoolz implementation when `n` is small, we should optimize for that case.\
/// Observed speeds:\
/// **0.81x** -> `n=2`\
/// **0.93x** -> `n=8`\
/// **1.17x** -> `n=32`\
/// **1.40x** -> `n=128`\
#[pyclass(module = "pyochain._iterators", frozen, extends=abc::PyoIterator)]
pub struct MapWindow(InnerWindow);

#[pymethods]
impl MapWindow {
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        self.0.next(py).and_then_transpose(|item| {
            self.0
                .as_tuple(py, item.unbind())
                .and_then(|arg| self.0.func.bind(py).call1((arg,)))
        })
    }
}

#[pyclass(module = "pyochain._iterators", frozen, extends=abc::PyoIterator)]
pub struct MapWindowStar(InnerWindow);

#[pymethods]
impl MapWindowStar {
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        self.0.next(py).and_then_transpose(|item| {
            let mut vec = self.0.get_vec();
            move_window(&mut vec, item.unbind());
            self.0.func.bind(py).call_concat1(&*vec)
        })
    }
}

// TODO: One regression on iterators of 100k elements with 32 window size, need to investigate.
#[pyclass(module = "pyochain._iterators", frozen, extends=abc::PyoIterator)]
pub struct MapWindowStarMedium(InnerWindow);

#[pymethods]
impl MapWindowStarMedium {
    fn __next__<'py>(&self, py: Python<'py>) -> NextOk<'py> {
        self.0.next(py).and_then_transpose(|item| {
            self.0
                .as_tuple(py, item.unbind())
                .and_then(|arg| self.0.func.bind(py).call1(arg))
        })
    }
}
