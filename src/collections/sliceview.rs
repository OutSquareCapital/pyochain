use std::sync::{Mutex, MutexGuard};

use crate::abc;
use derive_more::{AsRef, Constructor};
use either::Either;
use pyo3::{
    PyTypeInfo,
    call::PyCallArgs,
    exceptions::{PyIndexError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyInt, PyNotImplemented, PyRange, PyRangeMethods, PySequence, PySlice, PyTuple},
};
use pyo3_ext::{
    prelude::*,
    types::{PyCmpOut, PyMutableSequence, PySupportsIndex},
};
use pyochain_macros::try_cast;
use std_tools::prelude::*;
use tap::prelude::*;
#[derive(Constructor)]
struct OpenRange {
    start: isize,
    step: isize,
}
impl OpenRange {
    /// Return a concrete range clamped to the current base length.
    fn resolve<'py>(&self, py: Python<'py>, b_len: isize) -> PyResult<Bound<'py, PyRange>> {
        let stop = if self.step > 0 { b_len } else { -1 };
        PyRange::new_with_step(py, self.start, stop, self.step)
    }
}

// TODO: See if it make sense to separate mutable vs immutable slices
// TODO: See if collections should have dedicated slice views methods

trait PyInit<'py, T: PyTypeInfo, A: PyCallArgs<'py>> {
    fn init(py: Python<'py>, args: A) -> PyResult<Bound<'py, T>>;
}
type SliceArgs<'py> = (
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
);
impl<'py> PyInit<'py, PySlice, SliceArgs<'py>> for PySlice {
    fn init(py: Python<'py>, args: SliceArgs<'py>) -> PyResult<Bound<'py, Self>> {
        Self::type_object(py)
            .call1(args)
            .map(|slice| unsafe { slice.cast_into_unchecked::<Self>() })
    }
}

#[derive(Constructor, AsRef)]
#[pyclass(module = "pyochain.collections",frozen, generic, sequence, extends=abc::PyoSequence)]
pub struct SliceView {
    #[as_ref]
    #[pyo3(get)]
    inner: Py<PySequence>,
    range: Mutex<Either<Py<PyRange>, OpenRange>>,
}

impl SliceView {
    fn get_range(&self) -> MutexGuard<'_, Either<Py<PyRange>, OpenRange>> {
        self.range
            .lock()
            .expect("Re-entrant error: SliceView::range is already used")
    }
    fn set_range(&self, range: Either<Py<PyRange>, OpenRange>) {
        *self.get_range() = range;
    }

    fn current_range<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyRange>> {
        self.get_range()
            .as_ref()
            .map_right(|r| {
                r.resolve(
                    py,
                    self.as_ref()
                        .clone_ref(py)
                        .into_bound(py)
                        .len()?
                        .cast_signed(),
                )
            })
            .map_left(|r| Ok(r.clone_ref(py).into_bound(py)))
            .into_inner()
    }
}
#[pymethods]
impl SliceView {
    #[pyo3(signature = (base, start=None, stop=None, step=None))]
    #[new]
    fn py_new(
        base: Bound<'_, PySequence>,
        start: Option<Bound<'_, PyAny>>,
        stop: Option<Bound<'_, PyAny>>,
        step: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let py = base.py();
        let base_len = base.len()?.cast_signed();
        let indices = match start {
            Some(s) => match s.cast_exact::<PySlice>().ok() {
                Some(slice) => slice.indices(base_len),
                None => PySlice::init(py, (Some(s), stop, step))?.indices(base_len),
            },
            None => PySlice::init(py, (start, stop, step))?.indices(base_len),
        }?;
        let range = if indices.stop == base_len {
            OpenRange::new(indices.start, indices.step).pipe(Either::Right)
        } else {
            PyRange::new_with_step(py, indices.start, indices.stop, indices.step)?
                .unbind()
                .pipe(Either::Left)
        };

        Self::new(base.unbind(), Mutex::new(range)).init().pipe(Ok)
    }
    fn __iter__(&self, py: Python<'_>) -> PyResult<SliceViewIterator> {
        SliceViewIterator::py_new(self.current_range(py)?, self.as_ref().clone_ref(py))
    }
    fn __contains__(slf: &Bound<'_, Self>, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        slf.try_iter().unwrap().try_any(|el| item.eq(el?))
    }

    fn __reversed__(&self, py: Python<'_>) -> PyResult<SliceViewReverseIterator> {
        SliceViewReverseIterator::py_new(self.current_range(py)?, self.as_ref().clone_ref(py))
    }

    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = other.py();
        let seq = self.as_ref().bind(py);
        other.cast::<PySequence>().ok().map_or_else(
            || PyNotImplemented::from_cmp(py),
            |o| {
                let elem_eq = self
                    .current_range(py)?
                    .iter_py()
                    .map(|x| seq.get_item(x?.extract::<usize>()?))
                    .zip(o.try_iter()?)
                    .try_all(|(a, b)| a?.eq(b?))?;
                let out = self.__len__(py)? == o.len()? && elem_eq;
                Ok(Either::Left(out))
            },
        )
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = Self::type_object(py).name()?;
        let repr = self.as_ref().bind(py).repr()?;
        let cr = self.current_range(py)?;
        Ok(format!(
            "{}({})[{}:{}:{}]",
            name,
            repr,
            cr.start()?,
            cr.stop()?,
            cr.step()?
        ))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.current_range(py)?.len()
    }

    fn __getitem__<'py>(
        &self,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Either<Bound<'py, Self>, Bound<'py, PyAny>>> {
        let py = index.py();
        let inner = self.as_ref().clone_ref(py);
        let current_range = self.current_range(py)?;
        if let Ok(slice) = index.cast_exact::<PySlice>() {
            // Compose slices using Python's range slicing — O(1), exact.
            let range = current_range
                .get_item(slice)
                .map(|r| unsafe { r.cast_into_unchecked::<PyRange>() })?
                .unbind()
                .pipe(Either::Left);
            Self::new(inner, Mutex::new(range))
                .init()
                .into_bound(py)
                .map(Either::Left)
        } else {
            let length = current_range.len()?.cast_signed();
            let mut idx = index.call_method0("__index__")?.extract::<isize>()?;
            if idx < 0 {
                idx += length;
            }
            if 0 <= idx && idx < length {
                Ok(Either::Right(inner.bind(py).get_item(
                    current_range.get_item(idx)?.extract::<usize>()?,
                )?))
            } else {
                let msg = "sliceview index out of range";
                Err(PyIndexError::new_err(msg))
            }
        }
    }

    fn __setitem__(&self, index: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = index.py();

        let inner = self.as_ref().bind(py);
        let cr = self.current_range(py)?;
        try_cast! {
            match (inner, index) {
                (Case::PyMutableSequence(seq), Case::PySlice(slice)) => {
                    let tr = cr
                        .get_item(slice)
                        .map(|r| unsafe { r.cast_into_unchecked::<PyRange>() })?;
                    if tr.step()?.abs() == 1 {
                        seq.set_slice_with_step(tr.start()?, tr.stop()?, tr.step()?, &value)
                    } else {
                        let values = PyTuple::try_from_py(value)?;
                        let values_len = values.len();
                        let tr_len = tr.len()?;
                        if values_len == tr_len {
                            tr.iter_py().zip(values).try_for_each(|(i, v)| {
                                seq.set_item(i?.extract::<usize>()?, v)?;
                                Ok::<(), PyErr>(())
                            })
                        } else {
                            let msg = format!(
                                "attempt to assign sequence of size {values_len} to slice of size {tr_len}"
                            );
                            Err(PyValueError::new_err(msg))
                        }
                    }
                }
                (Case::PyMutableSequence(seq), Case::PySupportsIndex(support_index)) => {
                    let length = cr.len()?.cast_signed();

                    let mut idx = support_index.index()?.extract::<isize>()?;
                    if idx < 0 {
                        idx += length;
                    }
                    if 0 <= idx && idx < length  {
                        seq.set_item(
                            cr.get_item(PyInt::new(py, idx).into_any())?
                                .extract::<usize>()?,
                            value,
                        )
                    } else {
                        let msg = "SliceView index out of range";
                        Err(PyIndexError::new_err(msg))
                    }
                }
                _ => {
                    let name = inner.get_type().name()?;
                    let msg = format!(
                        "underlying sequence of type '{name}' has no '__setitem__'"
                    );
                    Err(PyTypeError::new_err(msg))
                }
            }
        }
    }

    fn advance(slf: Bound<'_, Self>, n: isize) -> PyResult<Bound<'_, Self>> {
        let py = slf.py();
        let slf_get = slf.get();
        let b_len = slf_get.as_ref().bind(py).len()?.cast_signed();
        let cr = slf_get.current_range(py)?;
        let new_start = (cr.start()? + n).clamp(0, b_len);
        let delta = new_start - cr.start()?;
        let new_stop = (cr.stop()? + delta).clamp(0, b_len);
        slf_get.set_range(
            PyRange::new_with_step(py, new_start, new_stop, cr.step()?)
                .map(Bound::unbind)
                .map(Either::Left)?,
        );
        Ok(slf)
    }
}
#[derive(Constructor)]
#[pyclass(module = "pyochain._sliceview", generic)]
pub(crate) struct SliceViewIterator {
    current_index: usize,
    length: usize,
    range: Py<PyRange>,
    seq: Py<PySequence>,
}
#[pymethods]
impl SliceViewIterator {
    #[new]
    fn py_new(range: Bound<'_, PyRange>, seq: Py<PySequence>) -> PyResult<Self> {
        let length = range.len()?;
        Ok(Self::new(0, length, range.unbind(), seq))
    }
    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Bound<'_, PyAny>>> {
        if slf.current_index >= slf.length {
            Ok(None)
        } else {
            let py = slf.py();
            let base_idx = slf
                .range
                .bind(py)
                .get_item(slf.current_index)?
                .extract::<usize>()?;
            let item = slf.seq.bind(py).get_item(base_idx)?;
            slf.current_index += 1;
            Ok(Some(item))
        }
    }
}
#[derive(Constructor)]
#[pyclass(module = "pyochain._sliceview", generic)]
pub(crate) struct SliceViewReverseIterator {
    current_index: usize,
    length: usize,
    range: Py<PyRange>,
    seq: Py<PySequence>,
}
#[pymethods]
impl SliceViewReverseIterator {
    #[new]
    fn py_new(range: Bound<'_, PyRange>, seq: Py<PySequence>) -> PyResult<Self> {
        let length = range.len()?;
        Ok(Self::new(0, length, range.unbind(), seq))
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Bound<'_, PyAny>>> {
        if slf.current_index >= slf.length {
            Ok(None)
        } else {
            let py = slf.py();
            let rev_idx = slf.length - 1 - slf.current_index;
            let base_idx = slf.range.bind(py).get_item(rev_idx)?.extract::<usize>()?;
            let item = slf.seq.bind(py).get_item(base_idx)?;
            slf.current_index += 1;
            Ok(Some(item))
        }
    }
}
