use crate::{abc, traits::IntoWrapper};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    PyTypeInfo,
    basic::CompareOp,
    exceptions::PyTypeError,
    intern,
    prelude::*,
    types::{IntoPyDict, PyDict, PyInt, PyIterator, PyNotImplemented, PyTuple, PyType},
};
use pyo3_ext::{
    prelude::*,
    pylibs,
    types::{PyCmpOut, PyDeque, PyIterable, PySupportsIndex},
};
use pyochain_macros::{try_cast, try_cast_into};
use tap::prelude::*;
type Reduced<'py> = (
    Bound<'py, PyAny>,
    (Bound<'py, PyType>, (Py<PyDeque>,), Bound<'py, PyDict>),
);
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.collections",frozen, generic, sequence, extends = abc::PyoMutableSequence)]
pub struct Deque(Py<PyDeque>);
#[pymethods]
impl Deque {
    #[new]
    #[pyo3(signature = (*elements, max_length=None))]
    fn new(
        elements: Bound<'_, PyTuple>,
        max_length: Option<Bound<'_, PyInt>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        match elements.len() {
            1 => try_cast_into! {match unsafe { elements.get_item_unchecked(0) } {
                Case::PyIterable(iterable) => PyDeque::new(iterable.into_any(), max_length)?,
                any => tuple!(any)
                    .map(Bound::into_any)
                    .and_then(|iterable| PyDeque::new(iterable, max_length))?,
            }},
            _ => PyDeque::new(elements.into_any(), max_length)?,
        }
        .unbind()
        .conv::<Self>()
        .init()
        .pipe(Ok)
    }

    #[pyo3(signature = (iterable, /, max_length=None))]
    #[staticmethod]
    fn from_iter<'py>(
        iterable: Bound<'py, PyAny>,
        max_length: Option<Bound<'py, PyInt>>,
    ) -> PyResult<Bound<'py, Self>> {
        PyDeque::new(iterable, max_length)?.into_wrapper()
    }
    #[staticmethod]
    #[pyo3(signature = (*elements, max_length=None))]
    fn of<'py>(
        elements: Bound<'py, PyTuple>,
        max_length: Option<Bound<'py, PyInt>>,
    ) -> PyResult<Bound<'py, Self>> {
        PyDeque::new(elements.into_any(), max_length)?.into_wrapper()
    }
    #[pyo3(signature = (data, /))]
    #[staticmethod]
    fn wrap(data: Bound<'_, PyDeque>) -> PyResult<Bound<'_, Self>> {
        data.into_wrapper()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref()
            .bind(py)
            .repr()?
            .to_string()
            .replace("deque", &Self::type_object(py).name()?.to_string())
            .replace("maxlen", "max_length")
            .pipe(Ok)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Reduced<'py>> {
        let kwargs = [("max_length", self.max_length(py)?)].into_py_dict(py)?;
        let args = (self.as_ref().clone_ref(py),);
        Ok((
            pylibs::copyreg::newobj_ex(py).clone(),
            (Self::type_object(py), args, kwargs),
        ))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }

    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.copy(py)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.as_ref().bind(py).len()
    }

    fn __getitem__<'py>(&self, key: Bound<'py, PySupportsIndex>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().bind(key.py()).as_any().get_item(key)
    }

    fn __setitem__(
        &self,
        key: Bound<'_, PySupportsIndex>,
        value: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.as_ref().bind(key.py()).set_item(key, value)
    }

    fn __delitem__(&self, key: Bound<'_, PySupportsIndex>) -> PyResult<()> {
        self.as_ref().bind(key.py()).del_item(key)
    }

    fn __contains__(&self, key: Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(key.py()).contains(key)
    }

    fn __iadd__(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let inner = slf.get().as_ref().bind(py);
        let other = if value.is(slf) { inner } else { value };
        inner.iadd(other)?;
        Ok(())
    }

    fn __add__<'py>(&self, value: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        let inner = self.as_ref().bind(py);
        try_cast! {
            match value {
                CaseExact::Deque(d) => inner
                    .as_sequence()
                    .concat(d.get().as_ref().bind(py).as_sequence())
                    .map(|x| unsafe { x.cast_into_unchecked::<PyDeque>() })
                    .and_then(Self::wrap),
                Case::PyDeque(pyd) => inner
                    .as_sequence()
                    .concat(pyd.as_sequence())
                    .map(|x| unsafe { x.cast_into_unchecked::<PyDeque>() })
                    .and_then(Self::wrap),
                _ => Err(PyTypeError::new_err("")),
            }
        }
    }

    fn __mul__<'py>(&self, value: Bound<'py, PyInt>) -> PyResult<Bound<'py, Self>> {
        self.as_ref()
            .bind(value.py())
            .mul(value)
            .map(|x| unsafe { x.cast_into_unchecked::<PyDeque>() })
            .and_then(Self::wrap)
    }
    fn __rmul__<'py>(&self, value: Bound<'py, PyInt>) -> PyResult<Bound<'py, Self>> {
        self.__mul__(value)
    }
    fn __imul__(&self, value: Bound<'_, PyInt>) -> PyResult<()> {
        self.as_ref().bind(value.py()).imul(value)?;
        Ok(())
    }

    fn __richcmp__<'py>(&self, value: &Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = value.py();
        let inner = self.as_ref().bind(py);
        try_cast! {
            match value {
                CaseExact::Deque(d) => inner.rich_compare_bool(d.get().as_ref().bind(py), op).map(Either::Left),
                Case::PyDeque(pyd) => inner.rich_compare_bool(pyd, op).map(Either::Left),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }
    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        self.as_ref().bind(py).reversed()
    }

    #[getter]
    fn max_length<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().bind(py).getattr(intern!(py, "maxlen"))
    }

    fn append(&self, x: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(x.py()).append(x)
    }

    fn append_left(&self, x: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(x.py()).append_left(x)
    }

    fn extend(slf: &Bound<'_, Self>, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = iterable.py();
        let inner = slf.get().as_ref().bind(py);
        let other = if iterable.is(slf) { inner } else { iterable };
        inner.extend(other)
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.as_ref().bind(py).clear()
    }

    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref()
            .bind(py)
            .call_method0(intern!(py, "copy"))
            .map(|x| unsafe { x.cast_into_unchecked::<PyDeque>() })
            .and_then(Self::wrap)
    }

    fn extend_left(slf: &Bound<'_, Self>, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = iterable.py();
        let inner = slf.get().as_ref().bind(py);
        let other = if iterable.is(slf) { inner } else { iterable };
        inner.extend_left(other)
    }

    fn pop_left<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().bind(py).call_method0(intern!(py, "popleft"))
    }
    #[pyo3(signature = (n=1))]
    fn rotate(slf: Bound<'_, Self>, n: isize) -> PyResult<Bound<'_, Self>> {
        slf.get().as_ref().bind(slf.py()).rotate(n).map(|()| slf)
    }

    fn insert(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).insert(index, value)
    }
    fn count<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
        self.as_ref().bind(value.py()).count(value)
    }
    #[pyo3(signature = (x, start=None, stop=None, /))]
    fn index<'py>(
        &self,
        x: &Bound<'py, PyAny>,
        start: Option<&Bound<'py, PyAny>>,
        stop: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().bind(x.py()).index(x, start, stop)
    }
    fn pop<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().bind(py).pop()
    }
    #[pyo3(signature = (value, /))]
    fn remove(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).remove(value)
    }
}
