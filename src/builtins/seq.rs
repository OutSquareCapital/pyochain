use crate::{abc, traits::PyWrapper};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    prelude::*,
    types::{PyInt, PyIterator, PySequence, PySlice, PyTuple},
};
use pyo3_ext::prelude::*;
use pyochain_macros::try_cast;
use tap::prelude::*;
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.builtins",frozen, generic, sequence, extends=abc::PyoSequence)]
pub struct Seq(Py<PyTuple>);
#[pymethods]
impl Seq {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref().bind(py).as_any().pipe(Self::get_repr)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }

    fn __len__(&self, py: Python) -> usize {
        self.as_ref().bind(py).len()
    }

    fn __getitem__<'py>(
        &self,
        index: Bound<'py, PyAny>,
    ) -> PyResult<Either<Bound<'py, Self>, Bound<'py, PyAny>>> {
        let tuple = self.as_ref().bind(index.py()).as_any();
        try_cast! {
            match index {
                Case::PySlice(slice) => tuple
                    .get_item(slice)
                    .map(|x| unsafe { x.cast_into_unchecked::<PyTuple>() })?
                    .try_into_py()
                    .map(Either::Left),
                object => tuple.get_item(object).map(Either::Right),
            }
        }
    }

    fn __eq__(&self, other: Bound<'_, PyAny>) -> PyResult<bool> {
        let py = other.py();
        let inner = self.as_ref().bind(py);
        try_cast! {
            match other {
                CaseExact::Seq(seq) => inner.eq(seq.get().as_ref().bind(py)),
                CaseExact::PyTuple(tuple) => inner.eq(tuple),
                _ => Ok(false),
            }
        }
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_ref().bind(py).hash()
    }
    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(key.py()).contains(key)
    }
    fn __lt__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref()
            .bind(value.py())
            .lt(Self::extract_union(value)?)
    }
    fn __le__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref()
            .bind(value.py())
            .le(Self::extract_union(value)?)
    }
    fn __gt__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref()
            .bind(value.py())
            .gt(Self::extract_union(value)?)
    }
    fn __ge__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref()
            .bind(value.py())
            .ge(Self::extract_union(value)?)
    }
    fn __add__<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.concat(value)
    }
    fn __mul__<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.repeat(value)
    }
    fn __rmul__<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.repeat(value)
    }
    fn __repeat__<'py>(&self, py: Python<'py>, count: isize) -> PyResult<Bound<'py, Self>> {
        self.repeat(&PyInt::new(py, count))
    }
    fn __concat__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.concat(other)
    }
    fn __inplace_concat__<'py>(
        &self,
        other: &Bound<'py, PySequence>,
    ) -> PyResult<Bound<'py, PySequence>> {
        let py = other.py();
        let tup = Self::extract_union(other)?.as_sequence();
        self.as_ref().bind(py).as_sequence().in_place_concat(tup)
    }
    fn __inplace_repeat__<'py>(
        &self,
        py: Python<'py>,
        count: isize,
    ) -> PyResult<Bound<'py, PySequence>> {
        self.as_ref()
            .bind(py)
            .as_sequence()
            .in_place_repeat(count.cast_unsigned())
    }
    #[pyo3(signature = (value, /))]
    fn count<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
        self.as_ref().bind(value.py()).count(value)
    }
    #[pyo3(signature = (value, start = None, stop = None, /))]
    fn index<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        start: Option<&Bound<'py, PyAny>>,
        stop: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        PySequenceExtMethods::index(self.as_ref().bind(value.py()), value, start, stop)
    }

    fn repeat<'py>(&self, n: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = n.py();
        self.as_ref()
            .bind(py)
            .mul(n)
            .map(|x| unsafe { x.cast_into_unchecked::<PyTuple>() })
            .and_then(Bound::try_into_py)
    }
    fn concat<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let other_seq = Self::extract_union(other)?.as_sequence();
        self.as_ref()
            .bind(py)
            .as_sequence()
            .concat(other_seq)
            .map(|x| unsafe { x.cast_into_unchecked::<PyTuple>() })
            .and_then(Bound::try_into_py)
    }
}
