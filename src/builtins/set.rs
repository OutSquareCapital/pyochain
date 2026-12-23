use crate::{abc, traits::PyWrapper};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    prelude::*,
    types::{PyFrozenSet, PyIterator, PyNotImplemented, PySet},
};
use pyo3_ext::{
    prelude::*,
    types::{PyCmpOut, PyIterable},
};
use pyochain_macros::{BoundFromAny, py_abc, try_cast};
use tap::prelude::*;
/// Accepted types for set operations.
/// In the case of pyochain types, we extract the inner sets.
/// For python builtins, we directly work with them and call the corresponding numeric operators
#[derive(BoundFromAny)]
enum SetCmp<'a, 'py> {
    #[cast_exact]
    PyFrozen(Borrowed<'a, 'py, PyFrozenSet>),
    #[cast_exact]
    PySet(Borrowed<'a, 'py, PySet>),
    #[cast_exact]
    Set(Borrowed<'a, 'py, Set>),
    #[cast_exact]
    SetMut(Borrowed<'a, 'py, SetMut>),
    Iterable(Borrowed<'a, 'py, PyIterable>),
}
#[py_abc(Set, SetMut)]
trait SetCmpMethods:
    PyWrapper<Wrapped: BuiltinSet + TryFromPy<PyIterable>> + TryFromPy<Self::Wrapped>
{
    fn __eq__<'py>(&self, right: Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = right.py();
        let inner = self.as_ref().bind(py);
        try_cast! {
            match right {
                CaseExact::Set(set) | CaseExact::SetMut(set) => inner.eq(set.get().as_ref().bind(py)).map(Either::Left),
                Case::PySet(pyset) | Case::PyFrozenSet(pyset) => inner.eq(pyset).map(Either::Left),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }
    fn __and__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let slf = self.as_ref().bind(py);
        match other {
            SetCmp::PyFrozen(x) => slf.intersection_fast(&x),
            SetCmp::PySet(x) => slf.intersection_fast(&x),
            SetCmp::Set(x) => slf.intersection_fast(x.get().as_ref().bind(py)),
            SetCmp::SetMut(x) => slf.intersection_fast(x.get().as_ref().bind(py)),
            SetCmp::Iterable(x) => slf.intersection(x),
        }
        .and_then(Bound::try_into_py)
    }
    fn __or__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let slf = self.as_ref().bind(py);
        match other {
            SetCmp::PyFrozen(x) => slf.union_fast(&x),
            SetCmp::PySet(x) => slf.union_fast(&x),
            SetCmp::Set(x) => slf.union_fast(x.get().as_ref().bind(py)),
            SetCmp::SetMut(x) => slf.union_fast(x.get().as_ref().bind(py)),
            SetCmp::Iterable(x) => slf.union(x),
        }
        .and_then(Bound::try_into_py)
    }
    fn __xor__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let slf = self.as_ref().bind(py);
        match other {
            SetCmp::PyFrozen(x) => slf.symmetric_difference_fast(&x),
            SetCmp::PySet(x) => slf.symmetric_difference_fast(&x),
            SetCmp::Set(x) => slf.symmetric_difference_fast(x.get().as_ref().bind(py)),
            SetCmp::SetMut(x) => slf.symmetric_difference_fast(x.get().as_ref().bind(py)),
            SetCmp::Iterable(x) => slf.symmetric_difference(x),
        }
        .and_then(Bound::try_into_py)
    }
    fn __sub__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let slf = self.as_ref().bind(py);
        match other {
            SetCmp::PyFrozen(x) => slf.difference_fast(&x),
            SetCmp::PySet(x) => slf.difference_fast(&x),
            SetCmp::Set(x) => slf.difference_fast(x.get().as_ref().bind(py)),
            SetCmp::SetMut(x) => slf.difference_fast(x.get().as_ref().bind(py)),
            SetCmp::Iterable(x) => slf.difference(x),
        }
        .and_then(Bound::try_into_py)
    }
    fn __rand__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__and__(other)
    }
    fn __ror__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__or__(other)
    }
    fn __rxor__<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__xor__(other)
    }
    fn __rsub__<'py>(&self, other: Bound<'py, PyIterable>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        other
            .try_into_py::<Self::Wrapped>()?
            .difference_fast(self.as_ref().bind(py))
            .and_then(Bound::try_into_py)
    }
    fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(other.py()).le(other)
    }
    fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(other.py()).lt(other)
    }
    fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(other.py()).ge(other)
    }
    fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(other.py()).gt(other)
    }
    #[pyo3(signature = (s, /))]
    fn isdisjoint(&self, s: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(s.py()).isdisjoint(s)
    }
    #[pyo3(signature = (other, /))]
    fn is_subset(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(other.py()).issubset(other)
    }
    #[pyo3(signature = (other, /))]
    fn is_superset(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(other.py()).issuperset(other)
    }
    #[pyo3(signature = (other, /))]
    fn intersection<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__and__(other)
    }
    #[pyo3(signature = (other, /))]
    fn union<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__or__(other)
    }
    #[pyo3(signature = (other, /))]
    fn difference<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__sub__(other)
    }
    #[pyo3(signature = (other, /))]
    fn symmetric_difference<'py>(&self, other: SetCmp<'_, 'py>) -> PyResult<Bound<'py, Self>> {
        self.__xor__(other)
    }
}
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.builtins",frozen, generic, extends=abc::PyoSet)]
pub struct Set(Py<PyFrozenSet>);
#[pymethods]
impl Set {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref()
            .bind(py)
            .into_iter()
            .collect_pytuple(py)?
            .as_any()
            .pipe(Self::get_repr)
    }

    fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(item.py()).contains(item)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().bind(py).len()
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_ref().bind(py).hash()
    }
}
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.builtins",frozen, generic, extends=abc::PyoMutableSet)]
pub struct SetMut(Py<PySet>);
#[pymethods]
impl SetMut {
    fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }
    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().bind(py).len()
    }
    fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(item.py()).contains(item)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref().bind(py).as_any().pipe(Self::get_repr)
    }
    /// NOTE: We need to use `call_method1` for in-place operators here because Pyo3 doesn't allow returning something else than `PyResult<()>`.\
    /// And if we use `PySet::__ior__`, it will return `NotImplemented` on object who are NOT subclasses of `set` or `frozenset`.\
    /// As such, it fallback to `SetMut::__ror__` which will call `SetMut::__or__` and return a new `PySet` instead of updating the current one in-place.\
    /// Which then just doesn't work since we don't return anything, so we end up creating a new set AND then discarding it.
    fn __iand__(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).intersection_update(value)
    }
    fn __ior__(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).update(value)
    }
    fn __isub__(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).difference_update(value)
    }
    fn __ixor__(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref()
            .bind(value.py())
            .symmetric_difference_update(value)
    }
    fn add(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).add(value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref().bind(py).copy().and_then(Bound::try_into_py)
    }
    fn discard(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).discard(value)?;
        Ok(())
    }
    #[pyo3(signature = (s, /))]
    fn intersection_update(&self, s: &Bound<'_, PyAny>) -> PyResult<()> {
        self.__iand__(s)
    }
    fn remove(&self, element: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(element.py()).remove(element)
    }
    #[pyo3(signature = (s, /))]
    fn symmetric_difference_update(&self, s: &Bound<'_, PyAny>) -> PyResult<()> {
        self.__ixor__(s)
    }
    #[pyo3(signature = (s, /))]
    fn update(&self, s: &Bound<'_, PyAny>) -> PyResult<()> {
        self.__ior__(s)
    }
    #[pyo3(signature = (s, /))]
    fn difference_update(&self, s: &Bound<'_, PyAny>) -> PyResult<()> {
        self.__isub__(s)
    }
}
