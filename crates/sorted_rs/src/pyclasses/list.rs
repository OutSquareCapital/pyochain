use pyo3::{exceptions::PyNotImplementedError, prelude::*};
use pyo3_ext::types::PyCmpOut;
use tap::prelude::*;

use crate::{
    IntoList, List,
    pyclasses::CollectionLocked,
    types::{IndexOut, IntoIndex, SeqOrAny},
};

pub trait ListLocked: CollectionLocked<T = List<<Self as CollectionLocked>::C>> {
    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let out = IntoList::try_new::<Self>(other)?;
        self.read()?.concat(py, out)?.conv::<Self>().into_bound(py)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.copy(py)
    }
    fn __eq__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.read()?.eq(other)
    }

    fn __ne__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.read()?.ne(other)
    }

    fn __lt__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.read()?.lt(other)
    }

    fn __gt__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.read()?.gt(other)
    }

    fn __le__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.read()?.le(other)
    }

    fn __ge__<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.read()?.ge(other)
    }

    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        self.write()?.del_item_or_slice(index)
    }

    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.read()?.get_item_or_slice(index)
    }
    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.__add__(other)
    }
    fn __rmul__<'py>(&self, py: Python<'py>, num: usize) -> PyResult<Bound<'py, Self>> {
        self.__mul__(py, num)
    }
    fn __setitem__(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.set_item(index, value)
    }

    fn __iadd__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.extend(&other)
    }
    fn __mul__<'py>(&self, py: Python<'py>, num: usize) -> PyResult<Bound<'py, Self>> {
        self.read()?.mul(py, num)?.conv::<Self>().into_bound(py)
    }
    fn __imul__(&self, py: Python<'_>, num: usize) -> PyResult<()> {
        self.write()?.imul(py, num)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.read()?.contains(value)
    }
    fn append(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.append(value)
    }
    fn clear(&self) -> PyResult<()> {
        self.write().map(|mut x| x.clear())
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<usize> {
        self.read()?.count(&value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read()?.clone_ref(py).conv::<Self>().into_bound(py)
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.discard(&value)
    }
    fn extend(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = iterable.py();
        let out = IntoList::try_new::<Self>(iterable)?;
        self.write()?.extend(py, out)
    }
    #[allow(unused_variables)]
    fn insert(&self, index: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.append(value)
    }
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        self.write()?.pop(py, index)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.remove(value)
    }
    fn reverse(&self) -> PyResult<()> {
        let msg = "use ``sl.rev()`` instead";
        Err(PyNotImplementedError::new_err(msg))
    }
}
impl<T: CollectionLocked<T = List<<T as CollectionLocked>::C>>> ListLocked for T {}
