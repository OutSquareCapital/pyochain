use pyo3::{basic::CompareOp, exceptions::PyNotImplementedError, prelude::*};
use pyo3_ext::types::PyCmpOut;
use tap::prelude::*;

use crate::{
    IntoList, List,
    get_item::Getter,
    pyclasses::CollectionLocked,
    types::{IndexOut, IntoIndex, SeqOrAny},
};

pub trait ListLocked: CollectionLocked<T = List<<Self as CollectionLocked>::C>> {
    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        IntoList::try_new::<Self>(other)?
            .concat_into(py, &*self.read()?)?
            .conv::<Self>()
            .into_bound(py)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        Getter::new(index).del_from_list(&mut *self.write()?)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.read()?.get_item_or_slice(index)
    }
    fn __setitem__(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.set_item(index, value)
    }
    fn __mul__<'py>(&self, num: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = num.py();
        self.read()?.mul(num)?.conv::<Self>().into_bound(py)
    }
    fn __imul__(&self, num: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.imul(num)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.read()?.contains(value)
    }
    fn append(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.append(value)
    }
    fn cmp<'py>(&self, other: SeqOrAny<'py>, op: CompareOp) -> PyCmpOut<'py, bool> {
        self.read()?.cmp(other, op)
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
