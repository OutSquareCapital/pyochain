use pyo3::{basic::CompareOp, exceptions::PyNotImplementedError, prelude::*};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use std::borrow::Borrow;
use tap::prelude::*;

use crate::{
    core::Inner,
    extend::IntoList,
    get_item::Getter,
    item::KeyFunc,
    pyclasses::CollectionLocked,
    types::{IndexOut, IntoIndex, List, SeqOrAny},
};

pub trait ListLocked: CollectionLocked<T = ()> {
    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        IntoList::try_new::<Self>(other, &self.as_ref().func)?
            .concat_into(py, &self.as_ref().read(py).list)?
            .pipe(|list| List::new(self.as_ref().func.clone_ref(py), Inner::new(list, ())))
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn __delitem__(&self, index: IntoIndex<'_>) -> PyResult<()> {
        let py = index.py();
        Getter::new(index).del_from_list(&mut self.as_ref().write(py).list)
    }
    fn __getitem__<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.as_ref().read(index.py()).list.get_item_or_slice(index)
    }
    fn __setitem__(&self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let slf = self.as_ref();
        slf.func
            .val_to_item(value)
            .and_then(|item| slf.write(py).list.set_item(py, index, item))
    }
    fn __mul__<'py>(&self, num: Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = num.py();
        let slf = self.as_ref();
        slf.read(py)
            .list
            .mul(num)?
            .pipe(|list| List::new(slf.func.clone_ref(py), Inner::new(list, ())))
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn __imul__(&self, num: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().write(num.py()).list.imul(num)
    }
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let slf = self.as_ref();
        let key = slf.func.call_on(value)?;
        slf.read(value.py()).list.contains(key.borrow(), value)
    }
    fn append(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let slf = self.as_ref();
        slf.func
            .val_to_item(value)
            .and_then(|item| slf.write(py).list.append(py, item))
    }
    fn cmp<'py>(&self, other: SeqOrAny<'py>, op: CompareOp) -> PyCmpOut<'py, bool> {
        self.as_ref().read(other.py()).list.cmp(other, op)
    }
    fn clear(&self, py: Python<'_>) {
        self.as_ref().write(py).list.clear();
    }
    fn count(&self, value: Bound<'_, PyAny>) -> PyResult<usize> {
        let slf = self.as_ref();
        let key = slf.func.call_on(&value)?;
        slf.read(value.py()).list.count(key.borrow(), &value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let slf = self.as_ref();
        let list = Inner::new(slf.read(py).list.clone_ref(py), ());
        List::new(slf.func.clone_ref(py), list)
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let slf = self.as_ref();
        let key = slf.func.call_on(&value)?;
        slf.write(value.py()).list.discard(key.borrow(), &value)
    }
    fn extend(&self, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = iterable.py();
        IntoList::try_new::<Self>(iterable, &self.as_ref().func)?
            .extend_into(py, &mut self.as_ref().write(py).list)
    }
    fn pop<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().write(py).list.pop(py, index)
    }
    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let slf = self.as_ref();
        let key = slf.func.call_on(value)?;
        slf.write(value.py()).list.remove(key.borrow(), value)
    }
    fn reverse(&self) -> PyResult<()> {
        let msg = "use ``sl.rev()`` instead";
        Err(PyNotImplementedError::new_err(msg))
    }
}
impl<T: CollectionLocked<T = ()>> ListLocked for T {}
