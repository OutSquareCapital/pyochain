use pyo3::{prelude::*, types::PyIterator};

use crate::pylibs::iter::NativeIter;
pub trait PyIteratorExtMethods<'py> {
    fn into_native(self) -> NativeIter<Bound<'py, PyIterator>>;
    fn as_native(&self) -> NativeIter<&Bound<'py, PyIterator>>;
}
impl<'py> PyIteratorExtMethods<'py> for Bound<'py, PyIterator> {
    fn into_native(self) -> NativeIter<Bound<'py, PyIterator>> {
        NativeIter::new(self)
    }
    fn as_native(&self) -> NativeIter<&Bound<'py, PyIterator>> {
        NativeIter::new(self)
    }
}
