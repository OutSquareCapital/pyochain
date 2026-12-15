//! Traits extending the functionality of various pre-existing Pyo3 types

pub(crate) mod cmp;
pub(crate) mod dict;
pub(crate) mod enums;
pub(crate) mod exceptions;
pub(crate) mod iterator;
pub(crate) mod list;
pub(crate) mod mapping;
pub(crate) mod numbers;
pub(crate) mod pyany;
pub(crate) mod pystring;
pub(crate) mod range;
pub(crate) mod sequence;
pub(crate) mod sets;

use pyo3::{intern, prelude::*, types::DerefToPyAny};

#[inline(always)]
pub(super) fn copy_method<'py, T: DerefToPyAny>(obj: &Bound<'py, T>) -> PyResult<Bound<'py, T>> {
    obj.call_method0(intern!(obj.py(), "copy"))
        .map(|x| unsafe { x.cast_into_unchecked::<T>() })
}
