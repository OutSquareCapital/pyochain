use either::Either;
use pyo3::{BoundObject, basic::CompareOp, prelude::*, types::PyNotImplemented};
use tap::Pipe;

use crate::types::PyCmpOut;

/// Small extension trait for `PyNotImplemented` to allow for easy conversion to `PyCmpOut`.
pub trait FromCmp<'py, T> {
    fn from_cmp(py: Python<'py>) -> PyCmpOut<'py, T>;
}

impl<'py, T> FromCmp<'py, T> for PyNotImplemented {
    fn from_cmp(py: Python<'py>) -> PyCmpOut<'py, T> {
        Ok(PyNotImplemented::get(py).into_bound().pipe(Either::Right))
    }
}

pub trait CompareOpExtMethods {
    /// If two objects are the same, we know that they are equal.
    /// Return `true` if the comparison operator is one of `Eq`, `Le`, or `Ge`.
    fn on_identity(&self) -> bool;
    /// Return the corresponding comparison function for the given `CompareOp`.\
    /// Allow to handle both Rust and Python values with the same variant of `CompareOp`.
    fn as_fn<T: PartialOrd + PartialEq>(&self) -> impl Fn(&T, &T) -> bool;
}
impl CompareOpExtMethods for CompareOp {
    #[inline]
    fn on_identity(&self) -> bool {
        matches!(self, Self::Eq | Self::Le | Self::Ge)
    }
    #[inline]
    fn as_fn<T: PartialOrd + PartialEq>(&self) -> impl Fn(&T, &T) -> bool {
        match self {
            Self::Lt => PartialOrd::lt,
            Self::Le => PartialOrd::le,
            Self::Gt => PartialOrd::gt,
            Self::Ge => PartialOrd::ge,
            Self::Eq => PartialEq::eq,
            Self::Ne => PartialEq::ne,
        }
    }
}
