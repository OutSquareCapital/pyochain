use pyo3::{
    prelude::*,
    types::{PyDict, PyFrozenSet, PyList, PySet, PyTuple},
};
/// Create a new Python list from the given arguments.\
#[macro_export]
macro_rules! list {
    ($first:expr $(, $rest:expr)* $(,)?) => {{
        let first = $first;
        ::pyo3::types::PyList::new(first.py(), [first $(, $rest)*])
    }};
}
/// Create a new Python tuple from the given arguments (one or many).
/// The `Python` token is gotten from the first argument.
#[macro_export]
macro_rules! tuple {
    ($first:expr $(, $rest:expr)* $(,)?) => {{
        let first = $first;
        ::pyo3::types::PyTuple::new(first.py(), [first $(, $rest)*])
    }};
}

pub trait NewEmpty: Sized {
    /// Create a new, empty Python collection.\
    /// The only possible error is a `MemoryError`, which is where it's fair to panic instead of returning a Result.
    /// This trait exist because "empty" constructors assume the panic for builtins collections, except for `PySet` and `PyFrozenSet`.\
    ///
    /// Can be deleted or factorized in a macro once the following issue is resolved:
    /// <https://github.com/PyO3/pyo3/issues/6074>
    fn new_empty(py: Python<'_>) -> Py<Self>;
}
impl NewEmpty for PyList {
    fn new_empty(py: Python<'_>) -> Py<Self> {
        Self::empty(py).unbind()
    }
}
impl NewEmpty for PyTuple {
    fn new_empty(py: Python<'_>) -> Py<Self> {
        Self::empty(py).unbind()
    }
}
impl NewEmpty for PyDict {
    fn new_empty(py: Python<'_>) -> Py<Self> {
        Self::new(py).unbind()
    }
}
impl NewEmpty for PySet {
    fn new_empty(py: Python<'_>) -> Py<Self> {
        Self::empty(py).unwrap().unbind()
    }
}
impl NewEmpty for PyFrozenSet {
    fn new_empty(py: Python<'_>) -> Py<Self> {
        Self::empty(py).unwrap().unbind()
    }
}
