use derive_new::new;
use pyo3::{
    intern,
    prelude::*,
    types::{PyIterator, PyString},
};

/// Equivalent of a `Literal` in Python.\
/// Defining an Enum here, I feel isn't needed since we only pass around the string values, and we don't need to do anything with them later.
enum PosKinds {
    First,
    Middle,
    Last,
    Only,
}
impl PosKinds {
    #[inline(always)]
    fn new(did_iter: bool, has_next: bool) -> Self {
        match (did_iter, has_next) {
            (false, true) => PosKinds::First,
            (false, false) => PosKinds::Only,
            (true, true) => PosKinds::Middle,
            (true, false) => PosKinds::Last,
        }
    }
    #[inline(always)]
    fn as_str<'py>(&self, py: Python<'py>) -> &'py Bound<'py, PyString> {
        match self {
            Self::First => intern!(py, "first"),
            Self::Only => intern!(py, "only"),
            Self::Middle => intern!(py, "middle"),
            Self::Last => intern!(py, "last"),
        }
    }
}
#[derive(new)]
#[pyclass(module = "pyochain._iterators")]
pub struct WithPosition {
    #[new(into)]
    iter: Py<PyIterator>,
    #[new(default)]
    did_iter: bool,
    #[new(default)]
    peeked: Option<Py<PyAny>>,
}
#[pymethods]
impl WithPosition {
    fn __next__(
        mut slf: PyRefMut<'_, Self>,
    ) -> PyResult<Option<(&Bound<'_, PyString>, Bound<'_, PyAny>)>> {
        let py = slf.py();
        let mut iterator = slf.iter.clone_ref(py).into_bound(py);

        let current = match slf.peeked.take() {
            Some(item) => item.into_bound(py),
            None => match iterator.next() {
                Some(item) => item?,
                None => return Ok(None),
            },
        };

        let has_next = match iterator.next() {
            Some(item) => {
                slf.peeked = Some(item?.unbind());
                true
            }
            None => false,
        };
        let position = PosKinds::new(slf.did_iter, has_next);
        slf.did_iter = true;
        Ok(Some((position.as_str(py), current)))
    }
}
