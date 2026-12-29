use std::hint::unreachable_unchecked;

use pyo3::{ffi, intern, prelude::*, types::PyString};
use tap::Pipe;

use crate::types::UnicodeByteKind;
pub trait PyStringExtMethods<'py> {
    /// Number of code points. <https://docs.python.org/3/c-api/unicode.html#c.PyUnicode_GET_LENGTH>
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// <https://docs.python.org/3/c-api/unicode.html#c.PyUnicode_KIND>
    fn kind(&self) -> UnicodeByteKind;
    /// <https://docs.python.org/3/c-api/unicode.html#c.PyUnicode_1BYTE_DATA>
    /// # Safety
    /// The string must be of kind `UnicodeByteKind::One`, otherwise the returned value is meaningless.
    unsafe fn as_bytes_8(&self) -> &[u8];
    fn join<O: IntoPyObject<'py>>(&self, iterable: O) -> PyResult<Bound<'py, PyString>>;
}
impl<'py> PyStringExtMethods<'py> for Bound<'py, PyString> {
    fn len(&self) -> usize {
        unsafe { ffi::PyUnicode_GET_LENGTH(self.as_ptr()) }.cast_unsigned()
    }
    fn kind(&self) -> UnicodeByteKind {
        match unsafe { ffi::PyUnicode_KIND(self.as_ptr()) } {
            ffi::PyUnicode_1BYTE_KIND => UnicodeByteKind::One,
            ffi::PyUnicode_2BYTE_KIND => UnicodeByteKind::Two,
            ffi::PyUnicode_4BYTE_KIND => UnicodeByteKind::Four,
            _ => unsafe { unreachable_unchecked() },
        }
    }
    unsafe fn as_bytes_8(&self) -> &[u8] {
        debug_assert!(matches!(self.kind(), UnicodeByteKind::One));
        unsafe {
            self.as_ptr()
                .pipe(|ptr| ffi::PyUnicode_DATA(ptr))
                .cast::<u8>()
                .pipe(|data| std::slice::from_raw_parts(data, self.len()))
        }
    }
    fn join<O: IntoPyObject<'py>>(&self, iterable: O) -> PyResult<Bound<'py, PyString>> {
        self.call_method1(intern!(self.py(), "join"), (iterable,))
            .map(|x| unsafe { x.cast_into_unchecked::<PyString>() })
    }
}
