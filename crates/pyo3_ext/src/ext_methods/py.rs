use either::Either;
use pyo3::{ffi, prelude::*};

/// Convenience trait for enums with a lifetime bounded to the python interpreter.
///
/// # Safety
/// Types like `Option<Bound<'py, T>>` with one variant who's by definition bounded to the python lifetime,
/// makes the enum itself bounded to it as well.\
/// This means that getting a python token bounded to the same lifetime is safe.
pub unsafe trait BoundedEnum<'py> {
    #[inline(always)]
    fn py(&self) -> Python<'py> {
        unsafe { assume_attached() }
    }
}
unsafe impl<'py, T> BoundedEnum<'py> for Option<Bound<'py, T>> {}
unsafe impl<'py, T> BoundedEnum<'py> for Option<&Bound<'py, T>> {}
unsafe impl<'py, T, E> BoundedEnum<'py> for Result<Bound<'py, T>, E> {}
unsafe impl<'py, T, U> BoundedEnum<'py> for Either<Bound<'py, T>, U> {}

/// Like [`Python::assume_attached`], but asserts in debug builds that the thread is attached to the interpreter.
/// # Safety
/// The current thread must be attached to the Python interpreter.
#[must_use]
#[inline(always)]
pub unsafe fn assume_attached<'py>() -> Python<'py> {
    unsafe {
        debug_assert_eq!(ffi::PyGILState_Check(), 1);
        Python::assume_attached()
    }
}

pub trait PyExtMethods<T> {
    /// Like [`Py::bind`], without needing a `Python` token.
    /// # Safety
    /// The current thread must be attached to the Python interpreter.
    unsafe fn bind_unchecked<'py>(&self) -> &Bound<'py, T>;
}
impl<T> PyExtMethods<T> for Py<T> {
    #[inline(always)]
    unsafe fn bind_unchecked<'py>(&self) -> &Bound<'py, T> {
        self.bind(unsafe { assume_attached() })
    }
}
