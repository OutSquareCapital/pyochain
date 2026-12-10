use pyo3::{exceptions::PyKeyError, intern, prelude::*};
use pyo3_ext::{
    prelude::*,
    types::{PyAbstractSet, PyMutableSet},
};

use crate::abc::{PyoSet, set::py_from_iterable};
#[pyclass(module = "pyochain.abc",subclass, frozen, generic, extends=PyoSet)]
pub struct PyoMutableSet;

#[pymethods]
impl PyoMutableSet {
    fn __ior__<'py>(slf: &Bound<'py, Self>, it: &Bound<'py, PyAny>) -> PyResult<()> {
        let slf = slf.as_abstract();
        it.try_iter()?.try_for_each(|value| slf.add(&value?))
    }
    fn __iand__<'py>(slf: &Bound<'py, Self>, it: &Bound<'py, PyAny>) -> PyResult<()> {
        slf.sub(it)?
            .try_iter()?
            .try_for_each(|value| slf.as_abstract().discard(&value?))
    }
    fn __isub__<'py>(slf: &Bound<'py, Self>, it: &Bound<'py, PyAny>) -> PyResult<()> {
        let py = slf.py();
        if it.is(slf) {
            slf.call_method0(intern!(py, "clear"))?;
        } else {
            for value in it.try_iter()? {
                slf.as_abstract().discard(&value?)?;
            }
        }
        Ok(())
    }
    fn __ixor__<'py>(slf: &Bound<'py, Self>, it: Bound<'py, PyAny>) -> PyResult<()> {
        let py = slf.py();
        if it.is(slf) {
            slf.call_method0(intern!(py, "clear"))?;
            Ok(())
        } else {
            it.cast::<PyAbstractSet>()
                .ok()
                .map(|x| py_from_iterable(slf, x))
                .transpose()?
                .map(Bound::into_any)
                .unwrap_or(it)
                .try_iter()?
                .try_for_each(|value| {
                    let v = value?;
                    if slf.contains(&v)? {
                        slf.as_abstract().discard(&v)
                    } else {
                        slf.as_abstract().add(&v)?;
                        Ok(())
                    }
                })
        }
    }
    fn remove(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if slf.contains(value)? {
            slf.as_abstract().discard(value)
        } else {
            Err(PyKeyError::new_err(format!("{value}")))
        }
    }
    fn pop<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.try_iter()?
            .next()
            .transpose()?
            .map(|value| slf.as_abstract().discard(&value).map(|()| value))
            .transpose()?
            .ok_or_else(|| PyKeyError::new_err("pop from an empty set"))
    }
    fn clear(slf: &Bound<'_, Self>) -> PyResult<()> {
        loop {
            match slf.try_iter()?.next() {
                Some(Err(e)) => return Err(e),
                None => break Ok(()),
                Some(Ok(v)) => slf.as_abstract().discard(&v)?,
            }
        }
    }
}
trait BoundMutableSet<'py> {
    fn as_abstract(&self) -> &Bound<'py, PyMutableSet>;
}
impl<'py> BoundMutableSet<'py> for Bound<'py, PyoMutableSet> {
    fn as_abstract(&self) -> &Bound<'py, PyMutableSet> {
        unsafe { self.cast_unchecked::<PyMutableSet>() }
    }
}
