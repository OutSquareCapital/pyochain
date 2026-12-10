use either::Either;
use pyo3::{
    IntoPyObjectExt, PyTypeInfo,
    exceptions::PyKeyError,
    intern,
    prelude::*,
    types::{PyDict, PyMapping, PyNone, PyNotImplemented, PyTuple},
};
use tap::prelude::*;

use crate::{
    abc::{PyoCollection, PyoItemsView, PyoKeysView, PyoValuesView},
    core::{PyNull, PySome, PyoErr, PyoOk},
};
use pyo3_ext::{
    args::Sentinel,
    prelude::*,
    types::{FromCmp, PyCmpOut},
};
#[pyclass(module = "pyochain.abc",subclass, frozen, generic, mapping, extends=PyoCollection)]
pub struct PyoMapping;
#[pymethods]
impl PyoMapping {
    fn __contains__(slf: &Bound<'_, Self>, key: Bound<'_, PyAny>) -> PyResult<bool> {
        slf.get_item(key).map(|_| true).or_else(|err| {
            if err.is_instance_of::<PyKeyError>(slf.py()) {
                Ok(false)
            } else {
                Err(err)
            }
        })
    }

    fn __eq__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>) -> PyCmpOut<bool, 'py> {
        let py = slf.py();
        match other.cast::<PyMapping>() {
            Ok(other) => slf
                .call_method0(intern!(py, "items"))?
                .pipe_ref(PyDict::from_sequence)?
                .eq(other
                    .call_method0(intern!(py, "items"))?
                    .pipe_ref(PyDict::from_sequence)?)
                .map(Either::Left),
            Err(_) => PyNotImplemented::from_cmp(py),
        }
    }

    fn keys(slf: Bound<'_, Self>) -> PyResult<Bound<'_, PyoKeysView>> {
        PyoKeysView::type_object(slf.py())
            .call1((slf,))
            .map(|x| unsafe { x.cast_into_unchecked::<PyoKeysView>() })
    }

    fn values(slf: Bound<'_, Self>) -> PyResult<Bound<'_, PyoValuesView>> {
        PyoValuesView::type_object(slf.py())
            .call1((slf,))
            .map(|x| unsafe { x.cast_into_unchecked::<PyoValuesView>() })
    }

    fn items(slf: Bound<'_, Self>) -> PyResult<Bound<'_, PyoItemsView>> {
        PyoItemsView::type_object(slf.py())
            .call1((slf,))
            .map(|x| unsafe { x.cast_into_unchecked::<PyoItemsView>() })
    }

    #[pyo3(signature = (key, default=None))]
    fn get<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        slf.get_item(key).or_else(|err| {
            if err.is_instance_of::<PyKeyError>(py) {
                Ok(default.unwrap_or_else(|| PyNone::get(py).into_bound_py_any(py).unwrap()))
            } else {
                Err(err)
            }
        })
    }

    fn get_item<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        slf.get_item(key)
            .and_then(|value| PySome::new(value.unbind()).into_bound_py_any(py))
            .or_else(|err| {
                if err.is_instance_of::<PyKeyError>(py) {
                    PyNull::get(py).into_bound_py_any(py)
                } else {
                    Err(err)
                }
            })
    }

    /// Blocks `reversed()` fallback to the sequence protocol, matching `collections.abc.Mapping.__reversed__ = None`.
    #[classattr]
    fn __reversed__(py: Python<'_>) -> Py<PyAny> {
        py.None()
    }
}

#[pyclass(module = "pyochain.abc",subclass, frozen, generic, mapping, extends=PyoMapping)]
pub struct PyoMutableMapping;

#[pymethods]
impl PyoMutableMapping {
    #[pyo3(signature = (key, default = Sentinel::default()))]
    fn pop<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
        default: Sentinel<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match slf.get_item(key) {
            Ok(value) => {
                slf.del_item(key)?;
                Ok(value)
            }
            Err(err) => {
                if err.is_instance_of::<PyKeyError>(slf.py()) {
                    Option::from(default).ok_or(err)
                } else {
                    Err(err)
                }
            }
        }
    }

    fn popitem<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        slf.try_iter()?.next().map_or_else(
            || Err(PyKeyError::new_err("")),
            |k| {
                let key = k?;
                let value = slf.get_item(&key)?;
                slf.del_item(&key)?;
                Ok((key, value))
            },
        )
    }

    fn clear(slf: &Bound<'_, Self>) -> PyResult<()> {
        let py = slf.py();
        loop {
            match slf.call_method0(intern!(py, "popitem")) {
                Ok(_) => {}
                Err(err) => {
                    if err.is_instance_of::<PyKeyError>(py) {
                        return Ok(());
                    }
                    return Err(err);
                }
            }
        }
    }

    #[pyo3(signature = (other=None, **kwds))]
    fn update(
        slf: &Bound<'_, Self>,
        other: Option<Bound<'_, PyAny>>,
        kwds: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        if let Some(x) = other {
            if x.is_instance_of::<PyMapping>() {
                x.try_iter()?
                    .try_for_each(|key| key.and_then(|k| slf.set_item(&k, x.get_item(&k)?)))?;
            } else if x.hasattr("keys")? {
                x.call_method0(intern!(slf.py(), "keys"))
                    .unwrap()
                    .try_iter()?
                    .try_for_each(|key| key.and_then(|k| slf.set_item(&k, x.get_item(&k)?)))?;
            } else {
                x.try_iter()?.try_for_each(|item| {
                    let tup = item?.cast_into::<PyTuple>()?;
                    let (key, value) = (tup.get_item(0)?, tup.get_item(1)?);
                    slf.set_item(&key, &value)
                })?;
            }
        }
        if let Some(kwds) = kwds {
            kwds.items()
                .iter()
                .map(|x| unsafe { x.cast_into_unchecked::<PyTuple>() })
                .map(|x| unsafe { (x.get_item_unchecked(0), x.get_item_unchecked(1)) })
                .try_for_each(|(key, value)| slf.set_item(&key, &value))?;
        }
        Ok(())
    }
    #[pyo3(signature = (key, default=None))]
    fn setdefault<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        slf.get_item(key).or_else(|err| {
            if err.is_instance_of::<PyKeyError>(py) {
                let default = default.map_or_else(|| PyNone::get(py).into_bound_py_any(py), Ok)?;
                slf.set_item(key, &default)?;
                Ok(default)
            } else {
                Err(err)
            }
        })
    }

    fn insert<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let previous = slf.get_item(key);
        slf.set_item(key, value)?;
        previous.map_or_else(
            |_| PyNull::get(py).into_bound_py_any(py),
            |x| PySome::new(x.unbind()).into_bound_py_any(py),
        )
    }

    fn try_insert<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
        value: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if slf.contains(key)? {
            PyoErr::new(
                PyKeyError::new_err(format!(
                    "Key {} already exists with value {}.",
                    key,
                    slf.get_item(key)?
                ))
                .into_py_any(py)?,
            )
            .into_bound_py_any(py)
        } else {
            slf.set_item(key, &value)?;
            value.unbind().pipe(PyoOk::new).into_bound_py_any(py)
        }
    }

    fn remove<'py>(slf: &Bound<'py, Self>, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        slf.get_item(key)
            .and_then(|value| {
                slf.del_item(key)?;
                value.unbind().pipe(PySome::new).into_bound_py_any(py)
            })
            .or_else(|err| {
                if err.is_instance_of::<PyKeyError>(slf.py()) {
                    PyNull::get(py).into_bound_py_any(py)
                } else {
                    Err(err)
                }
            })
    }

    fn remove_entry<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        match slf.get_item(key) {
            Ok(value) => {
                slf.del_item(key)?;
                tuple!(key, &value)?
                    .into_any()
                    .unbind()
                    .pipe(PySome::new)
                    .into_bound_py_any(py)
            }
            Err(err) => {
                if err.is_instance_of::<PyKeyError>(slf.py()) {
                    PyNull::get(py).into_bound_py_any(py)
                } else {
                    Err(err)
                }
            }
        }
    }
}
