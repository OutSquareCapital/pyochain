use pyo3::{exceptions::PyTypeError, intern, prelude::*, types::PyMapping};

use crate::types;
pub trait PyMappingExtMethods<'py>: Sized {
    fn items_view(&self) -> PyResult<Bound<'py, types::PyItemsView>>;
    fn keys_view(&self) -> PyResult<Bound<'py, types::PyKeysView>>;
    fn values_view(&self) -> PyResult<Bound<'py, types::PyValuesView>>;
}

impl<'py> PyMappingExtMethods<'py> for Bound<'py, PyMapping> {
    fn items_view(&self) -> PyResult<Bound<'py, types::PyItemsView>> {
        self.call_method0(intern!(self.py(), "items"))?
            .cast_into::<types::PyItemsView>()
            .map_err(|_| PyTypeError::new_err("expected a mapping view for items"))
    }
    fn keys_view(&self) -> PyResult<Bound<'py, types::PyKeysView>> {
        self.call_method0(intern!(self.py(), "keys"))?
            .cast_into::<types::PyKeysView>()
            .map_err(|_| PyTypeError::new_err("expected a mapping view for keys"))
    }
    fn values_view(&self) -> PyResult<Bound<'py, types::PyValuesView>> {
        self.call_method0(intern!(self.py(), "values"))?
            .cast_into::<types::PyValuesView>()
            .map_err(|_| PyTypeError::new_err("expected a mapping view for values"))
    }
}
