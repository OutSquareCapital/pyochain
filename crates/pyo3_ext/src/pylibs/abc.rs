use pyo3::{prelude::*, types::PyType};

use crate::pylibs::registery::abc;

pub fn meta(py: Python<'_>) -> &Bound<'_, PyType> {
    abc::ABC_META.import(py)
}

pub fn init(cls: &Bound<'_, PyType>) -> PyResult<()> {
    abc::ABC_INIT.import(cls.py()).call1((cls,))?;
    Ok(())
}

pub fn register(cls: &Bound<'_, PyType>, subclass: &Bound<'_, PyType>) -> PyResult<()> {
    abc::ABC_REGISTER.import(cls.py()).call1((cls, subclass))?;
    Ok(())
}
