use pyo3::prelude::*;

use crate::pylibs::registery::NEWOBJ_EX;

#[inline(always)]
pub fn newobj_ex(py: Python<'_>) -> &Bound<'_, PyAny> {
    NEWOBJ_EX.import(py)
}
