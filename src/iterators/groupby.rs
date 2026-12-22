use pyo3::{
    prelude::*,
    types::{PyIterator, PyTuple},
};
use pyo3_ext::prelude::*;
use tap::Pipe;

use super::Iter;
#[pyclass(module = "pyochain.iterator", frozen)]
pub struct GroupBy(pub Py<PyIterator>);
#[pymethods]
impl GroupBy {
    fn __next__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, Iter>)>> {
        self.0
            .clone_ref(py)
            .into_bound(py)
            .next()
            .transpose()?
            .map(|item| unsafe { item.cast_into_unchecked::<PyTuple>() })
            .map(|tup| unsafe {
                let key = tup.get_item_unchecked(0);
                let group = tup
                    .get_item_unchecked(1)
                    .try_iter()
                    .unwrap()
                    .try_into_py()
                    .unwrap();
                (key, group)
            })
            .pipe(Ok)
    }
}
