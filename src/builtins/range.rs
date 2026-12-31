use crate::{abc, traits::IntoWrapper};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    PyTypeInfo,
    exceptions::PyTypeError,
    prelude::*,
    pyclass_init::PyClassInitializer,
    types::{PyInt, PyIterator, PyRange, PyRangeMethods, PySlice, PyTuple, PyType},
};
use pyo3_ext::{prelude::*, pylibs};
use pyochain_macros::try_cast;
use tap::prelude::*;
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.builtins",frozen, sequence, extends=abc::PyoSequence)]
pub struct Range(Py<PyRange>);
impl Range {
    pub fn new(py: Python<'_>, start: isize, stop: isize) -> PyResult<Self> {
        PyRange::new(py, start, stop).map(Bound::unbind).map(Self)
    }
    pub fn new_with_step(py: Python<'_>, start: isize, stop: isize, step: isize) -> PyResult<Self> {
        PyRange::new_with_step(py, start, stop, step)
            .map(Bound::unbind)
            .map(Self)
    }
}
#[pymethods]
impl Range {
    #[pyo3(signature = (*args))]
    #[new]
    fn py_new(args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
        let py = args.py();
        let item_at = |idx: usize| unsafe { args.get_item_unchecked(idx).extract::<isize>() };

        let inner = match args.len() {
            1 => PyRange::new(py, 0, item_at(0)?),
            2 => PyRange::new(py, item_at(0)?, item_at(1)?),
            3 => PyRange::new_with_step(py, item_at(0)?, item_at(1)?, item_at(2)?),
            invalid_length => Err(PyTypeError::new_err(format!(
                "{} expected at most 3 arguments, got {invalid_length}",
                Self::type_object(py).name()?
            ))),
        }?;

        inner.unbind().conv::<Self>().init().pipe(Ok)
    }
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, (isize, isize, isize))> {
        let inner = self.as_ref().bind(py);
        Ok((
            Self::type_object(py),
            (inner.start()?, inner.stop()?, inner.step()?),
        ))
    }
    #[getter]
    fn start(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_ref().bind(py).start()
    }
    #[getter]
    fn stop(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_ref().bind(py).stop()
    }
    #[getter]
    fn step(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_ref().bind(py).step()
    }
    pub fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().bind(py).as_sequence().len().unwrap()
    }

    fn __getitem__<'py>(
        &self,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Either<Bound<'py, Self>, Bound<'py, PyAny>>> {
        let py = index.py();
        let range = self.as_ref().bind(py);
        try_cast! {
            match index {
                Case::PySlice(slice) => range
                    .get_item(slice)
                    .map(|x| unsafe { x.cast_into_unchecked::<PyRange>() })?
                    .into_wrapper()
                    .map(Either::Left),
                object => range.get_item(object).map(Either::Right),
            }
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = Self::type_object(py).name()?;
        let inner = self.as_ref().bind(py);

        let params = format!("{}, {}, {}", inner.start()?, inner.stop()?, inner.step()?);
        Ok(format!("{name}({params})"))
    }

    fn __eq__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(value.py()).eq(value)
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_ref().bind(py).hash()
    }
    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(key.py()).as_sequence().contains(key)
    }
    pub fn __reversed__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref()
            .bind(py)
            .pipe_as_ref(pylibs::builtins::reversed)
    }
    #[pyo3(signature = (value, /))]
    fn count<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
        self.as_ref().bind(value.py()).count(value)
    }
    fn index<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
        self.as_ref().bind(value.py()).index(value)
    }
}
