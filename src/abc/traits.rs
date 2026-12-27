use crate::{
    abc,
    builtins::Dict,
    collections::{self, SliceViewIterator, SliceViewReverseIterator, sorted},
    iterators, mixins,
    option::{PyNull, PySome},
    result::{PyoErr, PyoOk, catch},
};
use pyo3::{
    PyTypeInfo,
    prelude::*,
    types::{DerefToPyAny, PyDict, PyTuple},
};
use pyo3_ext::prelude::*;
use pyochain_macros::py_abc;
use tap::prelude::*;
#[py_abc(Dict, collections::PyoCounter)]
pub trait ImplPyoReversible {
    fn rev<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, iterators::Iter>>;
    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, iterators::Iter>> {
        self.rev(py)
    }
}
#[py_abc(
    SliceViewIterator,
    SliceViewReverseIterator,
    abc::PyoIterator,
    iterators::OnceWith,
    iterators::Tail,
    iterators::collections::SequenceIterator,
    iterators::collections::SequenceReverseIterator,
    iterators::collections::ValuesViewIterator,
    iterators::collections::ItemsViewIterator,
    iterators::maps::MapJuxt,
    iterators::unique::UniqueIdentity,
    iterators::unique::UniqueKey,
    iterators::Intersperse,
    iterators::window::MapWindow,
    iterators::window::MapWindowStar,
    iterators::filters::FilterMap,
    iterators::filters::FilterMapStar,
    iterators::Scan,
    iterators::maps::MapWhile,
    iterators::FromFn,
    iterators::sequences::Drain,
    iterators::sequences::ExtractIf,
    iterators::Successors,
    iterators::filters::FilterStar,
    iterators::WithPosition,
    iterators::zips::ZipLongest,
    iterators::zips::Unzip,
    iterators::GroupBy,
    sorted::iter::SortedIter,
    sorted::iter::SortedIterRev,
    sorted::iter::SortedIterBounded,
    sorted::iter::SortedIterBoundedRev
)]
pub trait ImplPyoIterator: Sized {
    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }
}
#[py_abc(
    PySome,
    PyNull,
    PyoOk,
    PyoErr,
    mixins::Fluent,
    mixins::PyoPipe,
    abc::PyoIterable,
    abc::PyoIterator
)]
trait PipeMethod: PyTypeInfo {
    #[pyo3(name = "pipe", signature = (func, *args, **kwargs))]
    fn py_pipe(
        slf: Bound<'_, Self>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        func.call_concat((slf.as_any(), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }
    #[pyo3(name = "try_into", signature = (func, *exceptions))]
    fn py_try_into<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        exceptions: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        func.call1((slf,)).pipe(|res| catch(res, exceptions))
    }
}
#[py_abc(mixins::Fluent, mixins::PyoTap, abc::PyoIterable)]
trait TapMethod: PyTypeInfo {
    #[pyo3(signature = (f, *args, **kwargs))]
    fn tap<'py>(
        slf: Bound<'py, Self>,
        f: &Bound<'py, PyAny>,
        args: Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, Self>> {
        f.call_concat((slf.as_any(), args), kwargs)?;
        Ok(slf)
    }
}

#[py_abc(
    abc::PyoMappingView,
    abc::PyoKeysView,
    abc::PyoValuesView,
    abc::PyoItemsView
)]
pub trait MappingView: PyFrozenClass + DerefToPyAny {
    type M: Sized;
    #[skip]
    fn mapping(&self) -> &Py<Self::M>;
    fn __repr__(slf: Bound<'_, Self>) -> PyResult<String> {
        Ok(format!(
            "{}({:?})",
            slf.get_type().name()?,
            slf.get().mapping().bind(slf.py())
        ))
    }
    fn __len__(&self, py: Python<'_>) -> usize;
}

macro_rules! impl_mapping_view {
    ($($t:ty),* $(,)?) => {
        $(
            impl MappingView for $t {
                type M = PyAny;
                fn mapping(&self) -> &Py<Self::M> {
                    &self
                }
                fn __len__(&self, py: Python<'_>) -> usize {
                    self.mapping().bind(py).len().expect("Mapping should have a length")
                }
            }
        )*
    };
}

impl_mapping_view!(
    abc::PyoMappingView,
    abc::PyoKeysView,
    abc::PyoValuesView,
    abc::PyoItemsView,
);
