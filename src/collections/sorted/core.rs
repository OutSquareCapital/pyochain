use crate::{
    builtins::PyoVec,
    collections::sorted::{
        self,
        iter::{SortedIter, SortedIterBounded, SortedIterRev},
    },
};
use either::Either;
use parking_lot::RwLock;
use pyo3::{
    prelude::*,
    types::{PyTuple, PyType},
};
use pyo3_ext::prelude::*;
use pyochain_macros::py_abc;
use sorted_rs::{ChunksByKey, ChunksByVal, iter, prelude::*, types};
use tap::prelude::*;

pub(crate) type ObjOrVec<'py> = PyResult<Either<Bound<'py, PyoVec>, Bound<'py, PyAny>>>;
pub(super) type IterRes<'py> = PyResult<Bound<'py, SortedIterBounded>>;

macro_rules! impl_getters {
    ($($from:ty => $into:ty[$chunks:ty]),+ $(,)?) => {
        $(
            impl From<$from> for $into {
                fn from(inner: $from) -> Self {
                    Self(RwLock::new(inner))
                }
            }
            impl AsRef<RwLock<<$into as CollectionLocked>::T>> for $into {
                fn as_ref(&self) -> &RwLock<<$into as CollectionLocked>::T> {
                    &self.0
                }
            }
            impl CollectionLocked for $into {
                 type T = $from;
                 type C = $chunks;
             }
        )+
    };
}

impl_getters! {
    types::Dict<ChunksByVal> => sorted::SortedDict[ChunksByVal],
    types::Dict<ChunksByKey> => sorted::SortedKeyDict[ChunksByKey],
    types::ListOfKeys => sorted::SortedKeyList[ChunksByKey],
    types::ListOfVals => sorted::SortedList[ChunksByVal],
    types::Set<ChunksByVal> => sorted::SortedSet[ChunksByVal],
    types::Set<ChunksByKey> => sorted::SortedKeySet[ChunksByKey],
}
#[py_abc(
    sorted::SortedList,
    sorted::SortedKeyList,
    sorted::SortedSet,
    sorted::SortedKeySet,
    sorted::SortedDict,
    sorted::SortedKeyDict
)]
pub(super) trait SortedCollectionsMethods: CollectionLocked {
    fn __len__(&self, py: Python<'_>) -> usize {
        CollectionLocked::__len__(self, py)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        CollectionLocked::__repr__(self, py)
    }
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        CollectionLocked::__reduce__(self, py)
    }
    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, SortedIter>> {
        let py = slf.py();
        slf.conv::<iter::Fwd>()
            .conv::<SortedIter>()
            .init()
            .into_bound(py)
    }
    fn __reversed__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, SortedIterRev>> {
        let py = slf.py();
        slf.conv::<iter::Rev>()
            .conv::<SortedIterRev>()
            .init()
            .into_bound(py)
    }
    fn rev<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, SortedIterRev>> {
        Self::__reversed__(slf)
    }
    fn bisect_left(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        CollectionLocked::bisect_left(self, value)
    }
    fn bisect_right(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        CollectionLocked::bisect_right(self, value)
    }
    #[pyo3(signature = (value, start = None, stop = None, /))]
    fn index(
        &self,
        value: Bound<'_, PyAny>,
        start: Option<isize>,
        stop: Option<isize>,
    ) -> PyResult<usize> {
        CollectionLocked::index(self, value, start, stop)
    }
    #[pyo3(signature = (minimum = None, maximum = None, inclusive = (true, true)))]
    fn irange<'py>(
        slf: &Bound<'py, Self>,
        minimum: Option<Bound<'py, PyAny>>,
        maximum: Option<Bound<'py, PyAny>>,
        inclusive: (bool, bool),
    ) -> IterRes<'py> {
        iter::Builder::new(slf)
            .irange::<true>((minimum, maximum, inclusive))?
            .build()
    }
    #[pyo3(signature = (start = None, stop = None))]
    fn islice<'py>(
        slf: &Bound<'py, Self>,
        start: Option<isize>,
        stop: Option<isize>,
    ) -> IterRes<'py> {
        iter::Builder::new(slf).islice((start, stop)).build()
    }
    fn reset(&self, load: &Bound<'_, PyAny>) -> PyResult<()> {
        CollectionLocked::reset(self, load)
    }
}

#[py_abc(sorted::SortedKeyList, sorted::SortedKeySet, sorted::SortedKeyDict)]
pub(super) trait KeyedSortedCollection: SortedCollectionsMethods
where
    Self: CollectionLocked<C = ChunksByKey>,
{
    #[pyo3(signature = (min_key = None, max_key = None, inclusive = (true, true)))]
    fn irange_key<'py>(
        slf: &Bound<'py, Self>,
        min_key: Option<Bound<'py, PyAny>>,
        max_key: Option<Bound<'py, PyAny>>,
        inclusive: (bool, bool),
    ) -> IterRes<'py> {
        iter::Builder::new(slf)
            .irange::<false>((min_key, max_key, inclusive))?
            .build()
    }
    fn bisect_key_left(&self, key: &Bound<'_, PyAny>) -> PyResult<usize> {
        CollectionLocked::bisect_key_left(self, key)
    }
    fn bisect_key_right(&self, key: &Bound<'_, PyAny>) -> PyResult<usize> {
        CollectionLocked::bisect_key_right(self, key)
    }
}
