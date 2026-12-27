use parking_lot::RwLock;

use either::Either;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PySet, PySlice},
};

use crate::{ChunksByKey, ChunksByVal, Collection, List};

/// A `Vec` which contains python objects.
pub type VecPy = Vec<Py<PyAny>>;
/// A pair of items of the same type.
pub type Pair<T> = (T, T);
/// Arguments for an indexing (list[...]) operations
pub type IntoIndex<'py> = Either<Bound<'py, PySlice>, isize>;
/// Return type from an indexing operation
pub type IndexOut<'py> = Either<Bound<'py, PyList>, Bound<'py, PyAny>>;
pub type ListOfVals = List<ChunksByVal>;
pub type ListOfKeys = List<ChunksByKey>;
pub type Dict<T> = Collection<T, PyDict>;
pub type Set<T> = Collection<T, PySet>;
/// A sorted dict coming from python
pub type DictRef<T> = Py<RwLock<Dict<T>>>;
