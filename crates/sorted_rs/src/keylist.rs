use std::range::Range;

use crate::{
    KeyList,
    bisect::Bisect,
    bounds::{Loc, RawIrangeSpecs},
    chunks::ChunksWithKeys,
    iter::IrangeBounds,
    search::Search,
    sort::WithKey,
    traits::ListsMethods,
};
use pyo3::prelude::*;
use pyo3_ext::args::BoundedEnum;
use tap::prelude::*;
impl ListsMethods for KeyList {
    type Chunks = ChunksWithKeys;
    type Key<'py> = WithKey<'py>;
    fn key_func<'py>(&self, py: Python<'py>) -> Self::Key<'py> {
        self.func.clone_ref(py).into_bound(py).pipe(WithKey)
    }
    fn new_empty(&self, py: Python<'_>) -> Self {
        Self::new(self.func.clone_ref(py))
    }
    fn copy(&self, py: Python<'_>) -> Self {
        Self {
            inner: self.inner.clone_ref(py),
            func: self.func.clone_ref(py),
        }
    }
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>> {
        let py = specs.0.py();
        IrangeBounds::with_keys(specs, self.func.bind(py))
    }
    fn append(&mut self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let key = self.call_fn(&value)?;
        self.append_item(value.py(), (key.unbind(), value.unbind()))
    }

    #[inline]
    fn bisect<const LEFT: bool>(&mut self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.call_fn(value)
            .and_then(|x| self.bisect_by_key::<LEFT>(&x))
    }
    fn count(&mut self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        let key = self.call_fn(value)?;
        match self.try_bisect_left(&key).transpose()? {
            None | Some(Bisect::MaxesLen(_)) => Ok(0),
            Some(Bisect::AtLoc(loc)) => Search::new(self, loc, value, &key).count(),
        }
    }
    fn index_inner(
        &mut self,
        value: &Bound<'_, PyAny>,
        range: Range<usize>,
    ) -> PyResult<Option<usize>> {
        let key = self.call_fn(value)?;
        self.try_bisect_left(&key)
            .transpose()?
            .and_then(Bisect::on_index)
            .and_then(|loc| Search::new(self, loc, value, &key).index_by_key(range))
            .transpose()
    }
    fn find(&self, value: &Bound<'_, PyAny>) -> PyResult<Option<Loc>> {
        let key = self.call_fn(value)?;
        match self.try_bisect_left(&key).transpose()? {
            None | Some(Bisect::MaxesLen(_)) => Ok(None),
            Some(Bisect::AtLoc(loc)) => Search::new(self, loc, value, &key).find(),
        }
    }
}
