use std::range::Range;

use pyo3::prelude::*;
use tap::{Conv, Pipe};

use crate::{
    List,
    bisect::Bisect,
    bounds::{Loc, RawIrangeSpecs},
    chunks::VecOfChunks,
    iter::IrangeBounds,
    search::Search,
    sort::Identity,
    traits::ListsMethods,
};

impl ListsMethods for List {
    type Chunks = VecOfChunks;
    type Key<'py> = Identity<'py>;
    fn new_empty(&self, _py: Python<'_>) -> Self {
        Self::default()
    }
    fn copy(&self, py: Python<'_>) -> Self {
        Self(self.0.clone_ref(py))
    }
    fn key_func<'py>(&self, py: Python<'py>) -> Self::Key<'py> {
        Identity(py)
    }
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>> {
        specs.conv::<IrangeBounds>().pipe(Ok)
    }
    fn append(&mut self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.append_item(value.py(), value.unbind())
    }
    #[inline]
    fn bisect<const LEFT: bool>(&mut self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.bisect_by_key::<LEFT>(value)
    }
    fn count(&mut self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        match self.try_bisect_left(value)? {
            Bisect::Empty | Bisect::MaxesLen(_) => Ok(0),
            Bisect::AtLoc(left) => match self.try_bisect_right(value)? {
                Bisect::Empty => unreachable!(),
                Bisect::MaxesLen(_) => Ok(self.len() - left.into_index(self)),
                Bisect::AtLoc(right) => {
                    if left.pos == right.pos {
                        Ok(right.idx - left.idx)
                    } else {
                        let right_idx = right.into_index(self);
                        let left_idx = left.into_index(self);
                        Ok(right_idx - left_idx)
                    }
                }
            },
        }
    }
    fn index_inner(
        &mut self,
        value: &Bound<'_, PyAny>,
        range: Range<usize>,
    ) -> PyResult<Option<usize>> {
        self.try_bisect_left(value)?
            .on_index()
            .and_then(|x| Search::new(self, x, value, value).index_by_val(range))
            .transpose()
    }
    #[inline]
    fn find(&self, value: &Bound<'_, PyAny>) -> PyResult<Option<Loc>> {
        match self.try_bisect_left(value)? {
            Bisect::Empty | Bisect::MaxesLen(_) => Ok(None),
            Bisect::AtLoc(loc) => match self.chunks.get_at(loc).bind(value.py()).eq(value) {
                Ok(true) => Ok(Some(loc)),
                Ok(false) => Ok(None),
                Err(err) => Err(err),
            },
        }
    }
}
