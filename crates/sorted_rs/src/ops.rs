use pyo3::Python;

use crate::{chunks::Chunks, inner::InnerList};

pub(super) enum Expand {
    MustSplit(usize),
    IdxBuilt(usize),
    NoOp,
}
impl Expand {
    #[inline(always)]
    #[must_use]
    pub fn new<C: Chunks>(list: &InnerList<C>, pos: usize) -> Self {
        if list.load.must_split(list.chunks.len_at_pos(pos)) {
            Self::MustSplit(pos)
        } else if list.lengths.is_built() {
            Self::IdxBuilt(pos)
        } else {
            Self::NoOp
        }
    }
    #[inline(always)]
    pub(crate) fn expand<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) {
        match self {
            Self::MustSplit(pos) => {
                let load = *list.load;
                let last_max = list.chunks.split(py, pos, load);
                list.maxes.insert(pos + 1, last_max);
                list.refresh_max(py, pos);
                list.lengths.inner.clear();
            }
            Self::IdxBuilt(pos) => list.lengths.add_at(pos, 1),
            Self::NoOp => (),
        }
    }
}
