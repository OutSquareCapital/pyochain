use derive_more::From;
use itertools::Itertools;
use parking_lot::RwLock;
use pyo3::{prelude::*, types::PyIterator};
use pyo3_ext::types::PyFrozenClass;
use std_tools::prelude::TryIterator;
use tap::prelude::*;

use crate::{
    chunks::Chunks,
    item::KeyFunc,
    list::List,
    sort::{ExtendKind, SortedVec},
    types::VecPy,
};

pub trait PyListsDataRef:
    PyFrozenClass + AsRef<RwLock<List<Self::C>>> + From<List<Self::C>>
{
    type C: Chunks;
}
#[derive(From)]
pub enum IntoList {
    Vec(VecPy),
    PyIter(Py<PyIterator>),
}
impl IntoList {
    #[inline]
    pub fn try_new<R: PyListsDataRef>(right: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = right.py();
        match right.cast_exact::<R>().ok().map(Bound::get) {
            Some(list) => list
                .as_ref()
                .read()
                .chunks
                .values()
                .iter_owned(py)
                .collect_vec()
                .conv::<Self>()
                .pipe(Ok),
            None => right.try_iter().map(Bound::unbind).map(Into::into),
        }
    }
    pub fn into_new_list<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.chunks.new_empty(py).pipe(List::new);
        self.extend_into(py, &mut new_inst)?;
        Ok(new_inst)
    }
    pub fn concat_into<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.chunks.new_empty(py).pipe(List::new);
        let slf = list.chunks.values().iter_owned(py);
        match self {
            Self::PyIter(it) => slf
                .map(|x| Ok(x.into_bound(py)))
                .chain(it.into_bound(py))
                .map(|value| list.chunks.func().val_to_item(value?))
                .pipe(SortedVec::from_iter),
            Self::Vec(vec) => slf
                .chain(vec)
                .map(|value| list.chunks.func().val_to_item(value.into_bound(py)))
                .pipe(SortedVec::from_iter),
        }
        .map(ExtendKind::Big)?
        .extend_into(py, &mut new_inst)?;
        Ok(new_inst)
    }
    #[inline]
    pub fn extend_into(self, py: Python<'_>, list: &mut List<impl Chunks>) -> PyResult<()> {
        //TODO: Check `itertools::merge` to see if it can be beneficial here.
        match self {
            _ if list.is_empty() => Strategy::Empty(self),
            Self::Vec(vec) => Strategy::from_vec(vec, list),
            Self::PyIter(it) => it
                .into_bound(py)
                .map_ok(Bound::unbind)
                .try_collect_with_size_hint_capacity::<PyResult<VecPy>>()
                .map(|vec| Strategy::from_vec(vec, list))?,
        }
        .sorted(py, list)?
        .extend_into(py, list)
    }
}
enum Strategy {
    Empty(IntoList),
    Size(ExtendKind<VecPy>),
}
impl Strategy {
    fn from_vec(vec: VecPy, list: &List<impl Chunks>) -> Self {
        let length = vec.len();
        if 4 * length >= list.len() {
            Self::Size(ExtendKind::Big(vec))
        } else {
            Self::Size(ExtendKind::Small(vec))
        }
    }
    fn sorted<C: Chunks>(
        self,
        py: Python<'_>,
        list: &List<C>,
    ) -> PyResult<ExtendKind<SortedVec<C::Item>>> {
        match self {
            Self::Empty(IntoList::Vec(vec)) => {
                list.chunks.func().sort_vec(py, vec).map(ExtendKind::Big)
            }
            Self::Empty(IntoList::PyIter(it)) => it
                .into_bound(py)
                .map(|value| list.chunks.func().val_to_item(value?))
                .pipe(SortedVec::from_iter)
                .map(ExtendKind::Big),
            Self::Size(ExtendKind::Big(vec)) => list
                .chunks
                .values()
                .iter_owned(py)
                .chain(vec)
                .map(|value| list.chunks.func().val_to_item(value.into_bound(py)))
                .pipe(SortedVec::from_iter)
                .map(ExtendKind::Big),
            Self::Size(ExtendKind::Small(vec)) => {
                list.chunks.func().sort_vec(py, vec).map(ExtendKind::Small)
            }
        }
    }
}
