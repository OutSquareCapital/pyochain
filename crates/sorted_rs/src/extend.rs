use derive_more::From;
use itertools::Itertools;
use pyo3::{
    prelude::*,
    types::{PyDict, PyIterator, PyMapping},
};
use pyo3_ext::prelude::*;
use pyochain_macros::try_cast;
use std_tools::prelude::TryIterator;
use tap::prelude::*;

use crate::{
    ListLocked,
    chunks::Chunks,
    item::{Item, KeyFunc},
    list::List,
    sort::{Batch, IntoChunked, SortedVec},
    types::{Dict, VecPy},
};

#[derive(From)]
pub enum IntoList {
    Vec(VecPy),
    PyIter(Py<PyIterator>),
}
impl IntoList {
    #[inline]
    pub fn try_new<R: ListLocked>(right: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = right.py();
        match right.cast_exact::<R>().ok().map(Bound::get) {
            Some(list) => list
                .read(py)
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
pub(crate) enum ExtendKind<T> {
    Small(T),
    Big(T),
}
impl<T: Item> ExtendKind<SortedVec<T>> {
    #[inline]
    pub fn extend_into<C: Chunks<Item = T>>(
        self,
        py: Python<'_>,
        list: &mut List<C>,
    ) -> PyResult<()> {
        match self {
            Self::Big(vec) => vec.into_iter().into_chunked().extend_into::<C>(py, list),
            Self::Small(vec) => Batch::find_in(list, vec)?.extend_into(py, list),
        }
        Ok(())
    }
}
#[inline]
pub fn dict_update(
    slf: &mut Dict<impl Chunks>,
    m: Option<&Bound<'_, PyAny>>,
    kwargs: Option<Bound<'_, PyDict>>,
) -> PyResult<()> {
    let py = m.py();
    let inner = slf.data.bind(py);
    if inner.is_empty() {
        try_cast! {
                match m {
                    Some(CaseExact::PyDict(d)) => inner.update(d.as_mapping())?,
                    Some(Case::PyMapping(m)) => inner.update(m)?,
                    Some(iterable) => inner.update_from_sequence(iterable)?,
                    None => {}
            }
        }
        if let Some(kw) = kwargs {
            inner.update(kw.as_mapping())?;
        }
        dict_to_list(inner).extend_into(py, &mut slf.list)
    } else {
        let pairs = try_cast! {
            match (m, kwargs) {
                (Some(CaseExact::PyDict(d)), None) => d.clone(),
                (Some(CaseExact::PyDict(d)), Some(kw)) => {
                    let d = d.copy()?;
                    d.update(kw.as_mapping())?;
                    d
                }
                (Some(Case::PyMapping(m)), None) => PyDict::from_mapping(m)?,
                (Some(Case::PyMapping(m)), Some(kw)) => {
                    let d = PyDict::from_mapping(m)?;
                    d.update(kw.as_mapping())?;
                    d
                }
                (Some(iterable), Some(kw)) => {
                    let d = PyDict::from_sequence(iterable)?;
                    d.update(kw.as_mapping())?;
                    d
                }
                (Some(iterable), None) => PyDict::from_sequence(iterable)?,
                (None, Some(kw)) => kw,
                (None, None) => PyDict::new(py),
            }
        };
        if (10 * pairs.len()) > inner.len() {
            inner.update(pairs.as_mapping())?;
            slf.list.clear();
            dict_to_list(inner).extend_into(py, slf)
        } else {
            pairs.iter().map(|(k, _)| k).try_for_each(|key| {
                let new = pairs.as_any().get_item(&key)?;
                slf.set_item(key, new)
            })
        }
    }
}
fn dict_to_list(inner: &Bound<'_, PyDict>) -> IntoList {
    inner.keys().iter_py().unbind().conv::<IntoList>()
}
