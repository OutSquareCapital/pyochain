use derive_more::{Deref, From};
use either::{Either, for_both};
use itertools::Itertools;
use pyo3::{
    prelude::*,
    types::{PyDict, PyFrozenSet, PyIterator, PyMapping, PySet},
};
use pyo3_ext::prelude::*;
use pyochain_macros::try_cast;
use std_tools::prelude::TryIterator;
use tap::prelude::*;

use crate::{
    ListLocked, SetOp, SetPred,
    chunks::Chunks,
    exact_len::ExactLen,
    item::{Item, ItemRef, KeyFunc},
    list::List,
    pyclasses::{DictLocked, SetLocked},
    sort::{Batch, IntoChunked, IntoSorted},
    types::{Dict, Pair, Set, VecPy},
};

#[derive(From)]
pub enum IntoList {
    Vec(VecPy),
    PyIter(Py<PyIterator>),
}
impl<T: Into<Py<PyAny>>> FromIterator<T> for IntoList {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        it.into_iter().map(Into::into).collect::<VecPy>().into()
    }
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
                .iter()
                .map(|x| x.clone_ref(py))
                .collect::<Self>()
                .pipe(Ok),
            None => right.try_iter().map(Bound::unbind).map(Into::into),
        }
    }

    pub fn into_new_list<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.new_empty(py);
        self.extend_into(py, &mut new_inst)?;
        Ok(new_inst)
    }
    pub fn concat_into<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.new_empty(py);
        let slf = list.chunks.iter().map(|item| Ok(item.clone_ref(py)));
        match self {
            Self::PyIter(it) => slf
                .chain(it.into_bound(py).map(|value| list.func.val_to_item(value?)))
                .into_sorted(),
            Self::Vec(vec) => slf
                .chain(
                    vec.into_iter()
                        .map(|value| list.func.val_to_item(value.into_bound(py))),
                )
                .into_sorted(),
        }?
        .into_chunked()
        .extend_into(py, &mut new_inst);
        Ok(new_inst)
    }
    #[inline]
    pub fn extend_into(self, py: Python<'_>, list: &mut List<impl Chunks>) -> PyResult<()> {
        //TODO: Check `itertools::merge` to see if it can be beneficial here.
        match self {
            _ if list.is_empty() => Strategy::Empty(self),
            Self::Vec(vec) => Strategy::new(vec, list),
            Self::PyIter(it) => it
                .into_bound(py)
                .map_ok(Bound::unbind)
                .try_collect_with_size_hint_capacity::<PyResult<VecPy>>()
                .map(|vec| Strategy::new(vec, list))?,
        }
        .extend_into(py, list)
    }
}
enum Strategy {
    Empty(IntoList),
    Small(VecPy),
    Big(VecPy),
}
impl Strategy {
    fn new(vec: VecPy, list: &List<impl Chunks>) -> Self {
        if 4 * vec.len() >= list.len() {
            Self::Big(vec)
        } else {
            Self::Small(vec)
        }
    }
    fn extend_into<C: Chunks>(self, py: Python<'_>, list: &mut List<C>) -> PyResult<()> {
        match self {
            Self::Empty(IntoList::Vec(vec)) => list
                .func
                .to_items(py, vec)
                .into_sorted()?
                .into_chunked()
                .extend_into(py, list),
            Self::Empty(IntoList::PyIter(it)) => it
                .into_bound(py)
                .map(|value| list.func.val_to_item(value?))
                .into_sorted()?
                .into_chunked()
                .extend_into(py, list),
            Self::Big(vec) => list
                .take_chunks()
                .into_iter()
                .map(Ok)
                .chain(
                    vec.into_iter()
                        .map(|value| list.func.val_to_item(value.into_bound(py))),
                )
                .into_sorted()?
                .into_chunked()
                .extend_into(py, list),
            Self::Small(vec) => list
                .func
                .to_items(py, vec)
                .into_sorted()
                .and_then(|v| Batch::find_in(list, v))?
                .extend_into(py, list),
        }
        Ok(())
    }
}
pub(crate) enum IntoDict<'py> {
    Dict(Bound<'py, PyDict>),
    Mapping(Bound<'py, PyMapping>),
    None,
}
impl<'py> IntoDict<'py> {
    #[inline]
    pub fn try_new<D: DictLocked>(value: Option<&Bound<'py, PyAny>>) -> PyResult<Self> {
        value.map_or_else(|| Ok(Self::None), Self::new::<D>)
    }
    #[inline]
    pub fn new<D: DictLocked>(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        let py = value.py();
        try_cast! {
            match value {
                CaseExact::D(d) => Ok(Self::Dict(d.get().read(py).data.bind(py).clone())),
                CaseExact::PyDict(d) => Ok(Self::Dict(d.clone())),
                Case::PyMapping(m) => Ok(Self::Mapping(m.clone())),
                obj => obj.clone().try_into_py::<PyDict>().map(Self::Dict),
            }
        }
    }
    #[inline]
    pub fn extend_into<C: Chunks>(
        self,
        kwargs: Option<&Bound<'_, PyDict>>,
        collection: &mut Dict<C>,
    ) -> PyResult<()> {
        let py = kwargs.py();
        let dict = collection.data.bind(py);
        match (self, kwargs, collection.list.is_empty()) {
            (Self::None, None, _) => return Ok(()),
            (Self::Dict(d), None, true) => {
                dict.update(d.as_mapping())?;
                dict.iter().map(get_key).collect::<IntoList>()
            }
            (Self::Dict(d), Some(kw), true) => {
                dict.update(d.as_mapping())?;
                dict.update(kw.as_mapping())?;
                dict.iter().map(get_key).collect()
            }
            (Self::Dict(d), Some(kw), false) => d
                .iter()
                .chain(kw.iter())
                .try_filter(|item| insert(dict, item))
                .map_ok(get_key)
                .collect::<PyResult<_>>()?,
            (Self::Dict(d), None, false) => d
                .iter()
                .try_filter(|item| insert(dict, item))
                .map_ok(get_key)
                .collect::<PyResult<_>>()?,

            (Self::Mapping(mapping), None, true) => {
                dict.update(&mapping)?;
                dict.iter().map(get_key).collect()
            }
            (Self::Mapping(mapping), Some(kw), true) => {
                dict.update(&mapping)?;
                dict.update(kw.as_mapping())?;
                dict.iter().map(get_key).collect()
            }
            (Self::None, Some(kw), true) => {
                dict.update(kw.as_mapping())?;
                dict.iter().map(get_key).collect()
            }
            (Self::Mapping(mapping), Some(kw), false) => mapping
                .items_view()?
                .iter()
                .chain(kw.iter().map(Ok))
                .try_filter_ok(|item| insert(dict, item))
                .map_ok(get_key)
                .collect::<PyResult<_>>()?,
            (Self::Mapping(mapping), None, false) => mapping
                .items_view()?
                .iter()
                .try_filter_ok(|item| insert(dict, item))
                .map_ok(get_key)
                .collect::<PyResult<_>>()?,
            (Self::None, Some(kw), false) => kw
                .iter()
                .try_filter(|item| insert(dict, item))
                .map_ok(get_key)
                .collect::<PyResult<_>>()?,
        }
        .extend_into(py, &mut collection.list)
    }
}

/// Insert the item into the dict, returning whether its key was newly inserted.
fn insert(dict: &Bound<'_, PyDict>, item: &Pair<Bound<'_, PyAny>>) -> PyResult<bool> {
    let len = dict.len();
    dict.set_item(&item.0, &item.1)?;
    Ok(dict.len() > len)
}
#[inline(always)]
fn get_key<T>(pair: Pair<T>) -> T {
    pair.0
}

type BuiltinSet<'py> = Either<Bound<'py, PySet>, Bound<'py, PyFrozenSet>>;
#[derive(From, Deref)]
pub(super) struct IntoSet<'py>(BuiltinSet<'py>);
impl<'py> IntoSet<'py> {
    #[inline(always)]
    pub fn new<C: SetLocked>(obj: Bound<'py, PyAny>) -> PyResult<Self> {
        Self::try_new::<C>(&obj)
            .transpose()
            .unwrap_or_else(|| obj.try_into_py::<PySet>().map(Either::Left).map(Self))
    }
    #[inline(always)]
    pub fn try_new<S: SetLocked>(obj: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        let py = obj.py();
        try_cast! {
            match obj {
                CaseExact::S(sorted) => sorted
                    .get()
                    .read(py)
                    .data
                    .clone_ref(py)
                    .into_bound(py)
                    .pipe(BuiltinSet::Left)
                    .conv::<Self>()
                    .pipe(Some),
                Case::PySet(set) => set.clone().pipe(BuiltinSet::Left).conv::<Self>().pipe(Some),
                Case::PyFrozenSet(frozenset) => frozenset
                    .clone()
                    .pipe(BuiltinSet::Right)
                    .conv::<Self>()
                    .pipe(Some),
                _ => None,
            }
        }
        .pipe(Ok)
    }
    #[inline(always)]
    pub fn op<C: Chunks>(self, collection: &Set<C>, op: SetOp) -> PyResult<Set<C>> {
        let py = self.py();
        let set = collection.data.bind(py);
        let from_set = |values: Bound<'py, PySet>| {
            values
                .iter()
                .collect::<IntoList>()
                .into_new_list(py, &collection.list)
                .map(|list| Set::new(list, values.unbind()))
        };
        match op {
            SetOp::Union | SetOp::Difference | SetOp::SymmetricDifference
                if !is_big(&self.0, set) =>
            {
                let mut new = collection.copy(py)?;
                self.op_mut(&mut new, op)?;
                Ok(new)
            }
            SetOp::Difference => for_both!(self.0, obj => set.difference_fast(&obj))
                .and_then(|values| collection.filtered(py, values)),
            SetOp::ReverseDifference => self
                .0
                // Reuse hashes with cheap frozenset -> pyset conversion
                .map_right(PySet::try_from_py)
                .map_left(Ok)
                .into_inner()?
                .difference_fast(set)
                .and_then(from_set),
            SetOp::Intersection if is_big(&self.0, set) => {
                for_both!(self.0, obj => set.intersection_fast(&obj))
                    .and_then(|values| collection.filtered(py, values))
            }
            SetOp::Intersection => {
                for_both!(self.0, obj => set.intersection_fast(&obj)).and_then(from_set)
            }
            SetOp::Union => for_both!(self.0, obj => set.union_fast(&obj)).and_then(from_set),
            SetOp::SymmetricDifference => {
                for_both!(self.0, obj =>set.symmetric_difference_fast(&obj)).and_then(from_set)
            }
        }
    }
    #[inline(always)]
    pub fn op_mut(self, collection: &mut Set<impl Chunks>, op: SetOp) -> PyResult<()> {
        let py = self.py();
        let other = self.0;
        let set = collection.data.bind(py);
        match op {
            SetOp::Union if is_big(&other, set) => {
                for_both!(other => set.update_fast(&other)?);
                collection.rebuild(py)
            }
            SetOp::Difference if is_big(&other, set) => {
                for_both!(other => set.difference_update_fast(&other)?);
                collection.retain(py)
            }
            SetOp::SymmetricDifference if is_big(&other, set) => {
                for_both!(other => set.symmetric_difference_update_fast(&other)?);
                collection.rebuild(py)
            }
            SetOp::Intersection if !is_big(&other, set) => {
                for_both!(other => set.intersection_update_fast(&other)?);
                collection.rebuild(py)
            }
            SetOp::Intersection => {
                for_both!(other =>set.intersection_update_fast(&other)?);
                collection.retain(py)
            }
            SetOp::Difference => other.into_iter().try_for_each(|value| {
                if set.discard(&value)? {
                    collection.list.remove(&value)
                } else {
                    Ok(())
                }
            }),
            SetOp::Union => other
                .iter()
                .try_filter(|value| {
                    let len = set.len();
                    set.add(value)?;
                    Ok(set.len() > len)
                })
                .collect::<PyResult<IntoList>>()?
                .extend_into(py, &mut collection.list),
            SetOp::SymmetricDifference => other
                .iter()
                .try_filter(|value| {
                    if set.discard(value)? {
                        collection.list.remove(value)?;
                        Ok(false)
                    } else {
                        set.add(value)?;
                        Ok(true)
                    }
                })
                .collect::<PyResult<IntoList>>()?
                .extend_into(py, &mut collection.list),
            SetOp::ReverseDifference => unreachable!(),
        }
    }
    #[inline(always)]
    pub fn pred(self, collection: &Set<impl Chunks>, op: SetPred) -> PyResult<bool> {
        let set = collection.data.bind(self.py());
        let other = self.0;
        match op {
            SetPred::Subset => for_both!(other => set.issubset_fast(&other)),
            SetPred::Superset => {
                for_both!(other => set.issuperset_fast(&other))
            }
            SetPred::Disjoint => for_both!(other => set.isdisjoint(other)),
        }
    }
}

fn is_big(obj: &BuiltinSet, set: &Bound<'_, PySet>) -> bool {
    4 * for_both!(obj => obj.len()) > set.len()
}
impl<C: Chunks> Set<C> {
    fn rebuild(&mut self, py: Python<'_>) -> PyResult<()> {
        self.list.clear();
        self.data
            .bind(py)
            .iter()
            .collect::<IntoList>()
            .extend_into(py, &mut self.list)
    }
    fn retain(&mut self, py: Python<'_>) -> PyResult<()> {
        let set = self.data.bind(py);
        self.list
            .take_chunks()
            .into_iter()
            .try_filter(|item| set.contains(item.value()))
            .pipe(|it| ExactLen::new(it, set.len()))
            .into_chunked()
            .try_extend_into(py, &mut self.list)
    }
    fn filtered(&self, py: Python<'_>, values: Bound<'_, PySet>) -> PyResult<Self> {
        let mut list = self.list.new_empty(py);
        self.list
            .chunks
            .iter()
            .try_filter(|item| values.contains(item.value()))
            .map_ok(|item| item.clone_ref(py))
            .pipe(|it| ExactLen::new(it, values.len()))
            .into_chunked()
            .try_extend_into(py, &mut list)?;
        Ok(Self::new(list, values.unbind()))
    }
}
