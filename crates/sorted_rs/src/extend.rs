use derive_more::{Deref, DerefMut, From, IntoIterator};
use either::{Either, for_both};
use itertools::Itertools;
use pyo3::{
    prelude::*,
    types::{PyDict, PyFrozenSet, PyMapping, PySet},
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
    table::Entry,
    types::{Dict, Set, VecPy},
};
#[derive(IntoIterator, DerefMut, Deref, From)]
pub struct IntoList(VecPy);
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
            None => right
                .try_iter()?
                .map_ok(Bound::unbind)
                .try_collect_with_size_hint_capacity::<PyResult<VecPy>>()
                .map(Into::into),
        }
    }
    pub fn into_new_list<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.new_empty(py);
        self.extend_into(py, &mut new_inst)?;
        Ok(new_inst)
    }
    pub fn concat_into<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.new_empty(py);
        list.chunks
            .iter()
            .map(|item| Ok(item.clone_ref(py)))
            .chain(
                self.into_iter()
                    .map(|value| list.func.val_to_item(value.into_bound(py))),
            )
            .into_sorted()?
            .into_chunked()
            .extend_into(py, &mut new_inst);
        Ok(new_inst)
    }
    #[inline]
    pub fn extend_into<C: Chunks>(self, py: Python<'_>, list: &mut List<C>) -> PyResult<()> {
        if list.is_empty() {
            list.func
                .to_items(py, self.0)
                .into_sorted()?
                .into_chunked()
                .extend_into(py, list);
        } else if 4 * self.len() >= list.len() {
            list.take_chunks()
                .into_iter()
                .map(Ok)
                .chain(
                    self.into_iter()
                        .map(|value| list.func.val_to_item(value.into_bound(py))),
                )
                .into_sorted()?
                .into_chunked()
                .extend_into(py, list);
        } else {
            list.func
                .to_items(py, self.0)
                .into_sorted()
                .and_then(|v| Batch::find_in(list, v))?
                .extend_into(py, list);
        }
        Ok(())
    }
}
#[derive(From)]
pub(crate) struct IntoDict(Option<Vec<Entry>>);

impl IntoDict {
    #[inline]
    pub fn try_new<D: DictLocked>(
        value: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        match (value, kwargs) {
            (None, None) => None,
            (None, Some(kw)) => Some(kw.iter().map(Entry::try_from).try_collect()?),
            (Some(value), None) => Some(Self::to_dict::<D>(value)?),
            (Some(value), Some(kw)) => {
                let mut merged = Self::to_dict::<D>(value)?;
                kw.iter()
                    .map(Entry::try_from)
                    .process_results(|entries| merged.extend(entries))?;
                Some(merged)
            }
        }
        .conv::<Self>()
        .pipe(Ok)
    }
    #[inline]
    pub fn to_dict<D: DictLocked>(value: &Bound<'_, PyAny>) -> PyResult<Vec<Entry>> {
        let py = value.py();
        try_cast! {
            match value {
                CaseExact::D(d) => d.get().read(py).data.iter().cloned().collect::<Vec<_>>().pipe(Ok),
                CaseExact::PyDict(d) => d.iter().map(Entry::try_from).try_collect(),
                Case::PyMapping(m) => m
                    .keys()?
                    .iter()
                    .map(|key| m.get_item(&key).and_then(|value| Entry::try_from((key, value))))
                    .try_collect(),
                any => any
                    .try_iter()?
                    .map(|item| item?.extract::<(_, _)>().and_then(Entry::try_from))
                    .try_collect(),
            }
        }
    }
    #[inline]
    pub fn extend_into<C: Chunks>(self, py: Python<'_>, collection: &mut Dict<C>) -> PyResult<()> {
        self.0.map_or(Ok(()), |entries| {
            entries
                .into_iter()
                .map(|entry| collection.data.insert(py, entry))
                .flatten_ok()
                .collect::<PyResult<IntoList>>()?
                .extend_into(py, &mut collection.list)
        })
    }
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
                CaseExact::PySet(set) => set.clone().pipe(BuiltinSet::Left).conv::<Self>().pipe(Some),
                CaseExact::PyFrozenSet(frozenset) => frozenset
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
                .try_filter(|value| set.insert(value))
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
