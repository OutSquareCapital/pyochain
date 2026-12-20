use derive_more::From;
use derive_new::new;
use either::Either;
use itertools::Itertools;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyDict, PyFrozenSet, PyMapping, PySet},
};
use pyo3_ext::prelude::*;
use pyochain_macros::try_cast;
use std::{borrow::Borrow, mem, ops::Not};
use std_tools::prelude::TryIterator;
use tap::prelude::*;

use crate::{
    ListLocked, SetOp, SetPred,
    bisect::bisect,
    bounds::Loc,
    chunks::Chunks,
    core::Inner,
    exact_len::IntoExactLen,
    item::{Item, ItemRef, KeyFunc},
    list::RawList,
    pyclasses::{DictLocked, SetLocked},
    sort::{Batch, IntoChunked, KeysCheck},
    table::{Entry, HashedItems, PyHashTable, TableValue},
    types::{Dict, Set},
};
trait TryIntoList: Iterator + Sized {
    fn find_in<C: Chunks>(self, list: &RawList<C>) -> PyResult<Batch<C>>
    where
        Self: ExactSizeIterator<Item = C::Item>,
    {
        debug_assert!(!list.is_empty());
        let capacity = self.len();
        let mut idxs = Vec::<Loc>::with_capacity(capacity);
        let chunk = self
            .into_iter()
            .map(|item| {
                let key = item.as_key();
                let loc = idxs.last().copied().unwrap_or_default();
                let last = list.maxes.len() - 1;
                let pos = if loc.pos == last
                    || key.rich_compare_bool(list.maxes[loc.pos].bind(key.py()), CompareOp::Lt)?
                {
                    loc.pos
                } else {
                    bisect::<false>(&list.maxes[loc.pos + 1..last], &key)? + loc.pos + 1
                };
                let low = if pos == loc.pos { loc.idx } else { 0 };
                let idx = bisect::<false>(&list.chunks.keys()[pos][low..], &key)?;
                idxs.push(Loc::new(pos, low + idx));
                PyResult::Ok(item)
            })
            .try_collect_with_capacity::<PyResult<C::IntoChunk>>(capacity)?;
        Ok(Batch::new(chunk, idxs))
    }
    fn collect_with<C: Chunks>(self, after: IntoList<C>) -> IntoList<C>
    where
        Self: Iterator<Item = C::Item>,
    {
        (self.size_hint().0 + after.items.len())
            .pipe(Vec::with_capacity)
            .pipe(|items| IntoList {
                items,
                keys: after.keys,
            })
            .tap_mut(|out| out.extend(self))
            .tap_mut(|out| out.items.extend(after.items))
    }
    fn into_list<'py, C: Chunks>(self, func: &C::Func) -> PyResult<IntoList<C>>
    where
        Self: Iterator<Item = Bound<'py, PyAny>>,
    {
        self.map(|value| func.val_to_item(value)).collect_items()
    }
    fn try_into_list<'py, C: Chunks>(self, func: &C::Func) -> PyResult<IntoList<C>>
    where
        Self: Iterator<Item = PyResult<Bound<'py, PyAny>>>,
    {
        self.map(|value| func.val_to_item(value?)).collect_items()
    }
    fn collect_items<C: Chunks>(self) -> PyResult<IntoList<C>>
    where
        Self: Iterator<Item = PyResult<C::Item>>,
    {
        let mut out = self
            .size_hint()
            .0
            .pipe(Vec::with_capacity)
            .pipe(IntoList::new);
        self.process_results(|it| out.extend(it))?;
        Ok(out)
    }
}
impl<I: Iterator> TryIntoList for I {}
#[derive(new)]
pub(crate) struct IntoList<C: Chunks> {
    items: Vec<C::Item>,
    #[new(default)]
    keys: Option<KeysCheck>,
}
impl<C: Chunks> IntoList<C> {
    #[inline]
    pub fn try_new<R: ListLocked<C = C>>(
        right: &Bound<'_, PyAny>,
        func: &C::Func,
    ) -> PyResult<Self> {
        let py = right.py();
        match right.cast_exact::<R>().ok().map(Bound::get) {
            Some(list) => {
                let list = &list.as_ref().read(py).list;
                list.chunks
                    .values()
                    .iter()
                    .exact_len(list.len())
                    .map(|value| value.clone_ref(py).into_bound(py))
                    .into_list(func)
            }
            None => right.try_iter()?.try_into_list(func),
        }
    }
    pub fn concat_into(self, py: Python<'_>, list: &RawList<C>) -> PyResult<RawList<C>> {
        let mut new_inst = RawList::new();
        list.chunks
            .iter()
            .exact_len(list.len())
            .map(|item| item.clone_ref(py))
            .collect_with(self)
            .into_sorted()?
            .into_chunked()
            .extend_into(py, &mut new_inst);
        Ok(new_inst)
    }
    #[inline]
    pub fn extend_into(self, py: Python<'_>, list: &mut RawList<C>) -> PyResult<()> {
        if list.is_empty() {
            self.into_sorted()?.into_chunked().extend_into(py, list);
        } else if 4 * self.items.len() >= list.len() {
            let len = list.len();
            list.take_chunks()
                .into_iter()
                .exact_len(len)
                .collect_with(self)
                .into_sorted()?
                .into_chunked()
                .extend_into(py, list);
        } else {
            self.into_sorted()?.find_in(list)?.extend_into(py, list);
        }
        Ok(())
    }
    fn into_sorted(self) -> PyResult<std::vec::IntoIter<C::Item>> {
        self.keys
            .map(KeysCheck::into_strategy)
            .pipe(|x| match x {
                None => Ok(self.items),
                Some(strategy) => strategy.sort(self.items),
            })
            .map(Vec::into_iter)
    }
}
impl<C: Chunks> Extend<C::Item> for IntoList<C> {
    #[inline(always)]
    fn extend<I: IntoIterator<Item = C::Item>>(&mut self, iter: I) {
        let mut iter = iter.into_iter();
        self.keys = self
            .keys
            .or_else(|| {
                iter.next().map(|first| {
                    let mut keys = KeysCheck::new(&first.as_key());
                    keys.check(&first.as_key());
                    self.items.push(first);
                    keys
                })
            })
            .map(|mut keys| {
                self.items
                    .extend(iter.inspect(|item| keys.check(&item.as_key())));
                keys
            });
    }
}
impl<C: Chunks> FromIterator<C::Item> for IntoList<C> {
    fn from_iter<I: IntoIterator<Item = C::Item>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut out = Self::new(Vec::with_capacity(iter.size_hint().0));
        out.extend(iter);
        out
    }
}
impl<C: Chunks, V: TableValue> Inner<C, PyHashTable<V>> {
    pub(crate) fn extend(
        &mut self,
        py: Python<'_>,
        func: &C::Func,
        entries: impl Iterator<Item = PyResult<Entry<V>>>,
    ) -> PyResult<()> {
        entries
            .map(|entry| self.data.insert(py, entry?))
            .flatten_ok()
            .try_into_list(func)?
            .extend_into(py, &mut self.list)
    }
}
#[derive(From)]
pub(crate) struct IntoDict(Option<Vec<Entry<Py<PyAny>>>>);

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
    pub fn to_dict<D: DictLocked>(value: &Bound<'_, PyAny>) -> PyResult<Vec<Entry<Py<PyAny>>>> {
        let py = value.py();
        try_cast! {
            match value {
                CaseExact::D(d) => d.get().as_ref().read(py).data.iter().cloned().collect::<Vec<_>>().pipe(Ok),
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
    pub fn extend_into<C: Chunks>(self, py: Python<'_>, collection: &Dict<C>) -> PyResult<()> {
        self.0.map_or(Ok(()), |entries| {
            collection
                .write(py)
                .extend(py, &collection.func, entries.into_iter().map(Ok))
        })
    }
}

pub(super) struct IntoSet(Vec<Entry<()>>);
impl IntoSet {
    #[inline(always)]
    pub fn new<S: SetLocked>(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::try_new::<S>(obj).map_or_else(
            || {
                obj.try_iter()?
                    .map(|value| value.and_then(Entry::try_from))
                    .try_collect()
                    .map(Self)
            },
            Ok,
        )
    }
    #[inline(always)]
    pub fn try_new<S: SetLocked>(obj: &Bound<'_, PyAny>) -> Option<Self> {
        try_cast! {
            match obj {
                CaseExact::S(sorted) => {
                    Some(sorted.get().as_ref().read(obj.py()).data.iter().cloned().collect())
                }
                CaseExact::PySet(set) => Some(HashedItems::new(set.as_any().clone()).collect()),
                CaseExact::PyFrozenSet(set) => Some(HashedItems::new(set.as_any().clone()).collect()),
                _ => None,
            }
        }
        .map(Self)
    }
    fn common(self, py: Python<'_>, set: &PyHashTable<()>) -> PyResult<PyHashTable<()>> {
        let mut common = PyHashTable::new();
        self.0
            .into_iter()
            .try_filter(|entry| set.contains_entry(py, entry))
            .try_for_each(|entry| common.insert(py, entry?).map(drop))?;
        Ok(common)
    }
    #[inline(always)]
    pub fn op<C: Chunks>(self, py: Python<'_>, collection: &Set<C>, op: SetOp) -> PyResult<Set<C>> {
        let func = &collection.func;
        let inner = collection.read(py);
        match op {
            SetOp::Difference if is_big(&self.0, &inner.data) => {
                let mut values = inner.data.clone_ref(py);
                self.0
                    .iter()
                    .try_for_each(|entry| values.pop_entry(py, entry).map(drop))?;
                inner.filtered(py, values)
            }
            SetOp::Union | SetOp::Difference | SetOp::SymmetricDifference => {
                let new = collection.copy(py);
                self.op_mut(py, &new, op)?;
                return Ok(new);
            }
            SetOp::Intersection if is_big(&self.0, &inner.data) => self
                .common(py, &inner.data)
                .and_then(|values| inner.filtered(py, values)),
            SetOp::Intersection | SetOp::ReverseDifference => {
                let mut new = Inner::empty();
                let keep = matches!(op, SetOp::Intersection);
                self.0
                    .into_iter()
                    .try_filter(|entry| {
                        inner
                            .data
                            .contains_entry(py, entry)
                            .map(|found| found == keep)
                    })
                    .pipe(|entries| new.extend(py, func, entries))?;
                Ok(new)
            }
        }
        .map(|new| Set::new(func.clone_ref(py), new))
    }
    #[inline(always)]
    pub fn op_mut<C: Chunks>(self, py: Python<'_>, collection: &Set<C>, op: SetOp) -> PyResult<()> {
        let func = &collection.func;
        let inner = &mut *collection.write(py);
        match op {
            SetOp::Difference if is_big(&self.0, &inner.data) => {
                self.0
                    .iter()
                    .try_for_each(|entry| inner.data.pop_entry(py, entry).map(drop))?;
                inner.retain(py, inner.data.len())
            }
            SetOp::Intersection if is_big(&self.0, &inner.data) => {
                inner.data = self.common(py, &inner.data)?;
                inner.retain(py, inner.data.len())
            }
            SetOp::Intersection => {
                let data = mem::replace(&mut inner.data, PyHashTable::new());
                inner.list.clear();
                self.0
                    .into_iter()
                    .try_filter(|entry| data.contains_entry(py, entry))
                    .pipe(|entries| inner.extend(py, func, entries))
            }
            SetOp::SymmetricDifference if is_big(&self.0, &inner.data) => {
                let mut seen = PyHashTable::new();
                let new = self
                    .0
                    .into_iter()
                    .try_filter(|entry| seen.insert(py, entry.clone()).map(|key| key.is_some()))
                    .map(|entry| inner.data.toggle(py, entry?))
                    .filter_map_ok(Either::left)
                    .try_into_list(func)?;
                inner.retain(py, inner.data.len() - new.items.len())?;
                new.extend_into(py, &mut inner.list)
            }
            SetOp::Difference => {
                self.0
                    .iter()
                    .try_for_each(|entry| match inner.data.pop_entry(py, entry)? {
                        Some(key) => inner.list.remove(func.call_on(&key)?.borrow(), &key),
                        None => Ok(()),
                    })
            }
            SetOp::Union => inner.extend(py, func, self.0.into_iter().map(Ok)),
            SetOp::SymmetricDifference => {
                let mut seen = PyHashTable::new();
                self.0
                    .into_iter()
                    .try_filter(|entry| seen.insert(py, entry.clone()).map(|key| key.is_some()))
                    .map(|entry| match inner.data.toggle(py, entry?)? {
                        Either::Left(new) => Ok(Some(new)),
                        Either::Right(key) => {
                            inner.list.remove(func.call_on(&key)?.borrow(), &key)?;
                            Ok(None)
                        }
                    })
                    .flatten_ok()
                    .try_into_list(func)?
                    .extend_into(py, &mut inner.list)
            }
            SetOp::ReverseDifference => unreachable!(),
        }
    }
    #[inline(always)]
    pub fn pred(
        self,
        py: Python<'_>,
        collection: &Set<impl Chunks>,
        op: SetPred,
    ) -> PyResult<bool> {
        let set = &collection.read(py).data;
        let len = self.0.len();
        match op {
            SetPred::Subset | SetPred::Cmp(CompareOp::Le) => {
                Ok(set.len() <= len && self.common(py, set)?.len() == set.len())
            }
            SetPred::Superset | SetPred::Cmp(CompareOp::Ge) => self.is_subset(py, set),
            SetPred::Cmp(CompareOp::Lt) => {
                Ok(set.len() < len && self.common(py, set)?.len() == set.len())
            }
            SetPred::Cmp(CompareOp::Gt) => Ok(set.len() > len && self.is_subset(py, set)?),
            SetPred::Cmp(CompareOp::Eq) => Ok(set.len() == len && self.is_subset(py, set)?),
            SetPred::Cmp(CompareOp::Ne) => Ok(set.len() != len || !self.is_subset(py, set)?),
            SetPred::Disjoint => self
                .0
                .iter()
                .try_all(|entry| set.contains_entry(py, entry).map(bool::not)),
        }
    }
    fn is_subset(&self, py: Python<'_>, set: &PyHashTable<()>) -> PyResult<bool> {
        self.0.iter().try_all(|entry| set.contains_entry(py, entry))
    }
}

fn is_big(obj: &[Entry<()>], set: &PyHashTable<()>) -> bool {
    4 * obj.len() > set.len()
}
impl<C: Chunks> Inner<C, PyHashTable<()>> {
    fn retain(&mut self, py: Python<'_>, len: usize) -> PyResult<()> {
        self.list
            .take_chunks()
            .into_iter()
            .try_filter(|item| self.data.contains(item.value().bind(py)))
            .exact_len(len)
            .into_chunked()
            .try_extend_into(py, &mut self.list)
    }
    fn filtered(&self, py: Python<'_>, values: PyHashTable<()>) -> PyResult<Self> {
        let mut list = RawList::new();
        self.list
            .chunks
            .iter()
            .try_filter(|item| values.contains(item.value().bind(py)))
            .map_ok(|item| item.clone_ref(py))
            .exact_len(values.len())
            .into_chunked()
            .try_extend_into(py, &mut list)?;
        Ok(Self::new(list, values))
    }
}
