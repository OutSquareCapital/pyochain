use derive_more::{Deref, From};
use derive_new::new;
use either::{Either, for_both};
use itertools::Itertools;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyDict, PyFrozenSet, PyMapping, PySet},
};
use pyo3_ext::prelude::*;
use pyochain_macros::try_cast;
use std::borrow::Borrow;
use std_tools::prelude::TryIterator;
use tap::prelude::*;

use crate::{
    ListLocked, SetOp, SetPred,
    bisect::bisect,
    bounds::Loc,
    chunks::Chunks,
    exact_len::IntoExactLen,
    item::{Item, ItemRef, KeyFunc},
    list::RawList,
    pyclasses::{DictLocked, SetLocked},
    sort::{Batch, IntoChunked, KeysCheck},
    types::{Dict, Pair, Set},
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
                let guard = list.as_ref().read(py);
                guard
                    .chunks
                    .values()
                    .iter()
                    .exact_len(guard.len())
                    .map(|value| value.clone_ref(py).into_bound(py))
                    .into_list(func)
            }
            None => right.try_iter()?.try_into_list(func),
        }
    }
    pub fn into_new_list(self, py: Python<'_>) -> PyResult<RawList<C>> {
        let mut new_inst = RawList::new();
        self.extend_into(py, &mut new_inst)?;
        Ok(new_inst)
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
#[derive(From)]
pub(crate) struct IntoDict<'py>(Option<Bound<'py, PyDict>>);

impl<'py> IntoDict<'py> {
    #[inline]
    pub fn try_new<D: DictLocked>(
        value: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        match (value, kwargs) {
            (None, None) => None,
            (None, Some(kw)) => Some(kw.clone()),
            (Some(value), None) => Some(Self::to_dict::<D>(value)?),
            (Some(value), Some(kw)) => {
                let merged = Self::to_dict::<D>(value)?.copy()?;
                merged.update(kw.as_mapping())?;
                Some(merged)
            }
        }
        .conv::<Self>()
        .pipe(Ok)
    }
    #[inline]
    pub fn to_dict<D: DictLocked>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let py = value.py();
        try_cast! {
            match value {
                CaseExact::D(d) => d.get().as_ref().data.bind(py).clone().pipe(Ok),
                CaseExact::PyDict(d) => d.clone().pipe(Ok),
                Case::PyMapping(m) => PyDict::from_mapping(m),
                any => PyDict::from_sequence(any),
            }
        }
    }
    #[inline]
    pub fn extend_into<C: Chunks>(self, collection: &Dict<C>) -> PyResult<()> {
        self.0.map_or(Ok(()), |data| {
            let py = data.py();
            let mut list = collection.write(py);
            let dict = collection.data.bind(py);
            let func = &collection.func;
            if 10 * data.len() > dict.len() {
                dict.update(data.as_mapping())?;
                list.clear();
                dict.iter_keys().into_list(func)?
            } else {
                data.iter()
                    .try_filter(|(key, value)| dict.insert(key, value))
                    .map_ok(get_key)
                    .try_into_list(func)?
            }
            .extend_into(py, &mut list)
        })
    }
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
                    .as_ref()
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
                .into_list(&collection.func)?
                .into_new_list(py)
                .map(|list| Set::new(collection.func.clone_ref(py), list, values.unbind()))
        };
        match op {
            SetOp::Union | SetOp::Difference | SetOp::SymmetricDifference
                if !is_big(&self.0, set) =>
            {
                let new = collection.copy(py)?;
                self.op_mut(&new, op)?;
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
    pub fn op_mut<C: Chunks>(self, collection: &Set<C>, op: SetOp) -> PyResult<()> {
        let py = self.py();
        let other = self.0;
        let set = collection.data.bind(py);
        match op {
            SetOp::Union if is_big(&other, set) => {
                for_both!(other => set.update_fast(&other)?);
                collection.rebuild(py, &mut collection.write(py))
            }
            SetOp::Difference if is_big(&other, set) => {
                for_both!(other => set.difference_update_fast(&other)?);
                collection.retain(py, &mut collection.write(py))
            }
            SetOp::SymmetricDifference if is_big(&other, set) => {
                for_both!(other => set.symmetric_difference_update_fast(&other)?);
                collection.rebuild(py, &mut collection.write(py))
            }
            SetOp::Intersection if !is_big(&other, set) => {
                for_both!(other => set.intersection_update_fast(&other)?);
                collection.rebuild(py, &mut collection.write(py))
            }
            SetOp::Intersection => {
                for_both!(other =>set.intersection_update_fast(&other)?);
                collection.retain(py, &mut collection.write(py))
            }
            SetOp::Difference => other.into_iter().try_for_each(|value| {
                if set.discard(&value)? {
                    collection
                        .write(py)
                        .remove(collection.func.call_on(&value)?.borrow(), &value)
                } else {
                    Ok(())
                }
            }),
            SetOp::Union => other
                .iter()
                .try_filter(|value| set.insert(value))
                .try_into_list(&collection.func)?
                .extend_into(py, &mut collection.write(py)),
            SetOp::SymmetricDifference => other
                .iter()
                .try_filter(|value| {
                    if set.discard(value)? {
                        collection
                            .write(py)
                            .remove(collection.func.call_on(value)?.borrow(), value)?;
                        Ok(false)
                    } else {
                        set.add(value)?;
                        Ok(true)
                    }
                })
                .try_into_list(&collection.func)?
                .extend_into(py, &mut collection.write(py)),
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
    fn rebuild(&self, py: Python<'_>, list: &mut RawList<C>) -> PyResult<()> {
        list.clear();
        self.data
            .bind(py)
            .iter()
            .into_list(&self.func)?
            .extend_into(py, list)
    }
    fn retain(&self, py: Python<'_>, list: &mut RawList<C>) -> PyResult<()> {
        let set = self.data.bind(py);
        list.take_chunks()
            .into_iter()
            .try_filter(|item| set.contains(item.value()))
            .exact_len(set.len())
            .into_chunked()
            .try_extend_into(py, list)
    }
    fn filtered(&self, py: Python<'_>, values: Bound<'_, PySet>) -> PyResult<Self> {
        let mut list = RawList::new();
        self.read(py)
            .chunks
            .iter()
            .try_filter(|item| values.contains(item.value()))
            .map_ok(|item| item.clone_ref(py))
            .exact_len(values.len())
            .into_chunked()
            .try_extend_into(py, &mut list)?;
        Ok(Self::new(self.func.clone_ref(py), list, values.unbind()))
    }
}
