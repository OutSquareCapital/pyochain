use crate::{item::Item, sort::strategy::KeysCheck};
use derive_more::{Deref, IntoIterator};
use pyo3::prelude::*;

/// A sorted vec, ready to be added to a sorted list.
#[derive(Deref, IntoIterator)]
pub struct SortedVec<T>(Vec<T>);
impl<T: Item> SortedVec<T> {
    /// Citation from `CPython`'s listobject.c for the first phase of the sort:\
    /// > The pre-sort check: here's where we decide which compare function to use.\
    /// > How much optimization is safe?\
    /// > We test for homogeneity with respect to  several properties that are expensive to check at compare-time.
    pub(crate) fn from_iter(mut items: impl Iterator<Item = PyResult<T>>) -> PyResult<Self> {
        let capacity = items.size_hint().0;
        match items.next() {
            Some(Err(e)) => Err(e),
            Some(Ok(first)) => {
                let mut vec = Vec::with_capacity(capacity);
                let mut keys = KeysCheck::new(&first.as_key());
                keys.check(&first.as_key());
                vec.push(first);
                items.try_for_each(|item| {
                    let item = item?;
                    keys.check(&item.as_key());
                    vec.push(item);
                    PyResult::Ok(())
                })?;
                keys.into_strategy().sort(vec).map(Self)
            }
            None => Ok(Self(Vec::new())),
        }
    }
    /// Same as [`Self::new`], for items already collected: sorts them without moving them to a new `Vec`.
    pub(crate) fn from_vec(vec: Vec<T>) -> PyResult<Self> {
        match vec.first() {
            Some(first) => {
                let mut keys = KeysCheck::new(&first.as_key());
                for item in &vec {
                    keys.check(&item.as_key());
                }
                keys.into_strategy().sort(vec).map(Self)
            }
            None => Ok(Self(vec)),
        }
    }
}
