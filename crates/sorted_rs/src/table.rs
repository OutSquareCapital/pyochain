use derive_more::Deref;
use derive_new::new;
use either::Either;
use hashbrown::HashTable;
use itertools::Itertools;
use pyo3::{
    basic::CompareOp,
    exceptions::PyKeyError,
    ffi,
    prelude::*,
    sync::critical_section,
    types::{PyInt, PyString},
};
use pyo3_ext::{prelude::*, types::UnicodeByteKind};
use pyochain_macros::try_cast;
use tap::prelude::*;

use crate::{sort::Builtin, types::Pair};

pub trait TableValue: Sized {
    fn clone_ref(&self, py: Python<'_>) -> Self;
}
impl TableValue for Py<PyAny> {
    #[inline(always)]
    fn clone_ref(&self, py: Python<'_>) -> Self {
        self.clone_ref(py)
    }
}
impl TableValue for () {
    #[inline(always)]
    fn clone_ref(&self, _: Python<'_>) -> Self {}
}

#[derive(new, Deref)]
pub struct PyHashTable<V> {
    #[deref]
    #[new(default)]
    table: HashTable<Entry<V>>,
    #[new(default)]
    kind: Option<Builtin>,
}

impl<V: TableValue> PyHashTable<V> {
    #[must_use]
    pub fn clone_ref(&self, _: Python<'_>) -> Self {
        Self {
            table: self.table.clone(),
            kind: self.kind,
        }
    }
    pub fn contains(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        Hash::try_from(key)?
            .into_probe(key)
            .find_in(self)
            .map(|index| index.is_some())
    }
    pub(crate) fn contains_entry(&self, py: Python<'_>, entry: &Entry<V>) -> PyResult<bool> {
        entry.probe(py).find_in(self).map(|index| index.is_some())
    }
    pub fn try_pop(&mut self, key: &Bound<'_, PyAny>) -> PyResult<Option<V>> {
        Hash::try_from(key)?
            .into_probe(key)
            .find_in(self)?
            .map(|index| self.remove_at(index).value)
            .pipe(Ok)
    }
    pub fn pop(&mut self, key: &Bound<'_, PyAny>) -> PyResult<V> {
        self.try_pop(key)?.ok_or_else(|| PyKeyError::missing(key))
    }
    pub(crate) fn pop_entry<'py>(
        &mut self,
        py: Python<'py>,
        entry: &Entry<V>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        entry
            .probe(py)
            .find_in(self)?
            .map(|index| self.remove_at(index).key.into_bound(py))
            .pipe(Ok)
    }
    fn remove_at(&mut self, index: usize) -> Entry<V> {
        unsafe { self.table.get_bucket_entry_unchecked(index) }
            .remove()
            .0
    }
    pub fn clear(&mut self) {
        self.table.clear();
    }
    fn insert_new(&mut self, kind: Option<Builtin>, entry: Entry<V>) -> &mut Entry<V> {
        self.kind = if self.table.is_empty() || self.kind == kind {
            kind
        } else {
            None
        };
        self.table
            .insert_unique(entry.hash.0, entry, |entry| entry.hash.0)
            .into_mut()
    }
    pub fn insert<'py>(
        &mut self,
        py: Python<'py>,
        entry: Entry<V>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let probe = entry.probe(py);
        match probe.find_in(self)? {
            Some(index) => {
                unsafe { self.table.get_bucket_unchecked_mut(index) }.value = entry.value;
                Ok(None)
            }
            None => self
                .insert_new(probe.kind, entry)
                .key
                .bind(py)
                .clone()
                .pipe(Some)
                .pipe(Ok),
        }
    }
    pub(crate) fn toggle<'py>(
        &mut self,
        py: Python<'py>,
        entry: Entry<V>,
    ) -> PyResult<Either<Bound<'py, PyAny>, Bound<'py, PyAny>>> {
        let probe = entry.probe(py);
        match probe.find_in(self)? {
            Some(index) => self.remove_at(index).key.into_bound(py).pipe(Either::Right),
            None => self
                .insert_new(probe.kind, entry)
                .key
                .bind(py)
                .clone()
                .pipe(Either::Left),
        }
        .pipe(Ok)
    }
}
impl PyHashTable<Py<PyAny>> {
    pub fn get<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        Hash::try_from(key)?
            .into_probe(key)
            .find_in(self)?
            .map(|index| unsafe { self.table.get_bucket_unchecked(index) })
            .map(|entry| entry.value.bind(key.py()).clone())
            .ok_or_else(|| PyKeyError::missing(key))
    }
    pub fn set_default<'py>(
        &mut self,
        py: Python<'py>,
        entry: Entry<Py<PyAny>>,
    ) -> PyResult<(Option<Bound<'py, PyAny>>, Bound<'py, PyAny>)> {
        let probe = entry.probe(py);
        match probe.find_in(self)? {
            Some(index) => (
                None,
                unsafe { self.table.get_bucket_unchecked(index) }
                    .value
                    .bind(py)
                    .clone(),
            ),
            None => self
                .insert_new(probe.kind, entry)
                .pipe(|new| (Some(new.key.bind(py).clone()), new.value.bind(py).clone())),
        }
        .pipe(Ok)
    }
}
pub struct Entry<V> {
    hash: Hash,
    pub(crate) key: Py<PyAny>,
    value: V,
}
impl<V> Entry<V> {
    #[inline(always)]
    fn probe<'a, 'py>(&'a self, py: Python<'py>) -> Probe<'a, 'py> {
        self.hash.into_probe(self.key.bind(py))
    }
}
impl TryFrom<Pair<Bound<'_, PyAny>>> for Entry<Py<PyAny>> {
    type Error = PyErr;
    fn try_from((key, value): Pair<Bound<'_, PyAny>>) -> PyResult<Self> {
        Hash::try_from(&key).map(|hash| Self {
            hash,
            key: key.into(),
            value: value.into(),
        })
    }
}
impl TryFrom<Bound<'_, PyAny>> for Entry<()> {
    type Error = PyErr;
    fn try_from(key: Bound<'_, PyAny>) -> PyResult<Self> {
        Hash::try_from(&key).map(|hash| Self {
            hash,
            key: key.into(),
            value: (),
        })
    }
}
#[derive(new)]
pub(crate) struct HashedItems<'py> {
    set: Bound<'py, PyAny>,
    #[new(default)]
    pos: usize,
}
impl Iterator for HashedItems<'_> {
    type Item = Entry<()>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        critical_section::with_critical_section(&self.set, || {
            let set = unsafe { &*self.set.as_ptr().cast::<ffi::PySetObject>() };
            (self.pos..=set.mask.cast_unsigned())
                .map(|pos| (pos, unsafe { &*set.table.add(pos) }))
                .find(|(_, entry)| !entry.key.is_null() && entry.hash != -1)
                .map(|(pos, entry)| {
                    self.pos = pos + 1;
                    Entry {
                        hash: entry.hash.into(),
                        key: unsafe { Bound::from_borrowed_ptr(self.set.py(), entry.key) }.unbind(),
                        value: (),
                    }
                })
        })
    }
}
impl<V: TableValue> Clone for Entry<V> {
    fn clone(&self) -> Self {
        let key = unsafe { self.key.bind_unchecked() };
        Self {
            hash: self.hash,
            value: self.value.clone_ref(key.py()),
            key: key.clone().unbind(),
        }
    }
}
#[derive(Clone, Copy)]
struct Probe<'a, 'py> {
    key: &'a Bound<'py, PyAny>,
    hash: Hash,
    kind: Option<Builtin>,
}
impl Probe<'_, '_> {
    fn find_in<V>(self, table: &PyHashTable<V>) -> PyResult<Option<usize>> {
        let py = self.key.py();
        match (self.kind, table.kind) {
            (Some(Builtin::Int), Some(Builtin::Int)) => {
                let value = unsafe { self.key.cast_unchecked::<PyInt>().compact_value() };
                match value {
                    -2 | -1 => table.find_bucket_index(self.hash.0, |entry| {
                        value
                            == unsafe {
                                entry.key.bind(py).cast_unchecked::<PyInt>().compact_value()
                            }
                    }),
                    _ => table.find_bucket_index(self.hash.0, |entry| entry.hash == self.hash),
                }
                .pipe(Ok)
            }
            (Some(Builtin::String), Some(Builtin::String)) => {
                let bytes = unsafe { self.key.cast_unchecked::<PyString>().as_bytes_8() };
                table
                    .find_bucket_index(self.hash.0, |entry| {
                        entry.hash == self.hash
                            && unsafe {
                                entry.key.bind(py).cast_unchecked::<PyString>().as_bytes_8()
                            } == bytes
                    })
                    .pipe(Ok)
            }
            _ => table
                .iter_hash_buckets(self.hash.0)
                .map(|index| {
                    let entry = unsafe { table.get_bucket_unchecked(index) };
                    if entry.key.is(self.key) {
                        Ok(true)
                    } else if entry.hash == self.hash {
                        entry
                            .key
                            .bind(py)
                            .rich_compare_bool(self.key, CompareOp::Eq)
                    } else {
                        Ok(false)
                    }
                    .map(|found| found.then_some(index))
                })
                .flatten_ok()
                .next()
                .transpose(),
        }
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Hash(u64);
impl Hash {
    fn into_probe<'a, 'py>(self, key: &'a Bound<'py, PyAny>) -> Probe<'a, 'py> {
        Probe {
            key,
            hash: self,
            kind: try_cast! {
                match key {
                    CaseExact::PyInt(int) => int.is_compact().then_some(Builtin::Int),
                    CaseExact::PyString(string) => match string.kind() {
                        UnicodeByteKind::One => Some(Builtin::String),
                        UnicodeByteKind::Two | UnicodeByteKind::Four => None,
                    },
                    _ => None,
                }
            },
        }
    }
}
impl From<ffi::Py_hash_t> for Hash {
    fn from(hash: ffi::Py_hash_t) -> Self {
        Self((hash.cast_unsigned() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }
}
impl TryFrom<&Bound<'_, PyAny>> for Hash {
    type Error = PyErr;
    fn try_from(key: &Bound<'_, PyAny>) -> PyResult<Self> {
        key.hash().map(Into::into)
    }
}
