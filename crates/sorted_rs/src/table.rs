use derive_more::{Deref, DerefMut, From};
use derive_new::new;
use hashbrown::HashTable;
use itertools::Itertools;
use pyo3::{
    basic::CompareOp,
    exceptions::PyKeyError,
    prelude::*,
    types::{PyInt, PyString},
};
use pyo3_ext::{prelude::*, types::UnicodeByteKind};
use pyochain_macros::try_cast;
use tap::prelude::*;

use crate::{sort::Builtin, types::Pair};

#[derive(new, Deref, Clone)]
pub struct PyHashTable {
    #[deref]
    #[new(default)]
    table: HashTable<Entry>,
    #[new(default)]
    kind: Option<Builtin>,
}

impl PyHashTable {
    pub fn contains(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        Hash::try_from(key)?
            .into_probe(key)
            .find_in(self)
            .map(|index| index.is_some())
    }
    pub fn try_pop(&mut self, key: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
        Hash::try_from(key)?
            .into_probe(key)
            .find_in(self)?
            .map(|index| {
                unsafe { self.table.get_bucket_entry_unchecked(index) }
                    .remove()
                    .0
                    .value
            })
            .pipe(Ok)
    }
    pub fn pop(&mut self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.try_pop(key)?.ok_or_else(|| PyKeyError::missing(key))
    }
    pub fn clear(&mut self) {
        self.table.clear();
    }
    fn insert_new(&mut self, kind: Option<Builtin>, entry: Entry) -> &mut Entry {
        self.kind = if self.table.is_empty() || self.kind == kind {
            kind
        } else {
            None
        };
        self.table
            .insert_unique(entry.hash.0, entry, |entry| entry.hash.0)
            .into_mut()
    }
    pub fn get<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        Hash::try_from(key)?
            .into_probe(key)
            .find_in(self)?
            .map(|index| {
                unsafe { self.table.get_bucket_unchecked(index) }
                    .value
                    .bind(key.py())
                    .clone()
            })
            .ok_or_else(|| PyKeyError::missing(key))
    }
    pub fn insert<'py>(
        &mut self,
        py: Python<'py>,
        entry: Entry,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let probe = entry.hash.into_probe(entry.key.bind(py));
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
    pub fn set_default<'py>(
        &mut self,
        py: Python<'py>,
        entry: Entry,
    ) -> PyResult<(Option<Bound<'py, PyAny>>, Bound<'py, PyAny>)> {
        let probe = entry.hash.into_probe(entry.key.bind(py));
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
pub struct Entry {
    hash: Hash,
    key: Py<PyAny>,
    value: Py<PyAny>,
}
impl TryFrom<Pair<Bound<'_, PyAny>>> for Entry {
    type Error = PyErr;
    fn try_from((key, value): Pair<Bound<'_, PyAny>>) -> PyResult<Self> {
        Hash::try_from(&key).map(|hash| Self {
            hash,
            key: key.into(),
            value: value.into(),
        })
    }
}
impl Clone for Entry {
    fn clone(&self) -> Self {
        Self {
            hash: self.hash,
            key: unsafe { self.key.bind_unchecked().clone().unbind() },
            value: unsafe { self.value.bind_unchecked().clone().unbind() },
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
    fn find_in(self, table: &PyHashTable) -> PyResult<Option<usize>> {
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
#[derive(Clone, Copy, From, DerefMut, Deref, Eq, PartialEq, Hash)]
struct Hash(u64);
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
impl TryFrom<&Bound<'_, PyAny>> for Hash {
    type Error = PyErr;
    fn try_from(key: &Bound<'_, PyAny>) -> PyResult<Self> {
        key.hash()
            .map(|hash| (hash.cast_unsigned() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .map(Into::into)
    }
}
