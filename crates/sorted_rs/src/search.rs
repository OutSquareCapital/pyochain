use std::{ops::Deref, range::Range};

use derive_more::Constructor;
use pyo3::prelude::*;

use crate::{KeyList, bounds::Loc, chunks::Chunks, traits::ListsMethods};
type PyVal<'py> = Bound<'py, PyAny>;
#[derive(Debug, Constructor)]
pub(super) struct Search<'a, 'py, T> {
    list: T,
    loc: Loc,
    value: &'a PyVal<'py>,
    key: &'a PyVal<'py>,
}
impl<T> Search<'_, '_, T>
where
    T: Deref,
    T::Target: ListsMethods,
{
    fn found_in_keys(&self) -> PyResult<bool> {
        self.list.chunks.keys().eq_at(self.loc, self.key)
    }
    fn found_in_values(&self) -> PyResult<bool> {
        self.list.chunks.values().eq_at(self.loc, self.value)
    }
    #[inline]
    fn increment(&mut self) -> bool {
        if let Some(loc) = self.list.chunks.keys().checked_loc_after(self.loc) {
            self.loc = loc;
            false
        } else {
            true
        }
    }
}
impl<'a, T> Search<'a, '_, &'a mut T>
where
    T: ListsMethods,
{
    pub fn index_by_val(self, range: Range<usize>) -> Option<PyResult<usize>> {
        match self.found_in_values() {
            Ok(true) => match Placement::new(range, self.loc.into_index(self.list)) {
                Placement::Within(index) => Some(Ok(index)),
                Placement::After => None,
                Placement::Before => {
                    match self
                        .list
                        .bisect_by_key::<false>(self.value)
                        .map(|pos| range.start < pos)
                    {
                        Ok(true) => Some(Ok(range.start)),
                        Ok(false) => None,
                        Err(e) => Some(Err(e)),
                    }
                }
            },
            Ok(false) => None,
            Err(e) => Some(Err(e)),
        }
    }
    pub fn index_by_key(mut self, range: Range<usize>) -> Option<PyResult<usize>> {
        loop {
            match self.found_in_keys() {
                Err(e) => return Some(Err(e)),
                Ok(false) => return None,
                Ok(true) => match self.found_in_values() {
                    Ok(true) => match Placement::new(range, self.loc.into_index(self.list)) {
                        Placement::Within(index) => return Some(Ok(index)),
                        Placement::After => return None,
                        Placement::Before => {
                            if self.increment() {
                                return None;
                            }
                        }
                    },
                    Ok(false) => {
                        if self.increment() {
                            return None;
                        }
                    }
                    Err(e) => return Some(Err(e)),
                },
            }
        }
    }
}
impl<T> Search<'_, '_, T>
where
    T: Deref<Target = KeyList>,
{
    pub fn count(mut self) -> PyResult<usize> {
        let mut total = 0;
        loop {
            if !self.found_in_keys()? {
                return Ok(total);
            }
            if self.found_in_values()? {
                total += 1;
            }
            if self.increment() {
                return Ok(total);
            }
        }
    }
    pub fn find(mut self) -> PyResult<Option<Loc>> {
        loop {
            if !self.found_in_keys()? {
                return Ok(None);
            }
            if self.found_in_values()? {
                return Ok(Some(self.loc));
            }
            if self.increment() {
                return Ok(None);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Placement {
    Before,
    Within(usize),
    After,
}
impl Placement {
    pub const fn new(range: Range<usize>, index: usize) -> Self {
        if index < range.start {
            Self::Before
        } else if index < range.end {
            Self::Within(index)
        } else {
            Self::After
        }
    }
}
