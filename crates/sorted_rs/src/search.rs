use std::ops::Deref;

use derive_more::Constructor;
use pyo3::prelude::*;

use crate::{
    KeyList,
    bounds::{Bounds, Loc},
    chunks::ChunksMethods,
    traits::ListsMethods,
};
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
        let py = self.value.py();
        self.list
            .chunks
            .keys()
            .get_at(self.loc)
            .bind(py)
            .eq(self.key)
    }
    fn found_in_values(&self) -> PyResult<bool> {
        let py = self.value.py();
        self.list
            .chunks
            .values()
            .get_at(self.loc)
            .bind(py)
            .eq(self.value)
    }
    #[inline]
    fn increment(&mut self) -> bool {
        self.loc.idx += 1;
        if self.loc.idx == self.list.chunks.keys()[self.loc.pos].len() {
            self.loc.pos += 1;
            if self.loc.pos == self.list.chunks.keys().len() {
                return true;
            }
            self.loc.idx = 0;
        }
        false
    }
}
impl<'a, T> Search<'a, '_, &'a mut T>
where
    T: ListsMethods,
{
    pub fn index_by_val(self, bounds: Bounds<usize>) -> Option<PyResult<usize>> {
        match self.found_in_values() {
            Ok(true) => match Placement::new(bounds, self.loc.into_index(self.list)) {
                Placement::Within(index) => Some(Ok(index)),
                Placement::After => None,
                Placement::Before => {
                    match self
                        .list
                        .bisect_by_key::<false>(self.value)
                        .map(|pos| bounds.start < pos)
                    {
                        Ok(true) => Some(Ok(bounds.start)),
                        Ok(false) => None,
                        Err(e) => Some(Err(e)),
                    }
                }
            },
            Ok(false) => None,
            Err(e) => Some(Err(e)),
        }
    }
    pub fn index_by_key(mut self, bounds: Bounds<usize>) -> Option<PyResult<usize>> {
        loop {
            match self.found_in_keys() {
                Err(e) => return Some(Err(e)),
                Ok(false) => return None,
                Ok(true) => match self.found_in_values() {
                    Ok(true) => match Placement::new(bounds, self.loc.into_index(self.list)) {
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
    pub const fn new(bounds: Bounds<usize>, index: usize) -> Self {
        if index < bounds.start {
            Self::Before
        } else if index < bounds.stop {
            Self::Within(index)
        } else {
            Self::After
        }
    }
}
