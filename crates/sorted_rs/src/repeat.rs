use crate::{bounds::Loc, chunks::Chunks, list::List, sort::IntoChunked};
use derive_more::Constructor;
use derive_new::new;
use itertools::Itertools;
use pyo3::{exceptions::PyMemoryError, prelude::*};
use pyo3_ext::prelude::PyAnyExtMethods;
use std_tools::prelude::*;
use tap::prelude::*;
#[derive(Constructor, Clone, Copy)]
pub(crate) struct Repeated(usize);
impl Repeated {
    pub fn extend_into<C: Chunks>(self, py: Python<'_>, list: &List<C>) -> PyResult<List<C>> {
        let mut new_inst = list.chunks.new_empty(py).pipe(List::new);
        new_inst.load = list.load;
        list.len()
            .checked_mul(self.0)
            .ok_or_else(|| PyMemoryError::new_err(()))
            .map(|len| Groups::new(py, list, self.0, len))?
            .into_chunked()
            .try_extend_into::<C>(py, &mut new_inst)
            .map(|()| new_inst)
    }
}
impl TryFrom<Bound<'_, PyAny>> for Repeated {
    type Error = PyErr;
    fn try_from(value: Bound<'_, PyAny>) -> Result<Self, Self::Error> {
        value
            .extract::<isize>()?
            .try_conv::<usize>()
            .ok()
            .unwrap_or_default()
            .pipe(Repeated)
            .pipe(Ok)
    }
}
impl<C: Chunks> Iterator for Groups<'_, '_, C> {
    type Item = PyResult<C::Item>;
    fn next(&mut self) -> Option<Self::Item> {
        (self.len > 0).then(|| {
            if self.cur == self.end {
                if self.copies == 0 {
                    self.start = self.end;
                    self.end = self.group_end(self.start)?;
                    self.copies = self.num;
                }
                self.copies -= 1;
                self.cur = self.start;
            }
            let item = self.list.chunks.item_at(self.py, self.cur);
            self.cur = self.list.chunks.keys().loc_after(self.cur);
            self.len -= 1;
            Ok(item)
        })
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}
impl<C: Chunks> ExactSizeIterator for Groups<'_, '_, C> {}

#[derive(new)]
struct Groups<'py, 'l, C: Chunks> {
    py: Python<'py>,
    list: &'l List<C>,
    #[new(default)]
    copies: usize,
    #[new(default)]
    start: Loc,
    #[new(default)]
    end: Loc,
    #[new(default)]
    cur: Loc,
    num: usize,
    len: usize,
}
impl<C: Chunks> Groups<'_, '_, C> {
    fn group_end(&self, start: Loc) -> PyResult<Loc> {
        let keys = self.list.chunks.keys();
        std::iter::successors(Some(start), |&loc| keys.checked_loc_after(loc))
            .tuple_windows()
            .try_find_map(|(a, b)| {
                keys.get_at(a)
                    .bind(self.py)
                    .lt_fast(keys.get_at(b).bind(self.py))?
                    .is_lt()
                    .then_some(b)
                    .pipe(PyResult::Ok)
            })?
            .unwrap_or(keys.len_to_loc())
            .pipe(Ok)
    }
}
