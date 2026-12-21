use derive_more::From;
use pyo3::{prelude::*, types::PyIterator};
use std::collections::VecDeque;
use tap::prelude::*;

#[derive(From)]
#[pyclass(module = "pyochain._iterators")]
pub struct Tail(VecDeque<PyResult<Py<PyAny>>>);
#[pymethods]
impl Tail {
    /// # Credits
    /// code taken and adapted from [itertools](https://docs.rs/itertools/latest/itertools/)
    #[new]
    pub fn new(iterator: Bound<'_, PyIterator>, n: usize) -> PyResult<Self> {
        match n {
            0 => {
                iterator.last();
                VecDeque::new()
            }
            1 => iterator
                .last()
                .into_iter()
                .map(|item| item.map(Bound::unbind))
                .collect(),
            _ => {
                // Skip the starting part of the iterator if possible.
                let (low, _) = iterator.size_hint();
                let mut iter = iterator
                    .fuse()
                    .skip(low.saturating_sub(n))
                    .map(|item| item.map(Bound::unbind));
                // TODO: If VecDeque has a more efficient method than
                // `.pop_front();.push_back(val)` in the future then maybe revisit this.
                let mut data = iter.by_ref().take(n).collect::<Vec<_>>();
                // Update `data` cyclically.
                let idx = iter.fold(0, |i, val| {
                    debug_assert_eq!(data.len(), n);
                    data[i] = val;
                    if i + 1 == n { 0 } else { i + 1 }
                });
                // Respect the insertion order, efficiently.
                let mut data = VecDeque::from(data);
                data.rotate_left(idx);
                data
            }
        }
        .conv::<Self>()
        .pipe(Ok)
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Bound<'_, PyAny>>> {
        slf.0
            .pop_front()
            .transpose()?
            .map(|item| item.into_bound(slf.py()))
            .pipe(Ok)
    }
}
