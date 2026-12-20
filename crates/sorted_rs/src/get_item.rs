use derive_more::Constructor;
use either::Either;
use pyo3::prelude::*;
use pyo3_ext::prelude::*;

use crate::{
    chunks::Chunks,
    errors,
    list::RawList,
    slice::Slice,
    types::{IndexOut, IntoIndex, Set},
    views::ViewMethods,
};
#[derive(Constructor)]
pub struct Getter<'py>(IntoIndex<'py>);
impl<'py> Getter<'py> {
    #[inline]
    pub fn get_from_list(self, list: &RawList<impl Chunks>) -> PyResult<IndexOut<'py>> {
        let py = self.0.py();
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, list)?
                .extract_from(py, list)
                .into_iter()
                .collect_bound(py)
                .map(Either::Left),
            Either::Right(index) => list
                .get_item(py, index)
                .ok_or_else(errors::out_of_range)
                .map(Either::Right),
        }
    }
    #[inline]
    pub fn get_from_values_view(self, view: &impl ViewMethods) -> PyResult<IndexOut<'py>> {
        let py = self.0.py();
        let mapping = view.get().as_ref().read(py);
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, &mapping.list)?
                .extract_from(py, &mapping.list)
                .into_iter()
                .map(|key| mapping.data.get(key.bind(py)))
                .try_collect_bound(py)
                .map(Either::Left),
            Either::Right(int) => mapping
                .list
                .get_item(py, int)
                .ok_or_else(errors::out_of_range)
                .and_then(|key| mapping.data.get(&key))
                .map(Either::Right),
        }
    }
    #[inline]
    pub fn get_from_items_view(self, view: &impl ViewMethods) -> PyResult<IndexOut<'py>> {
        let py = self.0.py();
        let mapping = view.get().as_ref().read(py);
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, &mapping.list)?
                .extract_from(py, &mapping.list)
                .into_iter()
                .map(|key| {
                    let value = mapping.data.get(key.bind(py))?;
                    tuple!(key.bind(py), &value)
                })
                .try_collect_bound(py)
                .map(Either::Left),
            Either::Right(int) => {
                let key = mapping
                    .list
                    .get_item(py, int)
                    .ok_or_else(errors::out_of_range)?;
                let value = mapping.data.get(&key)?;
                tuple!(key, value).map(Bound::into_any).map(Either::Right)
            }
        }
    }
    #[inline]
    pub fn del_from_list(self, list: &mut RawList<impl Chunks>) -> PyResult<()> {
        let py = self.0.py();
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, list)?.delete_from(py, list),
            Either::Right(index) => list.del_item(py, index)?,
        }
        Ok(())
    }
    #[inline]
    pub fn del_from_set<C: Chunks>(self, set: &Set<C>) -> PyResult<()> {
        let py = self.0.py();
        let mut inner = set.write(py);
        match self.0 {
            Either::Left(pyslice) => {
                let slice = Slice::try_new(&pyslice, &inner.list)?;
                let values = slice.extract_from(py, &inner.list);
                values
                    .iter()
                    .try_for_each(|value| inner.data.pop(value.bind(py)))?;
                slice.delete_from(py, &mut inner.list);
                Ok(())
            }
            Either::Right(int) => {
                let value = inner
                    .list
                    .get_item(py, int)
                    .ok_or_else(errors::out_of_range)?;
                inner.data.pop(&value)?;
                inner.list.del_item(py, int)
            }
        }
    }
    #[inline]
    pub fn del_from_view<T: ViewMethods>(self, view: &T) -> PyResult<()> {
        let py = self.0.py();
        let mut mapping = view.get().as_ref().write(py);
        match self.0 {
            Either::Left(pyslice) => {
                let slice = Slice::try_new(&pyslice, &mapping.list)?;
                let keys = slice.extract_from(py, &mapping.list);
                slice.delete_from(py, &mut mapping.list);
                keys.iter()
                    .try_for_each(|key| mapping.data.pop(key.bind(py)).map(drop))
            }
            Either::Right(int) => mapping
                .list
                .pop(py, int)
                .and_then(|key| mapping.data.pop(&key))
                .map(drop),
        }
    }
}
