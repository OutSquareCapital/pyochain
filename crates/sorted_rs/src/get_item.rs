use derive_more::Constructor;
use either::Either;
use pyo3::{prelude::*, types::PySet};
use pyo3_ext::prelude::*;

use crate::{
    chunks::Chunks,
    errors,
    list::List,
    pyclasses::CollectionLocked,
    slice::Slice,
    types::{IndexOut, IntoIndex, Set},
    views::ViewMethods,
};
#[derive(Constructor)]
pub struct Getter<'py>(IntoIndex<'py>);
impl<'py> Getter<'py> {
    #[inline]
    pub fn get_from_list(self, list: &List<impl Chunks>) -> PyResult<IndexOut<'py>> {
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
        let mapping = view.get().read(py);
        let dict = mapping.data.clone_ref(py).into_bound(py).into_any();
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, &mapping.list)?
                .extract_from(py, &mapping.list)
                .into_iter()
                .map(|key| dict.get_item(key))
                .try_collect_bound(py)
                .map(Either::Left),
            Either::Right(int) => dict
                .get_item(
                    mapping
                        .list
                        .get_item(py, int)
                        .ok_or_else(errors::out_of_range)?,
                )
                .map(Either::Right),
        }
    }
    #[inline]
    pub fn get_from_items_view(self, view: &impl ViewMethods) -> PyResult<IndexOut<'py>> {
        let py = self.0.py();
        let mapping = view.get().read(py);
        let dict = mapping.data.clone_ref(py).into_bound(py).into_any();
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, &mapping.list)?
                .extract_from(py, &mapping.list)
                .into_iter()
                .map(|key| {
                    let value = dict.get_item(&key)?;
                    tuple!(key.bind(py), &value)
                })
                .try_collect_bound(py)
                .map(Either::Left),
            Either::Right(int) => {
                let key = mapping
                    .list
                    .get_item(py, int)
                    .ok_or_else(errors::out_of_range)?;
                let value = dict.get_item(&key)?;
                tuple!(key, value).map(Bound::into_any).map(Either::Right)
            }
        }
    }
    #[inline]
    pub fn del_from_list(self, list: &mut List<impl Chunks>) -> PyResult<()> {
        let py = self.0.py();
        match self.0 {
            Either::Left(slice) => Slice::try_new(&slice, list)?.delete_from(py, list),
            Either::Right(index) => list.del_item(py, index)?,
        }
        Ok(())
    }
    #[inline]
    pub fn del_from_set<C: Chunks>(self, set: &mut Set<C>) -> PyResult<()> {
        let py = self.0.py();
        match self.0 {
            Either::Left(pyslice) => {
                let slice = Slice::try_new(&pyslice, &set.list)?;
                let values = slice
                    .extract_from(py, &set.list)
                    .into_iter()
                    .collect_bound::<PySet>(py)?;
                set.data.bind(py).difference_update((values,))?;
                slice.delete_from(py, &mut set.list);
                Ok(())
            }
            Either::Right(int) => {
                let value = set
                    .list
                    .get_item(py, int)
                    .ok_or_else(errors::out_of_range)?;
                set.data.bind(py).remove(&value)?;
                set.list.del_item(py, int)
            }
        }
    }
    #[inline]
    pub fn del_from_view<T: ViewMethods>(self, view: &T) -> PyResult<()> {
        let py = self.0.py();
        let mut mapping = view.get().write(py);
        let dict = mapping.data.clone_ref(py).into_bound(py);
        match self.0 {
            Either::Left(pyslice) => {
                let slice = Slice::try_new(&pyslice, &mapping.list)?;
                let keys = slice.extract_from(py, &mapping.list);
                slice.delete_from(py, &mut mapping.list);
                keys.iter().try_for_each(|key| dict.del_item(key))
            }
            Either::Right(int) => mapping.list.pop(py, int).and_then(|key| dict.del_item(key)),
        }
    }
}
