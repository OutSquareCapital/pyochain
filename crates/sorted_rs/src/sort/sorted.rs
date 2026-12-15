use crate::{item::Item, sort::strategy::KeysCheck};
use pyo3::prelude::*;
use tap::prelude::*;
pub trait IntoSorted<T: Item>: Sized {
    fn into_sorted(self) -> PyResult<std::vec::IntoIter<T>>;
}
impl<T, I> IntoSorted<T> for I
where
    I: Iterator<Item = PyResult<T>> + Sized,
    T: Item,
{
    fn into_sorted(mut self) -> PyResult<std::vec::IntoIter<T>> {
        let capacity = self.size_hint().0;
        self.next()
            .transpose()?
            .map(|first| {
                let mut vec = Vec::with_capacity(capacity);
                let mut keys = KeysCheck::new(&first.as_key());
                keys.check(&first.as_key());
                vec.push(first);
                self.try_for_each(|item| {
                    let item = item?;
                    keys.check(&item.as_key());
                    vec.push(item);
                    PyResult::Ok(())
                })?;
                keys.into_strategy().sort(vec)
            })
            .transpose()?
            .unwrap_or_default()
            .into_iter()
            .pipe(Ok)
    }
}
/// Items already collected: sorted without moving them to a new `Vec`.
pub(crate) struct Unsorted<T>(pub(crate) Vec<T>);
impl<T: Item> IntoSorted<T> for Unsorted<T> {
    fn into_sorted(self) -> PyResult<std::vec::IntoIter<T>> {
        let vec = self.0;
        match vec.first() {
            Some(first) => {
                let mut keys = KeysCheck::new(&first.as_key());
                for item in &vec {
                    keys.check(&item.as_key());
                }
                keys.into_strategy().sort(vec)
            }
            None => Ok(vec),
        }
        .map(Vec::into_iter)
    }
}
