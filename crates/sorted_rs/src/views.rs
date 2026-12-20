use std::ops::Deref;

use crate::{
    get_item::Getter,
    pyclasses::DictLocked,
    types::{IndexOut, IntoIndex},
};
use derive_more::{Deref, From};
use pyo3::{PyTypeInfo, prelude::*};
use pyo3_ext::prelude::*;

#[derive(From, Deref)]
pub struct OnKeys<M>(Py<M>);
#[derive(From, Deref)]
pub struct OnValues<M>(Py<M>);
#[derive(From, Deref)]
pub struct OnItems<M>(Py<M>);
pub trait ViewMethods: From<Py<Self::Mapping>> + Deref<Target = Py<Self::Mapping>> {
    type Mapping: DictLocked;
    fn get_item<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>>;
    fn repr_from<Wrapper: PyTypeInfo>(&self, py: Python<'_>) -> PyResult<String> {
        let name = Wrapper::type_object(py).name()?;
        let values = self.get().as_ref().repr::<Self::Mapping>(py)?;
        Ok(format!("{name}({values})"))
    }
    fn del_item(&self, index: IntoIndex<'_>) -> PyResult<()> {
        Getter::new(index).del_from_view(self)
    }
}
impl<M: DictLocked> ViewMethods for OnKeys<M> {
    type Mapping = M;
    fn get_item<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        self.get()
            .as_ref()
            .read(index.py())
            .list
            .get_item_or_slice(index)
    }
}

impl<M: DictLocked> ViewMethods for OnValues<M> {
    type Mapping = M;
    fn get_item<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        Getter::new(index).get_from_values_view(self)
    }
}

impl<M: DictLocked> ViewMethods for OnItems<M> {
    type Mapping = M;
    fn get_item<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        Getter::new(index).get_from_items_view(self)
    }
}
