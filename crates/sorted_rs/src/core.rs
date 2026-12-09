use derive_more::{AsMut, AsRef, Constructor, Deref, DerefMut};
use pyo3::prelude::*;
use pyo3_ext::prelude::NewEmpty;

use crate::{List, chunks::Chunks};

#[derive(Constructor, AsRef, AsMut, Deref, DerefMut)]
pub struct Collection<T: Chunks, U: NewEmpty> {
    #[deref]
    #[deref_mut]
    #[as_ref]
    #[as_mut]
    pub list: List<T>,
    pub data: Py<U>,
}
