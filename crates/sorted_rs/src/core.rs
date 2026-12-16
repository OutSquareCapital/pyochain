use derive_more::{AsMut, AsRef, Constructor};
use pyo3::prelude::*;
use pyo3_ext::prelude::NewEmpty;

use crate::{List, chunks::Chunks};

#[derive(Constructor, AsRef, AsMut)]
pub struct Collection<T: Chunks, U: NewEmpty> {
    #[as_ref]
    #[as_mut]
    pub list: List<T>,
    pub data: Py<U>,
}
