use derive_more::{AsMut, AsRef, Constructor};

use crate::{List, chunks::Chunks};

#[derive(Constructor, AsRef, AsMut)]
pub struct Collection<T: Chunks, U> {
    #[as_ref]
    #[as_mut]
    pub list: List<T>,
    pub data: U,
}
