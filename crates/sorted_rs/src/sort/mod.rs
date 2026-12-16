mod collectors;
mod sorted;
mod strategy;
pub(crate) use collectors::{Batch, IntoChunked};
pub(crate) use sorted::{IntoSorted, Unsorted};
pub(crate) use strategy::Builtin;
