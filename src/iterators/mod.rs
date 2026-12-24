pub mod collections;
pub mod filters;
mod functions;
mod groupby;
pub mod maps;
mod peekable;
mod position;
mod scan;
pub mod sequences;
mod tail;
pub mod unique;
pub mod window;
mod wrappers;
pub mod zips;
pub use self::{
    functions::{
        FromFn, OnceWith, Successors, empty, from_count, from_fn, from_iter, new, of, once,
        once_with, repeat, successors,
    },
    groupby::GroupBy,
    intersperse::Intersperse,
    peekable::Peekable,
    position::WithPosition,
    scan::Scan,
    tail::Tail,
    wrappers::Iter,
};
mod intersperse;
use pyo3::prelude::*;

type NextOk<'py> = PyResult<Option<Bound<'py, PyAny>>>;
