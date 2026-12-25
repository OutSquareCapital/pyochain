mod abc;
mod builtins;
mod collections;
mod constructors;
mod decorators;
mod iterators;
mod mixins;
mod option;
mod package;
mod result;
mod traits;
use crate::package::Package;
use pyo3::prelude::*;

#[pymodule]
fn pyochain(m: &Bound<'_, PyModule>) -> PyResult<()> {
    if cfg!(debug_assertions) {
        unsafe {
            std::env::set_var("RUST_BACKTRACE", "full");
        }
        color_eyre::install().unwrap();
    }
    Package::build(m)
}
