mod enum_cast;
mod py_abc;
mod try_cast;
mod types;
use proc_macro::TokenStream;
use syn::{DeriveInput, ExprMatch, ItemTrait, parse_macro_input};

///`BoundFromAny` is a derive macro that generates a `FromPyObject` implementation for enums containing `Bound<'py, T>` or `Borrowed<'a, 'py, T>` variants.\
/// It allows matching a Python object against multiple possible `PyO3` types using `cast` or `cast_exact`.\
/// `Bound` variants own a new reference to the object, while `Borrowed` variants borrow it without touching the reference count, at the cost of a second lifetime on the enum.\
/// The generated extractor tries variants in declaration order.\
/// The benefit vs deriving `FromPyObject` is that the actual type check is much more efficient and lightweight, since the scope is more narrow, and specialized for `Bound<'py, T>`.\
/// On tests, with 3 match arms, 2 success and one `PyErr`, the output assembly is the same as a hand-written implementation and `try_cast`! macro calls.\
/// **Note**: The claims of efficiency are verified by ASM cross-check with Gemini and GPT, I'm not an expert on this, so take it with a grain of salt).
///## Example
///
///```rust
/// use pyo3::{exceptions::PyTypeError,types::{PyDict, PyList, PyTuple},prelude::*};
/// use pyochain_macros::BoundFromAny;
///
/// #[derive(BoundFromAny)]
/// enum Container<'py> {
///     #[cast]
///     List(Bound<'py, PyList>),
///     #[cast_exact]
///     Tuple(Bound<'py, PyTuple>),
/// }
///
/// fn kind(obj: &Bound<'_, PyAny>) -> PyResult<&'static str> {
///     match obj.extract::<Container>()? {
///         Container::List(_) => Ok("list"),
///         Container::Tuple(_) => Ok("tuple"),
///     }
/// }
///
/// Python::attach(|py| {
///     assert_eq!(kind(PyList::empty(py).as_any()).unwrap(), "list");
///     assert_eq!(kind(PyTuple::empty(py).as_any()).unwrap(), "tuple");
///     let err = kind(PyDict::new(py).as_any()).unwrap_err();
///     assert!(err.is_instance_of::<PyTypeError>(py));
/// });
///```
#[proc_macro_derive(BoundFromAny, attributes(cast, cast_exact, extract))]
pub fn derive_bound_from_any(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    enum_cast::generate_from_input(input)
}

/// Allow to define traits that acts just like python ABCs for pyclass types, i.e enforcing a common interface and providing default implementations for some methods.\
/// and avoids duplicating code by generating corresponding `#[pymethods]` impl blocks.\
/// This is needed because Pyo3 `#[pymethods]` macro does not allow to be used on traits and traits impl blocks.\
/// ## Usage
/// Use `#[py_abc(<pyclass types>)]` on a trait definition.\
/// The attribute arguments are the concrete `#[pyclass]` types which implement the trait.\
/// Use `#[skip]` on Rust-only helper methods.\
/// `PyO3` method attributes such as `#[new]` and `#[pyo3(signature = (...))]` are forwarded.\
/// A generated Rust method is named `py_<trait method>` while its Python name remains the original trait method name.\
/// If every method of the trait has a default body, `impl Trait for Type {}` is generated for each type.
/// ## Example
/// ```rust
/// use pyo3::{PyTypeInfo, prelude::*};
/// use pyochain_macros::py_abc;
///
/// #[pyclass(frozen)]
/// struct Cat;
///
/// #[pyclass(frozen)]
/// struct Dog;
///
/// #[py_abc(Cat, Dog)]
/// trait Animal: PyTypeInfo {
///     fn eat(&self, py: Python<'_>) -> String {
///         let name = Self::type_object(py).name().unwrap();
///         format!("a {} eats", name)
///     }
/// }
///
/// Python::attach(|py| {
///     let cat = Bound::new(py, Cat).unwrap();
///     let dog = Bound::new(py, Dog).unwrap();
///     let eat_py = cat.call_method0("eat").unwrap().extract::<String>().unwrap();
///     assert_eq!(eat_py, Cat.eat(py));
///     assert_eq!(Dog.eat(py), "a Dog eats");
/// });
/// ```
///
#[proc_macro_attribute]
pub fn py_abc(attr: TokenStream, item: TokenStream) -> TokenStream {
    let types = parse_macro_input!(attr with py_abc::parse_types);
    let item = parse_macro_input!(item as ItemTrait);
    py_abc::generate(item, &types)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Ergonomic "flat" match of one or more `Bound<'_, PyAny>`-like values against concrete pyo3 types.\
/// Use `Case::Type(binding)` for an `is_instance_of` check or `CaseExact::Type(binding)` for an `is_exact_instance_of` check.\
/// Matching bindings are borrowed `&Bound<'_, Type>` values obtained with `cast_unchecked` after their guard succeeds.\
/// This avoids awkward nested `match` statements, or verbose `if let` chains.\
/// Unfortunately, we still have to use `match` keyword systematically, otherwise rustfmt will completely skip the code inside the macro.
///
/// ## Formatting tips
/// To make rustfmt fully format the code block, simply delete the macro call, run rustfmt, then re-add the macro call.\
/// As such, prefer using `{ ... }` instead of `(...)` at call sites, to just have to delete `try_cast!`.
///
/// ## Example
/// ```rust
/// use pyo3::{types::{PyDict, PyList, PyTuple},exceptions::PyTypeError, prelude::*};
/// use pyochain_macros::try_cast;
///
/// fn foo(value: Bound<'_, PyAny>) -> PyResult<usize> {
///     try_cast! {match value {
///         Case::PyList(_) | CaseExact::PyTuple(_) => Ok(0),
///         Case::PyDict(x) => Ok(x.len()),
///         _ => Err(PyTypeError::new_err("Invalid type")),
///     }}
/// }
///
/// Python::attach(|py| {
///     assert_eq!(foo(PyList::empty(py).into_any()).unwrap(), 0);
///     assert_eq!(foo(PyTuple::empty(py).into_any()).unwrap(), 0);
///     let dict = PyDict::new(py);
///     dict.set_item("a", 1).unwrap();
///     assert_eq!(foo(dict.into_any()).unwrap(), 1);
///     let err = foo(py.None().into_bound(py)).unwrap_err();
///     assert!(err.is_instance_of::<PyTypeError>(py));
/// });
/// ```
#[proc_macro]
pub fn try_cast(input: TokenStream) -> TokenStream {
    let match_expr = parse_macro_input!(input as ExprMatch);
    try_cast::Cast::Borrowed.generate(&match_expr)
}

/// Owned variant of [`try_cast`].\
/// `Case` and `CaseExact` bindings are owned `Bound<'_, Type>` values obtained with `cast_into_unchecked`.\
/// The matched subject must therefore be owned.
#[proc_macro]
pub fn try_cast_into(input: TokenStream) -> TokenStream {
    let match_expr = parse_macro_input!(input as ExprMatch);
    try_cast::Cast::Owned.generate(&match_expr)
}
