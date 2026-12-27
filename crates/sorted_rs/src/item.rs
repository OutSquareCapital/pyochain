use std::{borrow::Borrow, cmp::Ordering, ops::Not};

use derive_more::{Deref, From};
use either::Either;
use pyo3::{
    basic::CompareOp,
    ffi,
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyNotImplemented, PyString, PyTuple},
};
use pyo3_ext::prelude::*;
use pyochain_macros::try_cast;
use std_tools::prelude::*;
use tap::{Conv, Pipe};

use crate::{
    bounds::RawIrangeSpecs,
    iter::IrangeBounds,
    sort::{IntoSorted, Unsorted},
    types::{Pair, VecPy},
};

/// The item stored in a sorted list: the value alone (`Py<PyAny>`) for a list sorted by value,
/// or `(key, value)` for a list sorted by key.\
/// The sort moves whole items: for pairs, the value follows its key.
pub trait Item: Sized {
    /// Whether the item is associated with a key function.
    const BY_KEY: bool;
    /// The key of the item, used for comparisons.
    fn as_key<'py>(&self) -> SortKey<'_, 'py>;
    fn value(&self) -> &Py<PyAny>;
}
pub trait ItemRef<'a>: Copy {
    type Owned: Item;
    fn value(self) -> &'a Py<PyAny>;
    fn clone_ref(self, py: Python<'_>) -> Self::Owned;
}

/// The key function of a sorted list: `()` when there is none, `Py<PyAny>` otherwise.
pub trait KeyFunc {
    type Item: Item;
    /// The key of a value: borrowed when the values are their own keys.
    type Key<'a, 'py: 'a>: Borrow<Bound<'py, PyAny>>;
    fn clone_ref(&self, py: Python<'_>) -> Self;
    /// The item stored for `value`: itself, or its key and itself.
    fn val_to_item(&self, value: Bound<'_, PyAny>) -> PyResult<Self::Item>;
    fn call_on<'a, 'py>(&self, value: &'a Bound<'py, PyAny>) -> PyResult<Self::Key<'a, 'py>>;
    fn to_items(&self, py: Python<'_>, values: VecPy) -> impl IntoSorted<Self::Item>;
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>>;
    /// The repr of the key function, if any.
    fn key_repr<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>>;
    fn init_args<'py>(&self, items: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>>;
}

/// A borrowed view of the key of an item, holding the sort comparisons.
#[derive(Clone, Copy, Deref, From)]
pub struct SortKey<'a, 'py>(&'a Bound<'py, PyAny>);
impl<'a, 'py> SortKey<'a, 'py> {
    ///Generic, safe comparison.
    #[inline(always)]
    pub(crate) fn cmp(self, b: Self) -> PyResult<Ordering> {
        self.0.lt_fast(b.0)
    }
    #[inline(always)]
    unsafe fn key_cast<T>(self, b: Self) -> Pair<&'a Bound<'py, T>> {
        unsafe { (self.0.cast_unchecked::<T>(), b.0.cast_unchecked::<T>()) }
    }
    #[inline(always)]
    pub(crate) fn long(self, b: Self) -> Ordering {
        unsafe {
            let (a, b) = self.key_cast::<PyInt>(b);
            a.compact_value().cmp(&b.compact_value())
        }
    }
    #[inline(always)]
    pub(crate) fn float(self, b: Self) -> Ordering {
        unsafe {
            let (a, b) = self.key_cast::<PyFloat>(b);
            a.as_double()
                .partial_cmp(&b.as_double())
                .unwrap_or(Ordering::Equal)
        }
    }
    #[inline(always)]
    pub(crate) fn latin(self, b: Self) -> Ordering {
        unsafe {
            let (a, b) = self.key_cast::<PyString>(b);
            a.as_bytes_8().cmp(b.as_bytes_8())
        }
    }
    /// Original `CPython`'s listobject.c:\
    /// > Homogeneous compare: safe for any two comparable objects of the same type.
    /// > (ms->key_richcompare is set to ob_type->tp_richcompare in the pre-sort check.)
    /// > Note that we can't assert
    /// >    res == `PyObject_RichCompareBool(v`, w, `Py_LT`);
    /// >because of evil compare functions like this:
    /// >    lambda a, b:  `int(random.random()` * 3) - 1)
    /// >(which is actually in `test_sort.py`)
    #[inline(always)]
    pub(crate) fn unsafe_object(self, b: Self, func: ffi::richcmpfunc) -> PyResult<Ordering> {
        let (a, b) = (self.0, b.0);
        /* No assumptions, because we check first: */
        unsafe {
            (*a.get_type_ptr())
                .tp_richcompare
                // The filter is present in original CPython.
                // Honestly if you write code that could make this filter fail, you should probably be banned from using a computer ever again.
                .filter(|richcmp| std::ptr::fn_addr_eq(*richcmp, func))
                .map(|richcmp| richcmp(a.as_ptr(), b.as_ptr(), ffi::Py_LT))
                .map(|ptr| Bound::from_owned_ptr_or_err(a.py(), ptr))
                .transpose()
                .and_then(|out| {
                    try_cast! {match out {
                        Some(CaseExact::PyNotImplemented(_)) | None => {
                            a.rich_compare_bool(b, CompareOp::Lt)
                        }
                        Some(CaseExact::PyBool(pybool)) => pybool.is_true().pipe(Ok),
                        Some(any) => any.is_truthy(),
                    }}
                })
                .map(|out| if out { Ordering::Less } else { Ordering::Equal })
        }
    }
    /// Comment from `CPython`'s listobject.c:\
    /// > Compare *any* two tuples, using ms->tuple_elem_compare to compare the first elements,\
    /// > which is set using the same pre-sort check as we use for ms->key_compare,\
    /// > but run on the list [x[0] for x in L].\
    /// > This allows us to optimize compares on two levels (as long as [x[0] for x in L] is type-homogeneous.)\
    /// > The idea is that most tuple compares don't involve x[1:].
    #[inline(always)]
    pub(crate) fn tuple<F>(self, b: Self, elem: F) -> PyResult<Ordering>
    where
        F: Fn(Self, Self) -> Ordering,
    {
        self.tup_cmp(b)?
            .map_left(|(item_a, item_b)| elem(item_a.into(), item_b.into()))
            .into_inner()
            .pipe(Ok)
    }
    /// Same as [`Self::tuple`], for a comparison of the first items that can fail.
    #[inline(always)]
    pub(crate) fn try_tuple<F>(self, b: Self, elem: F) -> PyResult<Ordering>
    where
        F: Fn(Self, Self) -> PyResult<Ordering>,
    {
        self.tup_cmp(b)?
            .map_left(|(item_a, item_b)| elem(item_a.into(), item_b.into()))
            .map_right(Ok)
            .into_inner()
    }
    #[inline(always)]
    fn tup_cmp(self, b: Self) -> PyResult<Either<Pair<&'a Bound<'py, PyAny>>, Ordering>> {
        let (a, b) = unsafe { self.key_cast::<PyTuple>(b) };
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .enumerate()
            .try_find_map(|(i, items)| {
                items
                    .0
                    .rich_compare_bool(items.1, CompareOp::Eq)
                    .map(bool::not)?
                    .then_some((i, items))
                    .pipe(Ok)
            })
            .and_then(|res| match res {
                None => Ok(Either::Right(a.len().cmp(&b.len()))),
                Some((0, items)) => Ok(Either::Left((items.0, items.1))),
                Some((_, items)) => items.0.lt_fast(items.1).map(Either::Right),
            })
    }
}

impl Item for Py<PyAny> {
    const BY_KEY: bool = false;
    #[inline(always)]
    fn as_key<'py>(&self) -> SortKey<'_, 'py> {
        let py = unsafe { Python::assume_attached() };
        self.bind(py).into()
    }
    #[inline(always)]
    fn value(&self) -> &Py<PyAny> {
        self
    }
}
impl Item for Pair<Py<PyAny>> {
    const BY_KEY: bool = true;
    #[inline(always)]
    fn as_key<'py>(&self) -> SortKey<'_, 'py> {
        let py = unsafe { Python::assume_attached() };
        self.0.bind(py).into()
    }
    #[inline(always)]
    fn value(&self) -> &Py<PyAny> {
        &self.1
    }
}
impl<'a> ItemRef<'a> for &'a Py<PyAny> {
    type Owned = Py<PyAny>;
    #[inline(always)]
    fn value(self) -> &'a Py<PyAny> {
        self
    }
    #[inline(always)]
    fn clone_ref(self, py: Python<'_>) -> Self::Owned {
        Py::clone_ref(self, py)
    }
}
impl<'a> ItemRef<'a> for Pair<&'a Py<PyAny>> {
    type Owned = Pair<Py<PyAny>>;
    #[inline(always)]
    fn value(self) -> &'a Py<PyAny> {
        self.1
    }
    #[inline(always)]
    fn clone_ref(self, py: Python<'_>) -> Self::Owned {
        (self.0.clone_ref(py), self.1.clone_ref(py))
    }
}

impl KeyFunc for () {
    type Item = Py<PyAny>;
    type Key<'a, 'py: 'a> = &'a Bound<'py, PyAny>;
    #[inline(always)]
    fn clone_ref(&self, _: Python<'_>) -> Self {}
    #[inline(always)]
    fn val_to_item(&self, value: Bound<'_, PyAny>) -> PyResult<Self::Item> {
        Ok(value.unbind())
    }
    #[inline(always)]
    fn call_on<'a, 'py>(&self, value: &'a Bound<'py, PyAny>) -> PyResult<Self::Key<'a, 'py>> {
        Ok(value)
    }
    fn to_items(&self, _py: Python<'_>, values: VecPy) -> impl IntoSorted<Self::Item> {
        Unsorted(values)
    }
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>> {
        specs.conv::<IrangeBounds>().pipe(Ok)
    }
    fn key_repr<'py>(&self, _py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>> {
        Ok(None)
    }
    fn init_args<'py>(&self, items: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let py = items.py();
        (items,).into_pyobject(py)
    }
}
impl KeyFunc for Py<PyAny> {
    type Item = Pair<Py<PyAny>>;
    type Key<'a, 'py: 'a> = Bound<'py, PyAny>;
    #[inline(always)]
    fn clone_ref(&self, py: Python<'_>) -> Self {
        self.clone_ref(py)
    }
    #[inline(always)]
    fn val_to_item(&self, value: Bound<'_, PyAny>) -> PyResult<Self::Item> {
        Ok((self.call_on(&value)?.unbind(), value.unbind()))
    }
    #[inline(always)]
    fn call_on<'a, 'py>(&self, value: &'a Bound<'py, PyAny>) -> PyResult<Self::Key<'a, 'py>> {
        self.bind(value.py()).call1((value,))
    }
    fn to_items(&self, py: Python<'_>, values: VecPy) -> impl IntoSorted<Self::Item> {
        values
            .into_iter()
            .map(move |value| self.val_to_item(value.into_bound(py)))
    }
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>> {
        let py = specs.0.py();
        IrangeBounds::with_keys(specs, self.bind(py))
    }
    fn key_repr<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>> {
        self.bind(py).repr().map(Some)
    }
    fn init_args<'py>(&self, items: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let py = items.py();
        (self, items).into_pyobject(py)
    }
}
