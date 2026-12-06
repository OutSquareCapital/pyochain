use pyo3::{
    IntoPyObjectExt, ffi,
    prelude::*,
    types::{PyDict, PyFrozenSet, PyList, PySet, PyTuple, frozenset::PyFrozenSetBuilder},
};

/// Trait for Python collection types that can be created from an iterator of `Bound<'_, PYAny>`.
/// Much more flexible than Pyo3 provided creations, who often require `ExactSizedIterator`, which is quickly limiting.
pub trait TryFromBoundIterator<'py, I>: Sized
where
    I: IntoIterator<Item = PyResult<Self::Item>>,
{
    type Item: IntoPyObject<'py>;

    fn try_from_iter_bound(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>>;
}
pub trait FromBoundIterator<'py, T: IntoPyObject<'py>>: Sized {
    fn from_iter_bound<I: IntoIterator<Item = T>>(
        iter: I,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, Self>>;
}
/// Mirror of std `Iterator::collect`, but for `PyO3` Python collection types.
pub trait CollectBoundIterator<'py>: Iterator + Sized {
    #[inline(always)]
    fn collect_bound<B>(self, py: Python<'py>) -> PyResult<Bound<'py, B>>
    where
        Self::Item: IntoPyObject<'py>,
        B: FromBoundIterator<'py, Self::Item>,
    {
        B::from_iter_bound(self, py)
    }

    #[inline(always)]
    fn try_collect_bound<B>(self, py: Python<'py>) -> PyResult<Bound<'py, B>>
    where
        B: TryFromBoundIterator<'py, Self>,
        Self: Iterator<Item = PyResult<B::Item>>,
    {
        B::try_from_iter_bound(self, py)
    }
}
impl<I> CollectBoundIterator<'_> for I where I: Iterator {}
macro_rules! impl_from_bound_iterator {
    ($target:ty) => {
        impl<'py, T: IntoPyObject<'py>> FromBoundIterator<'py, T> for $target {
            #[inline(always)]
            fn from_iter_bound<I>(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>>
            where
                I: IntoIterator<Item = T>,
            {
                Self::new(py, iter)
            }
        }
    };
}

impl_from_bound_iterator!(PyList);
impl_from_bound_iterator!(PySet);
impl<'py, T: IntoPyObject<'py>> FromBoundIterator<'py, T> for PyFrozenSet {
    #[inline(always)]
    fn from_iter_bound<I>(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>>
    where
        I: IntoIterator<Item = T>,
    {
        let mut builder = PyFrozenSetBuilder::new(py)?;
        iter.into_iter()
            .try_for_each(|item| builder.add(item))
            .map(|()| builder.finalize())
    }
}
/// Collects `(key, value)` pairs, where both can be anything convertible with `IntoPyObject`.\
/// Duplicate keys keep their first position and the last value, like `dict(pairs)` in Python.
///
/// Items are inserted one by one with `PyDict_SetItem`.
impl<'py, K, V> FromBoundIterator<'py, (K, V)> for PyDict
where
    K: IntoPyObject<'py>,
    V: IntoPyObject<'py>,
{
    #[inline(always)]
    fn from_iter_bound<I>(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>>
    where
        I: IntoIterator<Item = (K, V)>,
    {
        let dict = PyDict::new(py);
        iter.into_iter()
            .try_for_each(|(key, value)| dict.set_item(key, value))
            .map(|()| dict)
    }
}
impl<'py, K, V, I> TryFromBoundIterator<'py, I> for PyDict
where
    K: IntoPyObject<'py>,
    V: IntoPyObject<'py>,
    I: IntoIterator<Item = PyResult<(K, V)>>,
{
    type Item = (K, V);

    #[inline(always)]
    fn try_from_iter_bound(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let dict = PyDict::new(py);
        iter.into_iter()
            .try_for_each(|item| {
                let (key, value) = item?;
                dict.set_item(key, value)
            })
            .map(|()| dict)
    }
}
impl<'py, T, I> TryFromBoundIterator<'py, I> for PyFrozenSet
where
    T: IntoPyObject<'py>,
    I: IntoIterator<Item = PyResult<T>>,
{
    type Item = T;

    #[inline(always)]
    fn try_from_iter_bound(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let mut builder = PyFrozenSetBuilder::new(py)?;
        iter.into_iter()
            .try_for_each(|item| builder.add(item?))
            .map(|()| builder.finalize())
    }
}
impl<'py, T, I> TryFromBoundIterator<'py, I> for PySet
where
    T: IntoPyObject<'py>,
    I: IntoIterator<Item = PyResult<T>>,
{
    type Item = T;

    #[inline(always)]
    fn try_from_iter_bound(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let pyset = PySet::empty(py)?;
        iter.into_iter()
            .try_for_each(|item| pyset.add(item?))
            .map(|()| pyset)
    }
}

impl<'py, T, I> TryFromBoundIterator<'py, I> for PyList
where
    T: IntoPyObject<'py>,
    I: IntoIterator<Item = PyResult<T>>,
{
    type Item = T;
    #[allow(clippy::cast_possible_wrap)]
    #[inline(always)]
    fn try_from_iter_bound(iter: I, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let mut elements = iter.into_iter();
        let (min_len, _) = elements.size_hint();
        // PyList_New checks for overflow but has a bad error message, so we check ourselves
        let len: ffi::Py_ssize_t = min_len
            .try_into()
            .expect("out of range integral type conversion attempted on `elements.len()`");

        let list = unsafe {
            Bound::from_owned_ptr(py, ffi::PyList_New(len)).cast_into_unchecked::<PyList>()
        };

        (&mut elements)
            .take(min_len)
            .enumerate()
            .try_for_each(|(count, item)| unsafe {
                ffi::PyList_SET_ITEM(
                    list.as_ptr(),
                    count as ffi::Py_ssize_t,
                    item?.into_bound_py_any(py)?.into_ptr(),
                );
                Ok::<(), PyErr>(())
            })?;

        elements.try_for_each(|item| list.append(item?))?;

        Ok(list)
    }
}
impl<'py, I> TryFromBoundIterator<'py, I> for PyTuple
where
    I: ExactSizeIterator<Item = PyResult<Bound<'py, PyAny>>>,
{
    type Item = Bound<'py, PyAny>;
    #[inline]
    fn try_from_iter_bound(iter: I, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        // PyTuple_New checks for overflow but has a bad error message, so we check ourselves
        let len: ffi::Py_ssize_t = iter
            .len()
            .try_into()
            .expect("out of range integral type conversion attempted on `elements.len()`");

        let (tup, counter) = unsafe {
            let ptr = ffi::PyTuple_New(len);
            let tup = Bound::from_owned_ptr(py, ptr).cast_into_unchecked::<PyTuple>();

            let mut counter: ffi::Py_ssize_t = 0;

            for obj in iter {
                ffi::PyTuple_SET_ITEM(ptr, counter, obj?.into_ptr());
                counter += 1;
            }

            (tup, counter)
        };
        assert_eq!(
            len, counter,
            "Attempted to create PyTuple but `elements` was not the same length as reported by its `ExactSizeIterator` implementation."
        );

        Ok(tup)
    }
}
/// Mirror of `collect` for `PyTuple`, which needs the exact length up front.
pub trait CollectPyTuple<'py>: ExactSizeIterator + Sized {
    fn collect_pytuple(self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>>
    where
        Self::Item: IntoPyObject<'py>,
    {
        PyTuple::new(py, self)
    }
}
impl<I: ExactSizeIterator> CollectPyTuple<'_> for I {}
