use std::ops::ControlFlow;

use tap::Pipe;

use crate::collections::WithCapacity;

pub trait TryIterator: Iterator {
    /// Returns the first non-`None` value produced by `f`, or `None` if `f` returns `None` for every item.
    ///
    /// Iteration stops when `f` returns `Some` or an error.
    ///
    /// # Errors
    ///
    /// Returns the first error produced by `f`.
    #[inline]
    fn try_find_map<B, E, F>(&mut self, mut f: F) -> Result<Option<B>, E>
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Result<Option<B>, E>,
    {
        self.try_fold((), |(), item| match f(item) {
            Ok(Some(value)) => ControlFlow::Break(Ok(value)),
            Ok(None) => ControlFlow::Continue(()),
            Err(error) => ControlFlow::Break(Err(error)),
        })
        .break_value()
        .transpose()
    }
    /// Faillible version of `Iterator::all`.
    /// # Errors
    ///
    /// Returns the first error produced by the closure.
    #[inline]
    fn try_all<E, F>(&mut self, f: F) -> Result<bool, E>
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Result<bool, E>,
    {
        self.map(f)
            .find_map(|x| match x {
                Ok(true) => None,
                Ok(false) => Some(Ok(false)),
                Err(e) => Some(Err(e)),
            })
            .unwrap_or(Ok(true))
    }
    /// Faillible version of `Iterator::any`.
    /// # Errors
    ///
    /// Returns the first error produced by the closure.
    #[inline]
    fn try_any<E, F>(&mut self, f: F) -> Result<bool, E>
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Result<bool, E>,
    {
        self.map(f)
            .find_map(|x| match x {
                Ok(true) => Some(Ok(true)),
                Ok(false) => None,
                Err(e) => Some(Err(e)),
            })
            .unwrap_or(Ok(false))
    }
    /// Fallible version of `Iterator::filter`.
    ///
    /// Yields `Ok(item)` for each item the predicate accepts, and `Err` for each error it returns.\
    /// Iteration doesn't stop at an error: the caller decides, e.g. by collecting into a `Result`.
    ///
    /// # Example
    ///
    /// ```
    /// use std_tools::prelude::TryIterator;
    ///
    /// let even = |x: &i32| if *x < 0 { Err("negative") } else { Ok(x % 2 == 0) };
    ///
    /// let ok: Result<Vec<_>, _> = [1, 2, 3, 4].into_iter().try_filter(even).collect();
    /// assert_eq!(ok, Ok(vec![2, 4]));
    ///
    /// let err: Result<Vec<_>, _> = [2, -1, 4].into_iter().try_filter(even).collect();
    /// assert_eq!(err, Err("negative"));
    /// ```
    #[inline]
    fn try_filter<E, F>(self, mut predicate: F) -> impl Iterator<Item = Result<Self::Item, E>>
    where
        Self: Sized,
        F: FnMut(&Self::Item) -> Result<bool, E>,
    {
        self.filter_map(move |item| match predicate(&item) {
            Ok(true) => Some(Ok(item)),
            Ok(false) => None,
            Err(e) => Some(Err(e)),
        })
    }
    /// Fallible version of `Itertools::filter_ok`.
    ///
    /// Applies the predicate to the `Ok` values only: errors from the source are yielded unchanged,
    /// accepted values as `Ok`, and the predicate's errors as `Err`.
    ///
    /// # Example
    ///
    /// ```
    /// use std_tools::prelude::TryIterator;
    ///
    /// let even = |x: &i32| if *x < 0 { Err("negative") } else { Ok(x % 2 == 0) };
    ///
    /// let ok: Result<Vec<_>, _> = [Ok(1), Ok(2), Ok(4)].into_iter().try_filter_ok(even).collect();
    /// assert_eq!(ok, Ok(vec![2, 4]));
    ///
    /// let source: Result<Vec<_>, _> = [Ok(2), Err("source"), Ok(4)].into_iter().try_filter_ok(even).collect();
    /// assert_eq!(source, Err("source"));
    ///
    /// let predicate: Result<Vec<_>, _> = [Ok(2), Ok(-1)].into_iter().try_filter_ok(even).collect();
    /// assert_eq!(predicate, Err("negative"));
    /// ```
    #[inline]
    fn try_filter_ok<T, E, F>(self, mut predicate: F) -> impl Iterator<Item = Result<T, E>>
    where
        Self: Sized + Iterator<Item = Result<T, E>>,
        F: FnMut(&T) -> Result<bool, E>,
    {
        self.filter_map(move |item| match item {
            Ok(value) => match predicate(&value) {
                Ok(true) => Some(Ok(value)),
                Ok(false) => None,
                Err(e) => Some(Err(e)),
            },
            Err(e) => Some(Err(e)),
        })
    }
    /// Equivalent of `collect::<C>()`, preallocated with `capacity`.
    ///
    /// Useful when the exact length is known but not exposed by `size_hint`, e.g. after a `flat_map`.\
    /// The target collection must implement [`WithCapacity`], which is stricter than `FromIterator`.
    #[inline]
    fn collect_with_capacity<C: WithCapacity<Self::Item>>(self, capacity: usize) -> C
    where
        Self: Sized,
    {
        let mut out = C::with_capacity(capacity);
        self.for_each(|item| out.push(item));
        out
    }
    /// Fallible version of [`TryIterator::collect_with_capacity`].
    ///
    /// `R` is the full output type, as for `collect`, e.g. `PyResult<Vec<T>>`.
    #[inline]
    fn try_collect_with_capacity<R: FromIterWithCapacity<Self>>(self, capacity: usize) -> R
    where
        Self: Sized,
    {
        R::from_iter_with_capacity(self, capacity)
    }
    /// Equivalent of `collect::<R>()`, preallocated from the lower bound of `size_hint`.
    ///
    /// `R` is the full output type, as for `collect`, e.g. `PyResult<Vec<T>>`.
    ///
    /// `std` collects a `Result` through an adapter whose lower bound is always 0, since it can stop at the first error.\
    /// The collection then starts at a tiny capacity and grows by doubling, asking `size_hint` again on every growth.\
    /// This asks it once, which matters when it's costly to compute, e.g. `__length_hint__` on a Python iterator.
    #[inline]
    fn try_collect_with_size_hint_capacity<R: FromIterWithCapacity<Self>>(self) -> R
    where
        Self: Sized,
    {
        self.size_hint()
            .0
            .pipe(|capacity| R::from_iter_with_capacity(self, capacity))
    }
}

impl<I: Iterator> TryIterator for I {}

/// Counterpart of `FromIterator` for [`TryIterator::try_collect_with_capacity`].
pub trait FromIterWithCapacity<I> {
    fn from_iter_with_capacity(iter: I, capacity: usize) -> Self;
}

impl<I, C, T, E> FromIterWithCapacity<I> for Result<C, E>
where
    I: Iterator<Item = Result<T, E>>,
    C: WithCapacity<T>,
{
    #[inline(always)]
    fn from_iter_with_capacity(mut iter: I, capacity: usize) -> Self {
        let mut vec = C::with_capacity(capacity);
        iter.try_for_each(|item| item.map(|value| vec.push(value)))
            .map(|()| vec)
    }
}
