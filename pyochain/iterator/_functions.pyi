from collections.abc import Callable, Iterable
from typing import overload

from pyochain.abc import PyoIterator
from pyochain.iterator import Iter
from pyochain.option import Option

@overload
def new[T](data: Iterable[T], /, *more: T) -> Iter[T]: ...
@overload
def new[T](data: T, /, *more: T) -> Iter[T]: ...
def new[T](data: Iterable[T] | T = (), /, *more: T) -> Iter[T]:
    """Create a new `Iter` instance.

    If no arguments are provided, an empty `Iterator` is created.

    Args:
        data (Iterable[T] | T): Input data to create the `Iter` instance from.
        *more (T): Additional elements to yield from the iterator.

    Returns:
        Iter[T]: A new `Iter` instance.

    Example:
        ```python
        from pyochain.builtins import Range
        from pyochain import iterator

        data = (0, 1, 2, 3)

        # Create an `Iter` from an iterable
        assert (
            iterator.new(data).collect(tuple)
            == iterator.new(Range(0, 4)).collect(tuple)
            == data
        )

        # Create an `Iter` from individual elements
        assert (
            iterator.new(0, 1, 2, 3).collect(tuple)
            == iterator.new(*data).collect(tuple)
            == data
        )

        # Create an empty `Iter`
        assert (
            0
            == iterator.new().count()
            == iterator.from_iter(()).count()
            == iterator.empty().count()
        )
        ```
        You can also easily create an `Iter` from a generator expression:
        ```python
        from pyochain.builtins import Seq

        gen_expr = (x * x for x in range(5))
        assert iterator.new(gen_expr).collect(Seq) == Seq(0, 1, 4, 9, 16)
        ```
        Or from a generator function:
        ```python
        def gen_func():
            for x in range(5):
                yield x * x

        assert iterator.new(gen_func()).collect(Seq) == Seq(0, 1, 4, 9, 16)
        ```
    """

def empty[T]() -> Iter[T]:
    """Create an empty `Iter` instance.

    Returns:
        Iter[T]: An empty `Iter` instance.

    Example:
        ```python
        from pyochain import iterator

        assert iterator.empty().count() == 0
        assert iterator.empty().collect(tuple) == ()
        ```
    """

def from_iter[T](iterable: Iterable[T], /) -> Iter[T]:
    """Create an `Iter` instance from an existing `Iterable`.

    Can be instantiated from any `Iterable` (like lists, sets, generators, etc.) efficiently (it only calls the builtin `iter()` on the input).

    As such, creating an `Iter` from an `Iterator` is virtually free.

    Tip:
        `Iter::__iter__()` returns the underlying wrapped `Iterator`, hence native speed is kept.

        i.e `iterator.from_iter([...]).map(f).collect(list)` is as fast as `[f(x) for x in [...]]`.

    See Also:
        [`abc::PyoIterator`][PyoIterator]: The abstract base class that `Iter` implements.

    Example:
        ```python
        from pyochain.builtins import Seq
        from pyochain import iterator

        data = range(4)
        it = iterator.from_iter(data)

        # First we have a tuple iterator
        assert it.__iter__().__class__.__name__ == "range_iterator"
        assert isinstance(it.iter(), iterator.Iter)

        # Now we have a map object
        mapped = it.map(lambda x: x * 2)
        assert isinstance(mapped.iter(), iterator.Iter)
        assert mapped.__iter__().__class__.__name__ == "map"

        # We collect it
        assert mapped.collect(Seq) == (0, 2, 4, 6)

        # iterator is now exhausted
        assert it.collect(Seq).is_empty()
        ```
    """

def of[I](*elements: I) -> PyoIterator[I]: ...
def from_count(start: int = 0, step: int = 1) -> PyoIterator[int]:
    """Create an `Iterator` of evenly spaced values, beginning with *start*.

    Can be used with [`map()`][map] to generate consecutive data points or with [`zip()`][zip] to add sequence numbers.

    Warning:
        The `Iterator` returned is **infinite**, meaning it will never stop yielding elements.

        Be sure to use [`take`][] or [`slice`][] to limit the number of items taken.

        Otherwise you could quickly run out of memory, if you try to collect it into a collection.

    Args:
        start (int): Starting value of the `Iterator`.
        step (int): Difference between consecutive values.

    Returns:
        PyoIterator[int]: An `Iterator` of integers starting from **start** and increasing by **step**.

    Example:
        ```python
        from pyochain.builtins import Seq
        from pyochain import iterator

        assert iterator.from_count(10, 2).take(3).collect(Seq) == Seq(10, 12, 14)
        assert iterator.from_count(-5, 5).take(4).collect(Seq) == Seq(-5, 0, 5, 10)
        assert iterator.from_count(0, -1).take(5).collect(Seq) == (0, -1, -2, -3, -4)
        x = iterator.from_count(0, 5).map(lambda x: x**2).take(4).collect(tuple)
        assert x == (0, 25, 100, 225)
        y = iterator.from_count(0, 5).zip([1, 2, 3]).collect(tuple)
        assert y == ((0, 1), (5, 2), (10, 3))
        ```
    """

def from_fn[**P, R](
    f: Callable[P, Option[R]], *args: P.args, **kwargs: P.kwargs
) -> PyoIterator[R]:
    r"""Create an `Iterator` from a generator function.

    The `Callable` must return:

    - `Some(value)` to yield a value
    - [`NONE`][] to stop the iteration

    You could consider this as a way to create an `Iterator` where the `__next__()` is the `__call__()` method.

    As such, you can either provide lambdas, partials, closures, or pre-existing classes where `__call__()` is implemented, but a `__next__()` is not desired.

    If you do have an `Iterator` class, simply pass it to the regular constructor, as this will be more efficient, ergonomic and idiomatic.

    Args:
        f (Callable[P, Option[R]]): `Callable` that returns the next item wrapped in [`Option`][].
        *args (P.args): Positional arguments to pass to **f**.
        **kwargs (P.kwargs): Keyword arguments to pass to **f**.

    Returns:
        PyoIterator[R]: An `Iterator` yielding values produced by **f**.

    Note:
        In Rust, this avoids defining a full struct and implementing `Iterator` for it when you have simple logic to generate values.

        This is implemented for "Rust API compliance", but in Python, generators comprehensions/functions with `yield` statements are the ergonomic equivalent.

    Example:
        Closure with captured local variable:
        ```python
        from pyochain import iterator
        from pyochain.option import Some, NONE, Option

        def make_counter(max_val: int):
            counter = 0

            def gen() -> Option[int]:
                nonlocal counter
                counter += 1
                return Some(counter) if counter <= max_val else NONE

            return gen

        x = iterator.from_fn(make_counter(5)).collect(tuple)
        assert x == (1, 2, 3, 4, 5)
        ```
        Reading records from a text stream:
        ```python
        from io import StringIO

        stream = StringIO("Alice\nBob\nCharlie\n")

        def read_name() -> Option[str]:
            line = stream.readline()
            return Some(line.rstrip("\n")) if line else NONE

        iterator = iterator.from_fn(read_name)
        assert iterator.next() == Some("Alice")
        assert iterator.next() == Some("Bob")
        assert iterator.next() == Some("Charlie")
        assert iterator.next().is_none()
        ```
    """

def once[V](value: V) -> PyoIterator[V]:
    """Create an `Iterator` that yields a single value.

    It's a bit more performant compared to `Iter(value)`, since this bypass the runtime checks in its constructor.

    Useful if you want to create an `Iterator` of `Iterable`s.

    For example, from a `str` or `bytes` object, where you want to yield the entire object as a single element, rather than its individual characters.

    Args:
        value (V): The single value to yield.

    Returns:
        PyoIterator[V]: An `Iterator` yielding the specified value.

    Example:
        ```python
        from pyochain import iterator

        assert iterator.once(42).collect(list) == [42]
        assert iterator.once("Hello, World!").collect(list) == ["Hello, World!"]
        ```
    """

def once_with[**P, R](
    func: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> PyoIterator[R]:
    """Create an `Iterator`  that lazily generates a value exactly once by invoking the provided closure.

    This is the lazy equivalent of [`once`][], and can be useful if the value is expensive to compute and you want to defer its computation until the `Iterator` is consumed.

    Args:
        func (Callable[P, R]): The single value to yield.
        *args (P.args): Positional arguments to pass to **func**.
        **kwargs (P.kwargs): Keyword arguments to pass to **func**.

    Returns:
        PyoIterator[R]: An `Iterator` yielding the specified value.

    Example:
        ```python
        from pyochain.builtins import Seq
        from pyochain import iterator

        assert iterator.once_with(lambda: 42).collect(Seq) == Seq(42)
        ```
    """

def repeat[O](obj: O, n: int | None = None) -> PyoIterator[O]:
    """Repeat the provided object **n** times as elements of an `Iterator`.

    If **n** is `None`, this will create an infinite `Iterator`.

    Be sure to use [`take`][] or [`slice`][] to limit the number of items taken.

    Warning:
        Each repetition is a reference to the same object, not a copy.

        This means that if the object is mutable and you modify one of the repetitions, all next repetitions will reflect that change.

    Args:
        obj (O): The object to repeat.
        n (int | None): Optional number of repetitions.

    Returns:
        PyoIterator[O]: An `Iterator` of repeated **obj**.

    See Also:
        [`cycle`][] to repeat the **elements** of the `Iterator`.

    Example:
        ```python
        from pyochain.builtins import Seq
        from pyochain import iterator

        assert iterator.repeat(1, 3).collect(Seq) == (1, 1, 1)
        assert iterator.repeat(("a", "b"), 2).collect(Seq) == (("a", "b"), ("a", "b"))
        ```
        A common use for repeat is to supply a stream of constant values to map or zip:
        ```python
        from pyochain.builtins import Range

        out = Range(10).iter().map_with(pow, iterator.repeat(2)).collect(Seq)
        assert out == (0, 1, 4, 9, 16, 25, 36, 49, 64, 81)
        ```

        Shared reference behavior:
        ```python
        from pyochain.builtins import Vec

        base = ["Alice", "Bob", "Charlie"]

        first, second = iterator.repeat(base).take(2).collect(tuple)
        first.append("Joe")

        assert first == ["Alice", "Bob", "Charlie", "Joe"]
        assert base == ["Alice", "Bob", "Charlie", "Joe"]
        assert second == ["Alice", "Bob", "Charlie", "Joe"]
        assert first is second and first is base and second is base
        ```
    """

def successors[U](first: Option[U], succ: Callable[[U], Option[U]]) -> PyoIterator[U]:
    """Create an iterator of successive values computed from the previous one.

    The iterator yields `first` (if it is [`Some`][]), then repeatedly applies **succ** to the
    previous yielded value until it returns [`NONE`][].

    Args:
        first (Option[U]): Initial item.
        succ (Callable[[U], Option[U]]): Successor function.

    Returns:
        PyoIterator[U]: `Iterator` yielding `first` and its successors.

    Example:
        ```python
        from pyochain.builtins import Seq
        from pyochain import iterator
        from pyochain.option import Some, NONE, Option

        def next_pow10(x: int) -> Option[int]:
            return Some(x * 10) if x < 10_000 else NONE

        a = iterator.successors(Some(1), next_pow10).collect(Seq)
        assert a == (1, 10, 100, 1000, 10000)
        b = iterator.successors(NONE, next_pow10).collect(Seq)
        assert b == ()
        ```
    """
