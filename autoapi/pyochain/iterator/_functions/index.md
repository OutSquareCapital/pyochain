# `pyochain.iterator._functions`

Functions:

| Name | Description |
| --- | --- |
| `new` | Create a new `Iter` instance. |
| `empty` | Create an empty `Iter` instance. |
| `from_iter` | Create an `Iter` instance from an existing `Iterable`. |
| `of` | Create an `Iterator` from the provided elements. |
| `from_count` | Create an `Iterator` of evenly spaced values, beginning with *start*. |
| `from_fn` | Create an `Iterator` from a generator function. |
| `once` | Create an `Iterator` that yields a single value. |
| `once_with` | Create an `Iterator` that lazily generates a value exactly once by invoking the provided closure. |
| `repeat` | Repeat the provided object **n** times as elements of an `Iterator`. |
| `successors` | Create an iterator of successive values computed from the previous one. |

## `new[T](data: Iterable[T] | T = (), /, *more: T) -> Iter[T]`

```
new[T](data: Iterable[T], /, *more: T) -> Iter[T]
```

```
new[T](data: T, /, *more: T) -> Iter[T]
```

```
new[T]() -> Iter[T]
```

Create a new `Iter` instance.

If no arguments are provided, an empty `Iterator` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Input data to create the `Iter` instance from. | `()` |
| `*more` | `T` | Additional elements to yield from the iterator. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Iter[T]` | A new `Iter` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> data = (0, 1, 2, 3)
>
> # Create an `Iter` from an iterable
> assert (
>     iterator.new(data).collect(tuple)
>     == iterator.new(Range(0, 4)).collect(tuple)
>     == data
> )
> ```
>
> You can also easily create an `Iter` from a generator expression:
>
> ```
> gen_expr = (x * x for x in range(5))
> assert iterator.new(gen_expr).collect(Seq) == Seq(0, 1, 4, 9, 16)
> ```
>
> Or from a generator function:
>
> ```
> def gen_func():
>     for x in range(5):
>         yield x * x
>
> assert iterator.new(gen_func()).collect(Seq) == Seq(0, 1, 4, 9, 16)
> ```

## `empty[T]() -> Iter[T]`

Create an empty `Iter` instance.

Returns:

| Type | Description |
| --- | --- |
| `Iter[T]` | An empty `Iter` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> assert iterator.empty().collect(tuple) == ()
> assert (
>     0
>     == iterator.from_iter(()).count()
>     == iterator.empty().count()
>     == iterator.of().count()
> )
> ```

## `from_iter[T](iterable: Iterable[T]) -> Iter[T]`

Create an `Iter` instance from an existing `Iterable`.

Can be instantiated from any `Iterable` (like lists, sets, generators, etc.) efficiently (it only calls the builtin `iter()` on the input).

As such, creating an `Iter` from an `Iterator` is virtually free.

> [!TIP]
>
> `Iter::__iter__()` returns the underlying wrapped `Iterator`, hence native speed is kept.
>
> i.e `iterator.from_iter([...]).map(f).collect(list)` is as fast as `[f(x) for x in [...]]`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | The input `Iterable` to wrap into an `Iter` instance. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Iter[T]` | A new `Iter` instance wrapping the provided `Iterable`. |

**See Also**

[`abc::PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator[T]"): The abstract base class that `Iter` implements.

> [!NOTE]
>
> **Example**
>
> ```
> data = range(4)
> it = iterator.from_iter(data)
>
> # First we have a range iterator
> assert it.__iter__().__class__.__name__ == "range_iterator"
> assert isinstance(it.iter(), iterator.Iter)
>
> # Now we have a map object
> mapped = it.map(lambda x: x * 2)
> assert isinstance(mapped.iter(), iterator.Iter)
> assert mapped.__iter__().__class__.__name__ == "map"
>
> # We collect it
> assert mapped.collect(Seq) == (0, 2, 4, 6)
>
> # iterator is now exhausted
> assert it.collect(Seq).is_empty()
> ```

## `of[I](*elements: I) -> PyoIterator[I]`

Create an `Iterator` from the provided elements.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*elements` | `I` | Elements to yield from the iterator. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[I]` | An `Iterator` yielding the specified elements. |

> [!NOTE]
>
> **Example**
>
> ```
> data = Range(4)
> assert tuple(data) == iterator.of(*data).collect(tuple)
> ```

## `from_count(start: int = 0, step: int = 1) -> PyoIterator[int]`

Create an `Iterator` of evenly spaced values, beginning with *start*.

Can be used with [`map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]") to generate consecutive data points or with [`zip()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]") to add sequence numbers.

> [!WARNING]
>
> The `Iterator` returned is **infinite**, meaning it will never stop yielding elements.
>
> Be sure to use [`take`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.take> "            take(n: int) -> PyoIterator[T]") or [`slice`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.slice> "            slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]") to limit the number of items taken.
>
> Otherwise you could quickly run out of memory, if you try to collect it into a collection.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int` | Starting value of the `Iterator`. | `0` |
| `step` | `int` | Difference between consecutive values. | `1` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[int]` | An `Iterator` of integers starting from **start** and increasing by **step**. |

> [!NOTE]
>
> **Example**
>
> ```
> assert iterator.from_count(10, 2).take(3).collect(Seq) == Seq(10, 12, 14)
> assert iterator.from_count(-5, 5).take(4).collect(Seq) == Seq(-5, 0, 5, 10)
> assert iterator.from_count(0, -1).take(5).collect(Seq) == (0, -1, -2, -3, -4)
> x = iterator.from_count(0, 5).map(lambda x: x**2).take(4).collect(tuple)
> assert x == (0, 25, 100, 225)
> y = iterator.from_count(0, 5).zip([1, 2, 3]).collect(tuple)
> assert y == ((0, 1), (5, 2), (10, 3))
> ```

## `from_fn[**P, R](f: Callable[P, Option[R]], *args: P.args, **kwargs: P.kwargs) -> PyoIterator[R]`

Create an `Iterator` from a generator function.

The `Callable` must return:

- `Some(value)` to yield a value
- [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") to stop the iteration

You could consider this as a way to create an `Iterator` where the `__next__()` is the `__call__()` method.

As such, you can either provide lambdas, partials, closures, or pre-existing classes where `__call__()` is implemented, but a `__next__()` is not desired.

If you do have an `Iterator` class, simply pass it to [`from_iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/_functions/index.md#pyochain.iterator._functions.from_iter> "            from_iter[T](iterable: Iterable[T]) -> Iter[T]"), as this will be more efficient, ergonomic and idiomatic.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[P, Option[R]]` | `Callable` that returns the next item wrapped in [`Option`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] \| Null[T]"). | *required* |
| `*args` | `P.args` | Positional arguments to pass to **f**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **f**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` yielding values produced by **f**. |

> [!NOTE]
>
> In Rust, this avoids defining a full struct and implementing `Iterator` for it when you have simple logic to generate values.
>
> This is implemented for "Rust API compliance", but in Python, generators comprehensions/functions with `yield` statements are the ergonomic equivalent.

> [!NOTE]
>
> **Example**
>
> Closure with captured local variable:
>
> ```
> def make_counter(max_val: int):
>     counter = 0
>
>     def gen() -> Option[int]:
>         nonlocal counter
>         counter += 1
>         return Some(counter) if counter <= max_val else NONE
>
>     return gen
>
> x = iterator.from_fn(make_counter(5)).collect(tuple)
> assert x == (1, 2, 3, 4, 5)
> ```
>
> Reading records from a text stream:
>
> ```
> from io import StringIO
>
> stream = StringIO("Alice\nBob\nCharlie\n")
>
> def read_name() -> Option[str]:
>     line = stream.readline()
>     return Some(line.rstrip("\n")) if line else NONE
>
> it = iterator.from_fn(read_name)
> assert it.next() == Some("Alice")
> assert it.next() == Some("Bob")
> assert it.next() == Some("Charlie")
> assert it.next().is_none()
> ```

## `once[V](value: V) -> PyoIterator[V]`

Create an `Iterator` that yields a single value.

It's a bit more performant compared to `iterator.new(value)`, since this bypass its runtime checks.

Useful if you want to create an `Iterator` of `Iterable`s.

For example, from a `str` or `bytes` object, where you want to yield the entire object as a single element, rather than its individual characters.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `V` | The single value to yield. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[V]` | An `Iterator` yielding the specified value. |

> [!NOTE]
>
> **Example**
>
> ```
> assert iterator.once(42).collect(list) == [42]
> assert iterator.once("Hello, World!").collect(list) == ["Hello, World!"]
> ```

## `once_with[**P, R](func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> PyoIterator[R]`

Create an `Iterator` that lazily generates a value exactly once by invoking the provided closure.

This is the lazy equivalent of [`once`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/_functions/index.md#pyochain.iterator._functions.once> "            once[V](value: V) -> PyoIterator[V]"), and can be useful if the value is expensive to compute and you want to defer its computation until the `Iterator` is consumed.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[P, R]` | The single value to yield. | *required* |
| `*args` | `P.args` | Positional arguments to pass to **func**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **func**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` yielding the specified value. |

> [!NOTE]
>
> **Example**
>
> ```
> assert iterator.once_with(lambda: 42).collect(Seq) == Seq(42)
> ```

## `repeat[O](obj: O, n: int | None = None) -> PyoIterator[O]`

Repeat the provided object **n** times as elements of an `Iterator`.

If **n** is `None`, this will create an infinite `Iterator`.

Be sure to use [`take`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.take> "            take(n: int) -> PyoIterator[T]") or [`slice`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.slice> "            slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]") to limit the number of items taken.

> [!WARNING]
>
> Each repetition is a reference to the same object, not a copy.
>
> This means that if the object is mutable and you modify one of the repetitions, all next repetitions will reflect that change.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `obj` | `O` | The object to repeat. | *required* |
| `n` | `int \| None` | Optional number of repetitions. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[O]` | An `Iterator` of repeated **obj**. |

**See Also**

[`cycle`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.cycle> "            cycle() -> PyoIterator[T]") to repeat the **elements** of the `Iterator`.

> [!NOTE]
>
> **Example**
>
> ```
> assert iterator.repeat(1, 3).collect(Seq) == (1, 1, 1)
> assert iterator.repeat(("a", "b"), 2).collect(Seq) == (("a", "b"), ("a", "b"))
> ```
>
> A common use for repeat is to supply a stream of constant values to map or zip:
>
> ```
> out = Range(10).iter().map_with(pow, iterator.repeat(2)).collect(Seq)
> assert out == (0, 1, 4, 9, 16, 25, 36, 49, 64, 81)
> ```
>
> Shared reference behavior:
>
> ```
> base = ["Alice", "Bob", "Charlie"]
>
> first, second = iterator.repeat(base).take(2).collect(tuple)
> first.append("Joe")
>
> assert first == ["Alice", "Bob", "Charlie", "Joe"]
> assert base == ["Alice", "Bob", "Charlie", "Joe"]
> assert second == ["Alice", "Bob", "Charlie", "Joe"]
> assert first is second and first is base and second is base
> ```

## `successors[U](first: Option[U], succ: Callable[[U], Option[U]]) -> PyoIterator[U]`

Create an iterator of successive values computed from the previous one.

The iterator yields `first` (if it is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]")), then repeatedly applies **succ** to the previous yielded value until it returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `first` | `Option[U]` | Initial item. | *required* |
| `succ` | `Callable[[U], Option[U]]` | Successor function. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[U]` | `Iterator` yielding `first` and its successors. |

> [!NOTE]
>
> **Example**
>
> ```
> def next_pow10(x: int) -> Option[int]:
>     return Some(x * 10) if x < 10_000 else NONE
>
> a = iterator.successors(Some(1), next_pow10).collect(Seq)
> assert a == (1, 10, 100, 1000, 10000)
> b = iterator.successors(NONE, next_pow10).collect(Seq)
> assert b == ()
> ```
