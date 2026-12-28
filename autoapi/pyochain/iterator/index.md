# `pyochain.iterator`

Classes:

| Name | Description |
| --- | --- |
| `Iter` | Concrete implementation for `abc::PyoIterator`. |
| `Peekable` | An `Iterator` whose next value can be read without consuming it, returned by `PyoIterator::peekable`. |

Functions:

| Name | Description |
| --- | --- |
| `empty` | Create an empty `Iter` instance. |
| `from_count` | Create an `Iterator` of evenly spaced values, beginning with *start*. |
| `from_fn` | Create an `Iterator` from a generator function. |
| `from_iter` | Create an `Iter` instance from an existing `Iterable`. |
| `new` | Create a new `Iter` instance. |
| `of` | Create an `Iterator` from the provided elements. |
| `once` | Create an `Iterator` that yields a single value. |
| `once_with` | Create an `Iterator` that lazily generates a value exactly once by invoking the provided closure. |
| `repeat` | Repeat the provided object **n** times as elements of an `Iterator`. |
| `successors` | Create an iterator of successive values computed from the previous one. |

## `Iter[T]`

Bases: `PyoIterator[T]`

```

              flowchart TD
              pyochain.iterator.Iter[Iter]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.iterator.Iter
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.iterator.Iter href "" "pyochain.iterator.Iter"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Concrete implementation for `abc::PyoIterator`.

## `Peekable[T]`

Bases: `PyoIterator[T]`

```

              flowchart TD
              pyochain.iterator.Peekable[Peekable]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.iterator.Peekable
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.iterator.Peekable href "" "pyochain.iterator.Peekable"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

An `Iterator` whose next value can be read without consuming it, returned by `PyoIterator::peekable`.

Methods:

| Name | Description |
| --- | --- |
| `peek` | Returns the [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") value without advancing the `Iterator`. |
| `next_if` | Consume and return the next value of this iterator if a condition is `True`. |
| `next_if_eq` | Return the next item if it is equal to expected. |
| `next_if_map` | Consumes the next value of this `Iterator` and applies a function *f* on it, returning the result if the closure returns [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Ok> "            Ok[T=Any, E=Any]"). |

### `peek() -> Option[T]`

Returns the [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") value without advancing the `Iterator`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if available, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the iteration is over. |

Examples:

Peek at the next value of an iterator without consuming it.

```
iterator = Range(5).iter().peekable()

# Peek at the first item of the iterator without consuming it.
assert iterator.peek() == Some(0)

# The next item returned is still 0, as we haven't consumed it yet.
assert iterator.next() == Some(0)

# Now the next item returned is 1, as we have consumed the first item.
assert iterator.next() == Some(1)
```

### `next_if(func: Callable[[T], bool]) -> Option[T]`

Consume and return the next value of this iterator if a condition is `True`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], bool]` | A function that takes the next value and returns a boolean. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if the condition is true, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the condition is false or the iteration is over. |

Examples:

Consume a number if it's equal to 0.

```
iterator = Range(5).iter().peekable()

# The first item of the iterator is 0; consume it.
assert iterator.next_if(lambda x: x == 0) == Some(0)

# The next item returned is now 1, so `next_if` will return `None`.
assert iterator.next_if(lambda x: x == 0).is_none()

# `next_if` retains the next item if the predicate evaluates to `false` for it.
assert iterator.next() == Some(1)
```

Consume any number less than 10.

```
iterator = Range(1, 20).iter().peekable()

# Consume all numbers less than 10
while iterator.next_if(lambda x: x < 10).is_some():
    pass

# The next value returned will be 10
assert iterator.next() == Some(10)
```

### `next_if_eq(expected: object) -> Option[T]`

Return the next item if it is equal to expected.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `expected` | `object` | The value to compare the next item against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if it is equal to expected, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if it is not equal or the iteration is over. |

> [!NOTE]
>
> **Example**
>
> Consume a number if it's equal to 0.
>
> ```
> iterator = Range(5).iter().peekable()
>
> # The first item of the iterator is 0; consume it.
> assert iterator.next_if_eq(0) == Some(0)
>
> # The next item returned is now 1, so `next_if_eq` will return `None`.
> assert iterator.next_if_eq(0).is_none()
>
> # `next_if_eq` retains the next item if it was not equal to `expected`.
> assert iterator.next() == Some(1)
> ```

### `next_if_map[S, R](f: Callable[[S], Result[R, S]]) -> Option[R]`

Consumes the next value of this `Iterator` and applies a function *f* on it, returning the result if the closure returns [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Ok> "            Ok[T=Any, E=Any]").

Otherwise if the closure returns [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Err> "            Err[T=Any, E=Any]") the value is put back for the next iteration.

The content of the `Err` variant is typically the original value of the closure, but this is not required.

If a different value is returned, the next [`peek()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/_peekable/index.md#pyochain.iterator._peekable.Peekable.peek> "            peek() -> Option[T]") or [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") call will result in this new value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[S], Result[R, S]]` | A function that takes the next value and returns a Result. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function wrapped in `Some(R)` if the function returns `Ok(R)`, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the function returns `Err(S)` or the iteration is over. |

Examples:

Parse the leading decimal number from an iterator of characters.

```
import unicodedata

it = iterator.from_iter("125 GOTO 10").peekable()
line_num = 0

def try_parse_digit(c: str) -> Result[int, str]:
    try:
        res = Some(unicodedata.digit(c))
    except ValueError as e:
        res = NONE
    return res.ok_or(c)

digit = it.next_if_map(try_parse_digit)
while digit.is_some():
    line_num = line_num * 10 + digit.unwrap()
    digit = it.next_if_map(try_parse_digit)

assert line_num == 125
assert it.join("") == " GOTO 10"
```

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
