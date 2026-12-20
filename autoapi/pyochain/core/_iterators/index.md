# `pyochain.core._iterators`

Classes:

| Name | Description |
| --- | --- |
| `Iter` | Concrete implementation for `abc::PyoIterator`. |
| `Peekable` | An `Iterator` whose next value can be read without consuming it, returned by `PyoIterator::peekable`. |

## `Iter`

Bases: `PyoIterator[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core._iterators.Iter[Iter]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._iterator.PyoIterator --> pyochain.core._iterators.Iter
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.constructors.ArgsWrapper --> pyochain.core._iterators.Iter
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core._iterators.Iter href "" "pyochain.core._iterators.Iter"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

Concrete implementation for `abc::PyoIterator`.

Can be instantiated from any `Iterable` (like lists, sets, generators, etc.) efficiently (it only calls the builtin `iter()` on the input).

As such, creating an `Iter` from an `Iterator` is virtually free.

> [!TIP]
>
> `Iter::__iter__()` returns the underlying wrapped `Iterator`, hence native speed is kept.
>
> i.e `Vec(...).iter().map(f).collect(list)` is as fast as `list(map(f, [...]))`.

**See Also**

[`abc::PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator"): The abstract base class that `Iter` implements.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> data = (0, 1, 2, 3, 4)
>
> assert Iter(data).collect(Seq) == Seq(data)
> iterator = Iter(data)
>
> # First we have a tuple iterator
> assert iterator.__iter__().__class__.__name__ == "tuple_iterator"
>
> # Now we have a map object
> mapped = iterator.map(lambda x: x * 2)
> assert mapped.__iter__().__class__.__name__ == "map"
>
> # We collect it, by default into a Seq
> assert mapped.collect(Seq) == Seq(0, 2, 4, 6, 8)
>
> # iterator is now exhausted
> assert iterator.collect(Seq) == Seq()
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Iter` instance. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__(data: Iterable[T], /, *more: T) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

```
__new__() -> Self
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
| `Self` | A new `Iter` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Range
>
> data = (0, 1, 2, 3)
>
> # Create an `Iter` from an iterable
> assert Iter(data).collect(tuple) == Iter(Range(0, 4)).collect(tuple) == data
>
> # Create an `Iter` from individual elements
> assert Iter(0, 1, 2, 3).collect(tuple) == Iter(*data).collect(tuple) == data
>
> # Create an empty `Iter`
> assert 0 == Iter().count() == Iter(()).count() == Iter([]).count()
> ```
>
> You can also easily create an `Iter` from a generator expression:
>
> ```
> from pyochain import Iter, Seq
>
> gen_expr = (x * x for x in range(5))
> assert Iter(gen_expr).collect(Seq) == Seq(0, 1, 4, 9, 16)
> ```
>
> Or from a generator function:
>
> ```
> from pyochain import Iter
>
> def gen_func():
>     for x in range(5):
>         yield x * x
>
> assert Iter(gen_func()).collect(Seq) == Seq(0, 1, 4, 9, 16)
> ```

## `Peekable`

Bases: `PyoIterator[T]`

```

              flowchart TD
              pyochain.core._iterators.Peekable[Peekable]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.core._iterators.Peekable
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.core._iterators.Peekable href "" "pyochain.core._iterators.Peekable"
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
| `next_if_map` | Consumes the next value of this `Iterator` and applies a function *f* on it, returning the result if the closure returns [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |

### `peek() -> Option[T]`

Returns the [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") value without advancing the `Iterator`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if available, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the iteration is over. |

Examples:

Peek at the next value of an iterator without consuming it.

```
from pyochain import Range, Some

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
| `Option[T]` | The next value wrapped in `Some(T)` if the condition is true, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the condition is false or the iteration is over. |

Examples:

Consume a number if it's equal to 0.

```
from pyochain import Range, Some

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
| `Option[T]` | The next value wrapped in `Some(T)` if it is equal to expected, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if it is not equal or the iteration is over. |

> [!NOTE]
>
> **Example**
>
> Consume a number if it's equal to 0.
>
> ```
> from pyochain import Range, Some
>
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

Consumes the next value of this `Iterator` and applies a function *f* on it, returning the result if the closure returns [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Otherwise if the closure returns [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") the value is put back for the next iteration.

The content of the `Err` variant is typically the original value of the closure, but this is not required.

If a different value is returned, the next [`peek()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_iterators/index.md#pyochain.core._iterators.Peekable.peek> "            peek() -> Option[T]") or [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") call will result in this new value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[S], Result[R, S]]` | A function that takes the next value and returns a Result. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function wrapped in `Some(R)` if the function returns `Ok(R)`, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the function returns `Err(S)` or the iteration is over. |

Examples:

Parse the leading decimal number from an iterator of characters.

```
from pyochain import Iter, Option, Some, NONE, Result
import unicodedata

iterator = Iter("125 GOTO 10").peekable()
line_num = 0

def try_parse_digit(c: str) -> Result[int, str]:
    try:
        res = Some(unicodedata.digit(c))
    except ValueError as e:
        res = NONE
    return res.ok_or(c)

digit = iterator.next_if_map(try_parse_digit)
while digit.is_some():
    line_num = line_num * 10 + digit.unwrap()
    digit = iterator.next_if_map(try_parse_digit)

assert line_num == 125
assert iterator.join("") == " GOTO 10"
```
