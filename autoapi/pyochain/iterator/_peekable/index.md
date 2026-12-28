# `pyochain.iterator._peekable`

Classes:

| Name | Description |
| --- | --- |
| `Peekable` | An `Iterator` whose next value can be read without consuming it, returned by `PyoIterator::peekable`. |

## `Peekable[T]`

Bases: `PyoIterator[T]`

```

              flowchart TD
              pyochain.iterator._peekable.Peekable[Peekable]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.iterator._peekable.Peekable
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.iterator._peekable.Peekable href "" "pyochain.iterator._peekable.Peekable"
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
