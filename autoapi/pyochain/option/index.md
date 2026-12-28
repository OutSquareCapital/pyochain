# `pyochain.option`

Type Aliases:

| Name | Description |
| --- | --- |
| `Option` | Type `Option[T]` represents an optional value. |

Classes:

| Name | Description |
| --- | --- |
| `OptionUnwrapError` | Raised when calling `unwrap` or `expect` on a [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Null> "            Null[T=Any]"). |
| `OptionType` | OptionType is the common interface for an optional value. |
| `Some` | Option variant representing the presence of a value. |
| `Null` | Option variant representing the absence of a value. |

Functions:

| Name | Description |
| --- | --- |
| `option` | Creates an [`Option[V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] \| Null[T]") from a value that may be `None`. |
| `then_if_true` | Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] \| Null[T]") based on a **predicate** condition on the provided **value**. |
| `then_if_some` | Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] \| Null[T]") based on the truthiness of a value. |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `NONE` | `Final[Null[Never]]` | Singleton instance representing the absence of a value. |

## `NONE: Final[Null[Never]] = ...`

Singleton instance representing the absence of a value.

This is the only instance of [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Null> "            Null[T=Any]") who exists, and is similar to the logic used by `None` in standard Python.

This allows you to improve performance by avoiding unnecessary calls to `Null::__new__`.

> [!WARNING]
>
> Reassigning this variable is not recommended.

## `Option[T] = Some[T] | Null[T]`

Type `Option[T]` represents an optional value.

See [`OptionType`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.OptionType> "            OptionType[T]") for more details.

## `OptionUnwrapError`

Bases: `RuntimeError`

```

              flowchart TD
              pyochain.option.OptionUnwrapError[OptionUnwrapError]

              

              click pyochain.option.OptionUnwrapError href "" "pyochain.option.OptionUnwrapError"
            
```

Raised when calling `unwrap` or `expect` on a [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Null> "            Null[T=Any]").

## `OptionType[T]`

Bases: `Pipe`, `Protocol`

```

              flowchart TD
              pyochain.option.OptionType[OptionType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.mixins.Pipe --> pyochain.option.OptionType
                


              click pyochain.option.OptionType href "" "pyochain.option.OptionType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

OptionType is the common interface for an optional value.

`Option[T]` is the union of [`Some[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") and [`Null[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Null> "            Null[T=Any]"), and represents a value that can only have two states:

- `Some(value)`
- `Null()`.

This is a common type in Rust, and is used to represent values that may be absent.

In python, this is best tought of a an union type `T | None`, but with additional methods to operate on the contained value in a functional style.

`Option[T]` and/or `T | None` types are very useful, as they have a number of uses:

- Initial values
- Union types
- Return value where None is returned on error
- Optional class fields
- Optional function arguments

The fact that `T | None` is a very common pattern in python, but without a dedicated structure/handling, leads to:

- a lot of boilerplate code
- potential bugs (even with type checkers)
- less readable code (where does the None come from? is it expected?).

`Option[T]` instances are commonly paired with pattern matching. This allow to query the presence of a value and take action, always accounting for the None case.

> [!NOTE]
>
> **Example**
>
> ```
> def divide(a: int, b: int) -> Option[int]:
>     if b == 0:
>         return Null()
>     return Some(a // b)
>
> assert divide(10, 2) == Some(5)
> assert divide(10, 0).is_none()
> ```

Methods:

| Name | Description |
| --- | --- |
| `__bool__` | Prevent implicit `Some\|None` value checking in boolean contexts. |
| `__eq__` | Checks if this `Option` and *other* are equal. |
| `flatten` | Flattens a nested `Option`. |
| `map_star` | Maps an `Option[Iterable]` to `Option[U]` by unpacking the iterable into the function. |
| `and_then_star` | Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), unpacking the iterable into the function. |
| `ne` | Checks if two `Option[T]` instances are not equal. |
| `eq` | Checks if two `Option[T]` instances are equal. |
| `is_some` | Returns `True` if the option is a [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value. |
| `is_some_and` | Returns true if the option is a Some and the value inside of it matches a predicate. |
| `is_none` | Returns `True` if the option is a `None` value. |
| `is_none_or` | Returns true if the option is a None or the value inside of it matches a predicate. |
| `unwrap` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value. |
| `expect` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value. |
| `unwrap_or` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value or a provided default. |
| `unwrap_or_else` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value or computes it from a function. |
| `map` | Maps an `Option[T]` to `Option[U]`. |
| `and_` | Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the option is `NONE`, otherwise returns optb. |
| `or_` | Returns the option if it contains a value, otherwise returns optb. |
| `and_then` | Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), otherwise returns `None`. |
| `or_else` | Returns the `Option[T]` if it contains a value, otherwise calls a function and returns the result. |
| `ok_or` | Converts the option to a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]"). |
| `ok_or_else` | Converts the option to a Result. |
| `map_or` | Returns the result of applying a function to the contained value if Some, otherwise returns the default value. |
| `map_or_else` | Returns the result of applying a function to the contained value if Some, otherwise computes a default value. |
| `filter` | Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the option is `NONE`, otherwise calls predicate with the wrapped value. |
| `iter` | Creates an `Iterator` over the optional value. |
| `inspect` | Applies a function to the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value, returning the original `Option`. |
| `unzip` | Unzips an `Option` of a tuple into a tuple of `Option`s. |
| `zip` | Returns an `Option[tuple[T, U]]` containing a tuple of the values if both options are [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "). |
| `zip_with` | Zips `self` and another `Option` with function `f`. |
| `reduce` | Reduces two options into one, using the provided function if both are Some. |
| `transpose` | Transposes an `Option` of a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") into a `Result` of an `Option`. |
| `xor` | Returns [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") if exactly one of **self**, optb is `Some`, otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "). |
| `unwrap_or_none` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value or `None`. |

### `__bool__() -> Never`

Prevent implicit `Some|None` value checking in boolean contexts.

Always raises `TypeError` to prevent implicit `Some|None` value checking, as the `Option` truthiness is ambiguous.

Are we checking the presence or absence of the value, or the truthiness of the contained value?

Use `Option::{is_some, is_none, filter, map_if, or_else}`, and others alike for combining control flow with `Option` values.

Returns:

| Type | Description |
| --- | --- |
| `Never` | Always raises `TypeError`. |

> [!NOTE]
>
> **Example**
>
> ```
> import pytest
>
> x = Some(42)
> with pytest.raises(TypeError):
>     bool(x)
> ```

### `__eq__(other: object) -> bool`

Checks if this `Option` and *other* are equal.

A plain Python `None` is considered equal to a `pyochain.option.Null` instance.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The other object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both instances are equal, `False` otherwise. |

**See Also**

[`Option::eq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.OptionType.eq> "            eq(other: Option[object]) -> bool") for a type-safe, performant version that only accepts `Option[T]` instances.

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(42) == Some(42)
> assert Some(42) != Some(21)
> assert Some(42) != NONE
> assert NONE == NONE
> assert Some(42) != 42
> ```

### `flatten[T1]() -> Option[T1]`

```
flatten[T1]() -> Option[T1]
```

```
flatten[T1]() -> Null[T1]
```

Flattens a nested `Option`.

Converts an `Option[Option[U]]` into an `Option[U]` by removing one level of nesting.

Equivalent to `Option.and_then(lambda x: x)`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T1]` | The flattened option. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(Some(42)).flatten() == Some(42)
> assert Some(NONE).flatten().is_none()
> assert NONE.flatten().is_none()
> ```

### `map_star[*U, R](func: Callable[[*U], R]) -> Option[R]`

Maps an `Option[Iterable]` to `Option[U]` by unpacking the iterable into the function.

Done by applying a function to a contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value, leaving a `None` value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], R]` | The function to apply to the unpacked `Some` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | A new `Option` with the mapped value if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some((2, 3)).map_star(lambda x, y: x + y) == Some(5)
> assert NONE.map_star(lambda x, y: x + y).is_none()
> ```

### `and_then_star[*U, R](func: Callable[[*U], Option[R]]) -> Option[R]`

Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), unpacking the iterable into the function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Option[R]]` | The function to call with the unpacked `Some` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some((2, 3)).and_then_star(lambda x, y: Some(x + y)) == Some(5)
> assert NONE.and_then_star(lambda x, y: Some(x + y)).is_none()
> ```

### `ne(other: Option[object]) -> bool`

Checks if two `Option[T]` instances are not equal.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[object]` | The other `Option[object]` instance to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both instances are not equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(42).ne(Some(21))
> assert not Some(42).ne(Some(42))
> assert Some(42).ne(NONE)
> assert not NONE.ne(NONE)
> ```

### `eq(other: Option[object]) -> bool`

Checks if two `Option[T]` instances are equal.

> [!NOTE]
>
> This method behave similarly to `__eq__`, but only accepts `Option[T]` instances as argument.
>
> This avoids runtime isinstance checks (we check for boolean `is_some()`, which is a simple function call), and is more type-safe.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[object]` | The other `Option[T]` instance to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both instances are equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(42).eq(Some(42))
> assert not Some(42).eq(Some(21))
> assert not Some(42).eq(NONE)
> assert NONE.eq(NONE)
> ```

### `is_some() -> bool`

```
is_some() -> Literal[True]
```

```
is_some() -> Literal[False]
```

Returns `True` if the option is a [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is a `Some` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).is_some()
> assert not NONE.is_some()
> ```

### `is_some_and[**P](predicate: Callable[Concatenate[T, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns true if the option is a Some and the value inside of it matches a predicate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[Concatenate[T, P], bool]` | The predicate to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to predicate. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to predicate. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") and the predicate returns `True` for the contained value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> x = Some(2)
> assert x.is_some_and(lambda x: x > 1)
>
> x = Some(0)
> assert not x.is_some_and(lambda x: x > 1)
>
> x = NONE
> assert not x.is_some_and(lambda x: x > 1)
>
> x = Some("hello")
> assert x.is_some_and(lambda x: len(x) > 1)
> ```

### `is_none() -> bool`

```
is_none() -> Literal[False]
```

```
is_none() -> Literal[True]
```

Returns `True` if the option is a `None` value.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is a `_None` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> x = Some(2)
> assert not x.is_none()
> y = NONE
>
> assert y.is_none()
> ```

### `is_none_or[**P](func: Callable[Concatenate[T, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns true if the option is a None or the value inside of it matches a predicate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[T, P], bool]` | The predicate to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to func. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to func. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is `None` or the predicate returns `True` for the contained value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).is_none_or(lambda x: x > 1)
> assert not Some(0).is_none_or(lambda x: x > 1)
> assert NONE.is_none_or(lambda x: x > 1)
> assert Some("hello").is_none_or(lambda x: len(x) > 1)
> ```

### `unwrap() -> T`

```
unwrap() -> Never
```

```
unwrap() -> T
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value.

raises `OptionUnwrapError` if the option is `None`.

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Some` value. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some("car").unwrap() == "car"
>
> try:
>     NONE.unwrap()
> except OptionUnwrapError as e:
>     assert str(e) == "called `unwrap` on a `None`"
> ```

### `expect(msg: str) -> T`

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value.

Raises an exception with a provided message if the value is `None`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `msg` | `str` | The message to include in the exception if the result is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Some` value. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some("value").expect("fruits are healthy") == "value"
>
> try:
>     NONE.expect("fruits are healthy")
> except OptionUnwrapError as e:
>     assert str(e) == "fruits are healthy (called `expect` on a `None`)"
> ```

### `unwrap_or[S](default: S) -> T | S`

```
unwrap_or[S](default: object) -> T
```

```
unwrap_or[S](default: S) -> S
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value or a provided default.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `S` | The value to return if the result is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| S` | The contained `Some` value or the provided default. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some("car").unwrap_or("bike") == "car"
> assert NONE.unwrap_or("bike") == "bike"
> ```

### `unwrap_or_else[S](f: Callable[[], S]) -> T | S`

```
unwrap_or_else[S](f: Callable[[], object]) -> T
```

```
unwrap_or_else[S](f: Callable[[], S]) -> S
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value or computes it from a function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[], S]` | A function that returns a default value if the result is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| S` | The contained `Some` value or the result of the function. |

> [!NOTE]
>
> **Example**
>
> ```
> k = 10
>
> assert Some(4).unwrap_or_else(lambda: 2 * k) == 4
> assert NONE.unwrap_or_else(lambda: 2 * k) == 20
> ```

### `map[**P, R](f: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> Option[R]`

```
map[**P, R](
    f: Callable[Concatenate[T, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Some[R]
```

```
map[**P, R](
    f: Callable[Concatenate[T, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Null[R]
```

```
map[**P, R](
    f: Callable[Concatenate[T, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[R]
```

Maps an `Option[T]` to `Option[U]`.

Done by applying a function to a contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value, leaving a `None` value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[T, P], R]` | The function to apply to the `Some` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | A new `Option` with the mapped value if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some("Hello, World!").map(len) == Some(13)
> assert NONE.map(len).is_none()
> ```

### `and_[U](optb: Option[U]) -> Option[U]`

```
and_[U](optb: Option[U]) -> Option[U]
```

```
and_[U](optb: Option[U]) -> Null[U]
```

Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the option is `NONE`, otherwise returns optb.

This is similar to [`and_then`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.OptionType.and_then> "            and_then[**P, R](f: Callable[Concatenate[T, P], Option[R]], *args: P.args, **kwargs: P.kwargs) -> Option[R]"), except that the value is passed directly instead of through a closure.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optb` | `Option[U]` | The option to return if the original option is `NONE` | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[U]` | `NONE` if the original option is `NONE`, otherwise `optb`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).and_(NONE).is_none()
> assert NONE.and_(Some("foo")).is_none()
> assert Some(2).and_(Some("foo")) == Some("foo")
> assert NONE.and_(NONE).is_none()
> ```

### `or_[S](optb: Option[S]) -> Option[T | S]`

```
or_[S](optb: Option[object]) -> Some[T]
```

```
or_[S](optb: Option[S]) -> Option[S]
```

Returns the option if it contains a value, otherwise returns optb.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optb` | `Option[S]` | The option to return if the original option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T \| S]` | The original option if it is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), otherwise `optb`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).or_(NONE) == Some(2)
> assert NONE.or_(Some(100)) == Some(100)
> assert Some(2).or_(Some(100)) == Some(2)
> assert NONE.or_(NONE).is_none()
> ```

### `and_then[**P, R](f: Callable[Concatenate[T, P], Option[R]], *args: P.args, **kwargs: P.kwargs) -> Option[R]`

```
and_then[**P, R](
    f: Callable[Concatenate[T, P], Option[R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[R]
```

```
and_then[**P, R](
    f: Callable[Concatenate[T, P], Option[R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Null[R]
```

```
and_then[**P, R](
    f: Callable[Concatenate[T, P], Option[R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[R]
```

Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), otherwise returns `None`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[T, P], Option[R]]` | The function to call with the `Some` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> def sq(x: int) -> Option[int]:
>     return Some(x * x)
>
> def nope(x: int) -> Option[int]:
>     return NONE
>
> assert Some(2).and_then(sq).and_then(sq) == Some(16)
> assert Some(2).and_then(sq).and_then(nope).is_none()
> assert Some(2).and_then(nope).and_then(sq).is_none()
> assert NONE.and_then(sq).and_then(sq).is_none()
> ```

### `or_else[S](f: Callable[[], Option[S]]) -> Option[T | S]`

```
or_else[S](f: Callable[[], Option[object]]) -> Some[T]
```

```
or_else[S](f: Callable[[], Option[S]]) -> Option[S]
```

Returns the `Option[T]` if it contains a value, otherwise calls a function and returns the result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[], Option[S]]` | The function to call if the option is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T \| S]` | The original `Option` if it is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), otherwise the result of the function. |

> [!NOTE]
>
> **Example**
>
> ```
> def nobody() -> Option[str]:
>     return NONE
>
> def vikings() -> Option[str]:
>     return Some("vikings")
>
> assert Some("barbarians").or_else(vikings) == Some("barbarians")
> assert NONE.or_else(vikings) == Some("vikings")
> assert NONE.or_else(nobody).is_none()
> ```

### `ok_or[E](err: E) -> Result[T, E]`

```
ok_or[E](err: E) -> Ok[T, E]
```

```
ok_or[E](err: E) -> Err[T, E]
```

Converts the option to a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `err` | `E` | The error value to use if the option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | `Ok(v)` if `Some(v)`, otherwise `Err(err)`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(1).ok_or("fail").unwrap() == 1
> assert NONE.ok_or("fail").unwrap_err() == "fail"
> ```

### `ok_or_else[E](err: Callable[[], E]) -> Result[T, E]`

```
ok_or_else[E](err: Callable[[], E]) -> Ok[T, E]
```

```
ok_or_else[E](err: Callable[[], E]) -> Err[T, E]
```

Converts the option to a Result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `err` | `Callable[[], E]` | A function returning the error value if the option is NONE. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | Ok(v) if Some(v), otherwise Err(err()). |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(1).ok_or_else(lambda: "fail").unwrap() == 1
> assert NONE.ok_or_else(lambda: "fail").unwrap_err() == "fail"
> ```

### `map_or[**P, R](default: R, f: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> R`

Returns the result of applying a function to the contained value if Some, otherwise returns the default value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `R` | The default value to return if NONE. | *required* |
| `f` | `Callable[Concatenate[T, P], R]` | The function to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `R` | The result of f(self.unwrap()) if Some, otherwise default. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).map_or(0, lambda x: x * 10) == 20
> assert NONE.map_or(0, lambda x: x * 10) == 0
> ```

### `map_or_else[**P, R](default: Callable[[], R], f: Callable[[T], R]) -> R`

Returns the result of applying a function to the contained value if Some, otherwise computes a default value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `Callable[[], R]` | A function returning the default value if NONE. | *required* |
| `f` | `Callable[[T], R]` | The function to apply to the contained value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `R` | The result of f(self.unwrap()) if Some, otherwise default(). |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).map_or_else(lambda: 0, lambda x: x * 10) == 20
> assert NONE.map_or_else(lambda: 0, lambda x: x * 10) == 0
> ```

### `filter[**P](predicate: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Option[T]`

Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the option is `NONE`, otherwise calls predicate with the wrapped value.

This function works similar to [`PyoIterator::filter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.filter> "            filter[R, N](func: FilterFn[T, R] = None) -> PyoIterator[T] | PyoIterator[R]") in the sense that we only keep the value if it matches a predicate.

You can imagine the `Option[T]` being an iterator over one or zero elements.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[Concatenate[T, P], object]` | The predicate to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to predicate. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to predicate. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | [`Some[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") if predicate returns true (where T is the wrapped value), `NONE` if predicate returns false. |

> [!NOTE]
>
> **Example**
>
> ```
> def is_even(n: int) -> bool:
>     return n % 2 == 0
>
> assert NONE.filter(is_even).is_none()
> assert Some(3).filter(is_even).is_none()
> assert Some(4).filter(is_even) == Some(4)
> ```

### `iter() -> PyoIterator[T]`

Creates an `Iterator` over the optional value.

- If the option is `Some(value)`, the iterator yields `value`.
- If the option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "), the iterator yields nothing.

Equivalent to `iterator.once(self.unwrap())` if [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), or `iterator.empty()` if `NONE`.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` over the optional value. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(42).iter().next() == Some(42)
> assert NONE.iter().next().is_none()
> ```

### `inspect[**P](f: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Option[T]`

```
inspect[**P](
    f: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Some[T]
```

```
inspect[**P](
    f: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Null[T]
```

```
inspect[**P](
    f: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[T]
```

Applies a function to the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value, returning the original `Option`.

This allows side effects (logging, debugging, metrics, etc.) on the wrapped value without changing it.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[T, P], object]` | Function to apply to the `Some` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The original option, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> seen = Vec[int]([])
>
> assert Some(2).inspect(lambda x: seen.append(x)) == Some(2)
> assert seen == Vec(2)
>
> assert NONE.inspect(lambda x: seen.append(x)).is_none()
> assert seen == Vec(2)
> ```

### `unzip[S, U]() -> tuple[Option[S], Option[U]]`

```
unzip[S, U]() -> tuple[Some[S], Some[U]]
```

```
unzip[S, U]() -> tuple[Null[S], Null[U]]
```

Unzips an `Option` of a tuple into a tuple of `Option`s.

If the option is `Some((a, b))`, this method returns `(Some(a), Some(b))`. If the option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "), it returns `(NONE, NONE)`.

Returns:

| Type | Description |
| --- | --- |
| `tuple[Option[S], Option[U]]` | A tuple containing two options. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some((1, "a")).unzip() == (Some(1), Some("a"))
> assert NONE.unzip() == (NONE, NONE)
> ```

### `zip[U](other: Option[U]) -> Option[tuple[T, U]]`

```
zip[U](other: Some[U]) -> Some[tuple[T, U]]
```

```
zip[U](other: Option[U]) -> Option[tuple[T, U]]
```

Returns an `Option[tuple[T, U]]` containing a tuple of the values if both options are [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[U]` | The other option to zip with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[tuple[T, U]]` | Some((self, other)) if both are Some, otherwise NONE. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(1).zip(Some("a")) == Some((1, "a"))
> assert Some(1).zip(NONE).is_none()
> assert NONE.zip(Some("a")).is_none()
> ```

### `zip_with[U, R](other: Option[U], f: Callable[[T, U], R]) -> Option[R]`

```
zip_with[U, R](
    other: Some[U], f: Callable[[T, U], R]
) -> Some[R]
```

```
zip_with[U, R](
    other: Option[U], f: Callable[[T, U], R]
) -> Option[R]
```

Zips `self` and another `Option` with function `f`.

If `self` is `Some(s)` and other is `Some(o)`, this method returns `Some(f(s, o))`.

Otherwise, [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[U]` | The second option. | *required* |
| `f` | `Callable[[T, U], R]` | The function to apply to the unwrapped values. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The resulting option after applying the function. |

> [!NOTE]
>
> **Example**
>
> ```
> from dataclasses import dataclass
>
> @dataclass
> class Point:
>     x: float
>     y: float
>
> x = Some(17.5)
> y = Some(42.7)
>
> assert x.zip_with(y, Point) == Some(Point(x=17.5, y=42.7))
> assert x.zip_with(NONE, Point).is_none()
> assert NONE.zip_with(y, Point).is_none()
> ```

### `reduce[O, R](other: Option[O], func: Callable[[T, O], R]) -> Option[R]`

```
reduce[O, R](
    other: Some[O], func: Callable[[T, O], R]
) -> Some[R]
```

```
reduce[O, R](
    other: Null[O], func: Callable[[T, O], R]
) -> Some[T]
```

```
reduce[O, R](
    other: Some[O], func: Callable[[T, O], R]
) -> Some[O]
```

```
reduce[O, R](
    other: Null[O], func: Callable[[T, O], R]
) -> Null[R]
```

```
reduce[O, R](
    other: Option[O], func: Callable[[T, O], R]
) -> Option[T | O | R]
```

Reduces two options into one, using the provided function if both are Some.

If **self** is `Some(s)` and **other** is `Some(o)`, this method returns `Some(func(s, o))`.

Otherwise, if only one of **self** and **other** is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]"), that value is returned.

If both **self** and **other** are [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "), `NONE` is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[O]` | The second option. | *required* |
| `func` | `Callable[[T, O], R]` | The function to apply to the unwrapped values. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The resulting option after reduction. |

> [!NOTE]
>
> **Example**
>
> ```
> s12 = Some(12)
> s17 = Some(17)
>
> def add(a: int, b: int) -> int:
>     return a + b
>
> assert s12.reduce(s17, add) == Some(29)
> assert s12.reduce(NONE, add) == Some(12)
> assert NONE.reduce(s17, add) == Some(17)
> assert NONE.reduce(NONE, add).is_none()
>
> def concat(a: str, b: str) -> str:
>     return a + b
>
> a = Some("Hello, ").reduce(Some("World!"), concat)
> assert a == Some("Hello, World!")
> b = Some("I am ").reduce(Some(26), lambda a, b: a + str(b))
> assert b == Some("I am 26")
> ```

### `transpose[S, E]() -> Result[Option[S], E]`

Transposes an `Option` of a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") into a `Result` of an `Option`.

The mapping is as follows:

- `Some(Ok[T])` is mapped to `Ok(Some[T])`
- `Some(Err[E])` is mapped to `Err[E]`
- [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") is mapped to `Ok(NONE)`

Returns:

| Type | Description |
| --- | --- |
| `Result[Option[S], E]` | The transposed result. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(Ok(5)).transpose().unwrap().unwrap() == 5
> assert NONE.transpose().unwrap().is_none()
> assert Some(Err("error")).transpose().unwrap_err() == "error"
> ```

### `xor[O](optb: Option[object]) -> Option[T]`

```
xor(optb: Null[object]) -> Some[T]
```

```
xor(optb: Some[object]) -> Some[T]
```

```
xor(optb: Some[object]) -> Null[T]
```

```
xor(optb: Null[object]) -> Null[T]
```

```
xor[O](optb: Option[object]) -> Option[T]
```

Returns [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") if exactly one of **self**, optb is `Some`, otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optb` | `Option[object]` | The other option to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some` value if exactly one option is `Some`, otherwise `NONE`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(2).xor(NONE).unwrap() == 2
> assert NONE.xor(Some(2)).unwrap() == 2
> assert Some(2).xor(Some(2)).is_none()
> assert NONE.xor(NONE).is_none()
> assert Some("hello").xor(Some(1)).is_none()
> ```

### `unwrap_or_none() -> T | None`

```
unwrap_or_none() -> T
```

```
unwrap_or_none() -> None
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") value or `None`.

This is a convenience method for interoperability with APIs that use `None` to represent the absence of a value,

e.g. when interacting with standard Python libraries, or external dependencies.

This is **NOT** the recommended use for handling `Option` in any code that can be controlled, as it defeats the purpose of using `Option` for explicit handling of optional values.

Returns:

| Type | Description |
| --- | --- |
| `T \| None` | The contained `Some` value or `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert NONE.unwrap_or_none() is None
> assert Some(42).unwrap_or_none() == 42
> ```

## `Some[T=Any]`

Bases: `OptionType[T]`

```

              flowchart TD
              pyochain.option.Some[Some]
              pyochain.option.OptionType[OptionType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.option.OptionType --> pyochain.option.Some
                                pyochain.mixins.Pipe --> pyochain.option.OptionType
                



              click pyochain.option.Some href "" "pyochain.option.Some"
              click pyochain.option.OptionType href "" "pyochain.option.OptionType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Option variant representing the presence of a value.

For more documentation, see the [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") class.

> [!NOTE]
>
> **Example**
>
> ```
> assert Some(42).pipe(repr) == "Some(42)"
> assert Some("hello").pipe(repr) == "Some('hello')"
>
> match Some(42):
>     case Some(value):
>         assert value == 42
>     case Null():
>         assert False, "This should never happen"
> ```

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `value` | `Final[T]` | Final\[T\]: The contained value. |

### `value: Final[T]`

Final\[T\]: The contained value.

## `Null[T=Any]`

Bases: `OptionType[T]`

```

              flowchart TD
              pyochain.option.Null[Null]
              pyochain.option.OptionType[OptionType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.option.OptionType --> pyochain.option.Null
                                pyochain.mixins.Pipe --> pyochain.option.OptionType
                



              click pyochain.option.Null href "" "pyochain.option.Null"
              click pyochain.option.OptionType href "" "pyochain.option.OptionType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Option variant representing the absence of a value.

This class or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") can be used interchangeably, as calling `Null()` will always return the singleton instance `NONE`.

For pattern matching, you must use `Null`, as `NONE` isn't special cased by type checkers the same way python `None` is, and thus can't be narrowed to `Null`.

For more documentation, see the [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") class.

> [!NOTE]
>
> **Example**
>
> ```
> assert Null() is NONE
>
> def is_none(x: Option[int]) -> bool:
>     match x:
>         case Null():
>             return True
>         case Some(_):
>             return False
>
> assert is_none(NONE)
> assert not is_none(Some(42))
> assert is_none(Null())
> ```

## `option[T](value: T | None) -> Option[T]`

Creates an [`Option[V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") from a value that may be `None`.

When calling `Option(value)`, this method automatically redirects to: - `Some(value)` if the value is not `None` - [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") if the value is `None`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T \| None` | The value to convert into an `Option[T]`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the value is not `None`, otherwise `NONE`. |

> [!NOTE]
>
> **Example**
>
> ```
> assert option(42) == Some(42)
> assert option(None).is_none()
> ```

## `then_if_true[T](value: T, *, predicate: Callable[[T], bool]) -> Option[T]`

Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") based on a **predicate** condition on the provided **value**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to wrap in [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Some> "            Some[T=Any]") if the condition is `True`. | *required* |
| `predicate` | `Callable[[T], bool]` | The condition to evaluate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the condition is `True`, otherwise [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "). |

> [!NOTE]
>
> **Example**
>
> ```
> assert then_if_true(42, predicate=lambda x: x == 42) == Some(42)
> assert then_if_true(21, predicate=lambda x: x == 42).is_none()
>
> from pathlib import Path
>
> readme_path = then_if_true(Path("README.md"), predicate=Path.exists).map(str)
> assert readme_path == Some("README.md")
> ```

## `then_if_some[T](value: T) -> Option[T]`

Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") based on the truthiness of a value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to evaluate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the value is truthy, otherwise [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   "). |

> [!NOTE]
>
> **Example**
>
> ```
> assert then_if_some(42) == Some(42)
> assert then_if_some(0).is_none()
> assert then_if_some("hello") == Some("hello")
> assert then_if_some("").is_none()
> assert then_if_some(()).is_none()  # Empty sequence is falsy
> ```
