# `pyochain.core._result`

Type Aliases:

| Name | Description |
| --- | --- |
| `Result` | Type union representing the two variants of `Result`, [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

Classes:

| Name | Description |
| --- | --- |
| `ResultUnwrapError` | Raised when calling `unwrap` or `expect` on an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), or `unwrap_err` or `expect_err` on an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |
| `ResultType` | This is the base Protocol defined for returning and propagating errors. |
| `Ok` | Represents a successful value. |
| `Err` | Represents an error value. |

Functions:

| Name | Description |
| --- | --- |
| `then_if_true` | Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]") based on a **predicate** condition on the provided **value**. |
| `then_if_some` | Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]") based on the truthiness of a value. |

## `Result[T, E] = Ok[T, E] | Err[T, E]`

Type union representing the two variants of `Result`, [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

See the [`ResultType`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType> "            ResultType") Protocol for documentation on the methods available on `Result`, and the behavior of each variant.

## `ResultUnwrapError`

Bases: `RuntimeError`

```

              flowchart TD
              pyochain.core._result.ResultUnwrapError[ResultUnwrapError]

              

              click pyochain.core._result.ResultUnwrapError href "" "pyochain.core._result.ResultUnwrapError"
            
```

Raised when calling `unwrap` or `expect` on an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), or `unwrap_err` or `expect_err` on an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

## `ResultType`

Bases: `Pipe`, `Protocol`

```

              flowchart TD
              pyochain.core._result.ResultType[ResultType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.mixins.Pipe --> pyochain.core._result.ResultType
                


              click pyochain.core._result.ResultType href "" "pyochain.core._result.ResultType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

This is the base Protocol defined for returning and propagating errors.

[`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") is a the type union of the two possibles variants of the Protocol:

- [`Ok[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), representing success and containing a value
- [`Err[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), representing error and containing an error value

Functions return `Result` whenever errors are expected and recoverable.

For example, I/O or web requests can fail for many reasons, and using `Result` forces the caller to handle the possibility of failure.

This is directly inspired by Rust's `Result` type, and provides similar functionality for error handling in Python.

> [!NOTE]
>
> Due to Python typing nature, we need to separate both the Protocol definition (`ResultType`), and the type union (`Result`), which is the public facing type that users will interact with.
>
> This separation allows type checkers to flag exhaustive handling of both variants, in `match` statements notably, while avoiding duplicated docstrings and method definitions.

> [!WARNING]
>
> Do not try to instanciate this class, as it don't exist at runtime.
>
> `Result` does in fact exist in the namespace, but it's an empty `Rust` struct,
>
> and your type checker will warn you in any case because a `type Result = ...` is not supposed to be instanciable.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok, Result
>
> def is_positive(x: int) -> Result[str, ValueError]:
>     if x > 0:
>         return Ok(f"Value is {x}")
>     msg = f"{x} is not positive"
>     return Err(ValueError(msg))
>
> def handle_variant(x: Result[str, ValueError]) -> str:
>     match x:
>         case Ok(value):
>             return f"Success: {value}"
>         case Err(error):
>             return f"Failure: {error}"
>
> res1 = is_positive(5).map(lambda s: s.upper()).pipe(handle_variant)
> assert res1 == "Success: VALUE IS 5"
>
> res2 = is_positive(-3).map(lambda s: s.upper()).pipe(handle_variant)
> assert res2 == "Failure: -3 is not positive"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__eq__` | Checks equality between two `Result` instances. |
| `__ne__` | Checks inequality between two `Result` instances. |
| `swap` | Swaps the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") variants. |
| `flatten` | Flattens a nested `Result`. |
| `iter` | Returns an `Iterator` over the possibly contained value. |
| `map_star` | Maps a `Result[tuple[*U], E1]` to `Result[R, E1]` by unpacking the tuple. |
| `and_then_star` | Calls a function if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), unpacking the tuple. |
| `is_ok` | Returns `True` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |
| `is_err` | Returns `True` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |
| `unwrap` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value. |
| `unwrap_err` | Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value. |
| `map_or_else` | Maps a `Result[T, E]` to `U`. |
| `expect` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value. |
| `expect_err` | Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value. |
| `unwrap_or` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or a provided default. |
| `unwrap_or_else` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or computes it from a function. |
| `map` | Maps a `Result[T, E]` to `Result[U, E]`. |
| `map_err` | Maps a `Result[T, E]` to `Result[T, R]`. |
| `inspect` | Applies a function to the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, returning the original `Result`. |
| `inspect_err` | Applies a function to the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, returning the original `Result`. |
| `and_` | Returns `res` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value. |
| `and_then` | Calls `fn` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value of `self`. |
| `or_else` | Calls a function if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value. |
| `ok` | Converts from `Result[T, E]` to [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]"). |
| `err` | Converts from `Result[T, E]` to [`Option[E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]"). |
| `is_ok_and` | Returns True if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and the predicate is true for the contained value. |
| `is_err_and` | Returns True if the result is Err and the predicate is true for the error value. |
| `map_or` | Applies a function to the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value if present, otherwise returns the default value. |
| `transpose` | Transposes a Result containing an Option into an Option containing a Result. |
| `or_` | Returns res if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value of **self**. |

### `__eq__(other: object) -> bool`

Checks equality between two `Result` instances.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The other object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both are the same variant and their contained values are equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2) == Ok(2)
> assert Err("error") == Err("error")
> ```

### `__ne__(value: object) -> bool`

Checks inequality between two `Result` instances.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | The other object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both are not the same variant or their contained values are not equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2) != Err("error")
> assert Err("error") != Ok(2)
> assert Ok(2) != 2
> assert Err("error") != "error"
> ```

### `swap() -> Result[E, T]`

Swaps the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") variants.

Converts an `Ok[T]` into an `Err[T]` and an `Err[E]` into an `Ok[E]`.

Returns:

| Type | Description |
| --- | --- |
| `Result[E, T]` | The swapped result. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).swap().unwrap_err() == 2
> assert Err("error").swap().unwrap() == "error"
> ```

### `flatten[T1, E1]() -> Result[T1, E1]`

```
flatten[T1, E1]() -> Result[T1, E1]
```

```
flatten[T1, E1]() -> Err[T1, E1]
```

Flattens a nested `Result`.

Converts from `Result[Result[T1, E1], E1]` to `Result[T1, E1]`.

Equivalent to calling `Result.and_then(lambda x: x)`, but more convenient when there's no need to process the inner [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

Returns:

| Type | Description |
| --- | --- |
| `Result[T1, E1]` | The flattened result. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> a: Result[Result[str, int], int] = Ok(Ok("hello"))
> assert Ok("hello") == a.flatten()
> b: Result[Result[str, int], int] = Ok(Err(6))
> assert Err(6) == b.flatten()
> c: Result[Result[str, int], int] = Err(6)
> assert Err(6) == c.flatten()
> # flattening only remove one level of nesting at a time
> d: Result[Result[Result[str, int], int], int] = Ok(Ok(Ok("hello")))
> assert Ok(Ok("hello")) == d.flatten()
> assert Ok("hello") == d.flatten().flatten()
> ```

### `iter() -> PyoIterator[T]`

Returns an `Iterator` over the possibly contained value.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` over the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, or empty if [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some
>
> assert Ok(7).iter().next() == Some(7)
> assert Err("nothing!").iter().next().is_none()
> ```

### `map_star[*U, E1, R](func: Callable[[*U], R]) -> Result[R, E1]`

Maps a `Result[tuple[*U], E1]` to `Result[R, E1]` by unpacking the tuple.

Done by applying a function to a contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value (which is expected to be a `tuple`).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], R]` | The function to apply to the unpacked `Ok` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E1]` | A new `Result` with the mapped value if `Ok`, otherwise the original [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
> from operator import add
>
> assert Ok((2, 3)).map_star(add).unwrap() == 5
> assert Err("error").map_star(add).unwrap_err() == "error"
> ```

### `and_then_star[*U, E1, R](func: Callable[[*U], Result[R, E1]]) -> Result[R, E1]`

Calls a function if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), unpacking the tuple.

Done by applying a function to a contained `Ok` value (which is expected to be a tuple).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Result[R, E1]]` | The function to call with the unpacked `Ok` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E1]` | The result of the function if `Ok`, otherwise the original [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> def to_str(x: int, y: int) -> Result[str, str]:
>     return Ok(f"{x},{y}")
>
> assert Ok((2, 3)).and_then_star(to_str).unwrap() == "2,3"
> assert Err("error").and_then_star(to_str).unwrap_err() == "error"
> ```

### `is_ok() -> bool`

Returns `True` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the result is an `Ok` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> x: Result[int, str] = Ok(2)
> assert x.is_ok()
>
> y: Result[int, str] = Err("Some error message")
> assert not y.is_ok()
> ```

### `is_err() -> bool`

Returns `True` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the result is an `Err` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> x: Result[int, str] = Ok(2)
> assert not x.is_err()
>
> y: Result[int, str] = Err("Some error message")
> assert y.is_err()
> ```

### `unwrap() -> T`

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

raises `ResultUnwrapError` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Ok` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, ResultUnwrapError
>
> assert Ok(2).unwrap() == 2
>
> try:
>     _ = Err(1).unwrap()
> except ResultUnwrapError as e:
>     assert str(e) == "called `unwrap` on an `Err`: 1"
> ```

### `unwrap_err() -> E`

Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value.

raises `ResultUnwrapError` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Returns:

| Type | Description |
| --- | --- |
| `E` | The contained `Err` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err
>
> assert Err("emergency failure").unwrap_err() == "emergency failure"
> ```
>
> ```
> from pyochain import Ok, ResultUnwrapError
>
> try:
>     _ = Ok(2).unwrap_err()
> except ResultUnwrapError as e:
>     assert str(e) == "called `unwrap_err` on Ok"
> ```

### `map_or_else[U](ok: Callable[[T], U], err: Callable[[E], U]) -> U`

Maps a `Result[T, E]` to `U`.

Done by applying a fallback function to a contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, or a default function to a contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `ok` | `Callable[[T], U]` | The function to apply to the `Ok` value. | *required* |
| `err` | `Callable[[E], U]` | The function to apply to the `Err` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `U` | The result of applying the appropriate function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> k = 21
> assert Ok("foo").map_or_else(len, lambda e: k * 2) == 3
> assert Err("bar").map_or_else(len, lambda e: k * 2) == 42
> ```

### `expect(msg: str) -> T`

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

raises `ResultUnwrapError` with a provided message if the value is an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `msg` | `str` | The message to include in the exception if the result is `Err`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Ok` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok, ResultUnwrapError
>
> assert Ok(2).expect("No error") == 2
> try:
>     _ = Err(1).expect("Unexpected error")
> except ResultUnwrapError as e:
>     assert str(e) == "Unexpected error: 1"
> ```

### `expect_err(msg: str) -> E`

Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value.

raises `ResultUnwrapError` with a provided message if the value is an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `msg` | `str` | The message to include in the exception if the result is `Ok`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `E` | The contained `Err` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok, ResultUnwrapError
>
> e = Err("emergency failure").expect_err("Testing expect_err")
> assert str(e) == "emergency failure"
> try:
>     _ = Ok(10).expect_err("Testing expect_err")
> except ResultUnwrapError as e:
>     assert str(e) == "Testing expect_err: expected Err, got Ok(10)"
> ```

### `unwrap_or[D](default: D) -> T | D`

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or a provided default.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `D` | The value to return if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| D` | The contained `Ok` value or the provided default. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).unwrap_or(10) == 2
> assert Err("error").unwrap_or(10) == 10
> ```

### `unwrap_or_else[**P, O](fn: Callable[Concatenate[E, P], O], *args: P.args, **kwargs: P.kwargs) -> T | O`

```
unwrap_or_else[**P, O](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> T
```

```
unwrap_or_else[**P, O](
    fn: Callable[Concatenate[E, P], O],
    *args: P.args,
    **kwargs: P.kwargs,
) -> O
```

```
unwrap_or_else[**P, O](
    fn: Callable[Concatenate[E, P], O],
    *args: P.args,
    **kwargs: P.kwargs,
) -> T | O
```

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or computes it from a function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], O]` | A function that takes the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value and returns a default value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `T \| O` | The contained `Ok` value or the result of the function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).unwrap_or_else(len) == 2
> assert Err("foo").unwrap_or_else(len) == 3
> ```

### `map[**P, R](fn: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> Result[R, E]`

Maps a `Result[T, E]` to `Result[U, E]`.

Done by applying a function to a contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, leaving an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[T, P], R]` | The function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E]` | A new `Result` with the mapped value if `Ok`, otherwise the original `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).map(lambda x: x * 2).unwrap() == 4
> assert Err("error").map(lambda x: x * 2).unwrap_err() == "error"
> ```

### `map_err[**P, R](fn: Callable[Concatenate[E, P], R], *args: P.args, **kwargs: P.kwargs) -> Result[T, R]`

```
map_err[**P, R](
    fn: Callable[Concatenate[E, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, R]
```

```
map_err[**P, R](
    fn: Callable[Concatenate[E, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Err[T, R]
```

```
map_err[**P, R](
    fn: Callable[Concatenate[E, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, R]
```

Maps a `Result[T, E]` to `Result[T, R]`.

Done by applying a function to a contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, leaving an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], R]` | The function to apply to the `Err` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, R]` | A new `Result` with the mapped error if `Err`, otherwise the original `Ok`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).map_err(len).unwrap() == 2
> assert Err("foo").map_err(len).unwrap_err() == 3
> ```

### `inspect[**P](fn: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Result[T, E]`

```
inspect[**P](
    fn: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, E]
```

```
inspect[**P](
    fn: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Err[T, E]
```

```
inspect[**P](
    fn: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, E]
```

Applies a function to the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, returning the original `Result`.

This is primarily useful for debugging or logging, allowing side effects to be performed on the `Ok` value without changing the result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[T, P], object]` | Function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | The original result, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Vec
>
> seen = Vec[int](())
> assert Ok(2).inspect(lambda x: seen.append(x)).unwrap() == 2
> assert seen == Vec(2)
> ```

### `inspect_err[**P](fn: Callable[Concatenate[E, P], object], *args: P.args, **kwargs: P.kwargs) -> Result[T, E]`

```
inspect_err[**P](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, E]
```

```
inspect_err[**P](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Err[T, E]
```

```
inspect_err[**P](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, E]
```

Applies a function to the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, returning the original `Result`.

This mirrors [`inspect`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType.inspect> "            inspect[**P](fn: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Result[T, E]") but operates on the error value.

It is useful for logging or debugging error paths while keeping the `Result` unchanged.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], object]` | Function to apply to the `Err` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | The original result, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Vec
>
> seen = Vec[str](())
> res = Err("oops").inspect_err(lambda e: seen.append(e)).unwrap_err()
> assert res == "oops"
> assert seen == Vec(["oops"])
> ```

### `and_[O, U](res: Result[U, O]) -> Result[U, E | O]`

```
and_[O, U](res: Result[U, O]) -> Result[U, O]
```

```
and_[O, U](res: Result[U, O]) -> Err[T, O]
```

Returns `res` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value.

This is often used for chaining operations that might fail.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `res` | `Result[U, O]` | The result to return if the original result is `Ok`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[U, E \| O]` | `res` if the original result is `Ok`, otherwise the original `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> x = Ok(2)
> y = Err("late error")
> assert x.and_(y).unwrap_err() == "late error"
>
> x = Err("early error")
> y = Ok("foo")
> assert x.and_(y).unwrap_err() == "early error"
>
> x = Err("not a 2")
> y = Err("late error")
> assert x.and_(y).unwrap_err() == "not a 2"
>
> x = Ok(2)
> y = Ok("different result type")
> assert x.and_(y).unwrap() == "different result type"
> ```

### `and_then[**P, T1, E1, E2, R](fn: Callable[Concatenate[T1, P], Result[R, E2]] | type[ResultType[Any, Any]], *args: P.args, **kwargs: P.kwargs) -> Result[R, E1 | E2]`

```
and_then[T1, E1](
    fn: type[ResultType[Any, Any]],
) -> Result[T1, E1]
```

```
and_then[**P, T1, E1, E2, R](
    fn: Callable[Concatenate[T1, P], Result[R, E2]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[R, E1 | E2]
```

Calls `fn` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value of `self`.

This function can be used for control flow based on `Result` values.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[T1, P], Result[R, E2]] \| type[ResultType[Any, Any]]` | The function to call with the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E1 \| E2]` | The result of calling `fn` if the original result is `Ok`, otherwise the original `Err`. |

Examples:

```
from pyochain import Ok, Err, Result

def try_mul_to_str(x: int) -> Result[str, str]:
    if x < 100_000:
        return Ok(str(x * x))
    else:
        return Err("overflow")

assert Ok(2).and_then(try_mul_to_str) == Ok("4")
assert Ok(1_000_000).and_then(try_mul_to_str) == Err("overflow")
assert Err("hi").and_then(try_mul_to_str) == Err("hi")
```

Often used to chain fallible operations that may return `Err`.

```
from pyochain import Option, Some, NONE
from pathlib import Path

CONFIG = Path("pyproject")

def run(value: int = 10, path: Option[str] = NONE) -> Result[float, str]:
    return (
        check_toml(path.map(Path).unwrap_or(CONFIG))
        .map(lambda _: value)
        .and_then(parse_int)
        .and_then(reciprocal)
    )

def check_toml(path: Path) -> Result[None, str]:
    p = path.with_suffix(".toml")
    if p.exists():
        return Ok(None)
    else:
        return Err(f"File {p} does not exist")

def parse_int(s: str) -> Result[int, str]:
    try:
        return Ok(int(s))
    except ValueError:
        return Err(f"'{s}' is not a valid int")

def reciprocal(x: int) -> Result[float, str]:
    if x == 0:
        return Err("division by zero")
    else:
        return Ok(1 / x)

assert run() == Ok(0.1)
assert run(path=Some("ruff")) == Ok(0.1)
assert run(path=Some("bad")) == Err("File bad.toml does not exist")
assert run(value=0) == Err("division by zero")
assert run(value="hi") == Err("'hi' is not a valid int")
```

### `or_else[**P, R](fn: Callable[Concatenate[E, P], Result[object, R]], *args: P.args, **kwargs: P.kwargs) -> Result[T, R]`

```
or_else[**P, R](
    fn: Callable[Concatenate[E, P], Result[object, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, R]
```

```
or_else[**P, R](
    fn: Callable[Concatenate[E, P], Result[object, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[object, R]
```

```
or_else[**P, R](
    fn: Callable[Concatenate[E, P], Result[object, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, R]
```

Calls a function if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

This is often used for handling errors by trying an alternative operation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], Result[object, R]]` | The function to call with the `Err` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, R]` | The original `Ok` value, or the result of the function if `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> def fallback(e: str) -> Result[int, str]:
>     return Ok(len(e))
>
> assert Ok(2).or_else(fallback).unwrap() == 2
> assert Err("foo").or_else(fallback).unwrap() == 3
> ```

### `ok() -> Option[T]`

```
ok() -> Some[T]
```

```
ok() -> Null[T]
```

Converts from `Result[T, E]` to [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]").

`Ok(v)` becomes `Some(v)`, and `Err(e)` becomes `None`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | An `Option` containing the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, or `None` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some
>
> assert Ok(2).ok().unwrap() == 2
> assert Err("error").ok().is_none()
> ```

### `err() -> Option[E]`

```
err() -> Null[E]
```

```
err() -> Some[E]
```

Converts from `Result[T, E]` to [`Option[E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]").

`Err(e)` becomes `Some(e)`, and `Ok(v)` becomes `None`.

Returns:

| Type | Description |
| --- | --- |
| `Option[E]` | An `Option` containing the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, or `None` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some
>
> assert Ok(2).err().is_none()
> assert Err("error").err().unwrap() == "error"
> ```

### `is_ok_and[**P](pred: Callable[Concatenate[T, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns True if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and the predicate is true for the contained value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `pred` | `Callable[Concatenate[T, P], bool]` | Predicate function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to pred. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to pred. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if `Ok` and pred(value) is true, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).is_ok_and(lambda x: x > 1)
> assert not Ok(0).is_ok_and(lambda x: x > 1)
> assert not Err("err").is_ok_and(lambda x: x > 1)
> ```

### `is_err_and[**P](pred: Callable[Concatenate[E, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns True if the result is Err and the predicate is true for the error value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `pred` | `Callable[Concatenate[E, P], bool]` | Predicate function to apply to the Err value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to pred. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to pred. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if Err and pred(error) is true, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok
>
> assert Err("foo").is_err_and(lambda e: len(e) == 3)
> assert not Err("bar").is_err_and(lambda e: e == "baz")
> assert not Ok(2).is_err_and(lambda e: True)
> ```

### `map_or[**P, R](default: R, f: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> R`

Applies a function to the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value if present, otherwise returns the default value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `R` | Value to return if the result is Err. | *required* |
| `f` | `Callable[Concatenate[T, P], R]` | Function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `R` | Result of f(value) if Ok, otherwise default. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).map_or(10, lambda x: x * 2) == 4
> assert Err("err").map_or(10, lambda x: x * 2) == 10
> ```

### `transpose[S]() -> Option[Result[S, E]]`

Transposes a Result containing an Option into an Option containing a Result.

Can only be called if the inner type is [`Option[S, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]").

The mapping is as follows:

- `Ok(Some(v))` becomes `Some(Ok(v))`
- `Ok(NONE)` becomes [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ")
- `Err(e)` becomes `Some(Err(e))`

Returns:

| Type | Description |
| --- | --- |
| `Option[Result[S, E]]` | Option containing a Result or NONE. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some, NONE
>
> assert Ok(Some(2)).transpose().unwrap().unwrap() == 2
> assert Ok(NONE).transpose().is_none()
> assert Err("err").transpose().unwrap().unwrap_err() == "err"
> ```

### `or_[S, F](res: Result[S, F]) -> Result[T | S, F]`

```
or_[S, F](res: Result[S, F]) -> Ok[T, F]
```

```
or_[S, F](res: Result[S, F]) -> Result[S, F]
```

Returns res if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value of **self**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `res` | `Result[S, F]` | The result to return if the original result is `Err`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T \| S, F]` | The original `Ok` value, or `res` if the original result is `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).or_(Err("late error")).unwrap() == 2
> assert Err("early error").or_(Ok(2)).unwrap() == 2
> assert Err("not a 2").or_(Err("late error")).unwrap_err() == "late error"
> assert Ok(2).or_(Ok(100)).unwrap() == 2
> ```

## `Ok`

Bases: `ResultType[T, E]`

```

              flowchart TD
              pyochain.core._result.Ok[Ok]
              pyochain.core._result.ResultType[ResultType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.core._result.ResultType --> pyochain.core._result.Ok
                                pyochain.mixins.Pipe --> pyochain.core._result.ResultType
                



              click pyochain.core._result.Ok href "" "pyochain.core._result.Ok"
              click pyochain.core._result.ResultType href "" "pyochain.core._result.ResultType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Represents a successful value.

One of the two variants of [`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]"), where `T` is the type of the value in `Ok`.

For more documentation, see the [`ResultType[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType> "            ResultType") Protocol.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `value` | `Final[T]` | Final\[T\]: The contained successful value. |

### `value: Final[T]`

Final\[T\]: The contained successful value.

## `Err`

Bases: `ResultType[T, E]`

```

              flowchart TD
              pyochain.core._result.Err[Err]
              pyochain.core._result.ResultType[ResultType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.core._result.ResultType --> pyochain.core._result.Err
                                pyochain.mixins.Pipe --> pyochain.core._result.ResultType
                



              click pyochain.core._result.Err href "" "pyochain.core._result.Err"
              click pyochain.core._result.ResultType href "" "pyochain.core._result.ResultType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Represents an error value.

One of the two variants of [`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]"), where `E` is the type of the value in `Err`.

For more documentation, see the [`ResultType[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType> "            ResultType") Protocol.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `error` | `Final[E]` | Final\[E\]: The contained error value. |

### `error: Final[E]`

Final\[E\]: The contained error value.

## `then_if_true[T](value: T, *, predicate: Callable[[T], bool]) -> Option[T]`

Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") based on a **predicate** condition on the provided **value**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to wrap in [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some") if the condition is `True`. | *required* |
| `predicate` | `Callable[[T], bool]` | The condition to evaluate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the condition is `True`, otherwise [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import then_if_true, Some
>
> assert then_if_true(42, predicate=lambda x: x == 42) == Some(42)
> assert then_if_true(21, predicate=lambda x: x == 42).is_none()
>
> from pathlib import Path
>
> readme_path = then_if_true(Path("README.md"), predicate=Path.exists).map(str)
> assert readme_path == Some("README.md")
> ```

## `then_if_some[T](value: T) -> Option[T]`

Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") based on the truthiness of a value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to evaluate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the value is truthy, otherwise [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import then_if_some, Some
>
> assert then_if_some(42) == Some(42)
> assert then_if_some(0).is_none()
> assert then_if_some("hello") == Some("hello")
> assert then_if_some("").is_none()
> assert then_if_some(()).is_none()  # Empty sequence is falsy
> ```
