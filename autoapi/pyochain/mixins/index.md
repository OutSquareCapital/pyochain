# `pyochain.mixins`

Simple, implementation-agnostic classes that can be easily subclassed to provide additional convenience methods.

Classes:

| Name | Description |
| --- | --- |
| `Pipe` | Mixin class providing the [`pipe`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.pipe> "            pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R") and [`try_into`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.try_into> "            try_into[R, E: BaseException](func: Callable[[Self], R], *exceptions: type[E]) -> Result[R, E]") methods for fluent chaining. |
| `Tap` | Mixin class providing the [`tap`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Tap.tap> "            tap[**P](func: Callable[Concatenate[Self, P], object], *args: P.args, **kwargs: P.kwargs) -> Self") method. |
| `Fluent` | Mixin class providing [`pipe`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.pipe> "            pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R"), [`try_into`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.try_into> "            try_into[R, E: BaseException](func: Callable[[Self], R], *exceptions: type[E]) -> Result[R, E]") and [`tap`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Tap.tap> "            tap[**P](func: Callable[Concatenate[Self, P], object], *args: P.args, **kwargs: P.kwargs) -> Self") methods for fluent chaining. |
| `Checkable` | Mixin class providing conditional chaining methods based on truthiness. |

## `Pipe`

Bases: `Protocol`

```

              flowchart TD
              pyochain.mixins.Pipe[Pipe]

              

              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Mixin class providing the [`pipe`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.pipe> "            pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R") and [`try_into`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.try_into> "            try_into[R, E: BaseException](func: Callable[[Self], R], *exceptions: type[E]) -> Result[R, E]") methods for fluent chaining.

Methods:

| Name | Description |
| --- | --- |
| `pipe` | Convert `Self` to `R`. |
| `try_into` | Try to convert `Self` to `R` with a function that can raise, and return the given exceptions as an `Err`. |

### `pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R`

Convert `Self` to `R`.

This method allows to pipe the instance into an object or function that can convert `Self` into another type.

Conceptually, this allow to do `x.pipe(f)` instead of `f(x)`, hence keeping a fluent chaining style.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[Self, P], R]` | Function for conversion. | *required* |
| `*args` | `P.args` | Positional arguments to pass to **func**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **func**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `R` | The converted value. |

> [!NOTE]
>
> **Example**
>
> ```
> from collections.abc import Sequence
>
> def check_data(data: Sequence[int]) -> Result[Sequence[int], str]:
>     if len(data) == 0:
>         return Err("Empty data")
>     return Ok(data)
>
> def handle_result(res: Result[Sequence[int], str]) -> str:
>     match res:
>         case Ok(data):
>             return f"Data is valid: {data}"
>         case Err(err):
>             return f"Data is invalid: {err}"
>
> x = Seq(1, 2, 3).pipe(check_data).pipe(handle_result)
> assert x == "Data is valid: Seq(1, 2, 3)"
> ```

### `try_into[R, E: BaseException](func: Callable[[Self], R], *exceptions: type[E]) -> Result[R, E]`

Try to convert `Self` to `R` with a function that can raise, and return the given exceptions as an `Err`.

Any other exception is raised as usual.

> [!NOTE]
>
> On an `Iterator`, the exceptions raised by the previous steps of the chain are also returned as an `Err`, if **func** consumes it.

**See Also**

- [`pipe`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.pipe> "            pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R") for functions that don't raise.
- [`Result.and_then_try`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.ResultType.and_then_try> "            and_then_try[T1, E1, R, E2: BaseException](fn: Callable[[T1], R], *exceptions: type[E2]) -> Result[R, E1 | E2]") to call **func** with the value of an `Ok`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[Self], R]` | Function for conversion. | *required* |
| `*exceptions` | `type[E]` | The exceptions to catch. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E]` | `Ok(R)` if **func** succeeds, `Err(E)` if one of the exceptions is raised. |

> [!NOTE]
>
> **Example**
>
> ```
> from statistics import StatisticsError, mean
>
> assert Seq(1, 2, 3).try_into(mean, StatisticsError) == Ok(2)
> assert Seq[int]().try_into(mean, StatisticsError).is_err()
>
> def parse(*raw: str) -> Result[Vec[int], ValueError]:
>     return (
>         iterator
>         .from_iter(raw)
>         .map(int)
>         .try_into(Vec[int].from_iter, ValueError)
>     )
>
> assert parse("1", "2") == Ok(Vec(1, 2))
> assert parse("1", "foo").is_err()
> ```

## `Tap`

Bases: `Protocol`

```

              flowchart TD
              pyochain.mixins.Tap[Tap]

              

              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Mixin class providing the [`tap`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Tap.tap> "            tap[**P](func: Callable[Concatenate[Self, P], object], *args: P.args, **kwargs: P.kwargs) -> Self") method.

Methods:

| Name | Description |
| --- | --- |
| `tap` | Pass `Self` to **func**, call it, and return `Self` to continue chaining. |

### `tap[**P](func: Callable[Concatenate[Self, P], object], *args: P.args, **kwargs: P.kwargs) -> Self`

Pass `Self` to **func**, call it, and return `Self` to continue chaining.

This method is very useful for debugging or passing the instance to other functions for side effects (debugging, IO operations, logging, etc.), without breaking the fluent method chaining.

The return type *assume* that **func** does not modify the instance, and that it returns `None` or any other value that is not used.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[Self, P], object]` | Function to apply to the instance for side effects. | *required* |
| `*args` | `P.args` | Positional arguments to pass to **func**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **func**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The instance itself, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> v = Vec()
>
> x = Seq(1, 2, 3, 4).tap(v.extend).last()
>
> assert v == Vec(1, 2, 3, 4)
> assert x == 4
> ```

## `Fluent`

Bases: `Pipe`, `Tap`, `Protocol`

```

              flowchart TD
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Mixin class providing [`pipe`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.pipe> "            pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R"), [`try_into`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.try_into> "            try_into[R, E: BaseException](func: Callable[[Self], R], *exceptions: type[E]) -> Result[R, E]") and [`tap`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Tap.tap> "            tap[**P](func: Callable[Concatenate[Self, P], object], *args: P.args, **kwargs: P.kwargs) -> Self") methods for fluent chaining.

## `Checkable`

Bases: `Protocol`

```

              flowchart TD
              pyochain.mixins.Checkable[Checkable]

              

              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

Mixin class providing conditional chaining methods based on truthiness.

This class provides methods inspired by Rust's `bool` type for conditional execution and wrapping in [`Option`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") or [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") types.

All methods evaluate the instance's truthiness to determine their behavior.

Truthiness being determined by:

- `__bool__()` if defined
- otherwise by `__len__()` if defined (returning `False` if length is 0)
- otherwise all instances are truthy (Python's default behavior).

This can be very handy to cover the common pattern of checking if a collection is empty or not.

You can then explicitly handle each situation with `Option` or `Result` types, without breaking the fluent method chaining.

> [!TIP]
>
> This class is compiled in Rust with Pyo3 bindings.
>
> This means that even pure Python classes inheriting from `Checkable` can call these methods with builtin-like performance.

> [!NOTE]
>
> **Example**
>
> Pyochain collections can efficiently check for emptiness and execute code conditionally natively.
>
> ```
> assert Seq(1, 2, 3).then(sum) == Some(6)
> assert Seq().then(sum).is_none()
> ```
>
> This can also be extended to any type, not just collections.
>
> ```
> from pyochain.mixins import Checkable
>
> class MyString(str, Checkable): ...
>
> assert MyString("hello").then(lambda s: s.upper()) == Some("HELLO")
> assert MyString("").then(lambda s: s.upper()).is_none()
> ```
>
> This means that you can handle complex business logic in the same way.
>
> ```
> from dataclasses import dataclass
>
> @dataclass(slots=True)
> class User(Checkable):
>     name: str
>     is_active: bool
>     age: int
>     def __bool__(self) -> bool:
>         return self.is_active and self.age >= 18
>
>     def describe(self) -> str:
>         return f"{self.name} is an active adult"
>
> alice = User("Alice", is_active=True, age=30).then(User.describe)
> bob = (
>     User("Bob", is_active=False, age=24)
>     .then(User.describe)
>     .ok_or("Expected an active adult user")
>     .map_err(ValueError)
> )
> assert alice == Some("Alice is an active adult")
> assert (
>     bob.map_err(repr).unwrap_err()
>     == "ValueError('Expected an active adult user')"
> )
> ```

Methods:

| Name | Description |
| --- | --- |
| `then` | Wrap `Self` in an [`Option[R]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] \| Null[T]") based on its truthiness. |
| `then_some` | Wraps `Self` in an [`Option[Self]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] \| Null[T]") based on its truthiness. |
| `ok_or` | Wrap `Self` in a [`Result[Self, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") based on its truthiness. |
| `err_or` | Wrap `Self` in a [`Result[T, Self]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") based on its truthiness. |
| `ok_or_else` | Wrap `Self` in a [`Result[Self, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") based on its truthiness. |
| `err_or_else` | Wrap `Self` in a [`Result[T, Self]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") based on its truthiness. |

### `then[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> Option[R]`

Wrap `Self` in an [`Option[R]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") based on its truthiness.

`R` being the return type of **func**.

The function is only called if `Self` evaluates to `True` (lazy evaluation).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[Self, P], R]` | A callable that returns the value to wrap in Some. | *required* |
| `*args` | `P.args` | Positional arguments to pass to **func**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **func**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | `Some(R)` if self is truthy, [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> assert Seq(1, 2, 3).then(lambda s: s.iter().sum()) == Some(6)
> assert Seq().then(lambda s: s.iter().sum()).is_none()
> ```

### `then_some() -> Option[Self]`

Wraps `Self` in an [`Option[Self]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.Option> "            Option[T] = Some[T] | Null[T]") based on its truthiness.

Returns:

| Type | Description |
| --- | --- |
| `Option[Self]` | `Some(self)` if self is truthy, [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/index.md#pyochain.option.NONE> "            NONE: Final[Null[Never]] = ...           module-attribute   ") otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> data = Seq(1, 2, 3)
>
> assert data.then_some() == Some(data)
> assert Seq().then_some().is_none()
> ```

### `ok_or[E](err: E) -> Result[Self, E]`

Wrap `Self` in a [`Result[Self, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") based on its truthiness.

This method is the inverse of [`err_or`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Checkable.err_or> "            err_or[T](ok: T) -> Result[T, Self]").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `err` | `E` | The error value to wrap in Err if self is falsy. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[Self, E]` | `Ok(self)` if self is truthy, `Err(err)` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> data = Seq(1, 2, 3)
> msg = "empty"
>
> assert data.ok_or(msg).unwrap() == data
> assert Seq().ok_or(msg).unwrap_err() == msg
> ```

### `err_or[T](ok: T) -> Result[T, Self]`

Wrap `Self` in a [`Result[T, Self]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") based on its truthiness.

This method is the inverse of [`ok_or`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Checkable.ok_or> "            ok_or[E](err: E) -> Result[Self, E]").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `ok` | `T` | The ok value to wrap in Ok if self is falsy. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, Self]` | `Ok(ok)` if self is truthy, `Err(self)` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> msg = "should be empty"
> data = Seq(1, 2, 3)
>
> assert data.err_or(msg).unwrap_err() == data
> assert Seq().err_or(msg).unwrap() == msg
> ```

### `ok_or_else[**P, E](func: Callable[Concatenate[Self, P], E], *args: P.args, **kwargs: P.kwargs) -> Result[Self, E]`

Wrap `Self` in a [`Result[Self, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") based on its truthiness.

`E` being the return type of **func**.

The function is only called if self evaluates to False.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[Self, P], E]` | A callable that returns the error value to wrap in Err. | *required* |
| `*args` | `P.args` | Positional arguments to pass to the function. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to the function. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[Self, E]` | Ok(self) if self is truthy, Err(f(...)) otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> data = Seq(1, 2, 3)
> msg = "empty seq"
>
> assert data.ok_or_else(lambda s: msg).unwrap() == data
> assert Seq().ok_or_else(lambda s: msg).unwrap_err() == msg
> ```

### `err_or_else[**P, T](func: Callable[Concatenate[Self, P], T], *args: P.args, **kwargs: P.kwargs) -> Result[T, Self]`

Wrap `Self` in a [`Result[T, Self]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") based on its truthiness.

`T` being the return type of **func**.

The function is only called if self evaluates to False.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[Self, P], T]` | A callable that returns the error value to wrap in Err. | *required* |
| `*args` | `P.args` | Positional arguments to pass to the function. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to the function. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, Self]` | Ok(f(...)) if self is falsy, Err(self) otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> msg = "should be empty"
>
> data = Seq(1, 2, 3)
>
> assert data.err_or_else(lambda s: msg).unwrap_err() == data
> assert Seq().err_or_else(lambda s: msg).unwrap() == msg
> ```
