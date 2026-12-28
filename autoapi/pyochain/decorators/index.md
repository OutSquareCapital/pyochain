# `pyochain.decorators`

Decorators to convert the input, the output and the exceptions of a function.

Classes:

| Name | Description |
| --- | --- |
| `Catch` | Decorator returning a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") instead of raising the given exceptions. |
| `Into` | Decorator converting the return value of a function. |
| `From` | Decorator converting the first argument of a function. |

## `Catch[E: BaseException]`

Decorator returning a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/index.md#pyochain.result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") instead of raising the given exceptions.

Any other exception is raised as usual.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*exceptions` | `type[E]` | The exceptions to catch. | `()` |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.decorators import Catch
>
> @Catch(ZeroDivisionError)
> def div(x: int, y: int) -> float:
>     return x / y
>
> assert div(1, 2) == Ok(0.5)
> assert div(1, 0).map_err(str) == Err("division by zero")
> ```
>
> When stacked with other decorators, `Catch` handles the exceptions raised by everything below it.
>
> ```
> from datetime import date
>
> import pytest
>
> from pyochain.decorators import From
>
> from_iso_format = From(date.fromisoformat)
> value_error = Catch(ValueError)
>
> @value_error
> @from_iso_format
> def is_weekend(day: date) -> bool:
>     return day.weekday() >= 5
>
> @from_iso_format
> @value_error
> def birthday(birth: date, year: int) -> date:
>     return birth.replace(year=year)
>
> # `Catch` is above `From`: it also catches the errors of `date.fromisoformat`
> assert is_weekend("26/12/2026").is_err()
>
> # `Catch` is below `From`: it only catches the errors of `birth.replace`
> assert birthday("2000-02-29", 2026).is_err()
> # `date.fromisoformat` fails before `Catch` is called
> with pytest.raises(ValueError):
>     birthday("29/02/2000", 2026)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__call__` | Decorate **f**. |

### `__call__[**P, R](f: Callable[P, R]) -> Callable[P, Result[R, E]]`

Decorate **f**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[P, R]` | The function to decorate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Callable[P, Result[R, E]]` | A function returning `Ok(R)`, or `Err(E)` if one of the exceptions is raised. |

> [!NOTE]
>
> **Example**
>
> ```
> from dataclasses import dataclass
>
> from pyochain.decorators import Catch
>
> @dataclass
> class Shop:
>     prices: Dict[str, int]
>
>     @Catch(KeyError)
>     def price(self, name: str) -> int:
>         return self.prices[name]
>
> shop = Shop(Dict(apple=2))
> assert shop.price("apple") == Ok(2)
> assert shop.price("pear").is_err()
> ```

## `Into[R, R1]`

Decorator converting the return value of a function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[R], R1]` | The function converting the return value. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from collections.abc import Iterator
>
> from pyochain.decorators import Into
>
> @Into(Seq[int].from_iter)
> def fibonacci(limit: int) -> Iterator[int]:
>     a, b = 0, 1
>     while a < limit:
>         yield a
>         a, b = b, a + b
>
> assert fibonacci(10) == Seq(0, 1, 1, 2, 3, 5, 8)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__call__` | Decorate **f**. |

### `__call__[**P](f: Callable[P, R]) -> Callable[P, R1]`

Decorate **f**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[P, R]` | The function to decorate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Callable[P, R1]` | A function with the same parameters, returning the converted value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.decorators import Into
>
> @Into(" ".join)
> def full_name(first: str, last: str) -> tuple[str, str]:
>     return first.capitalize(), last.upper()
>
> assert full_name("ada", last="lovelace") == "Ada LOVELACE"
> ```

## `From[T, U]`

Decorator converting the first argument of a function.

The first argument becomes positional-only.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `conv` | `Callable[Concatenate[T, P], U]` | The function converting the first argument. | *required* |
| `*args` | `args` | Additional positional arguments to pass to **conv**. | `()` |
| `**kwargs` | `kwargs` | Additional keyword arguments to pass to **conv**. | `{}` |

> [!TIP]
>
> The first argument of a method is `self`.
>
> To convert the argument of a method, use a `staticmethod`.

> [!NOTE]
>
> **Example**
>
> ```
> from datetime import date
>
> from pyochain.decorators import From
>
> @From(date.fromisoformat)
> def is_weekend(day: date) -> bool:
>     return day.weekday() >= 5
>
> assert is_weekend("2026-12-26")
> assert not is_weekend("2026-12-28")
> ```
>
> Additional arguments are passed to **conv**.
>
> ```
> @From(int, base=16)
> def rgb(color: int) -> tuple[int, int, int]:
>     return color >> 16, color >> 8 & 0xFF, color & 0xFF
>
> assert rgb("ff8000") == (255, 128, 0)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__call__` | Decorate **f**. |

### `__call__[**P, R](f: Callable[Concatenate[U, P], R]) -> Callable[Concatenate[T, P], R]`

Decorate **f**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[U, P], R]` | The function to decorate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Callable[Concatenate[T, P], R]` | A function accepting the unconverted value as its first argument. |

> [!NOTE]
>
> **Example**
>
> ```
> from datetime import date, timedelta
>
> from pyochain.decorators import From
>
> @From(date.fromisoformat)
> def add_days(day: date, days: int) -> date:
>     return day + timedelta(days)
>
> assert add_days("2026-12-25", days=7) == date(2027, 1, 1)
> ```
