"""Decorators to convert the input, the output and the exceptions of a function."""

from collections.abc import Callable
from typing import Concatenate, Self, final

from pyochain.result import Result

@final
class Catch[E: BaseException]:
    """Decorator returning a [`Result`][] instead of raising the given exceptions.

    Any other exception is raised as usual.

    Args:
        *exceptions (type[E]): The exceptions to catch.

    Example:
        ```python
        from pyochain.decorators import Catch

        @Catch(ZeroDivisionError)
        def div(x: int, y: int) -> float:
            return x / y

        assert div(1, 2) == Ok(0.5)
        assert div(1, 0).map_err(str) == Err("division by zero")
        ```
        When stacked with other decorators, `Catch` handles the exceptions raised by everything below it.
        ```python
        from datetime import date

        import pytest

        from pyochain.decorators import From

        from_iso_format = From(date.fromisoformat)
        value_error = Catch(ValueError)

        @value_error
        @from_iso_format
        def is_weekend(day: date) -> bool:
            return day.weekday() >= 5

        @from_iso_format
        @value_error
        def birthday(birth: date, year: int) -> date:
            return birth.replace(year=year)

        # `Catch` is above `From`: it also catches the errors of `date.fromisoformat`
        assert is_weekend("26/12/2026").is_err()

        # `Catch` is below `From`: it only catches the errors of `birth.replace`
        assert birthday("2000-02-29", 2026).is_err()
        # `date.fromisoformat` fails before `Catch` is called
        with pytest.raises(ValueError):
            birthday("29/02/2000", 2026)
        ```
    """
    def __new__(cls, *exceptions: type[E]) -> Self: ...
    def __call__[**P, R](self, f: Callable[P, R], /) -> Callable[P, Result[R, E]]:
        """Decorate **f**.

        Args:
            f (Callable[P, R]): The function to decorate.

        Returns:
            Callable[P, Result[R, E]]: A function returning `Ok(R)`, or `Err(E)` if one of the exceptions is raised.

        Example:
            ```python
            from dataclasses import dataclass

            from pyochain.decorators import Catch

            @dataclass
            class Shop:
                prices: Dict[str, int]

                @Catch(KeyError)
                def price(self, name: str) -> int:
                    return self.prices[name]

            shop = Shop(Dict(apple=2))
            assert shop.price("apple") == Ok(2)
            assert shop.price("pear").is_err()
            ```
        """

@final
class Into[R, R1]:
    """Decorator converting the return value of a function.

    Args:
        func (Callable[[R], R1]): The function converting the return value.

    Example:
        ```python
        from collections.abc import Iterator

        from pyochain.decorators import Into

        @Into(Seq[int].from_iter)
        def fibonacci(limit: int) -> Iterator[int]:
            a, b = 0, 1
            while a < limit:
                yield a
                a, b = b, a + b

        assert fibonacci(10) == Seq(0, 1, 1, 2, 3, 5, 8)
        ```
    """
    def __new__(cls, func: Callable[[R], R1]) -> Self: ...
    def __call__[**P](self, f: Callable[P, R], /) -> Callable[P, R1]:
        """Decorate **f**.

        Args:
            f (Callable[P, R]): The function to decorate.

        Returns:
            Callable[P, R1]: A function with the same parameters, returning the converted value.

        Example:
            ```python
            from pyochain.decorators import Into

            @Into(" ".join)
            def full_name(first: str, last: str) -> tuple[str, str]:
                return first.capitalize(), last.upper()

            assert full_name("ada", last="lovelace") == "Ada LOVELACE"
            ```
        """

@final
class From[T, U]:
    """Decorator converting the first argument of a function.

    The first argument becomes positional-only.

    Args:
        conv (Callable[Concatenate[T, P], U]): The function converting the first argument.
        *args (P.args): Additional positional arguments to pass to **conv**.
        **kwargs (P.kwargs): Additional keyword arguments to pass to **conv**.

    Tip:
        The first argument of a method is `self`.

        To convert the argument of a method, use a `staticmethod`.

    Example:
        ```python
        from datetime import date

        from pyochain.decorators import From

        @From(date.fromisoformat)
        def is_weekend(day: date) -> bool:
            return day.weekday() >= 5

        assert is_weekend("2026-12-26")
        assert not is_weekend("2026-12-28")
        ```
        Additional arguments are passed to **conv**.
        ```python
        @From(int, base=16)
        def rgb(color: int) -> tuple[int, int, int]:
            return color >> 16, color >> 8 & 0xFF, color & 0xFF

        assert rgb("ff8000") == (255, 128, 0)
        ```
    """
    def __new__[**P](
        cls,
        conv: Callable[Concatenate[T, P], U],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Self: ...
    def __call__[**P, R](
        self, f: Callable[Concatenate[U, P], R], /
    ) -> Callable[Concatenate[T, P], R]:
        """Decorate **f**.

        Args:
            f (Callable[Concatenate[U, P], R]): The function to decorate.

        Returns:
            Callable[Concatenate[T, P], R]: A function accepting the unconverted value as its first argument.

        Example:
            ```python
            from datetime import date, timedelta

            from pyochain.decorators import From

            @From(date.fromisoformat)
            def add_days(day: date, days: int) -> date:
                return day + timedelta(days)

            assert add_days("2026-12-25", days=7) == date(2027, 1, 1)
            ```
        """

__all__ = ["Catch", "From", "Into"]
