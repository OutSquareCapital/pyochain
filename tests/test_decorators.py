from __future__ import annotations

from dataclasses import dataclass
from inspect import unwrap
from typing import TYPE_CHECKING, Never

import pytest

from pyochain.decorators import Catch, From, Into

if TYPE_CHECKING:
    from collections.abc import Callable


def parse(raw: str, base: int = 10) -> int:
    return int(raw, base)


def inverse(n: int, scale: float = 1) -> float:
    """Divide `scale` by `n`."""
    return scale / n


@dataclass(slots=True)
class Shop:
    price: int

    @staticmethod
    @From(parse)
    def discount(price: int) -> float:
        return price / 2

    @Catch(ZeroDivisionError)
    def share(self, buyers: int) -> float:
        return self.price / buyers

    @Into(str)
    def label(self, currency: str) -> Seq[str]:
        return Seq(str(self.price), currency)

    def buy(self, quantity: int) -> int:
        return self.price * quantity


SHOP = Shop(10)


def test_catch() -> None:
    caught = Catch(ZeroDivisionError, TypeError)(inverse)
    assert caught(2) == Ok(0.5)
    assert caught(2, scale=4) == Ok(2)
    assert isinstance(caught(0).unwrap_err(), ZeroDivisionError)


def test_catch_subclass() -> None:
    assert isinstance(
        Catch(ArithmeticError)(inverse)(0).unwrap_err(), ZeroDivisionError
    )


def test_catch_other_exceptions_are_raised() -> None:
    with pytest.raises(ZeroDivisionError):
        _ = Catch(ValueError)(inverse)(0)


def test_catch_without_exceptions() -> None:
    with pytest.raises(ZeroDivisionError):
        _ = Catch[Never]()(inverse)(0)


def test_into() -> None:
    assert Into(str)(inverse)(2, scale=4) == "2.0"
    assert Into(Vec[str].from_iter)(Seq[str])("a", "b") == Vec("a", "b")


def test_from() -> None:
    assert From(parse)(inverse)("1") == 1
    assert From(parse)(inverse)("2", 4) == 2
    assert From(parse)(inverse)("2", scale=4) == 2
    assert From(parse, 16)(inverse)("10", 32) == 2
    assert From(parse, base=16)(inverse)("10", 32) == 2


def test_from_first_argument_is_positional_only() -> None:
    decorated = From(parse)(inverse)
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-count]
        _ = decorated()  # zuban: ignore[call-arg]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-count, unexpected-keyword]
        _ = decorated(n="2")  # zuban: ignore[call-arg]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[missing-argument, unknown-argument]


def test_catch_handles_what_is_below() -> None:
    above = Catch(ValueError, ZeroDivisionError)(From(parse)(inverse))
    assert above("2") == Ok(0.5)
    assert isinstance(above("a").unwrap_err(), ValueError)
    assert isinstance(above("0").unwrap_err(), ZeroDivisionError)

    below = From(parse)(Catch(ValueError, ZeroDivisionError)(inverse))
    assert below("2") == Ok(0.5)
    assert isinstance(below("0").unwrap_err(), ZeroDivisionError)
    with pytest.raises(ValueError, match="invalid literal"):
        _ = below("a")


def test_stacked() -> None:
    decorated = From(parse)(Catch(ZeroDivisionError)(Into(str)(inverse)))
    assert decorated("2") == Ok("0.5")
    assert decorated("0").is_err()


def test_methods() -> None:
    assert SHOP.share(4) == Ok(2.5)
    assert SHOP.share(0).is_err()
    assert Shop.share(SHOP, 4) == Ok(2.5)
    assert SHOP.label("CHF") == "Seq('10', 'CHF')"
    assert SHOP.discount("10") == 5
    assert Shop.discount("10") == 5
    assert From(parse)(SHOP.buy)("3") == 30


@pytest.mark.parametrize(
    "decorated",
    (Catch(ValueError)(inverse), Into(str)(inverse), From(parse)(inverse)),
    ids=["Catch", "Into", "From"],
)
def test_metadata(decorated: Callable[..., object]) -> None:
    assert decorated.__name__ == inverse.__name__
    assert decorated.__doc__ == inverse.__doc__
    assert decorated.__module__ == inverse.__module__
    assert unwrap(decorated) is inverse
