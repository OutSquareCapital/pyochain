from collections.abc import Reversible

from pyochain.abc import PyoReversible

from . import checks
from ._utils import CanFail, ImplRev, assert_iter_eq


# pyrefly: ignore [implicit-abstract-class]
class _PyFail(Reversible[int]): ...  # pyright: ignore[reportImplicitAbstractClass]


class _PyOk(ImplRev, Reversible[int]): ...


# pyrefly: ignore [implicit-abstract-class]
class _PyoFail(CanFail, PyoReversible[int]): ...  # pyright: ignore[reportImplicitAbstractClass]


class _PyoOk(ImplRev, PyoReversible[int]): ...


def test_reversible() -> None:
    checks.init_fail(_PyFail)
    checks.reversed_fail(_PyoFail.new())
    assert_iter_eq(reversed(_PyOk()), reversed(_PyoOk()))
