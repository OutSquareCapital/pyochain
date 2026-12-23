from collections.abc import Container

from pyochain.abc import PyoContainer

from . import checks
from ._utils import CanFail, ImplContainer


# pyrefly: ignore [implicit-abstract-class]
class _PyFail(Container[int]): ...  # pyright: ignore[reportImplicitAbstractClass]


class _PyOk(ImplContainer, Container[int]): ...


# pyrefly: ignore [implicit-abstract-class]
class _PyoFail(CanFail, PyoContainer[int]): ...  # pyright: ignore[reportImplicitAbstractClass]


class _PyoOk(ImplContainer, PyoContainer[int]): ...


def test_container() -> None:
    checks.init_fail(_PyFail)
    checks.contains_fail(_PyoFail.new())
    assert 1 in _PyOk()
    assert 1 in _PyoOk()
