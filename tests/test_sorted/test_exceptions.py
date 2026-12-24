from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self

import pytest

from pyochain.builtins import Range
from pyochain.collections.sorted import SortedList

from ._utils import LIST_CLASSES, SORTED_CLS, List

if TYPE_CHECKING:
    import sortedcontainers as sc


def test_init_err() -> None:
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = SortedList((object(), object()))  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportUnknownVariableType]  # ty: ignore[invalid-argument-type]


@LIST_CLASSES
def test_mul_overflow(cls: type[List]) -> None:
    with pytest.raises(MemoryError):
        _ = cls((1, 2, 3, 4)) * (2**62)


class _RaisingLt:
    """Raises from `__lt__` once `limit` comparisons were made."""

    calls: ClassVar[int] = 0
    limit: ClassVar[int] = 0

    def __init__(self, value: int) -> None:
        self.value: int = value

    def __lt__(self, other: _RaisingLt) -> bool:
        _RaisingLt.calls += 1
        if _RaisingLt.calls > _RaisingLt.limit:
            msg = "lt"
            raise ValueError(msg)
        return self.value < other.value


def test_recursive_repr() -> None:
    """The `repr` of an item can call `repr` on the list containing it (issue #119)."""

    @dataclass(slots=True)
    class Owned:
        """Holds a reference to the list containing it, like the items of issue #119."""

        value: int
        owner: SortedList[Owned] | None = None

        def __lt__(self, other: Self) -> bool:
            return self.value < other.value

    sl = SortedList[Owned]()
    sl.append(Owned(1))
    sl.append(Owned(2, sl))
    assert "..." in repr(sl)


@pytest.mark.parametrize("cls", SORTED_CLS)
def test_init_lt_err(
    cls: type[SortedList[_RaisingLt] | sc.SortedList[_RaisingLt]],
) -> None:
    """The first error of `__lt__` is raised, whatever the comparisons the sort still had to do."""
    _RaisingLt.calls, _RaisingLt.limit = 0, 15
    with pytest.raises(ValueError, match="lt"):
        _ = Range(0, 21).iter().map(lambda i: _RaisingLt((i * 7919) % 503)).pipe(cls)
