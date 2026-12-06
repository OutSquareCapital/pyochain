from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import pytest

from pyochain import Range
from pyochain.collections import SortedList

from ._utils import LIST_CLASSES, SORTED_CLS, List

if TYPE_CHECKING:
    from collections.abc import Callable

    import sortedcontainers as sc


def test_init_err() -> None:
    with pytest.raises(TypeError):
        _ = SortedList((object(), object()))  # pyright: ignore[reportArgumentType, reportUnknownVariableType]


@LIST_CLASSES
def test_mul_overflow(cls: type[List]) -> None:
    with pytest.raises(MemoryError):
        _ = cls((1, 2, 3, 4)) * (2**62)


class _RaisingLt:
    """Raises from `__lt__` once `limit` comparisons were made."""

    calls: int = 0
    limit: int = 0

    def __init__(self, value: int) -> None:
        self.value: int = value

    def __lt__(self, other: _RaisingLt) -> bool:
        _RaisingLt.calls += 1
        if _RaisingLt.calls > _RaisingLt.limit:
            msg = "lt"
            raise ValueError(msg)
        return self.value < other.value


class _MutatingLt:
    """Appends to `target` from `__lt__`, once, if it was set."""

    target: SortedList[_MutatingLt] | None = None

    def __init__(self, value: int) -> None:
        self.value: int = value

    def __lt__(self, other: _MutatingLt) -> bool:
        target, _MutatingLt.target = _MutatingLt.target, None
        if target is not None:
            target.append(_MutatingLt(self.value))
        return self.value < other.value


@pytest.mark.parametrize(
    "op",
    (
        pytest.param(SortedList[_MutatingLt].append, id="append"),
        pytest.param(SortedList[_MutatingLt].bisect_left, id="bisect_left"),
        pytest.param(SortedList[_MutatingLt].index, id="index"),
    ),
)
def test_mutation_during_op(
    op: Callable[[SortedList[_MutatingLt], _MutatingLt], object],
) -> None:
    """Modifying the list from `__lt__` while an operation on it is running raises a `RuntimeError`."""
    sl = Range(0, 100).iter().map(_MutatingLt).collect(SortedList)
    _MutatingLt.target = sl
    with pytest.raises(RuntimeError):
        _ = op(sl, _MutatingLt(50))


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
