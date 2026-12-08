from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from operator import neg
from typing import TYPE_CHECKING

import pytest
from sortedcontainers import SortedSet as PySortedSet

from pyochain import Iter, Range
from pyochain.collections import SortedKeySet, SortedSet

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _pytest.mark import ParameterSet

    from pyochain.collections._sorted import BaseSortedSet
    from tests.test_sorted._utils import AnySet

type UpdateFn1[T] = Callable[[SortedSet[int], Iterable[int]], T]
type PyUpdateFn1[*A, T] = Callable[[set[int], *A], T]
type UpdateVarFn[*A, T] = Callable[[SortedSet[int], *A], T]
type SortedSetFactory = Callable[[], BaseSortedSet[int]]
DATA = Range(5)
PY_EMPTY = set[int]()
PY_DATA_SET = set[int](DATA)
DATA_SET = SortedSet(DATA)
DATA_KEY_SET = SortedKeySet(neg, DATA)


@pytest.mark.parametrize("data", (DATA_SET, SortedKeySet(neg, DATA)))
def test_set_bisect(data: BaseSortedSet[int]) -> None:
    assert data.bisect_left(2) == 2
    assert data.bisect_right(2) == 3


def _param[T](fn: UpdateFn1[T], expected: T) -> ParameterSet:
    return pytest.param(fn, expected, id=fn.__name__)


def _param1[T](fn: UpdateFn1[T], pyfn: PyUpdateFn1[Iterable[int], T]) -> ParameterSet:
    return pytest.param(fn, pyfn, id=fn.__name__)


@pytest.mark.parametrize(
    ("method", "expected"),
    (
        _param(SortedSet[int].difference, PY_EMPTY),
        _param(SortedSet[int].__sub__, PY_EMPTY),
        _param(SortedSet[int].symmetric_difference, PY_EMPTY),
        _param(SortedSet[int].__xor__, PY_EMPTY),
        _param(SortedSet[int].union, PY_DATA_SET),
        _param(SortedSet[int].__or__, PY_DATA_SET),
        _param(SortedSet[int].intersection, PY_DATA_SET),
        _param(SortedSet[int].__and__, PY_DATA_SET),
        _param(SortedSet[int].is_disjoint, False),
        _param(SortedSet[int].is_subset, True),
        _param(SortedSet[int].is_superset, True),
    ),
)
def test_deadlock(
    method: UpdateFn1[AbstractSet[int]], expected: AbstractSet[int]
) -> None:
    a = SortedSet(DATA)
    assert method(a, a) == expected


@pytest.mark.parametrize(
    ("method", "expected"),
    (
        _param(SortedSet[int].difference_update, PY_EMPTY),
        _param(SortedSet[int].__isub__, PY_EMPTY),
        _param(SortedSet[int].symmetric_difference_update, PY_EMPTY),
        _param(SortedSet[int].__ixor__, PY_EMPTY),
        _param(SortedSet[int].update, PY_DATA_SET),
        _param(SortedSet[int].__ior__, PY_DATA_SET),
        _param(SortedSet[int].intersection_update, PY_DATA_SET),
        _param(SortedSet[int].__iand__, PY_DATA_SET),
    ),
)
def test_deadlock_mut[T](method: UpdateFn1[object], expected: object) -> None:
    a = SortedSet(DATA)
    _ = method(a, a)
    assert a == expected


@pytest.mark.parametrize(
    ("method", "pymethod"),
    (
        _param1(SortedSet[int].update, set[int].update),
        _param1(SortedSet[int].difference_update, set[int].difference_update),
        _param1(SortedSet[int].intersection_update, set[int].intersection_update),
        _param1(
            SortedSet[int].symmetric_difference_update,
            set[int].symmetric_difference_update,
        ),
    ),
)
def test_mut_reads_self(
    method: UpdateFn1[object], pymethod: PyUpdateFn1[Iterable[int], object]
) -> None:
    a = SortedSet(DATA)
    b = PY_DATA_SET.copy()
    _ = method(a, _reads(a))
    _ = pymethod(b, _reads(b))
    assert a == b


@pytest.mark.parametrize(
    ("method", "pymethod"),
    (
        _param1(SortedSet[int].update, set[int].update),
        _param1(SortedSet[int].difference_update, set[int].difference_update),
        _param1(SortedSet[int].intersection_update, set[int].intersection_update),
    ),
)
def test_mut_many_reads_self(
    method: UpdateVarFn[Iterable[int], Iterable[int], object],
    pymethod: PyUpdateFn1[Iterable[int], Iterable[int], object],
) -> None:
    a = SortedSet(DATA)
    b = PY_DATA_SET.copy()
    _ = method(a, DATA, _reads(a))
    _ = pymethod(b, DATA, _reads(b))
    assert a == b


def _reads(s: AbstractSet[int]) -> Iterator[int]:
    return Iter((3, 5, 6)).filter(lambda x: x == 3 or x not in s)


@pytest.mark.parametrize(
    ("method", "pymethod"),
    (
        _param1(SortedSet[int].difference, set[int].difference),
        _param1(SortedSet[int].union, set[int].union),
        _param1(SortedSet[int].intersection, set[int].intersection),
    ),
)
def test_empty(
    method: UpdateVarFn[AbstractSet[int]], pymethod: PyUpdateFn1[AbstractSet[int]]
) -> None:
    a = SortedSet(DATA)
    assert set(method(a)) == pymethod(PY_DATA_SET.copy())


@pytest.mark.parametrize(
    ("method", "pymethod"),
    (
        _param1(SortedSet[int].difference_update, set[int].difference_update),
        _param1(SortedSet[int].update, set[int].update),
        _param1(SortedSet[int].intersection_update, set[int].intersection_update),
    ),
)
def test_empty_mut[T](
    method: UpdateVarFn[object], pymethod: PyUpdateFn1[object]
) -> None:
    a = SortedSet(DATA)
    b = PY_DATA_SET.copy()
    _ = method(a)
    _ = pymethod(b)
    assert a == b


@pytest.mark.parametrize(
    "cls",
    (
        pytest.param(set, id="std"),
        pytest.param(SortedSet, id="pyochain"),
        pytest.param(PySortedSet, id="sortedcontainers"),
    ),
)
def test_remove_and_iter(cls: type[AnySet]) -> None:
    """`sortedcontainers` issue # 36.

    https://github.com/grantjenks/python-sortedcontainers/issues/36"""

    match cls([1, 2, 3, 4, 5, 6]):
        case set() as pyset:
            with pytest.raises(RuntimeError):
                _iter_remove(pyset)
        case sortedset:
            _iter_remove(sortedset)
            assert tuple(sortedset) == (2, 4, 6)


def _iter_remove(anyset: AnySet) -> None:
    for i in anyset:
        anyset.remove(i)  # ruff: ignore[loop-iterator-mutation]
