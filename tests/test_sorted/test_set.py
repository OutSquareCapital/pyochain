from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from operator import eq, ge, le, neg
from typing import TYPE_CHECKING

import pytest

from pyochain import Iter, Range
from pyochain.collections import SortedKeySet, SortedSet

from ._utils import SET_CLASSES, SORTED_SET_CLS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import sortedcontainers as sc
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


@pytest.mark.skip("deadlock")
@pytest.mark.parametrize(
    ("method", "pymethod"),
    (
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


@pytest.mark.skip("deadlock")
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


@SET_CLASSES
@pytest.mark.parametrize("cmp", (eq, le, ge))
def test_cmp_frozenset(
    cls: type[AnySet], cmp: Callable[[AnySet, frozenset[int]], bool]
) -> None:
    assert cmp(cls((1, 2)), frozenset((1, 2)))


@pytest.mark.parametrize("cls", SORTED_SET_CLS)
@pytest.mark.parametrize("into", (set, frozenset, list, tuple))
def test_rsub(
    cls: type[SortedSet[int] | sc.SortedSet[int]],
    into: Callable[[Iterable[int]], Iterable[int]],
) -> None:
    assert into((1, 2)) - cls((1,)) == {2}  # pyright: ignore[reportOperatorIssue]
