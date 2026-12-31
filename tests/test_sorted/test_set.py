from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from operator import eq, ge, le, neg
from typing import TYPE_CHECKING

import pytest

from pyochain import iterator
from pyochain.builtins import Range
from pyochain.collections.sorted import SortedKeySet, SortedSet

from ._utils import SET_CLASSES, SORTED_SET_CLS

if TYPE_CHECKING:
    from collections.abc import Callable

    import sortedcontainers as sc
    from _pytest.mark import ParameterSet

    from pyochain.collections.sorted import BaseSortedSet
    from tests.test_sorted._utils import AnySet

type UpdateFn1[T] = Callable[[SortedSet[int], Iterable[int]], T]
type PyUpdateFn1[T] = Callable[[set[int], Iterable[int]], T]
type SortedSetFactory = Callable[[], BaseSortedSet[int]]
DATA = Range(5)
PY_EMPTY = set[int]()
PY_DATA_SET = set[int](DATA)
DATA_SET = SortedSet(DATA)
DATA_KEY_SET = SortedKeySet(neg, DATA)


@pytest.mark.parametrize("data", (DATA_SET, DATA_KEY_SET))
def test_set_bisect(data: BaseSortedSet[int]) -> None:
    assert data.bisect_left(2) == 2
    assert data.bisect_right(2) == 3


@pytest.mark.parametrize(
    ("data", "expected"),
    ((DATA_SET, DATA), (DATA_KEY_SET, Range(4, -1, -1))),
)
def test_sequence_methods(data: BaseSortedSet[int], expected: Range) -> None:
    assert data.first() == expected.first()
    assert data.last() == expected.last()
    assert data.get(1) == expected.get(1)
    assert data.get(5) == expected.get(5)
    assert data.rev().eq(expected.rev())


def _param[T](fn: UpdateFn1[T], expected: T) -> ParameterSet:
    return pytest.param(fn, expected, id=fn.__name__)  # ty: ignore[missing-attribute]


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
    a = DATA_SET.copy()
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
    a = DATA_SET.copy()
    _ = method(a, a)
    assert a == expected


@pytest.mark.parametrize(
    ("method", "expected"),
    (
        _param(SortedSet[int].update, {0, 1, 2, 3, 4, 5, 6}),
        _param(SortedSet[int].difference_update, {0, 1, 2, 4}),
        _param(SortedSet[int].intersection_update, {3}),
        _param(SortedSet[int].symmetric_difference_update, {0, 1, 2, 4, 5, 6}),
    ),
)
def test_mut_reads_self(method: UpdateFn1[object], expected: set[int]) -> None:
    a = DATA_SET.copy()
    _ = method(a, iterator.of(3, 5, 6).filter(lambda x: x == 3 or x not in a))
    assert a == expected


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
    # pyrefly: ignore[unsupported-operation]
    assert into((1, 2)) - cls((1,)) == {2}  # zuban: ignore[operator]  # pyright: ignore[reportOperatorIssue]  # ty: ignore[unsupported-operator]
