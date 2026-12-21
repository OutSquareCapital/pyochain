from __future__ import annotations

from typing import TYPE_CHECKING

from sortedcontainers import SortedList as PySortedList

from pyochain.builtins import Range
from pyochain.collections.sorted import SortedList
from pyochain.iterators import Iter

from ._utils import (
    BOUNDED_PARAMS,
    LOAD,
    REVERSE_PARAM,
    IterStop,
    List,
    SliceFn,
    assert_stop_iter,
    reset_list,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@REVERSE_PARAM
@BOUNDED_PARAMS
def test_pop[T: List](cls: type[T], f: SliceFn[T], *, reverse: bool) -> None:
    sl = cls(Range(LOAD).iter().map(lambda i: LOAD + i))
    it = f(sl, 0, LOAD * 2, reverse=reverse)
    _ = next(it)
    for _ in range(LOAD - 1):
        _ = sl.pop()
    match sl:
        case PySortedList():
            assert_stop_iter(it, IndexError)
        case _:
            assert_stop_iter(it)


@BOUNDED_PARAMS
def test_remove_below_lower_bound[T: List](cls: type[T], f: SliceFn[T]) -> None:
    remove_range = 2
    stop = LOAD * 3
    sl = cls(range(stop))
    reset_list(sl)
    it = f(sl, LOAD - remove_range, stop, reverse=True)
    for value in range(remove_range):
        sl.remove(value)
    match sl:
        case list():
            assert_stop_iter(it)
        case PySortedList():
            _iter_after_removed_lower_bound(it, IndexError)
        case SortedList():
            _iter_after_removed_lower_bound(it, StopIteration)


def _iter_after_removed_lower_bound(it: Iterator[object], err: IterStop) -> None:
    iterator = Iter(it).skip(LOAD * 2 - 1)
    assert iterator.next().is_some()
    assert_stop_iter(iterator, err)
