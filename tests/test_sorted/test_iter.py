from __future__ import annotations

import multiprocessing

import pytest
import sortedcontainers as sc

from pyochain import iterator
from pyochain.builtins import Range, Seq
from pyochain.collections import sorted as pyosc

from ._utils import (
    DICT_CLS,
    INTO_ITER_PARAMS,
    LIST_CLASSES,
    LOAD,
    SET_CLS,
    AnySet,
    IntoIter,
    List,
    SortedDict,
    assert_stop_iter,
    update_list,
)


def test_iterator_pointer() -> None:
    """Can crash if we don't correctly handle references with unsafe impls.

    A crash kills the pytest process silently, hence the child process.
    """
    proc = multiprocessing.Process(target=_consume_orphan_iter)
    proc.start()
    proc.join()
    assert proc.exitcode == 0


def _consume_orphan_iter() -> None:
    _ = Range(10).pipe(pyosc.SortedList).iter().collect(list)


@LIST_CLASSES
@INTO_ITER_PARAMS
def test_pop[T: List](cls: type[T], into_iter: IntoIter[T]) -> None:
    data = Seq(1, 2, 3, 4, 5)
    sl = cls(data)
    it = into_iter(sl)
    elem = next(it)
    assert elem == data[0] or elem == data[-1]
    for _ in range(data.len() - 1):
        _ = sl.pop()
    assert_stop_iter(it)


@LIST_CLASSES
def test_add_after_last_consumed[T: List](cls: type[T]) -> None:
    stop = 10
    sl = cls(range(stop))
    it = iterator.from_iter(sl)
    _ = it.take(stop).last()
    update_list(sl, [stop])
    assert next(it) == stop
    assert_stop_iter(it)


@LIST_CLASSES
def test_remove_consumed_in_chunk[T: List](cls: type[T]) -> None:
    stop = LOAD * 2
    sl = cls(range(stop))
    it = iterator.from_iter(sl)
    _ = it.take(LOAD - 1).last()
    sl.remove(0)
    assert tuple(it) == tuple(range(LOAD, stop))


@pytest.mark.parametrize("cls", (*DICT_CLS, *SET_CLS))
def test_remove_and_iter(cls: type[SortedDict | AnySet]) -> None:
    """`sortedcontainers` issues # 36 and # 141.

    https://github.com/grantjenks/python-sortedcontainers/issues/36
    https://github.com/grantjenks/python-sortedcontainers/issues/141"""
    c = cls()
    update_list(c, Range(1, 7))
    match c:
        case pyosc.SortedDict() | sc.SortedDict() | pyosc.SortedSet() | sc.SortedSet():
            _iter_remove(c)
            assert tuple(c) == (2, 4, 6)
        case _:
            with pytest.raises(RuntimeError):
                _iter_remove(c)


def _iter_remove(c: SortedDict | AnySet) -> None:
    for x in c:
        match c:
            case set() | pyosc.SortedSet() | sc.SortedSet():
                c.remove(x)  # ruff: ignore[loop-iterator-mutation]
            case _:
                del c[x]  # ruff: ignore[loop-iterator-mutation]


@LIST_CLASSES
def test_remove_far_chunk_rev[T: List](cls: type[T]) -> None:
    start = LOAD * 2
    sl = cls(range(start))
    it = reversed(sl)
    _ = iterator.from_iter(it).take(LOAD).last()
    for value in range(LOAD):
        sl.remove(value)
    assert tuple(it) == tuple(range(start - 1, LOAD - 1, -1))
