from __future__ import annotations

import pytest
import sortedcontainers as sc

from pyochain import Iter, Range
from pyochain.collections import SortedKeyList, SortedList
from pyochain.collections._sorted import check_sorted_key_list, check_sorted_list  # ruff: ignore[import-private-name]

from ._utils import (
    DICT_CLS,
    LIST_CLASSES,
    LIST_CLS,
    SET_CLS,
    SORTED_CLS,
    AnySet,
    Dict,
    List,
    reset_list,
    update_list,
)


@LIST_CLASSES
def test_mut_empty_collection(cls: type[List]) -> None:
    x = cls()
    # On a slice, it's a no-op
    del x[0:1]
    # On an index, it raises an IndexError
    with pytest.raises(IndexError):
        del x[-1]
    match x:
        case sc.SortedList():
            _try_setitem(x, NotImplementedError)
        case _:
            _try_setitem(x, IndexError)


def _try_setitem(x: List, err: type[Exception]) -> None:
    with pytest.raises(err):
        x[-1] = 0


_SLICE_VALS = (-6, -4, -2, 0, 2, 4, 6)
_SLICE_STEPS = (-3, -2, -1, 1, 2, 3)


@pytest.mark.parametrize("start", _SLICE_VALS)
@pytest.mark.parametrize("stop", _SLICE_VALS)
@pytest.mark.parametrize("step", _SLICE_STEPS)
def test_delitem_slice_big(start: int, stop: int, step: int) -> None:
    r = range(10)
    slt = SortedList(r)
    _check_lst(slt, list(r), slice(start, stop, step))
    check_sorted_list(slt)


@pytest.mark.parametrize("start", _SLICE_VALS)
@pytest.mark.parametrize("stop", _SLICE_VALS)
@pytest.mark.parametrize("step", _SLICE_STEPS)
def test_delitem_slice_big_key(start: int, stop: int, step: int) -> None:
    r = range(10)
    slt = SortedKeyList(lambda x: x, r)
    _check_lst(slt, list(r), slice(start, stop, step))
    check_sorted_key_list(slt)


def _check_lst(
    slt: SortedList[int] | SortedKeyList[int, int], lst: list[int], pyslice: slice
) -> None:
    slt.reset(4)
    del slt[pyslice]
    del lst[pyslice]
    assert slt == lst


@LIST_CLASSES
def test_extend_self(cls: type[List]) -> None:
    x = cls([1, 2, 3, 4, 5])
    update_list(x, x)
    match x:
        case list():
            return
        case _:
            assert x == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


@pytest.mark.skip("currently deadlock")
@pytest.mark.parametrize("cls", (*LIST_CLS, *DICT_CLS, *SET_CLS))
@pytest.mark.parametrize(
    ("data", "expected"), (((), (3, 4)), ((1, 2, 3), (1, 2, 3, 4)))
)
def test_update_reads_self(
    cls: type[List | Dict | AnySet],
    data: tuple[int, ...],
    expected: tuple[int, ...],
) -> None:
    c = cls()
    update_list(c, data)
    update_list(c, Iter((3, 4)).filter(lambda x: x not in c))
    assert tuple(c) == expected


@pytest.mark.parametrize("cls", SORTED_CLS)
def test_extend_after_merge(cls: type[SortedList[int] | sc.SortedList[int]]) -> None:
    """The last sublist is merged into the previous one while the batch still has items for it."""
    base = Range(0, 110, 10)
    r = Range(1, 11)
    small = (85, 105)
    x = cls(base)
    reset_list(x)
    r.iter().for_each(lambda value: _add(x, value))
    update_list(x, (85, 105))
    assert x == base.iter().chain(r, small).sort()
    match x:
        case SortedList():
            check_sorted_list(x)
        case _:
            return


def _add(x: SortedList[int] | sc.SortedList[int], value: int) -> None:
    match x:
        case SortedList():
            x.append(value)
        case _:
            x.add(value)
