from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import TYPE_CHECKING

import pytest

from pyochain import iterator
from pyochain.builtins import Range
from pyochain.collections.sorted import (
    SortedDict,
    SortedList,
    SortedSet,
    check_dict,
    check_list,
    check_set,
)

from ._utils import LOAD

if TYPE_CHECKING:
    from _pytest.mark.structures import ParameterSet

THREADS = 8
PER_THREAD = 100
type Work[C] = Callable[[C, Range], object]


def _list_work(sl: SortedList[int], block: Range) -> object:
    sl.extend(block.iter().step_by(2))
    block.iter().skip(1).step_by(2).for_each(sl.append)
    block.iter().skip(1).step_by(4).for_each(sl.remove)
    return sl.iter().count()


def _set_work(s: SortedSet[int], block: Range) -> object:
    _ = s.update(block)
    block.iter().skip(1).step_by(4).for_each(s.discard)
    return s.iter().filter(lambda x: x in s).count()


def _dict_work(d: SortedDict[int, int], block: Range) -> object:
    d.update(block.iter().step_by(2).map(lambda k: (k, k)))
    block.iter().skip(1).step_by(2).for_each(lambda k: d.__setitem__(k, k))
    block.iter().skip(1).step_by(4).for_each(d.pop)
    return d.keys().iter().count()


def _concurrent_param(cls: type[object], *args: object) -> ParameterSet:
    return pytest.param(cls, *args, id=cls.__name__)


@pytest.mark.parametrize(
    ("cls", "work", "check"),
    (
        _concurrent_param(SortedList, _list_work, check_list),
        _concurrent_param(SortedSet, _set_work, check_set),
        _concurrent_param(SortedDict, _dict_work, check_dict),
    ),
)
def test_concurrent_updates[C: SortedList[int] | SortedSet[int] | SortedDict[int, int]](
    cls: type[C], work: Work[C], check: Callable[[C], None]
) -> None:
    collection = cls()
    collection.reset(LOAD)
    barrier = Barrier(THREADS)

    def task(i: int) -> object:
        _ = barrier.wait()
        return work(collection, Range(i * PER_THREAD, (i + 1) * PER_THREAD))

    with ThreadPoolExecutor(THREADS) as pool:
        assert iterator.from_iter(pool.map(task, Range(THREADS))).count() == THREADS
    check(collection)
    assert collection.iter().eq(
        Range(THREADS * PER_THREAD).iter().filter(lambda x: x % 4 != 1)
    )
