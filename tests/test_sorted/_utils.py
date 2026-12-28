from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Protocol

import pytest
import sortedcontainers as sc

from pyochain import iterator
from pyochain.collections import sorted as pyosc

if TYPE_CHECKING:
    from _pytest.mark import MarkDecorator
    from _pytest.mark.structures import ParameterSet

    from pyochain.abc import DoubleEndedIterator

type IntoIter[T] = Callable[[T], Iterator[object]]
type List = list[int] | pyosc.SortedList[int] | sc.SortedList[int]
type AnySet = set[int] | pyosc.SortedSet[int] | sc.SortedSet[int]
type SortedDict = (
    dict[int, object] | pyosc.SortedDict[int, object] | sc.SortedDict[int, object]
)
type IterStop = type[StopIteration | IndexError]


class ClsSrc(StrEnum):
    Builtins = auto()
    Pyochain = auto()
    SortedContainers = auto()


SORTED_CLS = (
    pytest.param(sc.SortedList, id=ClsSrc.SortedContainers),
    pytest.param(pyosc.SortedList, id=ClsSrc.Pyochain),
)
SORTED_SET_CLS = (
    pytest.param(pyosc.SortedSet, id=ClsSrc.Pyochain),
    pytest.param(sc.SortedSet, id=ClsSrc.SortedContainers),
)
LIST_CLS = (*SORTED_CLS, pytest.param(list))
DICT_CLS = (
    pytest.param(dict, id=ClsSrc.Builtins),
    pytest.param(pyosc.SortedDict, id=ClsSrc.Pyochain),
    pytest.param(sc.SortedDict, id=ClsSrc.SortedContainers),
)
SET_CLS = (pytest.param(set, id=ClsSrc.Builtins), *SORTED_SET_CLS)
LIST_CLASSES = pytest.mark.parametrize("cls", LIST_CLS)
DICT_CLASSES = pytest.mark.parametrize("cls", DICT_CLS)
SET_CLASSES = pytest.mark.parametrize("cls", SET_CLS)


class SliceFn[T](Protocol):
    def __call__(
        self,
        it: T,
        start: int,
        stop: int,
        reverse: bool = False,  # ruff: ignore[boolean-positional-parameter-default]
    ) -> Iterator[object]: ...


LOAD = 10


def method_param[T](cls: type[T], f: Callable[[T], object]) -> ParameterSet:
    id_ = f"{cls.__module__}.{cls.__name__}.{f.__name__}"  # zuban: ignore[attr-defined]  # ty: ignore[missing-attribute]
    return pytest.param(cls, f, id=id_)


def bool_param(name: str) -> MarkDecorator:
    return pytest.mark.parametrize(name, (True, False))


def list_slice(
    lst: list[int], start: int, stop: int, *, reverse: bool = False
) -> Iterator[int]:
    it = iter(lst) if not reverse else reversed(lst)
    bounds = (
        (start, stop) if not reverse else (max(len(lst) - stop, 0), len(lst) - start)
    )
    return itertools.islice(it, *bounds)


def _irange(
    obj: pyosc.SortedList[int],
    minimum: int | None = None,
    maximum: int | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    *,
    reverse: bool = False,
) -> DoubleEndedIterator[int]:
    return _may_rev(obj.irange(minimum, maximum, inclusive), reverse)


def _islice(
    obj: pyosc.SortedList[int],
    start: int | None = None,
    stop: int | None = None,
    *,
    reverse: bool = False,
) -> DoubleEndedIterator[int]:
    return _may_rev(obj.islice(start, stop), reverse)


def _may_rev(it: DoubleEndedIterator[int], reverse: bool) -> DoubleEndedIterator[int]:
    if reverse:
        return it.rev()
    else:
        return it


INTO_ITER_PARAMS = pytest.mark.parametrize("into_iter", (iter, reversed))
UPDATE_PARAMS = bool_param("update")
REVERSE_PARAM = bool_param("reverse")
BOUNDED_PARAMS = pytest.mark.parametrize(
    ("cls", "f"),
    ((
        method_param(sc.SortedList, sc.SortedList[int].irange),
        method_param(sc.SortedList, sc.SortedList[int].islice),
        method_param(pyosc.SortedList, _irange),
        method_param(pyosc.SortedList, _islice),
        pytest.param(list, list_slice),
    )),
)


def assert_stop_iter(it: Iterator[object], err: IterStop = StopIteration) -> None:
    with pytest.raises(err):
        _ = next(it)


def update_list(sl: List | SortedDict | AnySet, values: Iterable[int]) -> None:
    match sl:
        case list() | pyosc.SortedList():
            sl.extend(values)
        case dict() | pyosc.SortedDict() | sc.SortedDict():
            sl.update(iterator.from_iter(values).map(lambda v: (v, v)))
        case _:
            _ = sl.update(values)


def reset_list(sl: List) -> None:
    match sl:
        case list():
            return
        case pyosc.SortedList():
            sl.reset(LOAD)
        case _:
            sl._reset(LOAD)
