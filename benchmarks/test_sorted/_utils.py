from __future__ import annotations

import math
from collections.abc import Iterable
from enum import Enum
from functools import cache
from random import Random
from typing import TYPE_CHECKING, Final, TypeIs

import pytest
import sortedcontainers as sc

from pyochain import iterator
from pyochain.builtins import Range, Seq, Vec
from pyochain.collections import sorted as pyosc

from .._utils import SIZES, Lib

if TYPE_CHECKING:
    from collections.abc import Callable

    from _pytest.mark import MarkDecorator, ParameterSet

    from pyochain.abc import PyoIterable

    from .._utils import BenchFixture
SEED: Final[int] = 0
RANDOM: Final[Random] = Random(SEED)
SC_SIZES: Final[MarkDecorator] = pytest.mark.parametrize("size", SIZES[1:])
"""`sortedcontainers` original benchs don't have a size of 10, so we skip it when the scaling (e.g `.step_by(10)`) cause issues."""
type List = pyosc.SortedList[int] | sc.SortedList[int]
type SortedSet = pyosc.SortedSet[int] | sc.SortedSet[int]
type SortedSequence = List | SortedSet
type SortedDict = pyosc.SortedDict[int, int] | sc.SortedDict[int, int]
type SortedCollection = SortedSequence | SortedDict
type KeyList = pyosc.SortedKeyList[int, int] | sc.SortedKeyList[int, int]
type InitFn[E, L] = Callable[[Iterable[E]], L]
type InitDict[D] = InitFn[tuple[int, int], D]
type KeyFn = Callable[[int], int]
type SetupOut[L] = tuple[tuple[L], dict[str, object]]
type AddFn = Callable[[List, int], None]


class ParamEnum(Enum):
    @classmethod
    def as_params(cls) -> MarkDecorator:
        return (
            iterator
            .from_iter(cls)
            .map(lambda slf: pytest.param(slf, id=slf.name))
            .collect(Seq)
            .pipe(lambda params: pytest.mark.parametrize(cls.__name__.lower(), params))
        )


def make_params(
    pyochain: type[object], sortedcontainers: type[object]
) -> Seq[ParameterSet]:
    return Seq(
        Lib.Pyochain.to_param(pyochain), Lib.SortedContainers.to_param(sortedcontainers)
    )


LISTS: Final[Seq[ParameterSet]] = make_params(pyosc.SortedList, sc.SortedList)
_SETS = make_params(pyosc.SortedSet, sc.SortedSet)
_SEQS = LISTS + _SETS
DICTS: Final[Seq[ParameterSet]] = make_params(pyosc.SortedDict, sc.SortedDict)
COLLECTIONS: Final[Seq[ParameterSet]] = _SEQS + DICTS
LST_PARAMS: Final[MarkDecorator] = pytest.mark.parametrize("cls", LISTS)
SET_PARAMS: Final[MarkDecorator] = pytest.mark.parametrize("cls", _SETS)
DICT_PARAMS: Final[MarkDecorator] = pytest.mark.parametrize("cls", DICTS)
SEQ_PARAMS: Final[MarkDecorator] = pytest.mark.parametrize("cls", _SEQS)
COLLECTION_PARAMS: Final[MarkDecorator] = pytest.mark.parametrize("cls", COLLECTIONS)


def update(
    benchmark: BenchFixture, cls: type[List], size: int, values: PyoIterable[int]
) -> None:
    if cls is pyosc.SortedList:
        run_pedantic(
            benchmark, pyosc.SortedList[int], size, lambda lst: lst.extend(values)
        )
    else:
        run_pedantic(
            benchmark, sc.SortedList[int], size, lambda lst: lst.update(values)
        )


def run_pedantic[C: SortedCollection](
    bench: BenchFixture,
    cls: type[C],
    size: int,
    f: Callable[[C], object],
    *,
    empty: bool = False,
) -> None:
    min_rounds = 20
    rounds = max(min_rounds, int(50 * math.sqrt(SIZES.last() // max(size, 4_000))))
    warmup_rounds = rounds // min_rounds

    def setup() -> SetupOut[Seq[C]]:
        values = Range(size if not empty else 0)
        data = (
            Range(_calls_nb(SIZES.last()) // _calls_nb(size))
            .iter()
            .map(lambda _: into_sorted(values, cls))
            .collect(Seq[C])
        )
        return (data,), {}

    def target(data: Seq[C]) -> None:
        data.iter().for_each(f)

    bench.pedantic(target, setup=setup, rounds=rounds, warmup_rounds=warmup_rounds)


def into_sorted[C: SortedCollection](values: PyoIterable[int], cls: type[C]) -> C:
    if is_dict(cls):
        return cls(values.iter().map(item_to_pair))  # zuban: ignore[return-value]  # pyright: ignore[reportReturnType]  # ty: ignore[invalid-explicit-return]
    else:
        return cls(values)  # zuban: ignore[call-overload, arg-type]  # pyright: ignore[reportReturnType]


def _calls_nb(size: int) -> int:
    return min(size // 4, 1_000)


def is_dict(cls: type[SortedCollection]) -> TypeIs[type[SortedDict]]:
    return cls is pyosc.SortedDict or cls is sc.SortedDict


@cache
def shuffled_pairs(size: int, step: int = 1) -> Vec[tuple[int, int]]:
    return shuffled(size, step).iter().map(item_to_pair).collect(Vec)


@cache
def shuffled(size: int, step: int = 1) -> Vec[int]:
    return Vec.wrap(RANDOM.sample(range(size), size // step))


@cache
def with_repeats(size: int) -> Vec[int]:
    return Vec.wrap(RANDOM.choices(range(size), k=max(size // 100, 1_000)))


def item_to_pair(item: int) -> tuple[int, int]:
    return item, -item


def add_fn(cls: type[SortedSequence]) -> Callable[[SortedSequence, int], None]:
    if cls is pyosc.SortedList:
        # pyrefly: ignore [bad-return]
        return pyosc.SortedList[int].append  # zuban: ignore[return-value]  # pyright: ignore[reportReturnType]  # ty: ignore[invalid-explicit-return]
    else:
        # pyrefly: ignore[missing-attribute]
        return cls.add  # zuban: ignore[return-value, union-attr]  # pyright: ignore[reportReturnType]  # ty: ignore[invalid-explicit-return, missing-union-attribute]
