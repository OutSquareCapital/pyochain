from __future__ import annotations

import operator
from functools import partial
from typing import TYPE_CHECKING

import pytest
import sortedcontainers as sc
from _pytest.mark import ParameterSet  # ruff: ignore[import-private-name]

from pyochain.builtins import Range, Seq
from pyochain.collections import sorted as pyosc

from .._utils import SIZE_PARAMS, consume
from ._utils import (
    COLLECTION_PARAMS,
    COLLECTIONS,
    DICTS,
    LISTS,
    LST_PARAMS,
    RANDOM,
    SC_SIZES,
    SEED,
    SEQ_PARAMS,
    List,
    SortedCollection,
    SortedSequence,
    add_fn,
    into_sorted,
    is_dict,
    run_pedantic,
    shuffled,
    shuffled_pairs,
    with_repeats,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._utils import BenchFixture

type Cls = type[SortedCollection]
type FnFactory = Callable[[SortedCollection], Callable[[int], object]]
type Lookup = tuple[FnFactory, str, Seq[ParameterSet]]


LOOKUP_FNS = (
    Seq[Lookup](
        (lambda lst: partial(operator.getitem, lst), "getitem", LISTS.concat(DICTS)),
        (lambda lst: lst.__contains__, "contains", COLLECTIONS),
        (lambda lst: lst.index, "index", LISTS),
        (lambda lst: lst.bisect_right, "bisect_right", LISTS),
    )
    .iter()
    .flat_map_star(
        lambda f, name, classes: classes.iter().map(
            lambda cls: pytest.param(*cls.values, f, id=f"{cls.id}-{name}")
        )
    )
    .collect(Seq[ParameterSet])
)


@COLLECTION_PARAMS
@SIZE_PARAMS
def test_init(benchmark: BenchFixture, cls: type[SortedCollection], size: int) -> None:
    values = shuffled_pairs(size) if is_dict(cls) else shuffled(size)
    # pyrefly: ignore[bad-argument-type]
    assert len(benchmark(cls, values)) == size  # zuban: ignore[arg-type]  # pyright: ignore[reportCallIssue]  # ty: ignore[invalid-argument-type]


@LST_PARAMS
@SIZE_PARAMS
def test_iter(benchmark: BenchFixture, cls: type[List], size: int) -> None:
    benchmark(consume, cls(Range(size)))


@COLLECTION_PARAMS
@SC_SIZES
def test_delitem(benchmark: BenchFixture, cls: Cls, size: int) -> None:
    if is_dict(cls):
        values = shuffled(size, 100)
    else:
        RANDOM.seed(SEED)
        values = (
            Range(size // 100)
            .iter()
            .map(lambda val: RANDOM.randrange(size - val))
            .collect(Seq)
        )
    run_pedantic(benchmark, cls, size, lambda x: values.iter().for_each(x.__delitem__))


@pytest.mark.parametrize(("cls", "factory"), LOOKUP_FNS)
@SC_SIZES
def test_lookup(
    benchmark: BenchFixture, cls: Cls, size: int, factory: FnFactory
) -> None:
    values = with_repeats(size)
    f = factory(into_sorted(Range(size), cls))
    benchmark(lambda: values.iter().for_each(f))


@SEQ_PARAMS
@SC_SIZES
def test_count(benchmark: BenchFixture, cls: type[SortedSequence], size: int) -> None:
    values = with_repeats(size)
    f = cls(Range(size)).count
    benchmark(lambda: values.iter().for_each(f))


@SEQ_PARAMS
@SC_SIZES
def test_remove(benchmark: BenchFixture, cls: type[SortedSequence], size: int) -> None:
    values = shuffled(size, 100)
    run_pedantic(benchmark, cls, size, lambda lst: values.iter().for_each(lst.remove))


@SEQ_PARAMS
@SC_SIZES
def test_pop(benchmark: BenchFixture, cls: type[SortedSequence], size: int) -> None:
    values = Range(size // 100)

    def f(lst: SortedSequence) -> None:
        values.iter().for_each(lambda _: lst.pop())

    run_pedantic(benchmark, cls, size, f)


@SEQ_PARAMS
@SC_SIZES
def test_add(benchmark: BenchFixture, cls: type[SortedSequence], size: int) -> None:
    add_method = add_fn(cls)
    values = shuffled(size, 100)
    if cls is sc.SortedSet or cls is pyosc.SortedSet:
        values = values.iter().map(operator.neg).collect(Seq)

    def f(lst: SortedSequence) -> None:
        for val in values:
            add_method(lst, val)

    run_pedantic(benchmark, cls, size, f)
