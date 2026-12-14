from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import pytest

from pyochain import Range

from ._utils import (
    DICT_PARAMS,
    SC_SIZES,
    Dict,
    Stop,
    into_sorted,
    run_pedantic,
    shuffled_pairs,
)

if TYPE_CHECKING:
    from .._utils import BenchFixture


@pytest.mark.parametrize(
    "empty", (pytest.param(False, id="filled"), pytest.param(True, id="empty"))
)
@DICT_PARAMS
@SC_SIZES
def test_setitem(
    benchmark: BenchFixture, cls: type[Dict], size: int, empty: bool
) -> None:

    values = shuffled_pairs(size, 100)

    def f(dct: Dict) -> None:
        values.iter().for_each_star(dct.__setitem__)

    run_pedantic(benchmark, cls, size, f, empty=empty)


@Stop.as_params()
@DICT_PARAMS
@SC_SIZES
def test_or(benchmark: BenchFixture, cls: type[Dict], size: int, stop: Stop) -> None:
    start = size // 2
    other = (
        Range(start, start + stop.get(size))
        .iter()
        .map(lambda key: (key, -key))
        .collect(dict)
    )
    dct = into_sorted(Range(size), cls)
    _ = benchmark(operator.or_(dct, other))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
