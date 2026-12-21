from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pyochain.builtins import Vec

from ._utils import (
    DICT_PARAMS,
    SC_SIZES,
    Dict,
    item_to_pair,
    run_pedantic,
    shuffled_pairs,
    with_repeats,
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

    values = (
        shuffled_pairs(size, 100)
        if empty
        else with_repeats(size).iter().map(item_to_pair).collect(Vec)
    )

    def f(dct: Dict) -> None:
        values.iter().for_each_star(dct.__setitem__)

    run_pedantic(benchmark, cls, size, f, empty=empty)
