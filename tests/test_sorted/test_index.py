from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pyochain.builtins import Range, Vec

from ._utils import LIST_CLASSES, LOAD, SORTED_CLS, List, reset_list

if TYPE_CHECKING:
    from sortedcontainers import SortedList as PySortedList

    from pyochain.collections.sorted import SortedList


@LIST_CLASSES
def test_stop_below_neg_len[T: List](cls: type[T]) -> None:
    """Should raise `ValueError` if stop is below -len(list)."""
    sl = cls(range(LOAD))
    reset_list(sl)
    with pytest.raises(ValueError):
        _ = sl.index(0, 0, -LOAD - 1)


@pytest.mark.parametrize("cls", SORTED_CLS)
def test_getitem_slice_from_first_chunk(
    cls: type[PySortedList[int] | SortedList[int]],
) -> None:
    sl = cls(range(LOAD * 3))
    reset_list(sl)
    assert sl[LOAD // 2 : LOAD * 2] == Vec(Range(LOAD // 2, LOAD * 2))
