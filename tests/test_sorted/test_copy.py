from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pyochain.builtins import Dict, Range, Vec
from pyochain.collections.sorted import SortedKeyDict, SortedKeyList, SortedKeySet

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize("cls", (SortedKeyList, SortedKeySet, SortedKeyDict))
def test_copy_does_not_call_key(
    cls: Callable[
        [Callable[[int], int], Dict[int, int]],
        SortedKeyList[int, int] | SortedKeySet[int, int] | SortedKeyDict[int, int, int],
    ],
) -> None:
    """`sortedcontainers` PR # 269.

    https://github.com/grantjenks/python-sortedcontainers/pull/269"""
    values = Range(1, 4)
    calls = Vec[int]()

    def key(value: int) -> int:
        calls.append(value)
        return -value

    original = cls(key, values.iter().zip(values).collect(Dict))
    calls.clear()
    assert original.copy().iter().eq(values.rev())
    assert calls.is_empty()
