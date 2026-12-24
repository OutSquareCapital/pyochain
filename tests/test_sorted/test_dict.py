from __future__ import annotations

from collections import ChainMap
from collections.abc import Callable, Mapping, MutableMapping
from typing import TYPE_CHECKING

import pytest

from pyochain.collections import sorted as pyosc

from ._utils import DICT_CLASSES

if TYPE_CHECKING:
    from sortedcontainers import SortedDict as PySorteDict

    from ._utils import SortedDict


@DICT_CLASSES
def test_or_existing_key(cls: type[SortedDict]) -> None:
    other = {1: 10}
    # pyrefly: ignore[unsupported-operation]
    d = cls({1: 1, 2: 2}) | other  # zuban: ignore[operator]  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # ty: ignore[unsupported-operator]
    assert tuple(d.items()) == ((1, 10), (2, 2))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]


@DICT_CLASSES
def test_update_keeps_argument(
    cls: type[dict[str, int] | pyosc.SortedDict[str, int] | PySorteDict[str, int]],
) -> None:
    arg = {"b": 2}
    cls({"a": 1}).update(arg, c=3)
    assert arg == {"b": 2}


Map = Mapping[str, int]
type FromMap[T] = Callable[[Map], T]


@DICT_CLASSES
@pytest.mark.parametrize("into_arg", (dict, pyosc.SortedDict, ChainMap, Map.items))
def test_update_with_kwargs(
    cls: FromMap[MutableMapping[str, int]], into_arg: FromMap[Map]
) -> None:
    arg = into_arg({"b": 2})
    d = cls({"a": 1})
    d.update(arg, b=3, c=4)
    assert dict(d) == {"a": 1, "b": 3, "c": 4}
    assert dict(arg) == {"b": 2}
