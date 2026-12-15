from __future__ import annotations

from collections import ChainMap
from collections.abc import Callable, Mapping, MutableMapping
from typing import TYPE_CHECKING

import pytest

from pyochain.collections import SortedDict

from ._utils import DICT_CLASSES

if TYPE_CHECKING:
    from sortedcontainers import SortedDict as PySorteDict

    from ._utils import Dict


@DICT_CLASSES
def test_or_existing_key(cls: type[Dict]) -> None:
    other = {1: 10}
    d = cls({1: 1, 2: 2}) | other  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]
    assert tuple(d.items()) == ((1, 10), (2, 2))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]


@DICT_CLASSES
def test_update_keeps_argument(
    cls: type[dict[str, int] | SortedDict[str, int] | PySorteDict[str, int]],
) -> None:
    arg = {"b": 2}
    cls({"a": 1}).update(arg, c=3)
    assert arg == {"b": 2}


@DICT_CLASSES
def test_pop_key_error_args(cls: type[Dict]) -> None:
    with pytest.raises(KeyError) as exc:
        _ = cls({1: 1}).pop(2)
    assert exc.value.args == (2,)


Map = Mapping[str, int]
type FromMap[T] = Callable[[Map], T]


@DICT_CLASSES
@pytest.mark.parametrize("into_arg", (dict, SortedDict, ChainMap, Map.items))
def test_update_with_kwargs(
    cls: FromMap[MutableMapping[str, int]], into_arg: FromMap[Map]
) -> None:
    arg = into_arg({"b": 2})
    d = cls({"a": 1})
    d.update(arg, b=3, c=4)
    assert dict(d) == {"a": 1, "b": 3, "c": 4}
    assert dict(arg) == {"b": 2}
