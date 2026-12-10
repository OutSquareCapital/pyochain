from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from sortedcontainers import SortedDict as PySorteDict

from pyochain.collections import SortedDict

from ._utils import DICT_CLASSES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ._utils import Dict


@DICT_CLASSES
def test_or_existing_key(cls: type[Dict]) -> None:
    other = {1: 10}
    d = cls({1: 1, 2: 2}) | other  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]
    assert tuple(d.items()) == ((1, 10), (2, 2))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]


@pytest.mark.parametrize(
    "from_keys",
    (
        pytest.param(dict[str, None].fromkeys, id="dict"),
        pytest.param(SortedDict[str, None].from_keys, id="pyochain"),
        pytest.param(PySorteDict[str, None].fromkeys, id="sortedcontainers"),
    ),
)
def test_from_keys_duplicates(
    from_keys: Callable[[Iterable[str]], dict[str, None] | SortedDict[str, None]],
) -> None:
    assert list(from_keys("aab")) == ["a", "b"]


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
