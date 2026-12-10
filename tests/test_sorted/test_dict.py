from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from sortedcontainers import SortedDict as PySorteDict

from pyochain import Iter
from pyochain.collections import SortedDict

from ._utils import DICT_CLASSES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ._utils import Dict
type DictOfInt = dict[int, int]


@DICT_CLASSES
def test_del_and_iter(cls: type[Dict]) -> None:
    """`sortedcontainers` issue # 141.

    https://github.com/grantjenks/python-sortedcontainers/issues/141"""
    match Iter.from_count(1).map(lambda i: (i, 0)).take(4).collect(cls):
        case SortedDict() | PySorteDict() as sortedict:
            _iter_del(sortedict)
            assert tuple(sortedict) == (2, 4)
        case pydict:
            with pytest.raises(RuntimeError):
                _iter_del(pydict)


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


@pytest.mark.skip("currently deadlock")
@DICT_CLASSES
@pytest.mark.parametrize(
    ("data", "expected"),
    (({}, {1: 1, 2: 1, 3: 1}), ({1: 1, 2: 2}, {1: 2, 2: 3, 3: 1})),
)
def test_update_reads_self(
    cls: type[DictOfInt | SortedDict[int, int] | PySorteDict[int, int]],
    data: DictOfInt,
    expected: DictOfInt,
) -> None:
    d = cls(data)
    d.update(Iter((1, 2, 3)).map(lambda k: (k, d.get(k, 0) + 1)))
    assert d == expected


def _iter_del(d: Dict) -> None:
    for k in d:
        del d[k]  # ruff: ignore[loop-iterator-mutation]
