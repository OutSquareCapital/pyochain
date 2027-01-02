"""Adapted from `sortedcontainers` test suite.

Copyright 2014-2024 Grant Jenks — Licensed under the Apache License 2.0

Original source:
https://github.com/grantjenks/python-sortedcontainers/blob/master/tests/test_coverage_sorteddict.py
"""

from __future__ import annotations

import gc
import operator
import platform
import string
from typing import TYPE_CHECKING, Final, override

import pytest

from pyochain.collections.sorted import SortedDict, SortedKeyDict, check_dict

if TYPE_CHECKING:
    from collections.abc import ItemsView, KeysView, Mapping

    from pyochain._types import (  # pyright: ignore[reportMissingModuleSource]
        SupportsHashableAndRichComparison,
    )
    from pyochain.abc import PyoIterator


ENUMERATED: Final[list[tuple[str, int]]] = (
    iterator
    .from_iter(string.ascii_lowercase)
    .enumerate()
    .map_star(lambda pos, val: (val, pos))
    .collect(list)
)
SORTED: Final[SortedDict[str, int]] = SortedDict(ENUMERATED)


def modulo(value: int) -> int:
    return value % 10


def test_init() -> None:
    temp = SortedDict[str, int]()
    check_dict(temp)


def test_init_key() -> None:
    temp = SortedKeyDict[int, int, int](operator.neg)
    # assert temp.key == operator.neg  # ruff: ignore[commented-out-code]
    check_dict(temp)


def test_init_args() -> None:
    temp = SortedDict([("a", 1), ("b", 2)])
    assert len(temp) == 2
    assert temp["a"] == 1
    assert temp["b"] == 2
    check_dict(temp)


def test_init_kwargs() -> None:
    temp = SortedDict[str, int](a=1, b=2)
    assert len(temp) == 2
    assert temp["a"] == 1
    assert temp["b"] == 2
    check_dict(temp)


def test_clear() -> None:
    temp = SORTED.copy()
    assert len(temp) == 26
    assert temp.items().pipe(list) == ENUMERATED
    temp.clear()
    assert len(temp) == 0


def test_contains() -> None:
    temp = SORTED.copy()
    assert ascii_lowercase().all(lambda val: val in temp)


def test_delitem() -> None:
    temp = SORTED.copy()
    del temp["a"]
    check_dict(temp)


def test_getitem() -> None:
    temp = SORTED.copy()
    assert all((temp[val] == pos) for pos, val in ascii_lowercase().enumerate())


def test_eq() -> None:
    temp1 = SORTED.copy()
    temp2 = SORTED.copy()
    assert temp1 == temp2
    assert temp1 == temp2
    temp2["a"] = 100
    assert temp1 != temp2
    assert temp1 != temp2
    del temp2["a"]
    assert temp1 != temp2
    assert temp1 != temp2
    temp2["zz"] = 0
    assert temp1 != temp2
    assert temp1 != temp2


def test_iter() -> None:
    assert (
        SORTED.iter().zip(ascii_lowercase(), strict=False).map_star(operator.eq).all()
    )


def test_iter_key() -> None:
    temp = SortedKeyDict(operator.neg, (Range(100).iter().map(lambda val: (val, val))))
    temp.reset(7)
    assert temp.iter().zip(Range(100).rev(), strict=False).map_star(operator.eq).all()


def test_reversed() -> None:
    assert (
        SORTED
        .rev()
        .zip(reversed(string.ascii_lowercase), strict=False)
        .map_star(operator.eq)
        .all()
    )


def test_reversed_key() -> None:
    temp = SortedKeyDict(modulo, Range(100).iter().map(lambda val: (val, val)))
    temp.reset(7)
    values = Range(100).iter().sort_by(modulo).rev()
    assert temp.rev().zip(values, strict=False).map_star(operator.eq).all()


def test_islice() -> None:
    temp = SORTED.copy()
    temp.reset(7)

    for start in range(30):
        for stop in range(30):
            assert temp.islice(start, stop).collect(list) == (
                ascii_lowercase().slice(start, stop).collect(list)
            )


def test_irange() -> None:
    temp = SORTED.copy()
    temp.reset(7)
    for start in range(26):
        for stop in range(start + 1, 26):
            result = ascii_lowercase().slice(start, stop).collect(list)
            assert temp.irange(result[0], result[-1]).collect(list) == result


def test_irange_key() -> None:
    temp = SortedKeyDict(modulo, ((val, val) for val in range(100)))
    temp.reset(7)
    values = sorted(range(100), key=modulo)

    for start in range(10):
        for stop in range(start, 10):
            result = temp.irange_key(start, stop).collect(list)
            assert result == values[(start * 10) : ((stop + 1) * 10)]


def test_len() -> None:
    temp = SORTED.copy()
    assert len(temp) == 26


def test_setitem() -> None:
    temp = SortedDict[str, int]()

    for pos, key in ascii_lowercase().enumerate():
        temp[key] = pos
        check_dict(temp)

    assert len(temp) == 26

    for pos, key in ascii_lowercase().enumerate():
        temp[key] = pos
        check_dict(temp)

    assert len(temp) == 26


def test_copy() -> None:
    temp = SORTED.copy()
    dup = temp.copy()
    assert len(temp) == 26
    assert len(dup) == 26
    dup.clear()
    assert len(temp) == 26
    assert len(dup) == 0


def test_copy_copy() -> None:
    import copy

    temp = SORTED.copy()
    dup = copy.copy(temp)
    assert len(temp) == 26
    assert len(dup) == 26
    dup.clear()
    assert len(temp) == 26
    assert len(dup) == 0


def test_get() -> None:
    temp = SORTED.copy()
    assert temp.get("a") == 0
    assert temp.get("A", -1) == -1


def test_items() -> None:
    temp = SORTED.copy()
    assert list(temp.items()) == ENUMERATED


def test_keys() -> None:
    temp = SORTED.copy()
    assert list(temp.keys()) == [key for key, _ in ENUMERATED]


def test_values() -> None:
    temp = SORTED.copy()
    assert list(temp.values()) == [pos for _, pos in ENUMERATED]


def test_pop() -> None:

    temp = SORTED.copy()
    assert temp.pop("a") == 0
    assert temp.pop("a", -1) == -1


def test_pop2() -> None:
    temp = SORTED.copy()
    with pytest.raises(KeyError):
        _ = temp.pop("A")


def test_popitem() -> None:
    temp = SORTED.copy()
    assert temp.popitem() == ("z", 25)


def test_popitem2() -> None:
    temp = SortedDict[str, str]()
    with pytest.raises(KeyError):
        _ = temp.popitem()


def test_popitem3() -> None:
    temp = SORTED.copy()
    assert temp.popitem(index=0) == ("a", 0)


def test_peekitem() -> None:
    temp = SORTED.copy()
    assert temp.peekitem() == ("z", 25)
    assert temp.peekitem(0) == ("a", 0)
    assert temp.peekitem(index=4) == ("e", 4)


def test_peekitem2() -> None:
    temp = SORTED.copy()
    with pytest.raises(IndexError):
        _ = temp.peekitem(index=100)


def test_setdefault() -> None:
    temp = SORTED.copy()
    assert temp.setdefault("a", -1) == 0
    assert temp["a"] == 0
    assert temp.setdefault("A", -1) == -1


def test_update() -> None:
    temp = SortedDict[str, int]()
    temp.update()
    temp.update(ENUMERATED)
    temp.update(dict(ENUMERATED))
    temp.update(ENUMERATED[5:7])
    assert list(temp.items()) == ENUMERATED


def test_update2() -> None:
    temp = SortedDict[str, int]()
    temp.update(**dict(ENUMERATED))
    assert list(temp.items()) == ENUMERATED


def test_repr() -> None:
    temp = SortedDict({"alice": 3, "bob": 1, "carol": 2, "dave": 4})
    assert repr(temp) == "SortedDict({'alice': 3, 'bob': 1, 'carol': 2, 'dave': 4})"


class Identity:
    def __call__[T](self, value: T) -> T:
        return value

    @override
    def __repr__(self) -> str:
        return "identity"


@pytest.mark.skip(reason="We don't handle recursive repr as of now. Need to fix.")
def test_repr_recursion() -> None:
    temp = SortedKeyDict(Identity(), {"alice": 3, "bob": 1, "carol": 2, "dave": 4})
    # pyrefly: ignore [unsupported-operation]
    temp["bob"] = temp  # zuban: ignore[assignment]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-assignment]
    assert (
        repr(temp)
        == "SortedKeyDict(identity, {'alice': 3, 'bob': ..., 'carol': 2, 'dave': 4})"
    )


@pytest.mark.skip(reason="We don't support subclassing SortedDict as of now")
def test_repr_subclass() -> None:
    class CustomSortedDict[K: SupportsHashableAndRichComparison, V](
        # pyrefly: ignore[invalid-inheritance]
        SortedDict[K, V]  # zuban: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]  # ty: ignore[subclass-of-final-class]
    ):
        pass

    temp = CustomSortedDict({"alice": 3, "bob": 1, "carol": 2, "dave": 4})
    assert (
        repr(temp) == "CustomSortedDict({'alice': 3, 'bob': 1, 'carol': 2, 'dave': 4})"
    )


def test_index() -> None:
    temp = SORTED.copy()
    assert temp.index("a") == 0
    assert temp.index("f", 3, -3) == 5


def test_index_key() -> None:
    temp = SortedKeyDict(operator.neg, ((val, val) for val in range(100)))
    temp.reset(7)
    assert all(temp.index(val) == (99 - val) for val in range(100))


def test_bisect() -> None:
    temp = SORTED.copy()
    assert temp.bisect_left("a") == 0
    assert temp.bisect_right("f") == 6


def test_bisect_key() -> None:
    temp = SortedKeyDict(modulo, ((val, val) for val in range(100)))
    temp.reset(7)
    assert all(temp.bisect_right(val) == ((val % 10) + 1) * 10 for val in range(100))
    assert all(temp.bisect_left(val) == (val % 10) * 10 for val in range(100))


def test_bisect_key2() -> None:
    temp = SortedKeyDict(modulo, ((val, val) for val in range(100)))
    temp.reset(7)
    assert all(temp.bisect_key_right(val) == ((val % 10) + 1) * 10 for val in range(10))
    assert all(temp.bisect_key_left(val) == (val % 10) * 10 for val in range(10))


def test_keysview() -> None:
    temp = SortedDict(ENUMERATED[:13])
    keys = temp.keys()

    assert len(keys) == 13
    assert "a" in keys
    assert list(keys) == [val for val, _ in ENUMERATED[:13]]
    assert keys[0] == "a"
    assert keys.rev().collect(list) == list(reversed(string.ascii_lowercase[:13]))
    assert keys.index("f") == 5
    assert keys.count("m") == 1
    assert keys.count("0") == 0
    assert keys.isdisjoint(["1", "2", "3"])

    temp.update(ENUMERATED[13:])

    assert len(keys) == 26
    assert "z" in keys
    assert list(keys) == [val for val, _ in ENUMERATED]

    that = dict(ENUMERATED)

    that_keys = get_keysview(that)

    assert keys == that_keys
    assert keys == that_keys
    assert not (keys < that_keys)
    assert not (keys > that_keys)
    assert keys <= that_keys
    assert keys >= that_keys

    assert list(keys & that_keys) == [val for val, _ in ENUMERATED]
    assert list(keys | that_keys) == [val for val, _ in ENUMERATED]
    assert list(keys - that_keys) == []
    assert list(keys ^ that_keys) == []

    keys = SortedDict(ENUMERATED[:2]).keys()
    assert repr(keys) == "SortedKeysView(SortedDict({'a': 0, 'b': 1}))"


def get_keysview[K, V](dic: Mapping[K, V]) -> KeysView[K]:
    return dic.keys()


def test_valuesview() -> None:
    temp = SortedDict(ENUMERATED[:13])
    values = temp.values()

    assert len(values) == 13
    assert 0 in values
    assert list(values) == [pos for _, pos in ENUMERATED[:13]]
    assert values[0] == 0
    assert values[-3:] == [10, 11, 12]
    assert list(reversed(values)) == list(reversed(range(13)))
    assert values.index(5) == 5
    assert values.count(10) == 1

    temp.update(ENUMERATED[13:])

    assert len(values) == 26
    assert 25 in values
    assert list(values) == [pos for _, pos in ENUMERATED]

    values = SortedDict(ENUMERATED[:2]).values()
    assert repr(values) == "SortedValuesView(SortedDict({'a': 0, 'b': 1}))"


def test_values_view_index() -> None:
    temp = SortedDict(ENUMERATED[:13])
    values = temp.values()
    with pytest.raises(ValueError):
        _ = values.index(100)


def test_itemsview() -> None:
    temp = SortedDict(ENUMERATED[:13])
    items = temp.items()

    assert len(items) == 13
    assert ("a", 0) in items
    assert list(items) == ENUMERATED[:13]
    assert items[0] == ("a", 0)
    assert items[-3:] == [("k", 10), ("l", 11), ("m", 12)]
    assert list(reversed(items)) == list(reversed(ENUMERATED[:13]))
    assert items.index(("f", 5)) == 5
    assert items.count(("m", 12)) == 1
    assert items.isdisjoint([("0", 26), ("1", 27)])
    assert not items.isdisjoint([("a", 0), ("b", 1)])

    temp.update(ENUMERATED[13:])

    assert len(items) == 26
    assert ("z", 25) in items
    assert list(items) == ENUMERATED

    that = dict(ENUMERATED)
    that_items = get_itemsview(that)

    assert items == that_items
    assert items == that_items
    assert not (items < that_items)
    assert not (items > that_items)
    assert items <= that_items
    assert items >= that_items

    assert list(items & that_items) == ENUMERATED
    assert list(items | that_items) == ENUMERATED
    assert list(items - that_items) == []
    assert list(items ^ that_items) == []

    items = SortedDict(ENUMERATED[:2]).items()
    assert repr(items) == "SortedItemsView(SortedDict({'a': 0, 'b': 1}))"


def get_itemsview[K, V](dic: Mapping[K, V]) -> ItemsView[K, V]:
    return dic.items()


def test_items_view_index() -> None:
    temp = SortedDict(ENUMERATED[:13])
    items = temp.items()
    with pytest.raises(ValueError):
        _ = items.index(("f", 100))


def test_pickle() -> None:
    import pickle

    alpha = SortedKeyDict(operator.neg, zip(range(100), range(100), strict=False))
    alpha.reset(500)
    beta: SortedKeyDict[int, int, int] = pickle.loads(pickle.dumps(alpha))  # pyright: ignore[reportAny]  # ty: ignore[unsound-assignment]
    assert alpha == beta
    # assert alpha.key == beta.key  # ruff: ignore[commented-out-code]


@pytest.mark.skip(
    reason="I'm not sure how pertinent this is when our code lives in rust."
)
def test_ref_counts() -> None:
    if platform.python_implementation() == "CPython":
        start_count = len(gc.get_objects())
        temp = SortedDict[float, float]()
        init_count = len(gc.get_objects())
        assert init_count > start_count
        del temp
        del_count = len(gc.get_objects())
        assert start_count == del_count


def test_or() -> None:
    temp1 = SortedDict(ENUMERATED[:13])
    temp2 = SortedDict(ENUMERATED[13:])
    temp3 = temp1 | temp2
    assert temp3 == dict(ENUMERATED)


def test_ror() -> None:
    temp1 = dict(ENUMERATED[:13])
    temp2 = SortedDict(ENUMERATED[13:])
    temp3 = temp1 | temp2
    assert temp3 == dict(ENUMERATED)


def test_ior() -> None:
    temp1 = SortedDict(ENUMERATED[:13])
    temp2 = SortedDict(ENUMERATED[13:])
    temp1 |= temp2
    assert temp1 == dict(ENUMERATED)


def ascii_lowercase() -> PyoIterator[str]:
    return iterator.from_iter(string.ascii_lowercase)
