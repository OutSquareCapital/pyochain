import collections.abc as pyabc
from collections.abc import Set as AbstractSet
from functools import partial
from typing import ClassVar

import pytest

from pyochain import abc, builtins, collections, iterator

type Classes = builtins.Seq[type[object]]
check_slf = partial(pytest.mark.parametrize, "slf")
"""The child class."""
check_other = partial(pytest.mark.parametrize, "other")
"""The parent class."""


class Parents:
    COLLECTION: ClassVar[Classes] = builtins.Seq(
        abc.PyoIterable,
        abc.PyoContainer,
        abc.PyoSized,
        pyabc.Collection,
        pyabc.Container,
        pyabc.Sized,
    )
    SET: ClassVar[Classes] = COLLECTION.concat((abc.PyoSet, AbstractSet))
    SEQUENCE: ClassVar[Classes] = COLLECTION.concat((
        abc.PyoReversible,
        abc.PyoSequence,
        pyabc.Reversible,
        pyabc.Sequence,
    ))
    MAPPING: ClassVar[Classes] = COLLECTION.concat((abc.PyoMapping, pyabc.Mapping))
    MAPPING_VIEW: ClassVar[Classes] = builtins.Seq(
        abc.PyoMappingView, pyabc.MappingView
    )
    VIEW_SET: ClassVar[Classes] = SET.concat(MAPPING_VIEW)


class Childs:
    DICTS: ClassVar[Classes] = builtins.Seq(
        builtins.Dict,
        collections.PyoCounter,
        collections.sorted.SortedDict,
        collections.sorted.SortedKeyDict,
    )
    KEY_DICT: ClassVar[collections.sorted.SortedKeyDict[int, int, int]] = (
        collections.sorted.SortedKeyDict(abs)
    )
    SORTED_SETS: ClassVar[Classes] = builtins.Seq(
        collections.sorted.SortedSet, collections.sorted.SortedKeySet
    )


@check_slf((abc.PyoIterator, iterator.Iter, iterator.Peekable))
@check_other((abc.PyoIterable, abc.PyoIterator, pyabc.Iterable, pyabc.Iterator))
def test_iterators(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_other(Parents.COLLECTION)
def test_collection(other: type[object]) -> None:
    assert issubclass(abc.PyoCollection, other)


@check_slf((
    abc.PyoSequence,
    builtins.Seq,
    builtins.Range,
    collections.SliceView,
    *Childs.SORTED_SETS,
    collections.sorted.SortedKeysView,
    collections.sorted.SortedItemsView,
    collections.sorted.SortedValuesView,
    type(Childs.KEY_DICT.keys()),
    type(Childs.KEY_DICT.items()),
    type(Childs.KEY_DICT.values()),
))
@check_other(Parents.SEQUENCE)
def test_sequences(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_slf((
    abc.PyoMutableSequence,
    builtins.Vec,
    collections.Deque,
    collections.Heap,
    collections.HeapMax,
    collections.HeapMin,
    collections.sorted.SortedList,
    collections.sorted.SortedKeyList,
))
@check_other(Parents.SEQUENCE.concat((abc.PyoMutableSequence, pyabc.MutableSequence)))
def test_mutable_sequences(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_slf((abc.PyoSet, builtins.Set))
@check_other(Parents.SET)
def test_sets(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_slf((
    abc.PyoMutableSet,
    builtins.SetMut,
    collections.StableSet,
    *Childs.SORTED_SETS,
))
@check_other(Parents.SET.concat((abc.PyoMutableSet, pyabc.MutableSet)))
def test_mutable_sets(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_other(Parents.MAPPING)
def test_mapping(other: type[object]) -> None:
    assert issubclass(abc.PyoMapping, other)


@check_slf((abc.PyoMutableMapping, *Childs.DICTS))
@check_other(Parents.MAPPING.concat((abc.PyoMutableMapping, pyabc.MutableMapping)))
def test_mutable_mappings(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_slf(Childs.DICTS)
def test_reversible_mappings(slf: type[object]) -> None:
    assert issubclass(slf, abc.PyoReversible)


@check_slf((
    abc.PyoKeysView,
    collections.sorted.SortedKeysView,
    type(Childs.KEY_DICT.keys()),
))
@check_other(Parents.VIEW_SET.concat((abc.PyoKeysView, pyabc.KeysView)))
def test_keys_views(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_slf((
    abc.PyoItemsView,
    collections.sorted.SortedItemsView,
    type(Childs.KEY_DICT.items()),
))
@check_other(Parents.VIEW_SET.concat((abc.PyoItemsView, pyabc.ItemsView)))
def test_items_views(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@check_slf((
    abc.PyoValuesView,
    collections.sorted.SortedValuesView,
    type(Childs.KEY_DICT.values()),
))
@check_other(
    Parents.COLLECTION.concat(Parents.MAPPING_VIEW).concat((
        abc.PyoValuesView,
        pyabc.ValuesView,
    ))
)
def test_values_views(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)


@pytest.mark.parametrize(
    ("slf", "other"),
    (
        (abc.PyoReversible, abc.PyoIterable),
        (abc.PyoIterable, pyabc.Iterable),
        (abc.PyoContainer, pyabc.Container),
        (abc.PyoSized, pyabc.Sized),
        (abc.PyoReversible, pyabc.Reversible),
        (abc.PyoMappingView, pyabc.MappingView),
        (abc.PyoMappingView, pyabc.Sized),
    ),
)
def test_simple_abcs(slf: type[object], other: type[object]) -> None:
    assert issubclass(slf, other)
