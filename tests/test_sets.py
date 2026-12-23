from __future__ import annotations

import operator
from collections.abc import Callable, Iterable
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING

import pytest

from pyochain.collections import StableSet
from pyochain.collections.sorted import SortedDict, SortedKeySet, SortedSet

if TYPE_CHECKING:
    from pyochain.abc import PyoSet

type AnySet = Set[int] | SetMut[int]
type BinOp = Callable[[object, object], object]
BASE = frozenset((1, 2))
OTHER_BASE = frozenset((2, 3))
CLASSES = pytest.mark.parametrize("cls", (Set, SetMut))
OTHER_ITERABLES = Seq(
    list(OTHER_BASE),
    tuple(OTHER_BASE),
    Seq(OTHER_BASE),
    set(OTHER_BASE),
    OTHER_BASE,
)
OTHERS = pytest.mark.parametrize("other", OTHER_ITERABLES)


def _pyo_sets(data: Iterable[int]) -> Seq[PyoSet[int]]:
    return Seq(
        Set(data),
        SetMut(data),
        StableSet(data),
        SortedSet(data),
        SortedKeySet(operator.neg, data),
        Dict.from_keys(data, 0).keys(),
        SortedDict(Dict.from_keys(data, 0)).keys(),
    )


PYO_SETS = pytest.mark.parametrize("slf", _pyo_sets(BASE))

OPS = pytest.mark.parametrize(
    "op",
    # pyrefly: ignore[partially-unknown-type]
    (  # pyright: ignore[reportUnknownArgumentType]
        # pyrefly: ignore[partially-unknown-type]
        operator.and_,  # pyright: ignore[reportUnknownMemberType]
        # pyrefly: ignore[partially-unknown-type]
        operator.or_,  # pyright: ignore[reportUnknownMemberType]
        operator.sub,
        # pyrefly: ignore[partially-unknown-type]
        operator.xor,  # pyright: ignore[reportUnknownMemberType]
    ),
)


@CLASSES
@OTHERS
@OPS
def test_op_return_type(cls: type[AnySet], other: Iterable[int], op: BinOp) -> None:
    slf = cls(BASE)
    assert type(op(slf, other)) is type(op(other, slf)) is cls


@CLASSES
@OPS
def test_op_not_iterable(cls: type[AnySet], op: BinOp) -> None:
    with pytest.raises(TypeError):
        _ = op(cls(BASE), 1)
    with pytest.raises(TypeError):
        _ = op(1, cls(BASE))


@OTHERS
@pytest.mark.parametrize(
    "op",
    # pyrefly: ignore[partially-unknown-type]
    (  # pyright: ignore[reportUnknownArgumentType]
        # pyrefly: ignore[partially-unknown-type]
        operator.iand,  # pyright: ignore[reportUnknownMemberType]
        # pyrefly: ignore[partially-unknown-type]
        operator.ior,  # pyright: ignore[reportUnknownMemberType]
        # pyrefly: ignore[partially-unknown-type]
        operator.isub,  # pyright: ignore[reportUnknownMemberType]
        # pyrefly: ignore[partially-unknown-type]
        operator.ixor,  # pyright: ignore[reportUnknownMemberType]
    ),
)
def test_mut_inplace(other: Iterable[int], op: BinOp) -> None:
    s = SetMut(BASE)
    assert op(s, other) is s
    assert s == op(BASE, OTHER_BASE)


@pytest.mark.parametrize(
    "other", (OTHER_ITERABLES.concat(_pyo_sets(OTHER_BASE))), ids=repr
)
@PYO_SETS
def test_op(slf: PyoSet[int], other: Iterable[int]) -> None:
    assert (
        slf.intersection(other)
        == (slf & other)
        == (other & slf)
        == BASE.intersection(OTHER_BASE)
    )
    assert slf.union(other) == (slf | other) == (other | slf) == BASE.union(OTHER_BASE)
    assert slf.difference(other) == (slf - other) == BASE.difference(OTHER_BASE)
    assert (other - slf) == OTHER_BASE.difference(BASE)
    symmetric_difference = BASE.symmetric_difference(OTHER_BASE)
    assert slf.symmetric_difference(other) == (slf ^ other) == symmetric_difference
    assert (other ^ slf) == symmetric_difference


@pytest.mark.parametrize(
    "other",
    (
        *_pyo_sets(BASE),
        dict.fromkeys(BASE, 0).keys(),
        BASE,
        set(BASE),
        BASE.union(OTHER_BASE),
        BASE.difference(OTHER_BASE),
        OTHER_BASE.difference(BASE),
    ),
    ids=repr,
)
@PYO_SETS
def test_predicate(slf: PyoSet[int], other: AbstractSet[int]) -> None:
    other_base = frozenset(other)
    assert slf.is_subset(other) == (slf <= other) == (other_base >= BASE)
    assert slf.is_subset_strict(other) == (slf < other) == (other_base > BASE)
    assert slf.is_superset(other) == (slf >= other) == (other_base <= BASE)
    assert slf.is_superset_strict(other) == (slf > other) == (other_base < BASE)
    assert slf.is_disjoint(other) == BASE.isdisjoint(other_base)
    assert (slf == other) == (other == slf) == (other_base == BASE)
    assert (slf != other) == (other_base != BASE)
