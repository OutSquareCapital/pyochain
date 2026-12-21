import operator
from collections.abc import Callable, Iterable

import pytest

from pyochain.builtins import Seq, Set, SetMut

type AnySet = Set[int] | SetMut[int]
type BinOp = Callable[[object, object], object]
BASE = (1, 2)
OTHER_BASE = (2, 3)
CLASSES = pytest.mark.parametrize("cls", (Set, SetMut))
OTHERS = pytest.mark.parametrize(
    "other",
    (
        list(OTHER_BASE),
        OTHER_BASE,
        Seq(OTHER_BASE),
        set(OTHER_BASE),
        frozenset(OTHER_BASE),
    ),
)
OPS = pytest.mark.parametrize(
    "op",
    (  # pyright: ignore[reportUnknownArgumentType]
        operator.and_,  # pyright: ignore[reportUnknownMemberType]
        operator.or_,  # pyright: ignore[reportUnknownMemberType]
        operator.sub,
        operator.xor,  # pyright: ignore[reportUnknownMemberType]
    ),
)


@CLASSES
@OTHERS
@OPS
def test_op(cls: type[AnySet], other: Iterable[int], op: BinOp) -> None:
    slf = cls(BASE)
    slf_frozen = frozenset(BASE)
    other_frozen = frozenset(other)
    out = op(slf, other)
    reflected = op(other, slf)
    assert type(out) is type(reflected) is cls
    assert out == op(slf_frozen, other_frozen)
    assert reflected == op(other_frozen, slf_frozen)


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
    (  # pyright: ignore[reportUnknownArgumentType]
        operator.iand,  # pyright: ignore[reportUnknownMemberType]
        operator.ior,  # pyright: ignore[reportUnknownMemberType]
        operator.isub,  # pyright: ignore[reportUnknownMemberType]
        operator.ixor,  # pyright: ignore[reportUnknownMemberType]
    ),
)
def test_mut_inplace(other: Iterable[int], op: BinOp) -> None:
    s = SetMut(BASE)
    assert op(s, other) is s
    assert s == op(set(BASE), set(other))
