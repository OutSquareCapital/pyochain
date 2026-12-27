import operator
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from functools import partial
from typing import Final, NamedTuple, final, override
from unittest.mock import ANY

import pytest

from pyochain.collections import Deque, PyoCounter, SliceView, StableSet

type BinOp = Callable[[object, object], object]
type Data = tuple[int, ...]
type Factory[T] = Callable[[T], object]


class _Parity[T](NamedTuple):
    py: Factory[T]
    pyo: Factory[T]

    def check(self, op: BinOp, base: T, other: object) -> None:
        assert op(self.pyo(base), other) == op(self.py(base), other)


class _Tuple(tuple[int, ...]):
    __slots__: tuple[()] = ()


class _List(list[int]): ...


@final
class _NotComparable:
    __hash__: None = None  # pyright: ignore[reportIncompatibleMethodOverride]

    @override
    def __eq__(self, other: object) -> bool:
        raise TypeError


BASE: Final[Data] = (1, 2)
BASE_DICT: Final[dict[int, int]] = {1: 1}
EQ_OPS = (operator.eq, operator.ne)
TUPLE = _Parity[Data](tuple[int, ...], Seq[int])
LIST = _Parity[Data](list[int], Vec[int])
NOT_COMPARABLE = _NotComparable()


@pytest.mark.parametrize(
    "op", (*EQ_OPS, operator.lt, operator.le, operator.gt, operator.ge)
)
@pytest.mark.parametrize("data", (BASE, (1, 1), (1, 3), (*BASE, 3)))
@pytest.mark.parametrize(
    ("parity", "other"),
    (
        (TUPLE, tuple[int, ...]),
        (TUPLE, _Tuple),
        (LIST, list[int]),
        (LIST, _List),
        (_Parity[Data](deque[int], Deque[int]), deque[int]),
    ),
)
def test_compares_like_builtin(
    op: BinOp, parity: _Parity[Data], other: Factory[Data], data: Data
) -> None:
    parity.check(op, BASE, other(data))


@pytest.mark.parametrize("op", EQ_OPS)
@pytest.mark.parametrize("data", (BASE_DICT, {1: 2}))
@pytest.mark.parametrize(
    "other",
    (
        dict[int, int],
        OrderedDict[int, int],
        partial(defaultdict[int, int], int),
        Dict[int, int],
        PyoCounter[int],
    ),
)
@pytest.mark.parametrize(
    "parity",
    (
        _Parity[dict[int, int]](dict[int, int], Dict[int, int]),
        _Parity[dict[int, int]](Counter[int], PyoCounter[int]),
    ),
)
def test_mapping_compares_like_builtin(
    op: BinOp,
    parity: _Parity[dict[int, int]],
    other: Factory[dict[int, int]],
    data: dict[int, int],
) -> None:
    parity.check(op, BASE_DICT, other(data))


@pytest.mark.parametrize(
    "value",
    (
        Seq(BASE),
        Vec(BASE),
        Deque(BASE),
        Range(2),
        Set(BASE),
        SetMut(BASE),
        StableSet(BASE),
        SliceView(BASE),
        Dict(BASE_DICT),
        Dict(BASE_DICT).keys(),
        Dict(BASE_DICT).values(),
        PyoCounter(BASE_DICT),
        Some(1),
        NONE,
        Ok(1),
        Err(1),
    ),
    ids=repr,
)
def test_eq_defers_to_other(value: object) -> None:
    assert value == ANY
    assert operator.ne(value, ANY) is False


@pytest.mark.parametrize(
    ("value", "other"),
    (
        (Seq(NOT_COMPARABLE), Seq(1)),
        (Seq(NOT_COMPARABLE), (1,)),
        (Dict(a=NOT_COMPARABLE), Dict(a=1)),
        (Dict(a=NOT_COMPARABLE), {"a": 1}),
    ),
)
def test_eq_raises_original_error(value: object, other: object) -> None:
    with pytest.raises(TypeError):
        _ = value == other


@pytest.mark.parametrize(("value", "other"), ((Vec(1), (1,)), (Deque(1), [1])))
def test_order_unsupported_type(
    value: Vec[int] | Deque[int], other: list[int] | tuple[int, ...]
) -> None:
    with pytest.raises(TypeError, match="not supported between instances of"):
        assert operator.lt(value, other)
