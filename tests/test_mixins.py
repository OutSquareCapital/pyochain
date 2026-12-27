import pytest

from pyochain.abc import PyoSized
from pyochain.builtins import Dict, Range, Seq, Set, SetMut, Vec
from pyochain.collections import Deque
from pyochain.collections.sorted import SortedDict
from pyochain.mixins import Pipe

DATA = Seq(1, 2, 3)
DATA_MAP = DATA.iter().map(str).enumerate().collect(Dict)


@pytest.mark.parametrize(
    "data",
    (
        DATA,
        Seq[int](),
        DATA_MAP,
        Dict[str, int](),
        Vec(DATA),
        Vec[int](),
        Set(DATA),
        Set[int](),
        SetMut(DATA),
        SetMut[int](),
        DATA_MAP.keys(),
        DATA_MAP.values(),
        DATA_MAP.items(),
        Range(1, 4),
        Range(0),
        SortedDict({"a": 1, "b": 2, "c": 3}),
        SortedDict[str, int](),
        Deque(DATA),
        Deque[int](),
    ),
    ids=repr,
)
def test_then_some(data: PyoSized) -> None:
    assert data.then_some().is_some() if data.len() > 0 else data.then_some().is_none()


def test_then_some_peekable() -> None:
    assert DATA.iter().peekable().then_some().is_some()


def test_try_into() -> None:
    empty = Seq[int]()
    assert DATA.try_into(max, ValueError) == Ok(3)
    assert isinstance(empty.try_into(max, ValueError).unwrap_err(), ValueError)
    assert empty.try_into(max, KeyError, ValueError).is_err()
    with pytest.raises(ValueError, match="empty"):
        _ = empty.try_into(max, KeyError)


def test_try_into_catches_previous_steps() -> None:
    parsed = iterator.of("1", "foo").map(int).try_into(Vec[int].from_iter, ValueError)
    assert isinstance(parsed.unwrap_err(), ValueError)


@pytest.mark.parametrize("value", (Some(1), NONE, Ok(1), Err(1)))
def test_try_into_passes_the_variant(value: Pipe) -> None:
    assert value.try_into(repr, ValueError) == Ok(repr(value))
