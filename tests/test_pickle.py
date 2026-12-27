import copy
import pickle
from collections.abc import Callable
from typing import cast

import pytest

from pyochain.abc import PyoMutableSequence
from pyochain.collections import Deque, HeapMax, HeapMin, StableSet
from pyochain.collections.sorted import SortedDict, SortedSet
from pyochain.decorators import Catch, From, Into

BASE = Seq(3, 1, 2)
BASE_DICT = dict.fromkeys(BASE, "a")
PROTOCOLS = pytest.mark.parametrize("protocol", Range(pickle.HIGHEST_PROTOCOL + 1))


@Catch(ValueError)
def caught(raw: str) -> int:
    return int(raw)


@Into(str)
def converted(n: int) -> int:
    return n


@From(int)
def parsed(n: int) -> int:
    return n


@PROTOCOLS
@pytest.mark.parametrize(
    "value",
    (
        Dict(BASE_DICT),
        Set(BASE),
        SetMut(BASE),
        Deque(BASE, max_length=2),
        StableSet(BASE),
        HeapMin(BASE),
        HeapMax(BASE),
        SortedSet(BASE),
        SortedDict(BASE_DICT),
        Some(BASE),
        Ok(BASE),
        Err(BASE),
    ),
)
def test_round_trip(value: object, protocol: int) -> None:
    loaded = cast("object", pickle.loads(pickle.dumps(value, protocol)))
    assert type(loaded) is type(value)
    assert loaded == value
    assert repr(loaded) == repr(value)


@PROTOCOLS
@pytest.mark.parametrize("value", (NONE, caught, converted, parsed))
def test_same_object(value: object, protocol: int) -> None:
    assert pickle.loads(pickle.dumps(value, protocol)) is value


@pytest.mark.parametrize("copied", (copy.copy, copy.deepcopy))
@pytest.mark.parametrize("value", (Vec(BASE), HeapMin(BASE), HeapMax(BASE)))
def test_copy_is_independent(
    copied: Callable[[PyoMutableSequence[int]], PyoMutableSequence[int]],
    value: PyoMutableSequence[int],
) -> None:
    copied(value).append(1)
    assert value.len() == BASE.len()
