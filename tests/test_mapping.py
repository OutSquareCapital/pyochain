from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pyochain import Dict, Iter, Seq
from pyochain.abc import PyoMutableMapping
from pyochain.collections import PyoCounter

from .test_abc._utils import ImplMutableMapping
from .test_sorted._utils import DICT_CLS

if TYPE_CHECKING:
    from collections.abc import Callable, MutableMapping


class _Custom(ImplMutableMapping, PyoMutableMapping[int, int]): ...


@pytest.mark.parametrize(
    "cls",
    Iter(DICT_CLS)
    .chain(
        Iter((Dict, PyoCounter, _Custom)).map(
            lambda cls: pytest.param(cls, id=cls.__name__)
        )
    )
    .collect(Seq),
)
def test_pop_default_none(cls: Callable[[], MutableMapping[int, object]]) -> None:
    assert cls().pop(5, None) is None
