from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pyochain import iterator
from pyochain.abc import PyoMutableMapping
from pyochain.builtins import Dict, Seq
from pyochain.collections import PyoCounter

from .test_abc._utils import ImplMutableMapping
from .test_sorted._utils import DICT_CLS

if TYPE_CHECKING:
    from collections.abc import Callable, MutableMapping


class _Custom(ImplMutableMapping, PyoMutableMapping[int, int]): ...


MAPPING_CLASSES = pytest.mark.parametrize(
    "cls",
    iterator
    .from_iter(DICT_CLS)
    .chain(
        iterator.from_iter((Dict, PyoCounter, _Custom)).map(
            lambda cls: pytest.param(cls, id=cls.__name__)
        )
    )
    .collect(Seq),
)


@MAPPING_CLASSES
def test_pop_default_none(cls: Callable[[], MutableMapping[int, object]]) -> None:
    assert cls().pop(5, None) is None


@MAPPING_CLASSES
@pytest.mark.parametrize("key", (5, (1, 2)))
def test_pop_key_error_args(
    cls: Callable[[], MutableMapping[object, object]], key: object
) -> None:
    with pytest.raises(KeyError) as exc:
        _ = cls().pop(key)
    assert exc.value.args == (key,)
