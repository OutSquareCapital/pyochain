from __future__ import annotations

import math

import pytest

from pyochain.abc import PyoSized
from pyochain.builtins import Dict, Seq, Set, SetMut, Vec

from ._utils import (
    NO_ABSTRACT_METHODS,
    validate_abstract_methods,
    validate_isinstance,
)

ERRS: tuple[object, ...] = (None, 42, math.pi, 1j, (x for x in ()))


@pytest.mark.parametrize("x", ERRS)
def test_sized_err(x: object) -> None:
    assert not isinstance(x, PyoSized)
    assert not issubclass(type(x), PyoSized)


OKS: Seq[PyoSized] = Seq((
    Seq[object](),
    Vec[object](),
    Set[object](()),
    SetMut[object](()),
    Dict[object, object](()),
    Dict[object, object](()).keys(),
    Dict[object, object](()).items(),
    Dict[object, object](()).values(),
))


@pytest.mark.parametrize("x", OKS, ids=OKS.iter().map(lambda x: x.__class__.__name__))
def test_sized_ok(x: PyoSized) -> None:
    assert isinstance(x, PyoSized)
    assert issubclass(type(x), PyoSized)


@NO_ABSTRACT_METHODS
def test_abstract_methods() -> None:
    validate_abstract_methods(PyoSized, "__len__")
    validate_isinstance(PyoSized, "__len__")
