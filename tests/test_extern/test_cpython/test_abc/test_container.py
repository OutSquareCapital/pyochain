import math
from collections.abc import Container, Iterable, Sequence
from typing import override

import pytest

from pyochain.abc import (
    PyoContainer,
    PyoItemsView,
    PyoKeysView,
    PyoSequence,
    PyoValuesView,
)
from pyochain.builtins import Dict, Seq, Set, SetMut, Vec

from ._utils import (
    NEVER_EQ,
    NO_ABSTRACT_METHODS,
    NO_SUBCLASSHOOK,
    validate_abstract_methods,
    validate_isinstance,
)

ERRS: list[object] = [None, 42, math.pi, 1j, (x for x in ())]


@pytest.mark.parametrize("x", ERRS)
def test_not_pyocontainer(x: object) -> None:
    assert not isinstance(x, PyoContainer)
    assert not issubclass(type(x), PyoContainer)


OKS: Seq[Iterable[object]] = Seq((
    Seq(),
    Vec(),
    Set(),
    SetMut(),
    Dict[object, object](()),
    Dict[object, object](()).keys(),
    Dict[object, object](()).items(),
))


@pytest.mark.parametrize("x", OKS, ids=OKS.iter().map(lambda x: x.__class__.__name__))
def test_is_pyocontainer(x: PyoContainer[object]) -> None:
    assert isinstance(x, PyoContainer)
    assert issubclass(type(x), PyoContainer)


@NO_ABSTRACT_METHODS
def test_abstract_methods() -> None:
    validate_abstract_methods(PyoContainer, "__contains__")


@NO_SUBCLASSHOOK
def test_isinstance() -> None:
    validate_isinstance(PyoContainer, "__contains__")


# PyoContainer membership test should check identity first
class CustomSequence(PyoSequence[object]):
    def __init__(self, seq: Sequence[object]) -> None:
        self._seq: Sequence[object] = seq

    @override
    # pyrefly: ignore [bad-override]
    def __getitem__(self, index: int) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
        return self._seq[index]

    @override
    def __len__(self) -> int:
        return len(self._seq)


nan = float("nan")

CONTAINERS: Sequence[Container[object]] = (
    CustomSequence((nan, NEVER_EQ, nan)),
    PyoItemsView[object, object]({1: nan, 2: NEVER_EQ}),
    PyoKeysView({1: nan, 2: NEVER_EQ}),
    PyoValuesView({1: nan, 2: NEVER_EQ}),
)


def test_issue26915_seq() -> None:
    seq = CustomSequence([nan, NEVER_EQ, nan])
    assert seq.index(nan) == 0
    assert seq.index(NEVER_EQ) == 1
    assert seq.count(nan) == 2
    assert seq.count(NEVER_EQ) == 1


@pytest.mark.parametrize("container", CONTAINERS)
def test_issue26915(container: Container[object]) -> None:
    # pyrefly: ignore [not-iterable]
    for elem in container:  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # ty: ignore[not-iterable]
        # pyrefly: ignore[unknown-from-error]
        assert elem in container
