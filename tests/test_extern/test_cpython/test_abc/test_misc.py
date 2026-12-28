from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pyochain.abc import (
    PyoCollection,
    PyoContainer,
    PyoIterable,
    PyoIterator,
    PyoMapping,
    PyoReversible,
    PyoSequence,
    PyoSized,
)

if TYPE_CHECKING:
    from abc import ABCMeta
    from collections.abc import Sequence

REGISTERABLES: Sequence[type[object]] = (
    PyoIterable,
    PyoIterator,
    PyoReversible,
    PyoSized,
    PyoContainer,
)


@pytest.mark.parametrize("cls", REGISTERABLES)
def test_direct_subclassing(cls: type[object]) -> None:

    class C(cls):  # zuban: ignore[misc]  # ty: ignore[unsupported-base]
        pass

    assert issubclass(C, cls)
    assert not issubclass(int, C)


@pytest.mark.parametrize("cls", REGISTERABLES)
def test_registration(cls: ABCMeta) -> None:
    class C:
        # pyrefly: ignore[implicit-any-attribute, partially-unknown-type]
        __hash__ = None  # Make sure it isn't hashable by default  # pyright: ignore[reportAssignmentType, reportUnannotatedClassAttribute]

    assert not issubclass(C, cls)
    _ = cls.register(C)
    assert issubclass(C, cls)


# From TestPyoCollectionABCs
# TODO: For now, we only test some virtual inheritance properties.
# We should also test the proper behavior of the collection ABCs
# as real base classes or mix-in classes.


def test_illegal_patma_flags() -> None:
    with pytest.raises(TypeError):
        # pyrefly: ignore [implicit-abstract-class]
        class Both(PyoCollection[object]):  # pyright: ignore[reportImplicitAbstractClass, reportUnusedClass]
            __abc_tpflags__ = PyoSequence.__flags__ | PyoMapping.__flags__  # pyright: ignore[reportUnannotatedClassAttribute]
