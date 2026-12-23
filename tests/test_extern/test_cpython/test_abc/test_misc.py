from __future__ import annotations

from collections.abc import Sequence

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

REGISTERABLES: Sequence[type[object]] = (
    PyoIterable,
    PyoIterator,
    PyoReversible,
    PyoSized,
    PyoContainer,
)


@pytest.mark.parametrize("cls", REGISTERABLES)
def test_direct_subclassing(cls: type) -> None:

    # pyrefly: ignore[unknown-base-class]
    class C(cls):  # pyright: ignore[reportUntypedBaseClass]  # ty: ignore[unsupported-base]
        pass

    assert issubclass(C, cls)
    assert not issubclass(int, C)


@pytest.mark.parametrize("cls", REGISTERABLES)
def test_registration(cls: type) -> None:
    class C:
        # pyrefly: ignore[implicit-any-attribute, partially-unknown-type]
        __hash__ = None  # Make sure it isn't hashable by default  # pyright: ignore[reportAssignmentType, reportUnannotatedClassAttribute]

    assert not issubclass(C, cls)
    # pyrefly: ignore[unknown-attribute-access]
    cls.register(C)  # pyright: ignore[reportUnknownMemberType]  # ty: ignore[unresolved-attribute]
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
