import pytest

from pyochain.collections import SortedList

from ._utils import LIST_CLASSES, List


def test_init_err() -> None:
    with pytest.raises(TypeError):
        _ = SortedList((object(), object()))  # pyright: ignore[reportArgumentType, reportUnknownVariableType]


@LIST_CLASSES
def test_mul_overflow(cls: type[List]) -> None:
    with pytest.raises(MemoryError):
        _ = cls((1, 2, 3, 4)) * (2**62)
