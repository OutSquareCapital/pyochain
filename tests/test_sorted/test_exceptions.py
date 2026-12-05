import pytest
import sortedcontainers as sc

from pyochain import Range
from pyochain.collections import SortedList

from ._utils import LIST_CLASSES, SORTED_CLS, List


def test_init_err() -> None:
    with pytest.raises(TypeError):
        _ = SortedList((object(), object()))  # pyright: ignore[reportArgumentType, reportUnknownVariableType]


@LIST_CLASSES
def test_mul_overflow(cls: type[List]) -> None:
    with pytest.raises(MemoryError):
        _ = cls((1, 2, 3, 4)) * (2**62)


class _RaisingLt:
    """Raises from `__lt__` once `limit` comparisons were made."""

    calls: int = 0
    limit: int = 0

    def __init__(self, value: int) -> None:
        self.value: int = value

    def __lt__(self, other: "_RaisingLt") -> bool:
        _RaisingLt.calls += 1
        if _RaisingLt.calls > _RaisingLt.limit:
            msg = "lt"
            raise ValueError(msg)
        return self.value < other.value


@pytest.mark.parametrize("cls", SORTED_CLS)
def test_init_lt_err(
    cls: type[SortedList[_RaisingLt] | sc.SortedList[_RaisingLt]],
) -> None:
    """The first error of `__lt__` is raised, whatever the comparisons the sort still had to do."""
    _RaisingLt.calls, _RaisingLt.limit = 0, 15
    with pytest.raises(ValueError, match="lt"):
        _ = Range(0, 21).iter().map(lambda i: _RaisingLt((i * 7919) % 503)).pipe(cls)
