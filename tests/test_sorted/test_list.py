import pytest

from pyochain import Iter

from ._utils import LIST_CLASSES, List, update_list


@LIST_CLASSES
def test_mul_negative(cls: type[List]) -> None:
    out = cls((1, 2, 3)) * -1
    assert len(out) == 0


@pytest.mark.skip("currently deadlock")
@LIST_CLASSES
@pytest.mark.parametrize(
    ("data", "expected"), (((), (3, 4)), ((1, 2, 3), (1, 2, 3, 4)))
)
def test_update_reads_self(
    cls: type[List], data: tuple[int, ...], expected: tuple[int, ...]
) -> None:
    lst = cls(data)
    update_list(lst, Iter((3, 4)).filter(lambda x: x not in lst))
    assert tuple(lst) == expected
