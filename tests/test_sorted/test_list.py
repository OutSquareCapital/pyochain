from ._utils import LIST_CLASSES, List


@LIST_CLASSES
def test_mul_negative(cls: type[List]) -> None:
    out = cls((1, 2, 3)) * -1
    assert len(out) == 0
