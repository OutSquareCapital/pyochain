from typing import final, override

import pytest

from pyochain.builtins import Seq


@final
class _NotComparable:
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    @override
    def __eq__(self, other: object) -> bool:
        raise TypeError


def test_eq_raises_original_error() -> None:
    left, right = Seq((_NotComparable(),)), (_NotComparable(),)
    with pytest.raises(TypeError):
        _ = left == right
    with pytest.raises(TypeError):
        _ = left == Seq(right)


def test_hash_requires_hashable_elements() -> None:
    assert hash(Seq(1, 2)) == hash((1, 2))
    with pytest.raises(TypeError):
        _ = hash(Seq([1], [2]))
