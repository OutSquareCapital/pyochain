from collections.abc import Callable

import pytest

from pyochain.builtins import Range, Seq
from pyochain.iterators import Iter, Peekable
from pyochain.option import Option, Some
from pyochain.result import Ok

type NextIf = Callable[[Peekable[int]], Option[int]]


@pytest.mark.parametrize(
    "next_if",
    Iter[tuple[NextIf, str]](
        (lambda it: it.next_if(lambda x: x == 0), "next_if"),
        (lambda it: it.next_if_eq(0), "next_if_eq"),
        (lambda it: it.next_if_map(Ok[int, int]), "next_if_map"),
    )
    .map_star(lambda f, name: pytest.param(f, id=name))
    .collect(Seq),
)
def test_next_if_after_peek(next_if: NextIf) -> None:
    it = Range(2).iter().peekable()
    assert it.peek() == Some(0)
    assert next_if(it) == Some(0)
    assert it.next() == Some(1)


@pytest.mark.parametrize("length", (-1, 0, 1))
def test_map_windows_fail(length: int) -> None:
    match length:
        case -1:
            _with_err(length, OverflowError)
        case 0:
            _with_err(length, ValueError)
        case _:
            vals = Iter.repeat(1).take(5).map_windows(length, sum).sum()
            assert vals == 5


def _with_err(length: int, err: type[Exception]) -> None:
    it = Iter.once(1)
    with pytest.raises(err):
        _ = it.map_windows(length, len)
    with pytest.raises(err):
        _ = it.map_windows_star(length, Iter.of)
