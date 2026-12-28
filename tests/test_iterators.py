import operator
from collections.abc import Callable, Iterator

import pytest

from pyochain import iterator
from pyochain.abc import PyoIterator
from pyochain.builtins import Dict, Range, Seq
from pyochain.decorators import Catch
from pyochain.option import Option, Some
from pyochain.result import Ok

type NextIf = Callable[[iterator.Peekable[int]], Option[int]]
type Search = Callable[[PyoIterator[int], Callable[[int], bool]], object]


@pytest.mark.parametrize(
    "next_if",
    Dict[str, NextIf](
        next_if=lambda it: it.next_if(lambda x: x == 0),
        next_if_eq=lambda it: it.next_if_eq(0),
        next_if_map=lambda it: it.next_if_map(Ok[int, int]),
    )
    .items()
    .iter()
    .map_star(lambda name, f: pytest.param(f, id=name))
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
            vals = iterator.repeat(1).take(5).map_windows(length, sum).sum()
            assert vals == 5


def test_empty() -> None:
    a = Seq(1, 2, 3)
    b = iterator.empty().chain(a).collect(Seq)
    assert a == b


def test_adapt() -> None:
    assert Range(3).iter().adapt(_reversed).collect(Seq) == (2, 1, 0)
    assert Range(3).iter().adapt(_reversed, 1).collect(Seq) == (1, 0)
    assert Range(3).iter().adapt(_reversed, skip=1).collect(Seq) == (1, 0)


def test_try_methods_accept_any_callable() -> None:
    add = Catch(TypeError)(operator.add)
    assert Range(3).iter().try_fold(1, add) == Ok(4)
    assert Range(3).iter().try_reduce(add) == Ok(Some(3))
    assert Range(3).iter().try_find(Catch(TypeError)(operator.truth)) == Ok(Some(1))
    assert Range(3).iter().try_for_each(Ok[int, int]) == Ok(())


@pytest.mark.parametrize(
    "search",
    Dict[str, Search](
        all=lambda it, f: it.all(f),
        any=lambda it, f: it.any(f),
        find=lambda it, f: it.find(f),
    )
    .items()
    .iter()
    .map_star(lambda name, f: pytest.param(f, id=name))
    .collect(Seq),
)
def test_search_raises_original_error(search: Search) -> None:
    with pytest.raises(ZeroDivisionError):
        _ = search(Range(2).iter(), _is_inverse)
    with pytest.raises(ZeroDivisionError):
        _ = search(Range(2).iter().map(_is_inverse), bool)


def _is_inverse(n: int) -> bool:
    return 1 // n == n


def _reversed(data: Iterator[int], skip: int = 0) -> list[int]:
    return sorted(data, reverse=True)[skip:]


def _with_err(length: int, err: type[Exception]) -> None:
    it = iterator.once(1)
    with pytest.raises(err):
        _ = it.map_windows(length, len)
    with pytest.raises(err):
        _ = it.map_windows_star(length, iterator.of)
