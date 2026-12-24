from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING, Any, Literal, Never, assert_never, assert_type

from pyochain import iterator
from pyochain.abc import PyoIterable, PyoIterator
from pyochain.builtins import Dict, Range, Seq
from pyochain.option import Some

from ._utils import Animal, Dog

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


def check_iter_covariance() -> None:
    a = assert_type(iterator.of(Dog()), PyoIterator[Dog])
    b = assert_type(a.batched(1, strict=True).flatten(), PyoIterator[Dog])
    _a = assert_type(a.batched(1, strict=True).map_star(str), PyoIterator[str])
    _b: PyoIterator[Animal] = a
    _c: PyoIterator[Animal] = a
    _f: Iterator[Animal] = a
    _g: PyoIterator[Animal] = b
    _j: Iterator[Animal] = b


def check_iter_constructor() -> None:
    _ = assert_type(Seq[str]().iter(), PyoIterator[str])
    _ = assert_type(iterator.of(()), PyoIterator[tuple[()]])
    _ = assert_type(Range(3).iter(), PyoIterator[int])
    _ = assert_type(Range(3).iter().map(str), PyoIterator[str])
    _ = assert_type(iterator.of(1), PyoIterator[int])  # ty: ignore[type-assertion-failure]
    # ty infer the Literal
    # pyrefly: ignore [assert-type]
    _ = assert_type(iterator.of(1), PyoIterator[Literal[1]])  # pyright: ignore[reportAssertTypeFailure]
    _ = assert_type(iterator.of(1, 2, 3), PyoIterator[int])  # ty: ignore[type-assertion-failure]
    # pyrefly: ignore [assert-type]
    _ = assert_type(iterator.of(1, 2, 3), PyoIterator[Literal[1, 2, 3]])  # pyright: ignore[reportAssertTypeFailure]
    _ = assert_type(Dict[str, str]().items().iter(), PyoIterator[tuple[str, str]])


def check_iter_flatten() -> None:
    nested = (
        Range(3)
        .iter()
        .map(
            lambda x: (
                Range(x)
                .iter()
                .map(lambda y: Range(y).iter().map(lambda z: Range(z).pipe(list)))
            )
        )
    )
    _ = assert_type(nested, PyoIterator[PyoIterator[PyoIterator[list[int]]]])
    one = assert_type(nested.flatten(), PyoIterator[PyoIterator[list[int]]])
    two = assert_type(one.flatten(), PyoIterator[list[int]])
    _ = assert_type(two.flatten(), PyoIterator[int])


def check_iter_flatten_fail(x: PyoIterator[int]) -> None:
    _fail = assert_type(x.flatten(), Never)


def check_chain_covariance[T, S](base: PyoIterable[T], *others: Iterable[S]) -> None:
    _ = assert_type(base.iter().chain(*others), PyoIterator[T | S])
    _ = assert_type(itertools.chain(base, *others), itertools.chain[T | S])


def check_map_juxt() -> None:
    funcs = (float, str, bool)
    out = (
        Range(3)
        .iter()
        .map_juxt(float, str, bool, lambda x: [x, "hello"], *funcs)
        .filter_star(
            lambda f, s, b, lst, _, _a, _b: (
                f > 1.0 and s == "2" and b is True and lst[1] == "hello"
            )
        )
        .collect(Seq)
    )
    _ = assert_type(
        out, Seq[tuple[float, str, bool, list[int | str], float, str, bool]]
    )


def check_map_star() -> None:
    out = (
        Range(3)
        .iter()
        .map(lambda x: (x, str(x), bool(x)))
        .map_star(lambda x, s, b: (x + 1, s + "!", not b))
        .collect(Seq)
    )
    _ = assert_type(out, Seq[tuple[int, str, bool]])


def check_starred(failure: bool) -> None:
    r = assert_type(Range(3).iter(), PyoIterator[int])
    r_star = assert_type(r.batched(1, strict=True), PyoIterator[tuple[int]])
    match failure:
        case True:
            # pyrefly: ignore[assert-type, bad-argument-type]
            _ = assert_type(r.map_star(str), Any)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportUnknownVariableType]  # ty: ignore[invalid-argument-type, type-assertion-failure]
            # pyrefly: ignore[assert-type, bad-argument-type]
            _ = assert_type(r.filter_star(str), Any)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # ty: ignore[no-matching-overload]
            # pyrefly: ignore[assert-type, bad-argument-type]
            _ = assert_type(r.filter_map_star(Some), Any)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportUnknownVariableType]  # ty: ignore[invalid-argument-type, type-assertion-failure]
            # pyrefly: ignore[assert-type, bad-argument-type, incompatible-overload-argument]
            _ = assert_type(r.fold_star(1, str), Any)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # ty: ignore[invalid-argument-type, type-assertion-failure]
        case False:
            _ = assert_type(r_star.map_star(str), PyoIterator[str])
            _ = assert_type(r_star.filter_star(str), PyoIterator[tuple[int]])
            _ = assert_type(r_star.filter_map_star(Some), PyoIterator[int])


def check_lit_inference_on_fold() -> None:
    """ty infer the Literal wrongly."""
    r_star = Range(3).iter().batched(1, strict=True)
    _ = assert_type(r_star.fold_star(0, operator.add), int)  # ty: ignore[type-assertion-failure]
    # pyrefly: ignore[assert-type]
    _ = assert_type(  # pyright: ignore[reportAssertTypeFailure]
        r_star.fold_star(0, operator.add),
        Literal[0],
    )


def check_map_windows(failure: int) -> None:
    data = Range(3).iter()
    # pyrefly: ignore [no-matching-overload]
    _ = assert_type(data.map_windows_star(1, operator.add), Any)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]  # ty: ignore[no-matching-overload]
    _ = assert_type(data.map_windows_star(2, operator.add), PyoIterator[int])
    _ = assert_type(data.map_windows(3, sum), PyoIterator[int])
    _ = assert_type(data.map_windows_star(2, _varargs), PyoIterator[int])
    _ = assert_type(data.map_windows_star(3, _varargs), PyoIterator[int])
    match failure:
        case 0:
            _ = assert_never(data.map_windows(0, operator.add))
        case _:
            _ = assert_never(data.enumerate().map_windows_star(0, operator.add))


def check_for_each_star() -> None:

    data_tup = Range(3).iter().map(lambda _: Range(10)).map(tuple)
    data_2 = Range(3).iter().map(lambda x: (x, x + 1))

    _ = assert_type(data_tup.for_each_star(_varargs), None)
    _ = assert_type(data_2.for_each_star(_varargs), None)
    _ = assert_type(data_2.for_each_star(operator.add), None)


def _varargs(*x: int) -> int:
    return sum(x)
