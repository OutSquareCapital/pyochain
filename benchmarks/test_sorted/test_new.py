"""Additional benchmarks not presents in the original `sortedcontainers` package."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Final

import pytest

from benchmarks._utils import SIZE_PARAMS, SIZES
from pyochain.builtins import Range, Seq
from pyochain.iterators import Iter

from ._utils import (
    DICT_PARAMS,
    LST_PARAMS,
    SC_SIZES,
    SEQ_PARAMS,
    Dict,
    List,
    SortedCollection,
    SortedSequence,
    into_sorted,
    run_pedantic,
    shuffled,
    shuffled_pairs,
    update,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from _pytest.mark import MarkDecorator, ParameterSet

    from pyochain.abc import PyoIterable, PyoIterator

    from .._utils import BenchFixture

type SliceFn = Callable[[int], slice]
type InputFn = Callable[[int], PyoIterable[int]]
type LengthFn = Callable[[int], int]
type RangeFn = Callable[[int, int], Iterable[int]]


def into_inputs[T](inputs: PyoIterator[tuple[T, str]]) -> Seq[ParameterSet]:
    return inputs.map_star(lambda f, name: pytest.param(f, id=name)).collect(Seq)


SLICES: Final[Seq[object]] = Iter[tuple[SliceFn, str]](
    (lambda _: slice(None), "full"),
    (lambda n: slice(n // 2, n // 2 + n // 16), "partial"),
    (lambda n: slice(n - n // 16, None), "to_end"),
    (lambda n: slice(n // 4, 3 * n // 4), "large"),
    (lambda n: slice(n // 4, None), "large_to_end"),
    (lambda n: slice(n // 2 + n // 16, n // 2, -1), "backward"),
    (lambda _: slice(None, None, 10), "step"),
    (lambda _: slice(None, None, -10), "backward_step"),
    (lambda n: slice(None, None, n // 4), "huge_step"),
).pipe(into_inputs)
"""One slice per path of `ops::Slice` and `ForwardSlice`, built from the size of the collection."""
NUM: Final[int] = 3
"""Number of times to multiply the list in `test_mul` and `test_imul`."""
GROUP_LEN: Final[int] = 10
"""Number of equal items per group in the `grouped` inputs of `test_mul`."""
DICT_STEPS: Final[MarkDecorator] = pytest.mark.parametrize(
    "step", (pytest.param(1, id="rebuild"), pytest.param(100, id="per_key"))
)


def partition(size: int) -> Seq[int]:
    return (
        Range(NUM)
        .rev()
        .flat_map(lambda p: Range(p * size // NUM, (p + 1) * size // NUM))
        .collect(Seq)
    )


@pytest.mark.parametrize("slc", SLICES)
@LST_PARAMS
@SC_SIZES
def test_getitem_slice(
    benchmark: BenchFixture, cls: type[List], size: int, slc: SliceFn
) -> None:
    seq = cls(Range(size))
    idx = slc(size)
    _ = benchmark(lambda: seq[idx])


LENGTHS: Final[MarkDecorator] = pytest.mark.parametrize(
    "length",
    Iter[tuple[LengthFn, str]](
        (lambda _: 10, "short"), (lambda n: n // 2, "long")
    ).pipe(into_inputs),
)


@LENGTHS
@LST_PARAMS
@SC_SIZES
def test_irange(
    benchmark: BenchFixture, cls: type[List], size: int, length: LengthFn
) -> None:
    run_range(benchmark, Range(size).pipe(cls).irange, size, length)


@LENGTHS
@LST_PARAMS
@SC_SIZES
def test_islice(
    benchmark: BenchFixture, cls: type[List], size: int, length: LengthFn
) -> None:
    run_range(benchmark, Range(size).pipe(cls).islice, size, length)


def run_range(benchmark: BenchFixture, f: RangeFn, size: int, length: LengthFn) -> None:
    start = size // 4
    stop = start + length(size)

    def target() -> None:
        for _ in f(start, stop):
            pass

    benchmark(target)


@pytest.mark.parametrize("slc", SLICES)
@SEQ_PARAMS
@SC_SIZES
def test_delitem_slice(
    benchmark: BenchFixture, cls: type[SortedSequence], size: int, slc: SliceFn
) -> None:
    idx = slc(size)

    def f(seq: SortedSequence) -> None:
        del seq[idx]

    run_pedantic(benchmark, cls, size, f)


@pytest.mark.parametrize("step", (100, 1_000))
@SEQ_PARAMS
@pytest.mark.parametrize("size", SIZES[-2:])
def test_delitem_step(
    benchmark: BenchFixture, cls: type[SortedSequence], size: int, step: int
) -> None:
    """Steps of the order of a chunk (`load` = 1000), where deleting by filtering the chunks can stop beating deleting the items one by one.\n
    Independent of the size of the collection."""
    idx = slice(None, None, step)

    def f(seq: SortedSequence) -> None:
        del seq[idx]

    run_pedantic(benchmark, cls, size, f)


@pytest.mark.parametrize(
    "inputs",
    Iter[tuple[InputFn, str]](
        (Range, "distinct"),
        (
            lambda size: Range(size).iter().map(lambda x: x // GROUP_LEN).collect(Seq),
            "grouped",
        ),
    ).pipe(into_inputs),
)
@LST_PARAMS
@SC_SIZES
def test_mul(
    benchmark: BenchFixture, cls: type[List], size: int, inputs: InputFn
) -> None:
    lst = cls(inputs(size))
    _ = benchmark(lambda: lst * NUM)


@LST_PARAMS
@SC_SIZES
def test_imul(benchmark: BenchFixture, cls: type[List], size: int) -> None:
    def f(lst: List) -> None:
        lst *= NUM

    run_pedantic(benchmark, cls, size, f)


@pytest.mark.parametrize(
    "inputs",
    Iter[tuple[InputFn, str]](
        (lambda size: Seq(Range(size)), "sorted"), (partition, "partitioned")
    ).pipe(into_inputs),
)
@SEQ_PARAMS
@SIZE_PARAMS
def test_init_sorted(
    benchmark: BenchFixture, cls: type[SortedCollection], size: int, inputs: InputFn
) -> None:
    values = inputs(size)
    assert len(benchmark(cls, values)) == size  # pyright: ignore[reportCallIssue]


@DICT_PARAMS
@SIZE_PARAMS
def test_dict_copy(benchmark: BenchFixture, cls: type[Dict], size: int) -> None:
    obj = Range(size).iter().enumerate().collect(cls)
    assert obj == obj.copy()
    _ = benchmark(obj.copy)


@LST_PARAMS
@SC_SIZES
def test_update_tail(benchmark: BenchFixture, cls: type[List], size: int) -> None:
    """`size // 8` values greater than all the others.\n
    Few enough to be inserted in place rather than re-sorting the list, and all of them land in the last chunk."""
    update(benchmark, cls, size, Range(size, size + size // 8))


@LST_PARAMS
@SC_SIZES
def test_update_interleaved(
    benchmark: BenchFixture, cls: type[List], size: int
) -> None:
    """Each of the last `size // 16` values added twice: `size // 8` values in total, as in `test_update_tail`.\n
    Each one lands next to its equal, so the new items alternate with the existing ones, and make their chunks overflow."""
    values = (
        Range(size - size // 16, size).iter().flat_map(lambda x: (x, x)).collect(Seq)
    )
    update(benchmark, cls, size, values)


@DICT_STEPS
@DICT_PARAMS
@SC_SIZES
def test_update_dict(
    benchmark: BenchFixture, cls: type[Dict], size: int, step: int
) -> None:
    values = shuffled_pairs(size, step)
    run_pedantic(benchmark, cls, size, lambda dct: dct.update(values))


@DICT_STEPS
@DICT_PARAMS
@SC_SIZES
def test_or_dict(
    benchmark: BenchFixture, cls: type[Dict], size: int, step: int
) -> None:
    other = dict(shuffled_pairs(2 * size, step))
    _ = benchmark(operator.or_, into_sorted(Range(size), cls), other)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType, reportUnknownVariableType]


@LST_PARAMS
@SC_SIZES
def test_add_list(benchmark: BenchFixture, cls: type[List], size: int) -> None:
    _ = benchmark(operator.add, cls(Range(size)), shuffled(size))
