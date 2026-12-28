"""This modules contains tests that for the most part have been adapted from the CPython test suite for `heapq` functions.

Most modifications entails the conversion from `unittest` to `pytest`, the OOP shift (from functional paradigm to class-based), and the use of `HeapMin` and `HeapMax` instead of the `heapq` functions.

The original lives at:

https://github.com/python/cpython/blob/main/Lib/test/test_heapq.py
"""

from __future__ import annotations

import random
from itertools import chain
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Concatenate, Never, Self, final, override

import pytest

from pyochain.builtins import Vec
from pyochain.collections import Heap, HeapMax, HeapMin

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from _typeshed import SupportsRichComparison

    type HeapMethod[**P, T: SupportsRichComparison, R] = Callable[
        Concatenate[Heap[T], P], R
    ]


def test_push_pop() -> None:
    # 1) Push 16 random numbers and pop them off, verifying all's OK.
    heap = HeapMin[float]([])
    data: list[float] = []
    check_invariant(heap)
    for _i in range(16):
        item = random.random()
        data.append(item)
        heap.push(item)
        check_invariant(heap)
    results: list[float] = []
    # pyrefly: ignore[implicit-bool]
    while heap:
        item = heap.pop()
        check_invariant(heap)
        results.append(item)
    data_sorted = data.copy()
    data_sorted.sort()
    assert data_sorted == results
    # 2) Check that the invariant holds for a sorted array
    check_invariant(results)

    with pytest.raises(TypeError):
        # pyrefly: ignore [missing-argument]
        HeapMin[int]([]).push()  # zuban: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # ty: ignore[missing-argument]


def test_max_push_pop() -> None:
    # 1) Push 16 random numbers and pop them off, verifying all's OK.
    heap = HeapMax[float]([])
    data: list[float] = []
    check_max_invariant(heap)
    for _ in range(16):
        item = random.random()
        data.append(item)
        heap.push(item)
        check_max_invariant(heap)
    results: list[float] = []
    while len(heap) > 0:
        item = heap.pop()
        check_max_invariant(heap)
        results.append(item)
    data_sorted = data.copy()
    data_sorted.sort(reverse=True)

    assert data_sorted == results
    # 2) Check that the invariant holds for a sorted array
    check_max_invariant(results)
    with pytest.raises(TypeError):
        # pyrefly: ignore [missing-argument]
        HeapMax[int]([]).push()  # zuban: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # ty: ignore[missing-argument]


def test_heapify() -> None:
    for size in [*list(range(3)), 20]:
        heap = HeapMin([random.random() for _ in range(size)])
        check_invariant(heap)


def check_invariant(heap: Sequence[float]) -> None:
    # Check the heap invariant.
    for pos, item in enumerate(heap):
        if pos != 0:  # pos 0 has no parent
            parentpos = (pos - 1) >> 1
            assert heap[parentpos] <= item


def test_heapify_max() -> None:
    for size in [*list(range(3)), 20]:
        heap = HeapMax([random.random() for _ in range(size)])
        check_max_invariant(heap)


def check_max_invariant[T: SupportsRichComparison](heap: Sequence[T]) -> None:
    for pos, item in enumerate(heap[1:], start=1):
        parentpos = (pos - 1) >> 1
        # pyrefly: ignore [unsupported-operation]
        assert heap[parentpos] >= item  # pyright: ignore[reportOperatorIssue]  # ty: ignore[unsupported-operator]


def test_naive_nbest() -> None:
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMin[int]([])
    for item in data:
        _ = heap.push(item)
        if len(heap) > 10:
            _ = heap.pop()
    assert heap.iter().sort() == sorted(data)[-10:]


def test_nbest() -> None:
    # Less-naive "N-best" algorithm, much faster (if len(data) is big
    # enough <wink>) than sorting all of data.
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMin[int](data[:3])
    for item in data[3:]:
        if item > heap[0]:  # this gets rarer the longer we run
            _ = heap.replace(item)
    assert list(heapiter(heap)) == sorted(data)[-3:]
    with pytest.raises(IndexError):
        # pyrefly: ignore [bad-argument-type]
        _ = HeapMin[int]([]).replace(None)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def test_nbest_maxheap() -> None:
    # With a max heap instead of a min heap, the "N-best" algorithm can
    # go even faster still via heapify'ing all of data (linear time), then
    # doing 10 heappops (10 log-time steps).
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMax(data.copy())
    result = [heap.pop() for _ in range(3)]
    result.reverse()
    assert result == sorted(data)[-3:]


def test_nbest_with_pushpop() -> None:
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMin(data[:3])
    for item in data[3:]:
        _ = heap.push_pop(item)
    assert list(heapiter(heap)) == sorted(data)[-3:]
    assert HeapMin[str]([]).push_pop("x") == "x"


def heapiter[T: SupportsRichComparison](heap: HeapMin[T]) -> Iterator[T]:
    # An iterator returning a heap's elements, smallest-first.
    try:
        while True:
            yield heap.pop()
    except IndexError:
        pass


def test_naive_nworst() -> None:
    # Max-heap variant of "test_naive_nbest"
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMax[int]([])
    for item in data:
        heap.push(item)
        if heap.len() > 10:
            _ = heap.pop()
    assert heap.iter().sort() == sorted(data)[:10]


def test_nworst() -> None:
    # Max-heap variant of "test_nbest"
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMax(data[:3])
    for item in data[3:]:
        if item < heap[0]:  # this gets rarer the longer we run
            _ = heap.replace(item)
    expected = sorted(data, reverse=True)[-3:]
    assert list(heapiter_max(heap)) == expected
    with pytest.raises(IndexError):
        # pyrefly: ignore [bad-argument-type]
        _ = HeapMax[int]([]).replace(None)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def test_nworst_minheap() -> None:
    # Min-heap variant of "test_nbest_maxheap"
    data = [random.randrange(20) for _ in range(10)]
    heap = HeapMin(data.copy())
    result = [heap.pop() for _ in range(3)]
    result.reverse()
    expected = sorted(data, reverse=True)[-3:]
    assert result == expected


def test_nworst_with_pushpop() -> None:
    # Max-heap variant of "test_nbest_with_pushpop"
    data = Vec([random.randrange(20) for _ in range(10)])
    heap = HeapMax(data[:3])
    for item in data[3:]:
        _ = heap.push_pop(item)
    expected = data.iter().sort(reverse=True)[-3:]
    assert list(heapiter_max(heap)) == expected
    assert HeapMax[str]([]).push_pop("x") == "x"


def heapiter_max[T: SupportsRichComparison](heap: HeapMax[T]) -> Iterator[T]:
    # An iterator returning a max-heap's elements, largest-first.
    try:
        while True:
            yield heap.pop()
    except IndexError:
        pass


def test_pushpop() -> None:
    h = HeapMin[int]([])
    x = h.push_pop(10)
    assert (h, x) == ([], 10)

    h = HeapMin[float]([10])
    x = h.push_pop(10.0)
    assert (h, x) == ([10], 10.0)
    assert type(h[0]) is int
    assert type(x) is float

    h = HeapMin([10])
    x = h.push_pop(9)
    assert (h, x) == ([10], 9)

    h = HeapMin([10])
    x = h.push_pop(11)
    assert (h, x) == ([11], 10)


def test_pushpop_max() -> None:
    h = HeapMax[int]([])
    x = h.push_pop(10)
    assert (h, x) == ([], 10)

    h = HeapMax[float]([10])
    x = h.push_pop(10.0)
    assert (h, x) == ([10], 10.0)
    assert isinstance(h[0], int)
    assert isinstance(x, float)

    h = HeapMax([10])
    x = h.push_pop(11)
    assert (h, x) == ([10], 11)

    h = HeapMax([10])
    x = h.push_pop(9)
    assert (h, x) == ([9], 10)


def test_heappop_max() -> None:
    # heapop_max has an optimization for one-item lists which isn't
    # covered in other tests, so test that case explicitly here
    h = HeapMax([3, 2])
    assert h.pop() == 3
    assert h.pop() == 2


def test_heapsort() -> None:
    # Exercise everything with repeated heapsort checks
    for trial in range(10):
        size = random.randrange(5)
        data = [random.randrange(25) for _ in range(size)]
        # pyrefly: ignore[implicit-bool]
        if trial & 1:  # Half of the time, use heapify
            heap: HeapMin[int] = HeapMin(data.copy())
        else:  # The rest of the time, use push
            heap = HeapMin([])
            for item in data:
                _ = heap.push(item)
        heap_sorted = [heap.pop() for _ in range(size)]
        assert heap_sorted == sorted(data)


@pytest.mark.parametrize("trial", range(10))
def test_heapsort_max(trial: int) -> None:
    size = random.randrange(5)
    data = [random.randrange(25) for _ in range(size)]
    # pyrefly: ignore[implicit-bool]
    if trial & 1:  # Half of the time, use heapify_max
        heap: HeapMax[int] = HeapMax(data.copy())
    else:  # The rest of the time, use push_max
        heap = HeapMax([])
        for item in data:
            _ = heap.push(item)
    heap_sorted = [heap.pop() for _ in range(size)]
    assert heap_sorted == sorted(data, reverse=True)


def test_merge() -> None:
    inputs: list[list[tuple[str, int]]] = []
    for _i in range(random.randrange(25)):
        row: list[tuple[str, int]] = []
        for _j in range(random.randrange(10)):
            tup = random.choice("ABC"), random.randrange(-50, 50)
            row.append(tup)
        inputs.append(row)

    for key in [None, itemgetter(0), itemgetter(1), itemgetter(1, 0)]:
        for reverse in [False, True]:
            base = HeapMin[tuple[str, int]]([])
            seqs = [sorted(seq, key=key, reverse=reverse) for seq in inputs]
            assert sorted(chain(*inputs), key=key, reverse=reverse) == list(
                base.merge(*seqs, key=key, reverse=reverse)
            )
            assert list(base.merge()) == []


def test_empty_merges() -> None:
    # Merging two empty lists (with or without a key) should produce
    # another empty list.
    assert list(HeapMin[int]([]).merge([])) == []
    assert list(HeapMin[int]([]).merge([], key=lambda _: 6)) == []


def test_merge_does_not_suppress_index_error() -> None:
    # Issue 19018: Heapq.merge suppresses IndexError from user generator
    def iterable() -> Iterator[int]:
        s = list(range(10))
        for i in range(20):
            yield s[i]  # IndexError when i > 10

    with pytest.raises(IndexError):
        _ = list(HeapMin[int]([]).merge(iterable(), iterable()))


def test_merge_stability() -> None:
    class Int(int):
        pass

    base = HeapMin[Int]([])
    others: list[list[Int]] = [[], [], [], []]
    for _i in range(20):
        stream = random.randrange(4)
        x = random.randrange(500)
        obj = Int(x)
        # pyrefly: ignore [missing-attribute]
        obj.pair = (x, stream)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[missing-attribute]
        others[stream].append(obj)
    for stream in others:
        stream.sort()
    # pyrefly: ignore[missing-attribute]
    result = base.merge(*others).map(lambda i: i.pair).collect(list[tuple[int, int]])  # ty: ignore[missing-attribute]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportUnknownLambdaType]
    assert result == sorted(result)


def test_nsmallest() -> None:
    data = HeapMin([(random.randrange(20), i) for i in range(10)])
    for f in (None, _op_for_n):
        for n in (0, 1, 2, 10, 100, 400, 999, 1000, 1100):
            assert list(data.n_smallest(n)) == sorted(data)[:n]
            assert list(data.n_smallest(n, key=f)) == sorted(data, key=f)[:n]


def test_nlargest() -> None:
    data = HeapMax([(random.randrange(20), i) for i in range(10)])
    for f in (None, _op_for_n):
        for n in (0, 1, 2, 10, 100, 400, 999, 1000, 1100):
            assert list(data.n_largest(n)) == sorted(data, reverse=True)[:n]
            assert (
                list(data.n_largest(n, key=f)) == sorted(data, key=f, reverse=True)[:n]
            )


def _op_for_n(x: Sequence[int]) -> int:
    return x[0] * 547 % 2000


def test_comparison_operator() -> None:
    # Issue 3051: Make sure heapq works with both __lt__
    # For python 3.0, __le__ alone is not enough
    class _HasX:  # ruff:ignore[class-as-data-structure]
        def __init__(self, x: float) -> None:
            self.x: float = x

    class ImplLT(_HasX):
        def __lt__(self, other: Self) -> bool:
            return self.x > other.x

    class ImplLE(_HasX):
        def __le__(self, other: Self) -> bool:
            return self.x >= other.x

    def hsort[T: SupportsRichComparison](
        data: list[float], comp: Callable[[float], _HasX]
    ) -> list[float]:
        # pyrefly: ignore [bad-specialization]
        heap = HeapMin[_HasX]([comp(x) for x in data])  # zuban: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]  # ty: ignore[invalid-type-arguments]
        return [heap.pop().x for _ in range(len(data))]

    data = [random.random() for _ in range(100)]
    target = sorted(data, reverse=True)
    assert hsort(data, ImplLT) == target
    with pytest.raises(TypeError):
        _ = hsort(data, ImplLE)


# ==============================================================================


class LenOnly:
    """Dummy sequence class defining __len__ but not __getitem__."""

    def __len__(self) -> int:
        return 10


@final
class CmpErr:  # ruff:ignore[eq-without-hash]
    """Dummy element that always raises an error during comparison."""

    @override
    def __eq__(self, other: object) -> Never:
        raise ZeroDivisionError

    __ne__ = __eq__

    def __lt__(self, other: object) -> Never:
        raise ZeroDivisionError

    def __le__(self, other: object) -> Never:
        raise ZeroDivisionError

    def __gt__(self, other: object) -> Never:
        raise ZeroDivisionError

    def __ge__(self, other: object) -> Never:
        raise ZeroDivisionError


class ImplGetItem:
    """Sequence using __getitem__."""

    def __init__(self, seqn: Heap[int]) -> None:
        self.seqn: Heap[int] = seqn

    def __getitem__(self, i: int) -> int:
        return self.seqn[i]


class ImplIterator:
    """Sequence using iterator protocol."""

    def __init__(self, seqn: Heap[int]) -> None:
        self.seqn: Heap[int] = seqn
        self.i: int = 0

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> int:
        if self.i >= len(self.seqn):
            raise StopIteration
        v = self.seqn[self.i]
        self.i += 1
        return v


class ImplGenerator:
    """Sequence using iterator protocol defined with a generator."""

    def __init__(self, seqn: Iterable[int]) -> None:
        self.seqn: Iterable[int] = seqn
        self.i: int = 0

    def __iter__(self) -> Iterator[int]:
        yield from self.seqn


class MissGetItemAndIter:
    """Missing __getitem__ and __iter__."""

    def __init__(self, seqn: Heap[int]) -> None:
        self.seqn: Heap[int] = seqn
        self.i: int = 0

    def __next__(self) -> int:
        if self.i >= len(self.seqn):
            raise StopIteration
        v = self.seqn[self.i]
        self.i += 1
        return v


class MissNext:
    """Iterator missing __next__()."""

    def __init__(self, seqn: Heap[int]) -> None:
        self.seqn: Heap[int] = seqn
        self.i: int = 0

    def __iter__(self) -> Self:
        return self


class PropagateException:
    """Test propagation of exceptions."""

    def __init__(self, seqn: Heap[int]) -> None:
        self.seqn: Heap[int] = seqn
        self.i: int = 0

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> None:
        # pyrefly: ignore [division-by-zero]
        _ = 3 // 0  # ty: ignore[division-by-zero]


class RaiseImmediateStop:
    """Test immediate stop."""

    def __init__(self, seqn: Heap[int]) -> None:
        pass

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Never:
        raise StopIteration


def multiple_iterators(seqn: Heap[int]) -> Iterator[int]:
    """Test multiple tiers of iterators."""
    return chain(
        map(
            lambda x: x,
            # pyrefly: ignore[bad-argument-type]
            reg_generator(ImplGenerator(ImplGetItem(seqn))),  # zuban: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        )
    )


def reg_generator(seqn: Heap[int]) -> Iterator[int]:
    """Regular generator."""
    yield from seqn


class SideEffectLT[T: SupportsRichComparison]:
    def __init__(self, value: int, heap: Heap[T]) -> None:
        self.value: int = value
        self.heap: Heap[T] = heap

    def __lt__(self, other: Self) -> bool:
        self.heap[:] = []
        return self.value < other.value


# TestErrorHandling:

CLS_AND_POP = (HeapMin[int], HeapMin[int].pop, HeapMax[int], HeapMax[int].pop)


@pytest.mark.parametrize("f", CLS_AND_POP)
def test_non_sequence(f: Callable[[Heap[int], object], int]) -> None:
    with pytest.raises((TypeError, AttributeError)):
        # pyrefly: ignore [bad-argument-count, bad-argument-type]
        _ = f(10)  # zuban: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[invalid-argument-type, missing-argument]


@pytest.mark.parametrize(
    "f",
    (
        HeapMin[int].push,
        HeapMin[int].replace,
        HeapMax[int].push,
        HeapMax[int].replace,
        HeapMin[int].n_largest,
        HeapMin[int].n_smallest,
    ),
)
def test_non_sequence_2_args(f: Callable[[Heap[int], int, int], object]) -> None:
    with pytest.raises((TypeError, AttributeError)):
        # pyrefly: ignore [bad-argument-count, bad-argument-type]
        _ = f(10, 10)  # zuban: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[missing-argument, invalid-argument-type]


@pytest.mark.parametrize("f", CLS_AND_POP)
def test_len_only_init_and_pop(f: Callable[[Heap[int], object], object]) -> None:
    with pytest.raises((TypeError, AttributeError)):
        # pyrefly: ignore [bad-argument-count, bad-argument-type]
        _ = f(LenOnly())  # zuban: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue,  reportUnknownVariableType]  # ty: ignore[invalid-argument-type, missing-argument]


@pytest.mark.parametrize(
    "f",
    (
        HeapMin[int].push,
        HeapMin[int].replace,
        HeapMax[int].push,
        HeapMax[int].replace,
    ),
)
def test_len_only_push_replace(f: Callable[[Heap[int], int], object]) -> None:
    with pytest.raises((TypeError, AttributeError)):
        # pyrefly: ignore [bad-argument-type]
        _ = f(LenOnly(), 10)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("f", (HeapMin[int].n_largest, HeapMin[int].n_smallest))
def test_len_only_nlargest_nsmallest(
    f: Callable[[Heap[int], int, int], object],
) -> None:
    with pytest.raises((TypeError, AttributeError)):
        # pyrefly: ignore [bad-argument-count, bad-argument-type]
        _ = f(2, LenOnly())  # zuban: ignore[arg-type, call-arg]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[invalid-argument-type, missing-argument]


CMP_DATA = [CmpErr(), CmpErr(), CmpErr()]


@pytest.mark.parametrize(
    "heap",
    (HeapMin.from_ref(CMP_DATA), HeapMax.from_ref(CMP_DATA.copy())),
)
def test_cmp_err(heap: Heap[CmpErr]) -> None:
    with pytest.raises(ZeroDivisionError):
        _ = heap.pop()
    with pytest.raises(ZeroDivisionError):
        # pyrefly: ignore [bad-argument-type]
        _ = heap.push(10)  # zuban: ignore[func-returns-value, arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(ZeroDivisionError):
        # pyrefly: ignore [bad-argument-type]
        _ = heap.replace(10)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(ZeroDivisionError):
        _ = heap.n_largest(2)
    with pytest.raises(ZeroDivisionError):
        _ = heap.n_smallest(2)


@pytest.mark.parametrize(
    "f",
    (
        *CLS_AND_POP,
        HeapMin[int].push,
        HeapMin[int].replace,
        HeapMax[int].push,
        HeapMax[int].replace,
        HeapMin[int].n_largest,
        HeapMin[int].n_smallest,
    ),
)
def test_arg_parsing(f: HeapMethod[..., int, object]) -> None:
    with pytest.raises((TypeError, AttributeError)):
        # pyrefly: ignore[bad-argument-type]
        _ = f(10)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("f", (HeapMin[float].n_largest, HeapMin[float].n_smallest))
@pytest.mark.parametrize("s", ("123", "", range(10), (1, 1.2)))
@pytest.mark.parametrize(
    "g", (ImplGetItem, ImplIterator, ImplGenerator, multiple_iterators, reg_generator)
)
def test_iterable_args(
    f: HeapMethod[[int], float, Iterable[float]],
    s: Sequence[float] | str | range,
    g: Callable[[Heap[float | str]], object],
) -> None:
    # pyrefly: ignore [bad-argument-type]
    assert list(f(HeapMin[float](g(s)), 2)) == list(  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
        # pyrefly: ignore [bad-argument-type]
        f(HeapMin[float](s), 2)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    )


@pytest.mark.parametrize("f", (HeapMin[float].n_largest, HeapMin[float].n_smallest))
@pytest.mark.parametrize("s", ("123", "", range(10), (1, 1.2), range(200, 220, 5)))
def test_iterable_args_exceptions(
    f: HeapMethod[[int], float, Iterable[float]],
    s: Sequence[float] | str | range,
) -> None:
    assert (
        # pyrefly: ignore[bad-argument-type]
        list(f(HeapMin[float](RaiseImmediateStop(s)), 2))  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
        == []
    )
    with pytest.raises(TypeError):
        # pyrefly: ignore [bad-argument-type]
        _ = f(HeapMin[float](MissGetItemAndIter(s)), 2)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        # pyrefly: ignore [bad-argument-type]
        _ = f(HeapMin[float](MissNext(s)), 2)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(ZeroDivisionError):
        # pyrefly: ignore [bad-argument-type]
        _ = f(HeapMin[float](PropagateException(s)), 2)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


# Issue #17278: the heap may change size while it's being walked.


def test_push_mutating_heap() -> None:
    heap = HeapMin[Any]([])
    heap.extend(SideEffectLT(i, heap) for i in range(20))
    # Python version raises IndexError, C version RuntimeError
    with pytest.raises((IndexError, RuntimeError)):
        heap.push(SideEffectLT(5, heap))
    heap = HeapMax[Any]([])
    heap.extend(SideEffectLT(i, heap) for i in range(20))
    with pytest.raises((IndexError, RuntimeError)):
        heap.push(SideEffectLT(5, heap))


def test_heappop_mutating_heap() -> None:
    heap = HeapMin[Any]([])
    heap.extend(SideEffectLT(i, heap) for i in range(20))
    # Python version raises IndexError, C version RuntimeError
    with pytest.raises((IndexError, RuntimeError)):
        # pyrefly: ignore[explicit-any-use]
        _ = heap.pop()  # pyright: ignore[reportAny]
    heap = HeapMax[Any]([])
    heap.extend(SideEffectLT(i, heap) for i in range(20))
    with pytest.raises((IndexError, RuntimeError)):
        # pyrefly: ignore[explicit-any-use]
        _ = heap.pop()  # pyright: ignore[reportAny]


def test_comparison_operator_modifying_heap() -> None:
    # See bpo-39421: Strong references need to be taken
    # when comparing objects as they can alter the heap
    class EvilClass(int):
        @override
        def __lt__(self, o: object) -> bool:
            heap.clear()
            return NotImplemented

    heap = HeapMin[Any]([])
    heap.push(EvilClass(0))
    with pytest.raises(IndexError):
        # pyrefly: ignore[explicit-any-use]
        _ = heap.push_pop(1)  # pyright: ignore[reportAny]


def test_comparison_operator_modifying_heap_two_heaps() -> None:

    class MutList1(int):
        @override
        def __lt__(self, o: object) -> bool:
            list2.clear()
            return NotImplemented

    class MutList2(int):
        @override
        def __lt__(self, o: object) -> bool:
            list1.clear()
            return NotImplemented

    list1 = HeapMin[int]([])
    list2 = HeapMin[int]([])

    list1.push(MutList1(0))
    list2.push(MutList2(0))
    with pytest.raises((IndexError, RuntimeError)):
        list1.push(MutList2(1))
    with pytest.raises((IndexError, RuntimeError)):
        list2.push(MutList1(1))

    list1 = HeapMax[int]([])
    list2 = HeapMax[int]([])

    list1.push(MutList1(0))
    list2.push(MutList2(0))
    list1.push(MutList2(1))
    list2.push(MutList1(1))

    with pytest.raises((IndexError, RuntimeError)):
        list1.push(MutList2(1))
    with pytest.raises((IndexError, RuntimeError)):
        list2.push(MutList1(1))
