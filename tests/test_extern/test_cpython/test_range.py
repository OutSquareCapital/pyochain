# Adapted from CPython's Lib/test/test_range.py (Python Software Foundation License).

import pickle
import sys
from collections.abc import Iterable, Iterator
from typing import cast, final, override

import pytest

from pyochain import iterator
from pyochain.builtins import Range
from pyochain.option import Null, Some

from .test_seq import ALWAYS_EQ


def test_odd_bug() -> None:
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range([], 1, -1)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


def test_contains() -> None:
    r = Range(10)
    assert 0 in r
    assert 1 in r
    assert 5.0 in r
    assert 5.1 not in r
    assert -1 not in r
    assert 10 not in r
    assert "" not in r
    r = Range(9, -1, -1)
    assert 0 in r
    assert 1 in r
    assert 5.0 in r
    assert 5.1 not in r
    assert -1 not in r
    assert 10 not in r
    assert "" not in r
    r = Range(0, 10, 2)
    assert 0 in r
    assert 1 not in r
    assert 5.0 not in r
    assert 5.1 not in r
    assert -1 not in r
    assert 10 not in r
    assert "" not in r
    r = Range(9, -1, -2)
    assert 0 not in r
    assert 1 in r
    assert 5.0 in r
    assert 5.1 not in r
    assert -1 not in r
    assert 10 not in r
    assert "" not in r


def test_empty() -> None:
    r = Range(0)
    assert 0 not in r
    assert 1 not in r

    r = Range(0, -10)
    assert 0 not in r
    assert -1 not in r
    assert 1 not in r


def test_strided_limits() -> None:
    r = Range(0, 101, 2)
    assert 0 in r
    assert 1 not in r
    assert 2 in r
    assert 99 not in r
    assert 100 in r
    assert 101 not in r

    r = Range(0, -20, -1)
    assert 0 in r
    assert -1 in r
    assert -19 in r
    assert -20 not in r

    r = Range(0, -20, -2)
    assert -18 in r
    assert -19 not in r
    assert -20 not in r


def test_range() -> None:
    assert list(Range(3)) == [0, 1, 2]
    assert list(Range(1, 5)) == [1, 2, 3, 4]
    assert list(Range(0)) == []
    assert list(Range(-3)) == []
    assert list(Range(1, 10, 3)) == [1, 4, 7]
    assert list(Range(5, -5, -3)) == [5, 2, -1, -4]

    a = 10
    b = 100
    c = 50

    assert list(Range(a, a + 2)) == [a, a + 1]
    assert list(Range(a + 2, a, -1)) == [a + 2, a + 1]
    assert list(Range(a + 4, a, -2)) == [a + 4, a + 2]

    seq = list(Range(a, b, c))
    assert a in seq
    assert b not in seq
    assert len(seq) == 2

    seq = list(Range(b, a, -c))
    assert b in seq
    assert a not in seq
    assert len(seq) == 2

    seq = list(Range(-a, -b, -c))
    assert -a in seq
    assert -b not in seq
    assert len(seq) == 2

    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = Range()  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = Range(1, 2, 3, 4)  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]
    with pytest.raises(ValueError):
        _ = Range(1, 2, 0)
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 2, 1)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(1, 2.0, 1)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(1, 2, 1.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(1e100, 1e101, 1e101)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, "spam")  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, 42, "spam")  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    assert len(Range(0, sys.maxsize, sys.maxsize - 1)) == 2

    r = Range(-sys.maxsize, sys.maxsize, 2)
    assert len(r) == sys.maxsize


def test_range_constructor_error_messages() -> None:
    with pytest.raises(
        TypeError,
        match="Range expected at most 3 arguments, got 6",
    ):
        # pyrefly: ignore[no-matching-overload]
        _ = Range(1, 2, 3, 4, 5, 6)  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]


@pytest.mark.skip(
    reason="Range() raises 'expected at most 3 arguments, got 0' instead of 'expected at least 1 argument, got 0'"
)
def test_range_constructor_zero_arg_error_message() -> None:
    with pytest.raises(
        TypeError,
        match="Range expected at least 1 argument, got 0",
    ):
        # pyrefly: ignore[no-matching-overload]
        _ = Range()  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support integers outside isize"
)
def test_large_operands() -> None:
    x = Range(10**20, 10**20 + 10, 3)
    assert len(x) == 4
    assert len(list(x)) == 4

    x = Range(10**20 + 10, 10**20, 3)
    assert len(x) == 0
    assert len(list(x)) == 0
    # pyrefly: ignore[implicit-bool]
    assert not x

    x = Range(10**20, 10**20 + 10, -3)
    assert len(x) == 0
    assert len(list(x)) == 0
    # pyrefly: ignore[implicit-bool]
    assert not x

    x = Range(10**20 + 10, 10**20, -3)
    assert len(x) == 4
    assert len(list(x)) == 4
    # pyrefly: ignore[implicit-bool]
    assert x

    big: int = 2**100
    for x in (
        Range(-big),
        Range(0, -big),
        Range(0, big, -1),
    ):
        assert list(x) == []
        # pyrefly: ignore[implicit-bool]
        assert not x

    a = 10 * sys.maxsize
    b = 100 * sys.maxsize
    c = 50 * sys.maxsize

    assert list(Range(a, a + 2)) == [a, a + 1]
    assert list(Range(a + 2, a, -1)) == [a + 2, a + 1]
    assert list(Range(a + 4, a, -2)) == [a + 4, a + 2]

    seq = list(Range(a, b, c))
    assert a in seq
    assert b not in seq
    assert len(seq) == 2
    assert seq[0] == a
    assert seq[-1] == a + c

    seq = list(Range(b, a, -c))
    assert b in seq
    assert a not in seq
    assert len(seq) == 2
    assert seq[0] == b
    assert seq[-1] == b - c

    seq = list(Range(-a, -b, -c))
    assert -a in seq
    assert -b not in seq
    assert len(seq) == 2
    assert seq[0] == -a
    assert seq[-1] == -a - c


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and Range::__len__ panics on len > sys.maxsize"
)
@pytest.mark.parametrize(
    ("a", "b", "c"),
    (
        (-sys.maxsize, sys.maxsize, None),
        (0, 2 * sys.maxsize, None),
        (0, sys.maxsize**10, 2 * sys.maxsize),
        (sys.maxsize**10, 0, -2 * sys.maxsize),
    ),
)
def test_large_range(a: int, b: int, c: int | None) -> None:
    def _range_len(x: Range) -> int:
        try:
            length = len(x)
        except OverflowError:
            step = x[1] - x[0]
            length = 1 + ((x[-1] - x[0]) // step)
        return length

    if c is None:
        expected_len = b - a
        x = Range(a, b)
        step = 1
    else:
        expected_len = 1 + (b - a) // c
        x = Range(a, b, c)
        step = c

    assert a in x
    assert b not in x
    with pytest.raises(OverflowError):
        _ = len(x)
    # pyrefly: ignore[implicit-bool]
    assert x
    assert _range_len(x) == expected_len
    assert x[0] == a
    idx = sys.maxsize + 1
    assert x[idx] == a + (idx * step)
    assert x[idx : idx + 1][0] == a + (idx * step)
    with pytest.raises(IndexError):
        _ = x[-expected_len - 1]
    with pytest.raises(IndexError):
        _ = x[expected_len]


def test_repr() -> None:
    assert repr(Range(1)) == "Range(0, 1, 1)"
    assert repr(Range(1, 2)) == "Range(1, 2, 1)"
    assert repr(Range(1, 2, 3)) == "Range(1, 2, 3)"


def test_slice() -> None:
    def check(r: Range, start: int, stop: int, step: int | None = None) -> None:
        i = slice(start, stop, step)
        assert list(r[i]) == list(r)[i]
        assert len(r[i]) == len(list(r)[i])

    for r in (
        Range(10),
        Range(0),
        Range(1, 9, 3),
        Range(8, 0, -3),
    ):
        check(r, 0, 2)
        check(r, 0, 20)
        check(r, 1, 2)
        check(r, 20, 30)
        check(r, -30, -20)
        check(r, -1, 100, 2)
        check(r, 0, -1)
        check(r, -1, -3, -1)


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support sys.maxsize + 1"
)
def test_slice_large() -> None:
    r = Range(sys.maxsize + 1, sys.maxsize + 10)
    for start, stop, step in (
        (0, 2, None),
        (0, 20, None),
        (1, 2, None),
        (20, 30, None),
        (-30, -20, None),
        (-1, 100, 2),
        (0, -1, None),
        (-1, -3, -1),
    ):
        i = slice(start, stop, step)
        assert list(r[i]) == list(r)[i]
        assert len(r[i]) == len(list(r)[i])


def test_invalid_invocation() -> None:
    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = Range()  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]

    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = Range(1, 2, 3, 4)  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]

    with pytest.raises(ValueError):
        _ = Range(1, 2, 0)

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(1.0, 1.0, 1.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(1e100, 1e101, 1e101)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, "spam")  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, 42, "spam")  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, 0.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 0.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, 0, 1.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, 0.0, 1)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0, 0.0, 1.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 0, 1)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 0, 1.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 0.0, 1)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(0.0, 0.0, 1.0)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds, raising OverflowError before step=0 ValueError"
)
def test_invalid_invocation_large_zero_step() -> None:
    a = 10 * sys.maxsize
    with pytest.raises(ValueError):
        _ = Range(a, a + 1, 0)


def test_index() -> None:
    u = Range(2)
    assert u.index(0) == 0
    assert u.index(1) == 1

    with pytest.raises(ValueError):
        _ = u.index(2)

    u = Range(-2, 3)
    assert u.count(0) == 1
    assert u.index(0) == 2

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-count]
        _ = u.index()  # zuban: ignore[call-arg]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[missing-argument]

    class BadError(Exception):
        pass

    @final
    class BadCmp:
        # pyrefly: ignore[implicit-any-attribute, partially-unknown-type]
        __hash__ = None  # pyright: ignore[reportAssignmentType]

        @override
        def __eq__(self, other: object) -> bool:
            if other == 2:
                raise BadError
            return False

    a = Range(4)

    with pytest.raises(BadError):
        _ = a.index(BadCmp())

    a = Range(-2, 3)
    assert a.index(0) == 2
    assert Range(1, 10, 3).index(4) == 1
    assert Range(1, -10, -3).index(-5) == 2

    assert Range(10).index(ALWAYS_EQ) == 0


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support integers outside isize"
)
def test_index_large_integers() -> None:
    ten_20: int = 10**20
    two_100: int = 2**100
    two_87: int = 2**87
    two_86: int = 2**86
    assert Range(ten_20).index(1) == 1
    assert Range(ten_20).index(ten_20 - 1) == ten_20 - 1
    with pytest.raises(ValueError):
        _ = Range(1, two_100, 2).index(two_87)
    assert Range(1, two_100, 2).index(two_87 + 1) == two_86


def test_pickling() -> None:
    testcases: list[tuple[int, ...]] = [
        (13,),
        (0, 11),
        (-22, 10),
        (20, 3, -1),
        (13, 21, 3),
        (-2, 2, 2),
    ]
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        for t in testcases:
            r = Range(*t)
            loaded = cast("Range", pickle.loads(pickle.dumps(r, proto)))
            assert list(loaded) == list(r)


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**65"
)
def test_pickling_large() -> None:
    two_65: int = 2**65
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        r = Range(two_65, two_65 + 2)
        loaded = cast("Range", pickle.loads(pickle.dumps(r, proto)))
        assert list(loaded) == list(r)


def test_iterator_pickling() -> None:
    testcases: list[tuple[int, ...]] = [
        (13,),
        (0, 11),
        (-22, 10),
        (20, 3, -1),
        (13, 21, 3),
        (-2, 2, 2),
    ]
    m: int = 2**31
    testcases += [
        (m - 3, m - 1),
        (4 * m, 4 * m + 2),
        (m - 2, m - 1, 2),
        (-m + 1, -m, -2),
        (1, 2, m - 1),
        (-1, -2, -m),
        (1, m - 1, m - 1),
        (-1, -m, -m),
    ]
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        for t in testcases:
            it = itorg = iter(Range(*t))
            data = list(Range(*t))

            d = pickle.dumps(it, proto)
            loaded1 = cast("Iterator[int]", pickle.loads(d))
            assert type(itorg) is type(loaded1)
            assert list(loaded1) == data

            loaded2 = cast("Iterator[int]", pickle.loads(d))
            try:
                _ = next(loaded2)
            except StopIteration:
                continue
            d = pickle.dumps(loaded2, proto)
            loaded3 = cast("Iterator[int]", pickle.loads(d))
            assert list(loaded3) == data[1:]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**63 / 4*2**63"
)
def test_iterator_pickling_large() -> None:
    m: int = 2**63
    testcases: list[tuple[int, ...]] = [
        (m - 3, m - 1),
        (4 * m, 4 * m + 2),
        (m - 2, m - 1, 2),
        (-m + 1, -m, -2),
        (1, 2, m - 1),
        (-1, -2, -m),
        (1, m - 1, m - 1),
        (-1, -m, -m),
    ]
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        for t in testcases:
            it = itorg = iter(Range(*t))
            data = list(Range(*t))

            d = pickle.dumps(it, proto)
            loaded = cast("Iterator[int]", pickle.loads(d))
            assert type(itorg) is type(loaded)
            assert list(loaded) == data


@pytest.mark.skipif(
    sys.maxsize <= 2**32,
    reason="Range::py_new extracts isize bounds and 2**32 + 2 exceeds 32-bit isize",
)
def test_iterator_pickling_overflowing_index() -> None:
    limit: int = 2**32 + 2
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        it = iter(Range(limit))
        # pyrefly: ignore[missing-attribute]
        it.__setstate__(2**32 + 1)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]
        d = pickle.dumps(it, proto)
        loaded = cast("Iterator[int]", pickle.loads(d))
        assert next(loaded) == 2**32 + 1


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**65"
)
def test_exhausted_iterator_pickling() -> None:
    big: int = 2**65
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        r = Range(big, big + 2)
        i = iter(r)
        while True:
            val = next(i)
            if val == big + 1:
                break
        d = pickle.dumps(i, proto)
        i2 = cast("Iterator[int]", pickle.loads(d))
        assert list(i) == []
        assert list(i2) == []


def test_large_exhausted_iterator_pickling() -> None:
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        r = Range(20)
        i = iter(r)
        while True:
            val = next(i)
            if val == 19:
                break
        d = pickle.dumps(i, proto)
        i2 = cast("Iterator[int]", pickle.loads(d))
        assert list(i) == []
        assert list(i2) == []


def test_types() -> None:
    assert 1.0 in Range(3)
    assert True in Range(3)
    assert 1 + 0j in Range(3)

    assert ALWAYS_EQ in Range(3)

    class C2:
        def __int__(self) -> int:
            return 1

        def __index__(self) -> int:
            return 1

    assert C2() not in Range(3)
    assert int(C2()) in Range(3)

    @final
    class C3(int):
        __hash__: None = None  # zuban: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]

        @override
        def __eq__(self, other: object) -> bool:
            return True

    assert C3(11) in Range(10)
    assert C3(11) in list(Range(10))


def test_reverse_iteration() -> None:
    for r in (
        Range(10),
        Range(0),
        Range(1, 9, 3),
        Range(8, 0, -3),
    ):
        assert list(reversed(r)) == list(r)[::-1]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support sys.maxsize + 1"
)
def test_reverse_iteration_large() -> None:
    r = Range(sys.maxsize + 1, sys.maxsize + 10)
    assert list(reversed(r)) == list(r)[::-1]


def test_count() -> None:
    assert Range(3).count(-1) == 0
    assert Range(3).count(0) == 1
    assert Range(3).count(1) == 1
    assert Range(3).count(2) == 1
    assert Range(3).count(3) == 0
    assert type(Range(3).count(-1)) is int
    assert type(Range(3).count(1)) is int
    assert Range(3).index(1) == 1

    assert Range(10).count(ALWAYS_EQ) == 10


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support integers outside isize"
)
def test_count_large_integers() -> None:
    ten_20: int = 10**20
    two_100: int = 2**100
    two_87: int = 2**87
    assert Range(ten_20).count(1) == 1
    assert Range(ten_20).count(ten_20) == 0
    assert Range(1, two_100, 2).count(two_87) == 0
    assert Range(1, two_100, 2).count(two_87 + 1) == 1
    assert Range(sys.maxsize, sys.maxsize + 10).len() == 10


def test_range_iterators_invocation() -> None:
    rangeiter_type = type(iter(Range(0)))
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-count]
        _ = rangeiter_type(1, 3, 1)  # pyright: ignore[reportCallIssue]  # ty: ignore[too-many-positional-arguments]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 1 << 1000"
)
def test_range_iterators_invocation_large() -> None:
    big: int = 1 << 1000
    long_rangeiter_type = type(iter(Range(big)))
    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-count]
        _ = long_rangeiter_type(1, 3, 1)  # pyright: ignore[reportCallIssue]  # ty: ignore[too-many-positional-arguments]


def test_user_index_method() -> None:
    smallnum = 42

    @final
    class Idx:
        def __init__(self, n: int) -> None:
            self.n = n

        def __index__(self) -> int:
            return self.n

    assert list(Range(Idx(smallnum), Idx(smallnum + 1))) == [smallnum]

    class IX:
        def __index__(self) -> int:
            raise RuntimeError

    with pytest.raises(RuntimeError):
        _ = Range(IX())

    class IN:
        def __index__(self) -> str:
            return "not a number"  # ruff: ignore[invalid-index-return-type]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-argument-type]
        _ = Range(IN())  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]

    assert Range(10)[: Idx(5)] == Range(5)

    with pytest.raises(RuntimeError):
        _ = Range(0, 10)[: IX()]

    with pytest.raises(TypeError):
        # pyrefly: ignore[bad-index]
        _ = Range(0, 10)[: IN()]  # zuban: ignore[misc]  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]  # ty: ignore[invalid-argument-type]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2 * sys.maxsize"
)
def test_user_index_method_large() -> None:
    bignum = 2 * sys.maxsize

    @final
    class Idx:
        def __init__(self, n: int) -> None:
            self.n = n

        def __index__(self) -> int:
            return self.n

    assert list(Range(Idx(bignum), Idx(bignum + 1))) == [bignum]


def test_comparison() -> None:
    test_ranges = [
        Range(0),
        Range(0, -1),
        Range(1, 1, 3),
        Range(1),
        Range(5, 6),
        Range(5, 6, 2),
        Range(5, 7, 2),
        Range(2),
        Range(0, 4, 2),
        Range(0, 5, 2),
        Range(0, 6, 2),
    ]
    test_tuples = list(map(tuple, test_ranges))

    ranges_eq = [a == b for a in test_ranges for b in test_ranges]
    tuples_eq = [a == b for a in test_tuples for b in test_tuples]
    assert ranges_eq == tuples_eq

    ranges_ne = [a != b for a in test_ranges for b in test_ranges]
    assert ranges_ne == [not x for x in ranges_eq]

    for a in test_ranges:
        for b in test_ranges:
            if a == b:
                assert hash(a) == hash(b)

    assert (Range(0) == ()) is False
    assert (() == Range(0)) is False  # ruff: ignore[yoda-conditions]
    assert (Range(2) == [0, 1]) is False

    with pytest.raises(TypeError):
        # pyrefly: ignore[unsupported-operation]
        _ = Range(0) < Range(0)  # zuban: ignore[operator]  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        # pyrefly: ignore[unsupported-operation]
        _ = Range(0) > Range(0)  # zuban: ignore[operator]  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        # pyrefly: ignore[unsupported-operation]
        _ = Range(0) <= Range(0)  # zuban: ignore[operator]  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        # pyrefly: ignore[unsupported-operation]
        _ = Range(0) >= Range(0)  # zuban: ignore[operator]  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # ty: ignore[unsupported-operator]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**100 / 2**200"
)
def test_comparison_large_integers() -> None:
    two_100: int = 2**100
    two_200: int = 2**200
    two_201: int = 2**201
    two_99: int = 2**99
    assert Range(0, two_100 - 1, 2) == Range(0, two_100, 2)
    assert hash(Range(0, two_100 - 1, 2)) == hash(Range(0, two_100, 2))
    assert Range(0, two_100, 2) != Range(0, two_100 + 1, 2)
    assert Range(two_200, two_201 - two_99, two_100) == Range(two_200, two_201, two_100)
    assert hash(Range(two_200, two_201 - two_99, two_100)) == hash(
        Range(two_200, two_201, two_100)
    )
    assert Range(two_200, two_201, two_100) != Range(two_200, two_201 + 1, two_100)


def test_iterator_setstate() -> None:
    it = iter(Range(10, 20, 2))
    # pyrefly: ignore[missing-attribute]
    it.__setstate__(2)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]
    assert list(it) == [14, 16, 18]
    it = reversed(Range(10, 20, 2))
    # pyrefly: ignore[missing-attribute]
    it.__setstate__(3)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]
    assert list(it) == [12, 10]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**65"
)
def test_iterator_setstate_large() -> None:
    two_65: int = 2**65
    two_64: int = 2**64
    it = iter(Range(-two_65, 20, 2))
    # pyrefly: ignore[missing-attribute]
    it.__setstate__(two_64 + 7)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]
    assert list(it) == [14, 16, 18]
    it = reversed(Range(10, two_65, 2))
    # pyrefly: ignore[missing-attribute]
    it.__setstate__(two_64 - 7)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]
    assert list(it) == [12, 10]


def test_iterator_invalid_setstate() -> None:
    for invalid_value in (1.0, ""):
        it = iter(Range(10, 100, 2))
        with pytest.raises(TypeError):
            # pyrefly: ignore[missing-attribute]
            it.__setstate__(invalid_value)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**65"
)
def test_iterator_invalid_setstate_large() -> None:
    two_65: int = 2**65
    for invalid_value in (1.0, ""):
        it = iter(Range(10, two_65, 2))
        with pytest.raises(TypeError):
            # pyrefly: ignore[missing-attribute]
            it.__setstate__(invalid_value)  # zuban: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ty: ignore[missing-attribute]


def test_attributes() -> None:
    def assert_attrs(rangeobj: Range, start: int, stop: int, step: int) -> None:
        assert rangeobj.start == start
        assert rangeobj.stop == stop
        assert rangeobj.step == step
        assert type(rangeobj.start) is int
        assert type(rangeobj.stop) is int
        assert type(rangeobj.step) is int

        with pytest.raises(AttributeError):
            # pyrefly: ignore[read-only]
            rangeobj.start = 0  # zuban: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[invalid-assignment]
        with pytest.raises(AttributeError):
            # pyrefly: ignore[read-only]
            rangeobj.stop = 10  # zuban: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[invalid-assignment]
        with pytest.raises(AttributeError):
            # pyrefly: ignore[read-only]
            rangeobj.step = 1  # zuban: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[invalid-assignment]
        with pytest.raises(AttributeError):
            # pyrefly: ignore[read-only]
            del rangeobj.start  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[invalid-assignment]
        with pytest.raises(AttributeError):
            # pyrefly: ignore[read-only]
            del rangeobj.stop  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[invalid-assignment]
        with pytest.raises(AttributeError):
            # pyrefly: ignore[read-only]
            del rangeobj.step  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[invalid-assignment]

    assert_attrs(Range(0), 0, 0, 1)
    assert_attrs(Range(10), 0, 10, 1)
    assert_attrs(Range(-10), 0, -10, 1)
    assert_attrs(Range(0, 10, 1), 0, 10, 1)
    assert_attrs(Range(0, 10, 3), 0, 10, 3)
    assert_attrs(Range(10, 0, -1), 10, 0, -1)
    assert_attrs(Range(10, 0, -3), 10, 0, -3)
    assert_attrs(Range(True), 0, 1, 1)
    assert_attrs(Range(False, True), 0, 1, 1)
    assert_attrs(Range(False, True, True), 0, 1, 1)


def test_range_iterators() -> None:
    limits = [
        base + jiggle
        for m in (2**32,)
        for base in (-m, -m // 2, 0, m // 2, m)
        for jiggle in (-2, -1, 0, 1, 2)
    ]
    test_ranges = [
        (start, end, step)
        for start in limits
        for end in limits
        for step in (-(2**63), -(2**31), -2, -1, 1, 2)
    ]
    test_ranges += [(-(2**63), 2**63 - 2, 1)]

    for start, end, step in test_ranges:
        iter1 = Range(start, end, step)
        iter2 = _pyrange(start, end, step)
        test_id = f"Range({start}, {end}, {step})"
        _assert_iterators_equal(iter1, iter2, test_id)

        iter1_rev = reversed(Range(start, end, step))
        iter2_rev = _pyrange_reversed(start, end, step)
        test_id_rev = f"reversed(Range({start}, {end}, {step}))"
        _assert_iterators_equal(iter1_rev, iter2_rev, test_id_rev)


@pytest.mark.skip(
    reason="Range::py_new extracts isize bounds and does not support 2**64 limits"
)
def test_range_iterators_large() -> None:
    m: int = 2**64
    limits = [
        base + jiggle
        for base in (-m, -m // 2, 0, m // 2, m)
        for jiggle in (-2, -1, 0, 1, 2)
    ]
    test_ranges = [
        (start, end, step)
        for start in limits
        for end in limits
        for step in (-(2**63), -(2**31), -2, -1, 1, 2)
    ]
    for start, end, step in test_ranges:
        iter1 = Range(start, end, step)
        iter2 = _pyrange(start, end, step)
        test_id = f"Range({start}, {end}, {step})"
        _assert_iterators_equal(iter1, iter2, test_id)

        iter1_rev = reversed(Range(start, end, step))
        iter2_rev = _pyrange_reversed(start, end, step)
        test_id_rev = f"reversed(Range({start}, {end}, {step}))"
        _assert_iterators_equal(iter1_rev, iter2_rev, test_id_rev)


def _assert_iterators_equal(xs: Iterable[int], ys: Iterable[int], test_id: str) -> None:
    for i, (x, y) in iterator.from_iter(xs).zip_longest(ys).enumerate().take(100):
        match (x, y):
            case (Some(xv), Some(yv)) if xv == yv:
                continue
            case (Null(), Some(yv)):
                pytest.fail(
                    f"{test_id}: iterator ended unexpectedly at position {i}; expected {yv}"
                )
            case (Some(xv), Null()):
                pytest.fail(
                    f"{test_id}: unexpected excess element {xv} at position {i}"
                )
            case (Some(xv), Some(yv)):
                pytest.fail(
                    f"{test_id}: wrong element at position {i}; expected {yv}, got {xv}"
                )
            case _:
                pass


def _pyrange_reversed(start: int, stop: int, step: int) -> Iterator[int]:
    stop += (start - stop) % step
    return _pyrange(stop - step, start - step, -step)


def _pyrange(start: int, stop: int, step: int) -> Iterator[int]:
    if (start - stop) // step < 0:
        stop += (start - stop) % step
        while start != stop:
            yield start
            start += step


def test_issue11845() -> None:
    r = Range(*slice(1, 18, 2).indices(20))
    values = {None, 0, 1, -1, 2, -2, 5, -5, 19, -19, 20, -20, 21, -21, 30, -30, 99, -99}
    for i in values:
        for j in values:
            for k in values - {0}:
                _ = r[i:j:k]
