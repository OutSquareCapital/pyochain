import pytest

from pyochain import Range


@pytest.mark.parametrize(
    ("args", "expected"),
    (
        ((5,), (0, 1, 2, 3, 4)),
        ((2, 6), (2, 3, 4, 5)),
        ((1, 10, 2), (1, 3, 5, 7, 9)),
    ),
)
def test_range_args(args: tuple[int], expected: tuple[int, ...]) -> None:
    assert tuple(Range(*args)) == expected

def test_odd_bug() -> None:
    with pytest.raises(TypeError):
        Range([], 1, -1)

def test_range_invalid_args() -> None:
    with pytest.raises(TypeError, match="expected at most 3 arguments"):
        # pyrefly: ignore [no-matching-overload]
        _ = Range(1, 2, 3, 4)  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]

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
