import pytest

from pyochain.builtins import Range


@pytest.mark.parametrize(
    ("args", "expected"),
    (
        ((5,), (0, 1, 2, 3, 4)),
        ((2, 6), (2, 3, 4, 5)),
        ((1, 10, 2), (1, 3, 5, 7, 9)),
    ),
)
def test_range_args(args: tuple[int, ...], expected: tuple[int, ...]) -> None:
    assert tuple(Range(*args)) == expected


def test_range_invalid_args() -> None:
    with pytest.raises(TypeError, match="Range expected at most 3 arguments, got 0"):
        # pyrefly: ignore[no-matching-overload]
        _ = Range()  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]

    with pytest.raises(TypeError, match="expected at most 3 arguments"):
        # pyrefly: ignore [no-matching-overload]
        _ = Range(1, 2, 3, 4)  # zuban: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # ty: ignore[no-matching-overload]
