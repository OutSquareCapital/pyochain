import pytest

from pyochain.result import Err, Ok, Result, ResultUnwrapError


def test_ok_map() -> None:
    assert Ok(5).map(lambda x: x * 2).unwrap() == 10


def test_err_map_noop() -> None:
    assert Err[object, int](1).map(lambda x: x).unwrap_err() == 1


def test_ok_and_then() -> None:

    msg = "Division by zero"

    def safe_divide(x: int) -> Result[int, str]:
        if x == 0:
            return Err(msg)
        return Ok(100 // x)

    assert Ok(10).and_then(safe_divide).unwrap() == 10
    assert Ok(0).and_then(safe_divide).unwrap_err() == msg


def test_and_then_try() -> None:
    raw = Ok[str, str]("x")
    assert Ok("1").and_then_try(int, ValueError) == Ok(1)
    assert isinstance(raw.and_then_try(int, ValueError).unwrap_err(), ValueError)
    assert raw.and_then_try(int, KeyError, ValueError).is_err()
    assert Err("early").and_then_try(int, ValueError) == Err("early")
    with pytest.raises(ValueError, match="invalid literal"):
        _ = raw.and_then_try(int, KeyError)


def test_ok_pipe() -> None:
    assert Ok(42).pipe(lambda res: f"Result: {res.unwrap()}") == "Result: 42"


def test_err_unwrap_formats_python_exception_readably() -> None:

    with pytest.raises(ResultUnwrapError) as exc_info:
        Err(ValueError("line 1\nline 2")).unwrap()

    assert (
        str(exc_info.value) == "called `unwrap` on an `Err`: ValueError: line 1\nline 2"
    )


def test_err_expect_formats_python_exception_readably() -> None:

    with pytest.raises(ResultUnwrapError) as exc_info:
        Err(ValueError("line 1\nline 2")).expect("custom context")

    assert str(exc_info.value) == "custom context: ValueError: line 1\nline 2"


def test_err_unwrap_keeps_repr_for_non_exception_values() -> None:

    with pytest.raises(ResultUnwrapError) as exc_info:
        Err({"code": 12}).unwrap()

    assert str(exc_info.value) == "called `unwrap` on an `Err`: {'code': 12}"
