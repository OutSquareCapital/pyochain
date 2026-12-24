from __future__ import annotations

from typing import Any, Literal, assert_type

from pyochain.option import NONE, Null, Option, Some
from pyochain.result import Err, Ok, Result

from ._utils import Animal, Dog, identity

LitNb = Literal[10]


def check_covariance() -> None:
    res: Result[Animal, Any] = Ok(Dog()).map(lambda x: x)
    # pyrefly: ignore [assert-type]
    _ = assert_type(res, Result[Dog, Any])  # ty: ignore[type-assertion-failure]
    # ty does things differently and keep the explicit inference
    _ = assert_type(res, Result[Animal, Any])  # pyright: ignore[reportAssertTypeFailure]


def check_result_basic() -> None:
    def recover(_: str) -> Result[object, Animal]:
        return Ok(Animal())

    ok = assert_type(Ok(Dog()), Result[Dog, Any])
    err = assert_type(Err(Dog()), Result[Any, Dog])
    _ = assert_type(Ok[int, str](42), Result[int, str])
    _a = assert_type(ok.map(identity).map_err(Animal.as_parent), Result[Dog, Animal])
    _b = assert_type(ok.map_err(identity).map(Animal.as_parent), Result[Animal, Any])
    _c = assert_type(err.map(identity).map_err(Animal.as_parent), Result[Any, Animal])
    _d = assert_type(err.map_err(identity).map(Animal.as_parent), Result[Animal, Dog])

    res: Result[Dog, str] = ok
    other: Result[Animal, bytes] = Ok(Animal())
    if isinstance(res, Ok):
        _ = assert_type(res.ok(), Some[Dog])
        _ = assert_type(res.err(), Null[str])
        _ = assert_type(res.unwrap_or_else(len), Dog)
        _ = assert_type(res.map_err(len), Ok[Dog, int])
        _ = assert_type(res.inspect(print), Ok[Dog, str])
        _ = assert_type(res.inspect_err(print), Ok[Dog, str])
        _ = assert_type(res.and_(other), Result[Animal, bytes])
        _ = assert_type(res.or_(other), Ok[Dog, bytes])
        _ = assert_type(res.or_else(recover), Ok[Dog, Animal])
    else:
        _ = assert_type(res.ok(), Null[Dog])
        _ = assert_type(res.err(), Some[str])
        _ = assert_type(res.unwrap_or_else(len), int)
        _ = assert_type(res.map_err(len), Err[Dog, int])
        _ = assert_type(res.inspect(print), Err[Dog, str])
        _ = assert_type(res.inspect_err(print), Err[Dog, str])
        _ = assert_type(res.and_(other), Err[Dog, bytes])
        _ = assert_type(res.or_(other), Result[Animal, bytes])
        _ = assert_type(res.or_else(recover), Result[object, Animal])


def check_result_transpose() -> None:
    a = assert_type(Ok(Some(Dog())), Result[Option[Dog], Any])
    _a = assert_type(a.transpose(), Option[Result[Dog, Any]])
    b = assert_type(Err(Some(Dog())), Result[Any, Option[Dog]])
    _b = assert_type(b.transpose(), Option[Result[Any, Option[Dog]]])
    c = assert_type(Ok[Option[int], int](NONE), Result[Option[int], int])
    _c = assert_type(c.transpose(), Option[Result[int, int]])
    d = Err[Option[int], Option[int]](Null())
    _ = assert_type(d, Result[Option[int], Option[int]])
    _d = assert_type(d.transpose(), Option[Result[int, Option[int]]])


def check_result_literals() -> None:
    """ty infer the `Literal`."""
    # pyrefly: ignore [assert-type]
    _lit_ok = assert_type(Ok(Some(10)).transpose(), Option[Result[LitNb, Any]])  # pyright: ignore[reportAssertTypeFailure]
    # pyrefly: ignore [assert-type]
    _lit_err = assert_type(
        Err(Some(10)).transpose(),  # pyright: ignore[reportAssertTypeFailure]
        Option[Result[Any, Option[LitNb]]],
    )
    # pyrefly: ignore [assert-type]
    _ = assert_type(Err(Err("error")), Result[Any, Result[Any, Literal["error"]]])  # pyright: ignore[reportAssertTypeFailure]


def check_result_flatten() -> None:
    """Rust equivalent who compiles (the type hints for variables have been added *last*, so they are not helping for inference):

    ```rust
    let _a: Result<i32, i32> = Ok(Ok::<i32, i32>(10)).flatten();
    let _b: Result<&str, &str> = Ok(Err::<&str, &str>("error")).flatten();
    ```
    """
    _a = assert_type(Ok(Ok[Dog, Dog](Dog())).flatten(), Result[Dog, Dog])
    _b = assert_type(Ok(Err[Dog, Dog](Dog())).flatten(), Result[Dog, Dog])
    c: Result[Result[Dog, Dog], Dog] = Err(Dog())
    if isinstance(c, Err):
        _c = assert_type(c.flatten(), Err[Dog, Dog])
    _ = assert_type(Err(Err(Dog())), Result[Any, Result[Any, Dog]])


def check_and_then_result() -> None:
    """Rust equivalent who compiles (the type hints for variables have been added *last*, so they are not helping for inference):

    ```rust
    fn test_flatten() {
    let _a: Result<i32, i32> = Ok(Ok::<i32, i32>(10)).and_then(|x| x);
    let _b: Result<&str, &str> = Ok(Err::<&str, &str>("error")).and_then(|x| x);
    let _c: Result<&str, &str> = Err::<&str, &str>("error").and_then(|x| Ok(x));
    let _d: Result<Result<&str, &str>, Result<&str, &str>> =
        Err(Err::<&str, &str>("error")).and_then(|x: Result<&str, &str>| Ok(x));
    let _e: Result<Result<i32, i32>, Result<i32, i32>> =
        Err(Ok::<i32, i32>(10)).and_then(|x: Result<i32, i32>| Ok(x));
    }
    ```
    """
    msg = "error"
    a = Ok[Result[int, int], int](Ok[int, int](10)).and_then(lambda x: x)
    b = Ok[Result[str, str], str](Err[str, str](msg)).and_then(lambda x: x)
    c = Err[str, str](msg).and_then(Ok)
    d = Err(Err[str, str](msg)).and_then(_fn_str)
    e = Err(Ok[int, int](10)).and_then(_fn_int)
    _ = assert_type(a, Result[int, int])
    _ = assert_type(b, Result[str, str])
    _ = assert_type(c, Result[str, str])
    _ = assert_type(d, Result[Result[str, str], Result[str, str]])
    _ = assert_type(e, Result[Result[int, int], Result[int, int]])


def check_and_then_changes_error() -> None:
    r = assert_type(Err(ValueError("")), Result[Any, ValueError])
    out = r.and_then(_fn_changes_error)
    _ = assert_type(out, Result[Dog, ValueError | KeyError])


def _fn_str(x: Result[str, str]) -> Result[Result[str, str], Result[str, str]]:
    return Ok(x)


def _fn_int(x: Result[int, int]) -> Result[Result[int, int], Result[int, int]]:
    return Ok(x)


def _fn_changes_error(_x: int) -> Result[Dog, KeyError]:
    return Ok(Dog())
