from __future__ import annotations

from typing import Any, Literal, assert_type

from ._utils import Animal, Dog, TypeChecker, identity

type DogRes = Result[Dog, Dog]
LitNb = Literal[10]
LitErr = Literal["error"]
GoodBoy = Ok[Dog, Dog]
BadBoy = Err[Dog, Dog]


def check_covariance(checker: TypeChecker) -> None:
    res: Result[Animal, Any] = Ok(Dog()).map(lambda x: x)
    match checker:
        case TypeChecker.BasedPyright:
            # pyrefly: ignore[assert-type]
            _ = assert_type(res, Result[Dog, Any])  # zuban: ignore[assert-type]  # ty: ignore[type-assertion-failure]
        case _:
            _ = assert_type(res, Result[Animal, Any])  # pyright: ignore[reportAssertTypeFailure]


def check_result_basic() -> None:

    ok = assert_type(Ok(Dog()), Result[Dog, Any])
    err = assert_type(Err(Dog()), Result[Any, Dog])
    _ = assert_type(Ok[int, str](42), Result[int, str])
    _a = assert_type(ok.map(identity).map_err(Animal.as_parent), Result[Dog, Animal])
    _b = assert_type(ok.map_err(identity).map(Animal.as_parent), Result[Animal, Any])
    _c = assert_type(err.map(identity).map_err(Animal.as_parent), Result[Any, Animal])
    _d = assert_type(err.map_err(identity).map(Animal.as_parent), Result[Animal, Dog])


def check_on_kind(res: Result[Dog, str], other: Result[Animal, bytes]) -> None:
    match res:
        case Ok(_) as ok:
            _ = assert_type(ok.ok(), Some[Dog])
            _ = assert_type(ok.err(), Null[str])
            _ = assert_type(ok.unwrap_or_else(len), Dog)
            _ = assert_type(ok.map_err(len), Ok[Dog, int])
            _ = assert_type(ok.inspect(print), Ok[Dog, str])
            _ = assert_type(ok.inspect_err(print), Ok[Dog, str])
            _ = assert_type(ok.and_(other), Result[Animal, bytes])
            _ = assert_type(ok.or_(other), Ok[Dog, bytes])
            _ = assert_type(ok.or_else(recover), Ok[Dog, Animal])
        case Err(_) as e:
            _ = assert_type(e.ok(), Null[Dog])
            _ = assert_type(e.err(), Some[str])
            _ = assert_type(e.unwrap_or_else(len), int)
            _ = assert_type(e.map_err(len), Err[Dog, int])
            _ = assert_type(e.inspect(print), Err[Dog, str])
            _ = assert_type(e.inspect_err(print), Err[Dog, str])
            _ = assert_type(e.and_(other), Err[Dog, bytes])
            _ = assert_type(e.or_(other), Result[Animal, bytes])
            _ = assert_type(e.or_else(recover), Result[object, Animal])


def recover(_: str) -> Result[object, Animal]:
    return Ok(Animal())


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


type OptRes[T, E] = Option[Result[T, E]]
type OptResOk[E] = Option[Result[Any, E]]
type ResOrErr[E] = Result[Any, Result[Any, E]]


def check_result_literals(checker: TypeChecker) -> None:
    """ty infer the `Literal`."""
    lit_ok = Ok(Some(10)).transpose()
    e = Err(Some(10)).transpose()
    nested = Err(Err("error"))
    match checker:
        case TypeChecker.Ty:
            # pyrefly: ignore [assert-type]
            _ = assert_type(lit_ok, OptRes[LitNb, Any])  # zuban: ignore[assert-type]  # pyright: ignore[reportAssertTypeFailure]
            # pyrefly: ignore [assert-type]
            _a = assert_type(e, OptResOk[Option[LitNb]])  # zuban: ignore[assert-type]  # pyright: ignore[reportAssertTypeFailure]
            # pyrefly: ignore [assert-type]
            _b = assert_type(nested, ResOrErr[LitErr])  # zuban: ignore[assert-type]  # pyright: ignore[reportAssertTypeFailure]
        case _:
            _ = assert_type(lit_ok, OptRes[int, Any])  # ty: ignore[type-assertion-failure]
            _a = assert_type(e, OptResOk[Option[int]])  # ty: ignore[type-assertion-failure]
            _b = assert_type(nested, ResOrErr[str])  # ty: ignore[type-assertion-failure]


def check_result_flatten() -> None:
    """Rust equivalent who compiles (the type hints for variables have been added *last*, so they are not helping for inference):

    ```rust
    let _a: Result<i32, i32> = Ok(Ok::<i32, i32>(10)).flatten();
    let _b: Result<&str, &str> = Ok(Err::<&str, &str>("error")).flatten();
    ```
    """
    _a = assert_type(Ok(GoodBoy(Dog())).flatten(), DogRes)
    _b = assert_type(Ok(BadBoy(Dog())).flatten(), DogRes)
    c: Result[DogRes, Dog] = Err(Dog())
    if isinstance(c, Err):
        _c = assert_type(c.flatten(), BadBoy)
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
    a = Ok[DogRes, Dog](GoodBoy(Dog())).and_then(lambda x: x)
    b = Ok[DogRes, Dog](BadBoy(Dog())).and_then(lambda x: x)
    c = BadBoy(Dog()).and_then(Ok)
    d = Err(BadBoy(Dog())).and_then(_fn_and_then)
    e = Err(GoodBoy(Dog())).and_then(_fn_and_then)
    _ = assert_type(a, DogRes)
    _a = assert_type(b, DogRes)
    _b = assert_type(c, DogRes)
    _c = assert_type(d, Result[DogRes, DogRes])
    _d = assert_type(e, Result[DogRes, DogRes])


def check_and_then_changes_error() -> None:
    r = assert_type(Err(ValueError("")), Result[Any, ValueError])
    out = r.and_then(_fn_changes_error)
    _ = assert_type(out, Result[Dog, ValueError | KeyError])


def _fn_and_then(x: DogRes) -> Result[DogRes, DogRes]:
    return Ok(x)


def _fn_changes_error(_x: int) -> Result[Dog, KeyError]:
    return Ok(Dog())
