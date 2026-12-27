from __future__ import annotations

from typing import Any, Literal, assert_never, assert_type

from ._utils import Animal, AnimalLit, Cat, Dog, LitCat, LitDog, TypeChecker


def check_covariance(checker: TypeChecker) -> None:
    """The explicit assignment should never fail, but the inferred type may differ depending on the type checker."""
    opt: Option[Animal] = Some(Dog())
    match checker:
        case TypeChecker.Pyrefly | TypeChecker.Zuban:
            _ = assert_type(opt, Option[Animal])  # pyright: ignore[reportAssertTypeFailure]  # ty: ignore[type-assertion-failure]
        case _:
            # pyrefly: ignore[assert-type]
            _ = assert_type(opt, Option[Dog])  # zuban: ignore[assert-type]


def check_option_basic() -> None:
    base = assert_type(Some(Dog()), Option[Dog])
    canary = assert_type(base.unwrap_or_none(), Dog | None)
    _ = assert_type(base.map(Animal.as_parent), Option[Animal])
    if canary is not None:
        _ = assert_type(canary, Dog)


def check_option_transpose() -> None:
    _a: Result[Option[Dog], int] = Some(Ok(Dog())).transpose()
    _b: Result[Option[int], Dog] = Some(Err(Dog())).transpose()
    _c: Result[Option[Dog], Cat] = Null().transpose()


def check_option_lit_matchs(checker: TypeChecker) -> None:
    """The match cases do work as expected.

    However (more a *wish* than a *need*), the original `Option` type isn't inferred after the match.

    This also extends to containers.\\
    So even tough we know that `Some.value` **IS** a `LitDog`, `Some.unwrap()` stays as `AnimalLit`.
    """
    opt_casted = check_opt_lit_inference(checker)
    _ = assert_type(opt_casted.map(_literal), Option[AnimalLit])
    # pyrefly: ignore [non-exhaustive-match]
    match opt_casted:  # pyright: ignore[reportMatchNotExhaustive]  # ty: ignore[non-exhaustive-match]
        case Some("dog" as dog):
            _ = assert_type(dog, LitDog)
            # pyrefly: ignore [assert-type]
            _ = assert_type(opt_casted.unwrap(), LitDog)  # zuban: ignore[assert-type]  # pyright: ignore[reportAssertTypeFailure]  # ty: ignore[type-assertion-failure]
        case Some("cat" as cat):
            _ = assert_type(cat, LitCat)
            # pyrefly: ignore [assert-type]
            _ = assert_type(opt_casted.unwrap(), LitCat)  # zuban: ignore[assert-type]  # pyright: ignore[reportAssertTypeFailure]  # ty: ignore[type-assertion-failure]
        case Some("tyrannosaurus" as trex):  # pyright: ignore[reportUnnecessaryComparison, reportUnknownVariableType]
            _ = assert_never(trex)  # zuban: ignore[unreachable]
            _ = assert_never(opt_casted.unwrap())  # pyright: ignore[reportUnreachable]
        case Null():
            _ = assert_type(opt_casted, Null[AnimalLit])
            _ = assert_never(opt_casted.unwrap())


def check_opt_lit_inference(checker: TypeChecker) -> Option[AnimalLit]:
    lit = assert_type(_get_cat(), AnimalLit | None)
    # Need to add explicit type hint to get Option[AnimalLit]
    opt_casted: Option[AnimalLit] = assert_type(option(lit), Option[AnimalLit])
    match checker:
        case TypeChecker.BasedPyright:
            # pyrefly: ignore [assert-type]
            _ = assert_type(option(lit), Option[str])  # zuban: ignore[assert-type]  # ty: ignore[type-assertion-failure]
        case _:
            # ty and pyrefly do better and infer directly the output as Option[AnimalLit]
            _ = assert_type(option(lit), Option[AnimalLit])  # pyright: ignore[reportAssertTypeFailure]
    return opt_casted


def check_narrowed_overloads() -> None:
    opt = Some(Dog())
    _ = assert_type(opt.unwrap_or_none(), Dog | None)
    _ = assert_type(opt.unwrap_or(str(1)), Dog | str)
    match opt:
        case Some(_):
            _ = assert_type(opt.unwrap(), Dog)
            _ = assert_type(opt.is_some(), Literal[True])
            _ = assert_type(opt.is_none(), Literal[False])
            _ = assert_type(opt.unwrap_or_none(), Dog)
            _ = assert_type(opt.unwrap_or(str(1)), Dog)
            _ = assert_type(opt.map(Animal.as_parent), Some[Animal])
            _ = assert_type(opt.ok_or(Cat()), Ok[Dog, Cat])
            _ = assert_type(opt.unwrap_or_else(Animal), Dog)
            _ = assert_type(opt.and_(Some(Cat())), Option[Cat])
            _ = assert_type(opt.or_(Some("x")), Some[Dog])
            _ = assert_type(opt.or_else(lambda: Some("x")), Some[Dog])
            _ = assert_type(opt.ok_or_else(Cat), Ok[Dog, Cat])
            _ = assert_type(opt.inspect(print), Some[Dog])
        case Null():
            _ = assert_type(opt.is_some(), Literal[False])
            _ = assert_type(opt.is_none(), Literal[True])
            _ = assert_type(opt.unwrap_or_none(), None)
            _ = assert_type(opt.unwrap_or(str(1)), str)
            _ = assert_type(opt.map(Animal.as_parent), Null[Animal])
            _ = assert_type(opt.ok_or(Cat()), Err[Dog, Cat])
            _ = assert_type(opt.unwrap_or_else(Animal), Animal)
            _ = assert_type(opt.and_(Some(Cat())), Null[Cat])
            _ = assert_type(opt.or_(Some(Cat())), Option[Cat])
            _ = assert_type(opt.or_else(lambda: Some(Cat())), Option[Cat])
            _ = assert_type(opt.ok_or_else(Cat), Err[Dog, Cat])
            _ = assert_type(opt.inspect(print), Null[Dog])
            _ = assert_never(opt.unwrap())


def check_option_flatten() -> None:
    def late_inference(x: int) -> int:
        return x

    _a = assert_type(Some(Some(Dog())).flatten(), Option[Dog])
    _b = assert_type(Some(Null()).flatten(), Option[Any])
    _c = assert_type(Null().flatten(), Option[Any])
    _d = assert_type(Some(Null()).flatten().map(late_inference), Option[int])
    _e = assert_type(Some(Some(Some(10))).flatten().flatten().map(str), Option[str])


def check_option_unzip() -> None:
    match Some((Dog(), Animal())):
        case Some((_, _)) as s:
            _ = assert_type(s.unzip(), tuple[Some[Dog], Some[Animal]])
        case Null() as n:
            _ = assert_type(n.unzip(), tuple[Null[Dog], Null[Animal]])


def check_option_zip_family() -> None:
    opt_dog: Option[Dog] = Some(Dog())
    opt_animal: Option[Animal] = Some(Animal())
    if isinstance(opt_dog, Some) and isinstance(opt_animal, Some):
        _ = assert_type(opt_dog.zip(opt_animal), Some[tuple[Dog, Animal]])
        _ = assert_type(opt_dog.zip_with(opt_animal, lambda _, a: a), Some[Animal])
    _ = assert_type(opt_dog.zip(opt_animal), Option[tuple[Dog, Animal]])
    _ = assert_type(opt_dog.zip_with(opt_animal, lambda _, a: a), Option[Animal])


def check_option_reduce() -> None:
    def pick_second(_: Dog, animal: Animal) -> Animal:
        return animal

    match Some(Dog()), Some(Animal()):
        case Some(_) as a, Some(_) as b:
            _ = assert_type(a.reduce(b, pick_second), Some[Animal])
        case Some(_) as a, Null() as b:
            _ = assert_type(a.reduce(b, pick_second), Some[Dog])
        case Null() as a, Some(_) as b:
            _ = assert_type(a.reduce(b, pick_second), Some[Animal])
        case Null() as a, Null() as b:
            _ = assert_type(a.reduce(b, pick_second), Null[Animal])


def check_option_xor(checker: TypeChecker) -> None:
    """NOTE: `ty` and `pyrefly` do NOT need the `Dog` hint on the `Null` creation."""
    match checker:
        case TypeChecker.BasedPyright:
            match Some(Dog()), Null[Dog]():
                case Some(_) as a, Null() as b:
                    _ = assert_type(a.xor(b), Some[Dog])
                case Null() as a, Some(_) as b:
                    _ = assert_type(a.xor(b), Some[Dog])
                case Some(_) as a, Some(_) as b:
                    _ = assert_type(a.xor(b), Null[Dog])
                case Null() as a, Null() as b:
                    _ = assert_type(a.xor(b), Null[Dog])
        case _:
            match Some(Dog()), Null():
                case Some(_) as a, Null() as b:
                    _ = assert_type(a.xor(b), Some[Dog])
                case Null() as a, Some(_) as b:  # pyright: ignore[reportAny]
                    _ = assert_type(a.xor(b), Some[Dog])
                case Some(_) as a, Some(_) as b:  # pyright: ignore[reportAny]
                    _ = assert_type(a.xor(b), Null[Dog])
                case Null() as a, Null() as b:
                    _ = assert_type(a.xor(b), Null[Dog])


def check_option_and_then(checker: TypeChecker) -> None:
    """Rust equivalent who compiles (the type hints for variables have been added *last*, so they are not helping for inference):

    ```rust
    let _a: Option<i32> = Some(10).and_then(Some);
    let _b: Option<Option<i32>> = Some::<Option<i32>>(None).and_then(Some);
    let _c: Option<i32> = None::<i32>.and_then(Some);
    ```
    """
    x = Some(10).and_then(Some)
    match checker:
        case TypeChecker.Ty:
            # pyrefly: ignore [assert-type]
            _ = assert_type(x, Option[Literal[10]])  # zuban: ignore[assert-type]  # pyright: ignore[reportAssertTypeFailure]
        case _:
            _ = assert_type(x, Option[int])  # ty: ignore[type-assertion-failure]
    _b = assert_type(Some[Option[int]](Null()).and_then(Some), Option[Option[int]])
    _c = assert_type(Null[int]().and_then(Some), Option[int])


def _get_cat() -> AnimalLit | None:
    return "cat"


def _literal(x: AnimalLit) -> AnimalLit:
    return x
