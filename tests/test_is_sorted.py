from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import pytest

ASC = Seq(1, 2, 3)
DESC = Seq(3, 2, 1)


@dataclass(slots=True)
class Box:
    x: int


@dataclass(slots=True)
class Lt(Box):
    def __lt__(self, other: Self) -> bool:
        return self.x < other.x


@dataclass(slots=True)
class Gt(Box):
    def __gt__(self, other: Self) -> bool:
        return self.x > other.x


@dataclass(slots=True)
class Le(Box):
    def __le__(self, other: Self) -> bool:
        return self.x <= other.x


@dataclass(slots=True)
class Ge(Box):
    def __ge__(self, other: Self) -> bool:
        return self.x >= other.x


@pytest.mark.parametrize("cls", (Le, Ge))
def test_non_strict(cls: type[Le | Ge]) -> None:
    assert ASC.iter().map(cls).is_sorted()
    assert DESC.iter().map(cls).is_sorted(reverse=True)
    assert ASC.iter().is_sorted_by(cls)
    assert DESC.iter().is_sorted_by(cls, reverse=True)
    assert not DESC.iter().map(cls).is_sorted()
    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = ASC.iter().map(cls).is_sorted(strict=True)  # zuban: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = ASC.iter().is_sorted_by(cls, strict=True)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType]  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize("cls", (Lt, Gt))
def test_strict(cls: type[Lt | Gt]) -> None:
    assert ASC.iter().map(cls).is_sorted(strict=True)
    assert DESC.iter().map(cls).is_sorted(reverse=True, strict=True)
    assert ASC.iter().is_sorted_by(cls, strict=True)
    assert DESC.iter().is_sorted_by(cls, reverse=True, strict=True)
    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = ASC.iter().map(cls).is_sorted()  # zuban: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError):
        # pyrefly: ignore[no-matching-overload]
        _ = ASC.iter().is_sorted_by(cls)  # zuban: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType]  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize("strict", (False, True))
def test_unknown_strict(*, strict: bool) -> None:
    data = Seq(1, 2, 2)
    expected = not strict
    assert data.iter().is_sorted(strict=strict) is expected
    assert data.iter().is_sorted_by(str, strict=strict) is expected
