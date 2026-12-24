from __future__ import annotations

from enum import Enum, auto
from typing import Literal


class Animal:
    def as_parent(self) -> Animal:
        return self


class Dog(Animal): ...


class Cat(Animal): ...


class TypeChecker(Enum):
    """Used to better visually separate type checkers divergences in the tests."""

    Ty = auto()
    Pyrefly = auto()
    BasedPyright = auto()
    Zuban = auto()


type LitDog = Literal["dog"]
type LitCat = Literal["cat"]
type AnimalLit = Literal[LitDog, LitCat]


def identity[T](x: T) -> T:
    return x
