from collections.abc import Callable, Hashable, Iterable
from typing import Any, Literal, Protocol

import _typeshed as t  # ruff: ignore[import-private-name]

# TODO: Theses types are manually extracted from typeshed and rewritten in modern python style
# This is error prone, because we can very easily miss overloads, as well as being tedious¨
# We should handle this automatically with a dedicated script, if possible.

type SupportsHashableAndRichComparison = (
    SupportsHashableAndDunderLT[Any] | SupportsHashableAndDunderGT[Any]
)

type KeyFunc[T, OT: t.SupportsRichComparison] = Callable[[T], OT]

class SupportsHashableAndDunderLT[T](Hashable, t.SupportsDunderLT[T], Protocol): ...
class SupportsHashableAndDunderGT[T](Hashable, t.SupportsDunderGT[T], Protocol): ...

type SupportsAnyAdd = t.SupportsAdd[Any, Any]

class SupportsKeysAndGetItem[K, V](Protocol):
    def __getitem__(self, key: K, /) -> V: ...
    def keys(self) -> Iterable[K]: ...

class SupportsSumWithNoDefaultGiven(
    t.SupportsAdd[Any, Any], t.SupportsRAdd[int, Any], Protocol
): ...

type SupportsComparison[T] = (
    t.SupportsDunderLE[T]
    | t.SupportsDunderGE[T]
    | t.SupportsDunderGT[T]
    | t.SupportsDunderLT[T]
)

type PositiveInteger = Literal[
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
]
type NegativeInteger = Literal[
    -1,
    -2,
    -3,
    -4,
    -5,
    -6,
    -7,
    -8,
    -9,
    -10,
    -11,
    -12,
    -13,
    -14,
    -15,
    -16,
    -17,
    -18,
    -19,
    -20,
]
type LiteralInteger = PositiveInteger | NegativeInteger | Literal[0]
