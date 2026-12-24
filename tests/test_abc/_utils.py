from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Self, overload


class CanFail:
    @classmethod
    def new(cls) -> Self:
        return cls()


class _BaseImpl:
    def __init__(self) -> None:
        self._data: list[int] = [1, 2, 3]


class ImplIter(_BaseImpl):
    def __iter__(self) -> Iterator[int]:
        return iter(self._data)


class ImplSized(_BaseImpl):
    def __len__(self) -> int:
        return len(self._data)


class ImplRev(ImplIter):
    def __reversed__(self) -> Iterator[int]:
        return reversed(self._data)


class ImplContainer(_BaseImpl):
    def __contains__(self, item: object) -> bool:
        return item in self._data


class ImplCollection(ImplSized, ImplContainer, ImplIter):
    """Works to implement both `Collection` and `Set` ABCs as a standlone."""

    # pyrefly: ignore[missing-super-call]
    def __init__(self, it: Iterable[int] | None = None) -> None:
        self._data: list[int] = [1, 2, 3] if it is None else list(dict.fromkeys(it))


class ImplSequence(ImplSized):
    @overload
    def __getitem__(self, index: int) -> int: ...
    @overload
    def __getitem__(self, index: slice[int | None]) -> list[int]: ...
    def __getitem__(self, index: int | slice[int | None]) -> int | list[int]:
        return self._data[index]


class ImplMapping(ImplSized, ImplIter):
    # pyrefly: ignore[missing-super-call]
    def __init__(self) -> None:
        # pyrefly: ignore[bad-override]
        self._data: dict[int, int] = (  # pyright: ignore[reportIncompatibleVariableOverride]  # ty: ignore[incompatible-attribute-override]  # zuban: ignore[assignment]
            iterator.of(0, 1, 2).map(lambda i: (i, i * 10)).collect(dict)
        )

    def __getitem__(self, key: int) -> int:
        return self._data[key]


class ImplMutableMapping(ImplMapping):
    def __setitem__(self, key: int, value: int) -> None:
        self._data[key] = value

    def __delitem__(self, key: int) -> None:
        del self._data[key]


class ImplMutableSequence(ImplSequence):
    @overload
    def __setitem__(self, index: int, value: int) -> None: ...
    @overload
    def __setitem__(self, index: slice[int | None], value: Iterable[int]) -> None: ...
    def __setitem__(
        self, index: int | slice[int | None], value: int | Iterable[int]
    ) -> None:
        match index, value:
            case int(), int():
                self._data[index] = value
            case slice(), Iterable():
                self._data[index] = value
            case _:
                raise TypeError

    def __delitem__(self, index: int | slice[int | None]) -> None:
        del self._data[index]

    def insert(self, index: int, value: int) -> None:
        self._data.insert(index, value)


def assert_iter_eq(a: Iterable[object], b: Iterable[object]) -> None:
    assert tuple(a) == tuple(b)
