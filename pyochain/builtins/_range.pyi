from collections.abc import Iterator
from typing import Final, Self, SupportsIndex, final, overload, override

from pyochain.abc import PyoSequence

@final
class Range(PyoSequence[int]):
    """A wrapper around the built-in `range` type that implements the [`PyoSequence`][abc.PyoSequence] protocol.

    Behaves identically to Python's built-in range type.

    Example:
        ```python
        r = Range(1, 6, 2)
        assert r == Range(1, 6, 2)
        assert r.iter().collect(Seq) == Seq(1, 3, 5)
        assert r.rev().collect(Seq) == Seq(5, 3, 1)
        names = ("alice", "bob", "CHARLIE", "dave")
        indexed_names = (
            Range(100)
            .iter()
            .zip(names)
            .map_star(lambda i, n: (n.title(), i))
            .collect(Dict)
        )
        assert indexed_names == Dict(Alice=0, Bob=1, Charlie=2, Dave=3)
        ```
    """

    start: Final[int]
    stop: Final[int]
    step: Final[int]
    @overload
    def __new__(cls, stop: SupportsIndex, /) -> Self: ...
    @overload
    def __new__(
        cls, start: SupportsIndex, stop: SupportsIndex, step: SupportsIndex = 1, /
    ) -> Self: ...
    def __new__(cls, *args: SupportsIndex) -> Self:
        """Creates a new `Range` instance.

        The number of arguments passed will determine the behavior of the range:

            - 1 => `Range` from 0 to *stop* (exclusive).
            - 2 =>  `Range` from *start* (inclusive) to *stop* (exclusive).
            - 3 => `Range` from *start* to *stop* with *step*
            - 4 or more => Raises a `TypeError`.

        Args:
          *args (int): Start, stop, and step values for the range.

        Returns:
            Self: A new `Range` instance.

        Examples:
            ```python
            assert tuple(Range(5)) == (0, 1, 2, 3, 4)
            assert tuple(Range(1, 5)) == (1, 2, 3, 4)
            assert tuple(Range(1, 5, 2)) == (1, 3)
            ```

        """
    @override
    def __iter__(self) -> Iterator[int]: ...
    @override
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: SupportsIndex, /) -> int: ...
    @overload
    def __getitem__(self, key: slice[SupportsIndex | None], /) -> Self: ...
    @override
    def __getitem__(
        self, index: SupportsIndex | slice[SupportsIndex | None]
    ) -> int | Self: ...
    @override
    def __reversed__(self) -> Iterator[int]: ...
