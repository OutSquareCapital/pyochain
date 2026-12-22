from collections.abc import Iterator
from typing import final, override

from pyochain.abc import PyoIterator

@final
class Iter[T](PyoIterator[T]):
    """Concrete implementation for `abc::PyoIterator`."""
    @override
    def __iter__(self) -> Iterator[T]: ...
    @override
    def __next__(self) -> T: ...
