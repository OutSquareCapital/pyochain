"""ABCs provided by pyochain.

The ABCs in this module are designed to replicate the `collections::abc` builtin library, with additional methods provided by pyochain.

Each ABC is prefixed by `Pyo` to avoid name conflicts with the builtin ABCs.

They have 3 purposes:

1. Provide a common interface and DRY implementation for pyochain concrete classes.
2. A type hierarchy for static type checking, duck typing, isinstance checks, and flexibility in function signatures.
3. Custom subclassing for users who want to implement their own collection/iterable types.

Warning:
    Unlike the builtin ABCs, no `__subclasshook__` is implemented, meaning that `isinstance` and `issubclass` checks will only return `True` for classes that explicitly inherit from the ABCs, or are registered with the ABCs via `ABCMeta.register`.

    Additionally, missing abstract methods won't raise `TypeError` on instantiation.

    Hence, rely on type checkers and static analysis tools to catch missing methods, rather than runtime checks.
"""

from ._collection import PyoCollection, PyoContainer, PyoSized
from ._iterable import PyoIterable
from ._iterator import PyoIterator
from ._mappings import PyoMapping, PyoMutableMapping
from ._mutable_set import PyoMutableSet
from ._sequences import (
    DoubleEndedIterator,
    PyoMutableSequence,
    PyoReversible,
    PyoSequence,
)
from ._set import PyoSet
from ._views import PyoItemsView, PyoKeysView, PyoMappingView, PyoValuesView

__all__ = [
    "DoubleEndedIterator",
    "PyoCollection",
    "PyoContainer",
    "PyoItemsView",
    "PyoIterable",
    "PyoIterator",
    "PyoKeysView",
    "PyoMapping",
    "PyoMappingView",
    "PyoMutableMapping",
    "PyoMutableSequence",
    "PyoMutableSet",
    "PyoReversible",
    "PyoSequence",
    "PyoSet",
    "PyoSized",
    "PyoValuesView",
]
