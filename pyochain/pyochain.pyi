"""Re-export to allow to make it work with both package layouts, LSPs, etc...

Duplication of import here and in `__init__.py` is unfortunately necessary.

Importing the submodules from here in `__init__.py` is also faster than `from . import ...`, which would first create an empty namespace package for each of them.
"""

from . import (
    abc,
    builtins,
    collections,
    constructors,
    iterators,
    mixins,
    option,
    result,
)

__all__ = [
    "abc",
    "builtins",
    "collections",
    "constructors",
    "iterators",
    "mixins",
    "option",
    "result",
]
