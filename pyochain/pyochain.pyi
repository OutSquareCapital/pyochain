"""Re-export to allow to make it work with both package layouts, LSPs, etc...

Duplication of import here and in `__init__.py` is unfortunately necessary.
"""

from ._option import (
    NONE,
    Null,
    Option,
    OptionType,
    OptionUnwrapError,
    Some,
    option,
)
from ._result import (
    Err,
    Ok,
    Result,
    ResultType,
    ResultUnwrapError,
    then_if_some,
    then_if_true,
)
from .core import (
    Dict,
    Iter,
    Peekable,
    Range,
    Seq,
    Set,
    SetMut,
    SliceView,
    Vec,
)

__all__ = [
    "NONE",
    "Dict",
    "Err",
    "Iter",
    "Null",
    "Ok",
    "Option",
    "OptionType",
    "OptionUnwrapError",
    "Peekable",
    "Range",
    "Result",
    "ResultType",
    "ResultUnwrapError",
    "Seq",
    "Set",
    "SetMut",
    "SliceView",
    "Some",
    "Vec",
    "option",
    "then_if_some",
    "then_if_true",
]
