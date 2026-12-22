"""The most used names of `pyochain`, in a single module."""

from . import iterator
from .builtins import Dict, Range, Seq, Set, SetMut, Vec
from .collections import SliceView
from .iterator import Iter, Peekable
from .option import (
    NONE,
    Null,
    Option,
    OptionType,
    OptionUnwrapError,
    Some,
    option,
    then_if_some,
    then_if_true,
)
from .result import Err, Ok, Result, ResultType, ResultUnwrapError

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
    "iterator",
    "option",
    "then_if_some",
    "then_if_true",
]
