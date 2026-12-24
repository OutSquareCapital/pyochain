"""Single commands builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Self

from . import paths

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyochain.abc import PyoSequence


@dataclass(slots=True)
class Builder:
    """A command to run."""

    args: Vec[str]
    """Arguments always passed."""
    _checked_args: Vec[str] = field(default_factory=Vec[str])
    """Arguments passed when running in check mode."""
    _fixed_args: Vec[str] = field(default_factory=Vec[str])
    """Arguments passed when running in fix mode."""

    def check_args(self, *args: str) -> Self:
        """Add arguments to run **only** in check mode.

        Returns:
            Self: The builder, for chaining.
        """
        self._checked_args.extend(args)
        return self

    def fix_args(self, *args: str) -> Self:
        """Add arguments to run **only** in fix mode.

        Returns:
            Self: The builder, for chaining.
        """
        self._fixed_args.extend(args)
        return self

    def build(self, *, fix: bool) -> PyoSequence[str]:
        """Create a sequence of arguments to run the command with.

        Returns:
            PyoSequence[str]: Arguments to run the command with.
        """
        self.args.extend(self._fixed_args if fix else self._checked_args)
        return self.args


def formats() -> Sequence[Builder]:
    """Commands that can move around/format the code, without correctness/runtime impacts.

    Returns:
        Sequence[Builder]: Commands to run.
    """
    check = "--check"
    return (
        _Tools.FMT.do("--all").check_args("--", check),
        _Tools.SDSORT.do(".", "--stubs").check_args(check),
        _Tools.RUFF.do("format", ".", "--preview").check_args(check),
        _Tools.TOMBI.do("format").check_args(check),
    )


def lints() -> Sequence[Builder]:
    """Commands that check typing and linting, but are fast enough to run on every commit.

    Returns:
        Sequence[Builder]: Commands to run.
    """
    check = "check"
    return (
        _Tools.PYREFLY.do(check, str(paths.STUBS)),
        _Tools.PYREFLY.do(check, str(paths.SCRIPTS)),
        _Tools.TY.do(check, str(paths.STUBS)),
        _Tools.TY.do(check, str(paths.SCRIPTS)),
        _Tools.ZUBAN.do(check, str(paths.STUBS)),
        _Tools.ZUBAN.do(check, str(paths.SCRIPTS)),
        _Tools.TOMBI.do("lint"),
        _Tools.RUFF.do(check, ".").fix_args("--fix", "--unsafe-fixes"),
        _Tools.PYDOCLINT.do(paths.REPO),
    )


def slows() -> Sequence[Builder]:
    """Commands that can take several seconds to run.

    Returns:
            Sequence[Builder]: Commands to run.
    """
    workspace = "--workspace"
    return (
        _Tools.CLIPPY.do(workspace).fix_args("--fix", "--allow-dirty"),
        _Tools.TEST.do(workspace),
        _Tools.PYTEST.do(),
        _Tools.BASEDPYRIGHT.do("."),
    )


class _Tools(StrEnum):
    """Tools used for code checks."""

    RUFF = auto()
    PYDOCLINT = auto()
    TOMBI = auto()
    SDSORT = auto()
    BASEDPYRIGHT = auto()
    PYREFLY = auto()
    TY = auto()
    ZUBAN = auto()
    FMT = auto()
    CLIPPY = auto()
    TEST = auto()
    PYTEST = auto()

    def do(self, *args: str) -> Builder:
        match self:
            case self.FMT | self.CLIPPY | self.TEST:
                return Builder(Vec("cargo", self, *args))
            case py_tool:
                return Builder(Vec("uv", "run", py_tool, *args))
