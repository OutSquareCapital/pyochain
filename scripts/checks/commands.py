"""Single commands builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Self

from . import paths

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyochain.abc import PyoSequence
CHECK = "--check"


@dataclass(slots=True)
class Builder:
    """A command to run."""

    args: Vec[str]
    """Arguments always passed."""
    _checked_args: Vec[str] = field(default_factory=Vec[str], init=False)
    """Arguments passed when running in check mode."""
    _fixed_args: Vec[str] = field(default_factory=Vec[str], init=False)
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

    def edits_files(self, *, fix: bool) -> bool:
        """Whether the command edits files, i.e. it runs in fix mode and its arguments depend on the mode.

        Returns:
            bool: `True` if the command can't run at the same time as the others.
        """
        return fix and not (
            self._checked_args.is_empty() and self._fixed_args.is_empty()
        )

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
    return (
        _Tools.FMT.do("--all").check_args("--", CHECK),
        _Tools.RUFF.do("format", ".", "--preview").check_args(CHECK),
        _Tools.TOMBI.do("format").check_args(CHECK),
    )


def lints() -> Sequence[Builder]:
    """Commands that check typing and linting, but are fast enough to run on every commit.

    Returns:
        Sequence[Builder]: Commands to run.
    """
    check = "check"
    stubs = str(paths.STUBS)
    scripts = str(paths.SCRIPTS)
    return (
        _Tools.RUFF.do(check, ".").fix_args("--fix", "--unsafe-fixes"),
        _Tools.TOMBI.do("lint"),
        _Tools.ZUBAN.do(check, stubs, scripts),
        _Tools.TY.do(check, stubs, scripts),
        _Tools.PYREFLY.do(check, stubs, scripts),
        _Tools.PYDOCLINT.do(paths.REPO),
    )


def tests() -> Sequence[Builder]:
    """Commands that run tests.

    Returns:
        Sequence[Builder]: Commands to run.
    """
    return (
        _Tools.TEST.do("--workspace"),
        _Tools.PYTEST.do(),
    )


def slows() -> Sequence[Builder]:
    """Commands that can take several seconds to run.

    Returns:
            Sequence[Builder]: Commands to run.
    """
    workspace = "--workspace"
    return (
        _Tools.SDSORT.do(".", "--stubs").check_args(CHECK),
        _Tools.CLIPPY.do(workspace, "--", "-D", "warnings"),
        _Tools.BASEDPYRIGHT.do("."),
    )


def clippy_fix() -> Builder:
    """Command that applies the clippy suggestions.

    It succeeds even if some warnings can't be fixed, hence the need to run the clippy check of `slows` afterwards.

    Returns:
        Builder: Command to run in fix mode.
    """
    return _Tools.CLIPPY.do("--workspace").fix_args("--fix", "--allow-dirty")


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
                return (
                    iterator.once(py_tool).chain(args).collect(Vec[str]).pipe(Builder)
                )
