"""Run code checks."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from rich.console import Console
from rich.text import Text

from pyochain import iterator

from . import commands, paths

if TYPE_CHECKING:
    from pyochain.abc import PyoSequence
type RunOut = Literal[0, 1]
CONSOLE: Final[Console] = Console()
ENV: Final[dict[str, str]] = os.environ | (
    iterator
    .of("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
    .map(
        lambda var: (
            var,
            iterator
            .of(os.environ.get(var), sys.base_prefix, str(Path(sys.base_prefix, "lib")))
            .filter()
            .join(os.pathsep),
        )
    )
    .collect(dict[str, str])
)
"""Subprocesses environment.

The directories of the base python are appended to the dynamic libraries search paths of each OS (`PATH` on Windows, `LD_LIBRARY_PATH` on Linux, `DYLD_LIBRARY_PATH` on macOS), because Rust tests link the python shared library (e.g `python313.dll`, `libpython3.13.so`), which venvs managed by `uv` don't expose.
"""


@dataclass(slots=True)
class Runner:
    """Main runner to aggregate all commands and run them in order, caching the index of the last failed command."""

    fix: Final[bool]
    full: Final[bool]
    fmt: Final[bool]
    lint: Final[bool]

    def _clippy_bug(self) -> None:
        if self.full and self.fix:
            CONSOLE.print(
                "WARNING: clippy currently crashes on Windows when running with --fix.",
                style="bold red",
            )

    def _get_checks(self) -> Vec[commands.Builder]:
        all_checks = Vec[commands.Builder]()
        if self.full:
            all_checks.extend(commands.slows())
            all_checks.extend(commands.formats())
            all_checks.extend(commands.lints())
        else:
            if self.fmt:
                all_checks.extend(commands.formats())
            if self.lint:
                all_checks.extend(commands.lints())
        return all_checks

    def run(self) -> RunOut:
        """Run all code checks in order, stopping at the first failure and caching the index of the failed check.

        Returns:
            RunOut: 0 if all checks pass, 1 if a check fails.
        """
        all_checks = self._get_checks()
        self._clippy_bug()
        start = _start_index(all_checks.len())
        return (
            all_checks
            .iter()
            .map(lambda cmd: cmd.build(fix=self.fix))
            .enumerate()
            .skip(start)
            .find_map(_run_tool)
            .transpose()
            .pipe(_handle_result)
        )


def _start_index(commands_nb: int) -> int:
    if not paths.CACHE.exists():
        return 0
    else:
        cached = int(paths.CACHE.read_text(encoding="utf-8"))
        if cached < commands_nb:
            _ = paths.CACHE.unlink(missing_ok=True)
            return cached
        else:
            return 0


def _handle_result(result: Result[Option[None], str]) -> RunOut:
    match result:
        case Err(index):
            paths.CACHE.parent.mkdir(exist_ok=True)
            _ = paths.CACHE.write_text(index, encoding="utf-8")
            return 1
        case Ok(_):
            paths.CACHE.unlink(missing_ok=True)
            return 0


def _run_tool(args: tuple[int, PyoSequence[str]]) -> Option[Result[None, str]]:
    index, command = args
    msg = command.iter().join(" ")
    CONSOLE.rule(Text(msg, style="bold green"), style="bold yellow")
    match subprocess.run(command, check=False, env=ENV).returncode:
        case 0:
            return Null()
        case _:
            return Some(Err(str(index)))
