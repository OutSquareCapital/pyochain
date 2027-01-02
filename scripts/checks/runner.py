"""Run code checks."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from rich.console import Console
from rich.progress import track
from rich.text import Text

from pyochain import iterator

from . import commands

if TYPE_CHECKING:
    from pyochain.abc import PyoSequence
type RunOut = Literal[0, 1]
CONSOLE: Final[Console] = Console()
ENV: Final[Dict[str, str]] = (
    Dict(os.environ)
    .union_mut(
        iterator.of("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH").map(
            lambda var: (
                var,
                iterator
                .of(
                    os.environ.get(var),
                    sys.base_prefix,
                    str(Path(sys.base_prefix, "lib")),
                )
                .filter()
                .join(os.pathsep),
            )
        )
    )
    .union_mut(
        {"FORCE_COLOR": "1", "CLICOLOR_FORCE": "1"} if CONSOLE.is_terminal else {}
    )
)

"""Subprocesses environment.

The directories of the base python are appended to the dynamic libraries search paths of each OS (`PATH` on Windows, `LD_LIBRARY_PATH` on Linux, `DYLD_LIBRARY_PATH` on macOS), because Rust tests link the python shared library (e.g `python313.dll`, `libpython3.13.so`), which venvs managed by `uv` don't expose.
"""


@dataclass(slots=True)
class Runner:
    """Main runner to aggregate all commands and run them, in parallel when they don't edit files."""

    fix: Final[bool]
    full: Final[bool]
    fmt: Final[bool]
    tests: Final[bool]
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
            if self.fix:
                all_checks.append(commands.clippy_fix())
            all_checks.extend(commands.slows())
            all_checks.extend(commands.tests())
            all_checks.extend(commands.formats())
            all_checks.extend(commands.lints())

        else:
            if self.fmt:
                all_checks.extend(commands.formats())
            if self.lint:
                all_checks.extend(commands.lints())
            if self.tests:
                all_checks.extend(commands.tests())
        return all_checks

    def run(self) -> RunOut:
        """Run all code checks, and report every failure.

        The commands who edit files run first, one at a time.

        Returns:
            RunOut: 0 if all checks pass, 1 if a check fails.
        """
        self._clippy_bug()
        checks = self._get_checks()
        editors, readers = checks.iter().partition(
            lambda cmd: cmd.edits_files(fix=self.fix)
        )
        with ThreadPoolExecutor() as pool:
            failed = (
                editors
                .iter()
                .map(lambda cmd: _run_captured(cmd.build(fix=self.fix)))
                .chain(
                    readers
                    .iter()
                    .map(
                        lambda cmd: pool.submit(_run_captured, cmd.build(fix=self.fix))
                    )
                    .adapt(as_completed)
                    .map(Future[tuple[str, int, bytes]].result)
                )
                .adapt(
                    track,
                    description="Checks",
                    total=checks.len(),
                    console=CONSOLE,
                    transient=True,
                )
                .filter_map_star(_show_captured)
                .collect(Vec[tuple[str, bytes]])
            )
        failed.iter().for_each_star(_show_output)
        return 0 if failed.is_empty() else 1


def _run_captured(command: PyoSequence[str]) -> tuple[str, int, bytes]:
    process = subprocess.run(
        command,
        check=False,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return command.iter().join(" "), process.returncode, process.stdout


def _show_captured(
    title: str, returncode: int, output: bytes
) -> Option[tuple[str, bytes]]:
    match returncode:
        case 0:
            CONSOLE.print(f"OK: {title}", style="bold green")
            return NONE
        case _:
            CONSOLE.print(f"FAILED: {title}", style="bold red")
            return Some((title, output))


def _show_output(title: str, output: bytes) -> None:
    CONSOLE.rule(Text(title, style="bold red"), style="bold yellow")
    _ = sys.stdout.buffer.write(output)
    _ = sys.stdout.buffer.flush()
