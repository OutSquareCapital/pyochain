"""CLI entry point for Python scripts."""

from __future__ import annotations

from pathlib import Path  # ruff: ignore[typing-only-standard-library-import]
from typing import Annotated

import typer as tp

app = tp.Typer(name="profile", help="General dev tools.")


# BUG: need to kill the terminal manually after the script is done. CTRL + C won't work otherwise.
@app.command()
def profile() -> None:
    """Profile `t.py` with `samply`, for performance analysis of Rust calls from Python.

    Needed on Windows because it's not possible to attach samply directly to the running process.

    Make sure to set up `time.sleep(x)` with a few seconds at the top of the script.

    It gives you the time to accept the pop-up asking to give the permission to `samply` to modify things.

    Without this, it's needed to manually handle two terminal at once.
    """
    from .profiler import profiler

    profiler().unwrap()


@app.command()
def show(
    path: Annotated[Path, tp.Argument(help="Profile recorded by `samply`")],
    top: Annotated[int, tp.Option(help="Number of functions to show")] = 40,
) -> None:
    """Show the self and inclusive time of the functions in a `samply` profile.

    The native frames are symbolicated with the local server of `samply load`.
    """
    from .profiler import show

    show(path, top)


@app.command()
def ci(
    *,
    fix: Annotated[
        bool, tp.Option(help="Apply autofixes instead of check-only")
    ] = False,
    fmt: Annotated[bool, tp.Option(help="Run check flagged as formats.")] = True,
    lint: Annotated[bool, tp.Option(help="Run check flagged as lint.")] = True,
    tests: Annotated[bool, tp.Option(help="Run check flagged as tests.")] = False,
    full: Annotated[
        bool,
        tp.Option(help="""Run all checks, regardless of their type."""),
    ] = False,
) -> None:
    """Run CI checks in parallel, and report every failure.

    With `--fix`, the commands who edit files run first, one at a time.

    Raises:
        Exit: If a check fails or all checks pass, with the corresponding exit code.
    """
    from . import checks

    raise tp.Exit(
        checks.Runner(fix=fix, fmt=fmt, lint=lint, tests=tests, full=full).run()
    )


if __name__ == "__main__":
    app()
