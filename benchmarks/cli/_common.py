from __future__ import annotations

import platform
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final

import typer as tp
from rich.console import Console
from rich.text import Text

from pyochain import iterator
from pyochain.builtins import Dict, Vec
from pyochain.option import NONE, Option, Some
from pyochain.result import Err, Ok, Result

from .. import test_sorted

if TYPE_CHECKING:
    from pyochain.abc import PyoIterator

CONSOLE = Console()
PLATFORM_DIR: Final[str] = (
    f"{platform.system()}-CPython-{sys.version_info.major}.{sys.version_info.minor}-{platform.architecture()[0]}"
)
# NOTE: annoying repetition but wathever
RUN_PATH: Final[Path] = Path("benchmarks", "test_sorted")
SAVE_PATH: Final[Path] = Path(".benchmarks", "test_sorted")
"""Path to the benchmark results directory."""
GET_PATH: Final[Path] = SAVE_PATH.joinpath(PLATFORM_DIR)
"""Path to the benchmark results directory for the current platform (automatically appended by pytest-benchmark)."""


def check_method(method: str) -> Result[str, tp.BadParameter]:
    available_methods = get_test_funcs()
    if not available_methods.contains(method):
        methods = available_methods.iter().map(lambda m: " - " + m).join("\n")
        txt = Text("\nAvailable methods:\n", style="bold yellow").append(
            methods, style="bold green"
        )
        CONSOLE.print(txt)
        msg = f"Error: Method '{method}' not found in benchmark tests."
        return Err(tp.BadParameter(msg))
    else:
        return Ok(method)


@cache
def get_test_funcs() -> Vec[str]:
    return (
        Dict
        .from_object(test_sorted)
        .items()
        .iter()
        .filter_map_star(_add_module)
        .flatten()
        .sort()
    )


def _add_module(mod_name: str, obj: object) -> Option[PyoIterator[str]]:
    match obj:
        case ModuleType():
            return Some(
                iterator
                .from_iter(obj.__dict__)
                .filter(lambda fn: fn.startswith("test_"))
                .map(lambda fn: f"{mod_name}.py::{fn}")
            )
        case _:
            return NONE
