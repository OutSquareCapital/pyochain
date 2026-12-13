from __future__ import annotations

import subprocess

from pyochain import Err, Ok, Result

from .._utils import Lib
from ._common import CONSOLE, RUN_PATH, SAVE_PATH, Method


def _bench_arg(arg: str) -> str:
    return f"--benchmark-{arg}"


ARGS = (
    _bench_arg("only"),
    _bench_arg("warmup=true"),
    _bench_arg("disable-gc"),
    _bench_arg("max-time=0.5"),
    _bench_arg("precision=0.02"),
    _bench_arg("autosave"),
    _bench_arg("quiet"),
    _bench_arg(f"storage=file://{SAVE_PATH.as_posix()}"),
    "--override-ini=faulthandler_timeout=0",
)


def run(
    method: Method, repeat: int, k: str, calibrate: bool
) -> Result[None, ValueError]:
    match repeat:
        case _ if repeat < 1:
            txt = f"Repeat must be a positive integer, got {repeat}."
            return Err(ValueError(txt))
        case 1:
            return Ok(_inner_run(method, k, calibrate))
        case _:
            for i in range(repeat):
                CONSOLE.rule(f"Run {i + 1}/{repeat}", style="bold yellow")
                _ = _inner_run(method, k, calibrate and i == 0)
            return Ok(None)


def _inner_run(method: Method, k: str, calibrate: bool) -> None:
    args = ["pytest", RUN_PATH.joinpath(method).as_posix(), *ARGS]
    match (k, calibrate):
        case ("", True):
            pass
        case (_, True):
            args.extend(("-k", k))
        case ("", False):
            args.extend(("-k", Lib.Pyochain))
        case (_, False):
            args.extend(("-k", f"({k}) and {Lib.Pyochain}"))
    _ = subprocess.run(args, check=True)
