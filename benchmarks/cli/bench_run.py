from __future__ import annotations

import subprocess
from dataclasses import dataclass

from pyochain.result import Err, Ok, Result

from .._utils import Lib
from ._common import CONSOLE, RUN_PATH, SAVE_PATH


@dataclass(slots=True)
class BenchRunArgs:
    method: str
    repeat: int
    k: str
    calibrate: bool
    max_time: float

    def _inner_run(self) -> None:
        args = self._args()
        match (self.k, self.calibrate):
            case ("", True):
                pass
            case (_, True):
                args.extend(("-k", self.k))
            case ("", False):
                args.extend(("-k", Lib.Pyochain))
            case (_, False):
                args.extend(("-k", f"({self.k}) and {Lib.Pyochain}"))
        _ = subprocess.run(args, check=True)

    def _args(self) -> list[str]:
        return [
            "pytest",
            RUN_PATH.joinpath(self.method).as_posix(),
            *ARGS,
            _bench_arg(f"max-time={self.max_time}"),
        ]

    def run(self) -> Result[None, ValueError]:
        match self.repeat:
            case _ if self.repeat < 1:
                txt = f"Repeat must be a positive integer, got {self.repeat}."
                return Err(ValueError(txt))
            case 1:
                return Ok(self._inner_run())
            case _:
                for i in range(self.repeat):
                    CONSOLE.rule(f"Run {i + 1}/{self.repeat}", style="bold yellow")
                    _ = self._inner_run()
                return Ok(None)


def _bench_arg(arg: str) -> str:
    return f"--benchmark-{arg}"


ARGS = (
    _bench_arg("only"),
    _bench_arg("warmup=true"),
    _bench_arg("disable-gc"),
    _bench_arg("precision=0.02"),
    _bench_arg("autosave"),
    _bench_arg("quiet"),
    _bench_arg(f"storage=file://{SAVE_PATH.as_posix()}"),
    "--override-ini=faulthandler_timeout=0",
)
