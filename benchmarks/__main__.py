"""CLI entry point for benchmark scripts."""

from __future__ import annotations

from typing import Annotated

import typer as tp

from benchmarks.cli.bench_run import BenchRunArgs

app = tp.Typer(name="bench", help="Run pytest-benchmark and analyze the results.")

MethodArg = Annotated[str, tp.Argument(help="Benchmark method name")]


@app.command()
def run(  # ruff: ignore[too-many-parameters]
    method: Annotated[
        str,
        tp.Argument(
            help="Benchmark method name (default: all of them, without displaying the results)"
        ),
    ] = "",
    repeat: Annotated[int, tp.Option(help="How many times the benchmark is run")] = 1,
    k: Annotated[
        str,
        tp.Option(
            help="Additional parameters to filter the benchmark methods (e.g. `--k 'pyochain'`)"
        ),
    ] = "",
    *,
    calibrate: Annotated[
        bool,
        tp.Option(
            help="Run `sortedcontainers` as well, even if its results are already saved."
        ),
    ] = False,
    last: Annotated[
        int,
        tp.Option(help="Only show the last N runs of each parameter and size (0: all)"),
    ] = 0,
    max_time: Annotated[
        float,
        tp.Option(
            help="Maximum time in seconds spent on each benchmark (lower is faster, but noisier)"
        ),
    ] = 0.5,
) -> None:
    """Run a benchmark x time.

    The relative speed is compared to a median value across runs for `sortedcontainers`.

    If you don't already have saved results for it, make sure to use the `--calibrate` option.
    """
    from .cli import check_method, display, query

    match method:
        case "":
            return BenchRunArgs(method, repeat, k, calibrate, max_time).run().unwrap()
        case _:
            return (
                check_method(method)
                .and_then(
                    lambda method: BenchRunArgs(
                        method, repeat, k, calibrate, max_time
                    ).run()
                )
                .map(lambda _: query.run(method, last=last))
                .map(display.terminal, raw=False)
                .unwrap()
            )


@app.command()
def plot() -> None:
    """Open the marimo notebook to plot the benchmark results with `plotly`.

    The relative number correspond to the relative performance of `pyochain` compared to `sortedcontainers` for a given benchmark method.
    """
    import subprocess
    from pathlib import Path

    _ = subprocess.run(
        ("marimo", "edit", Path("benchmarks", "cli", "notebook.py").as_posix()),
        check=True,
    )


@app.command()
def show(
    method: MethodArg,
    *,
    raw: Annotated[
        bool,
        tp.Option(help="Render the table as raw markdown instead of pretty printing"),
    ] = False,
    param: Annotated[
        str, tp.Option(help="Only show the parameters containing this text")
    ] = "",
    last: Annotated[
        int,
        tp.Option(help="Only show the last N runs of each parameter and size (0: all)"),
    ] = 0,
) -> None:
    """Show the benchmark results in the terminal for a given method."""

    from .cli import check_method, display, query

    return (
        check_method(method)
        .map(lambda method: query.run(method, param_filter=param, last=last))
        .map(display.terminal, raw=raw)
        .unwrap()
    )


@app.command()
def check_jsons(
    *, unnest: Annotated[bool, tp.Option(help="Unnest the JSON structure")] = True
) -> None:
    """Display raw saved jsons."""

    from .cli import display, query

    return query.read_jsons(unnest).collect().pipe(display.show, "raw jsons", raw=False)


if __name__ == "__main__":
    app()
