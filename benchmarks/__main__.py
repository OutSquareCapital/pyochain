"""CLI entry point for benchmark scripts."""

from __future__ import annotations

from typing import Annotated

import typer as tp

app = tp.Typer(name="bench", help="Run pytest-benchmark and analyze the results.")

MethodArg = Annotated[str, tp.Argument(help="Benchmark method name")]


@app.command()
def run(
    method: MethodArg,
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
) -> None:
    """Run a benchmark x time.

    The relative speed is compared to a median value across runs for `sortedcontainers`.

    If you don't already have saved results for it, make sure to use the `--calibrate` option.
    """
    from .cli import bench_run, check_method, display, query

    return (
        check_method(method)
        .and_then(lambda method: bench_run.run(method, repeat, k, calibrate))
        .map(lambda _: query.run(method))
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
