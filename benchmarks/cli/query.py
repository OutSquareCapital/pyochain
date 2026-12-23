from __future__ import annotations

from enum import auto
from typing import TYPE_CHECKING, Final

import polars as pl

from pyochain import iterator

from .._utils import Lib, PlEnum
from ._common import GET_PATH

if TYPE_CHECKING:
    from collections.abc import Sequence

SEC_TO_MS_FACTOR: Final[int] = 1_000_000
"""Convert seconds to microseconds."""


class Cols(PlEnum):
    """Column names used in the benchmarks."""

    Size = auto()
    TimeStamp = auto()
    Relative = auto()
    Lib = auto()
    Commit = auto()
    Run = auto()
    Param = auto()
    Min = auto()
    Name = auto()


GROUP = (Cols.Name, Cols.Param, Cols.Size)


def run(
    *methods: str, agg_by_commit: bool = False, param_filter: str = "", last: int = 0
) -> pl.DataFrame:
    param = Cols.Param.col().list
    run_nb = Cols.Run.col()
    return (
        read_jsons(True)
        .filter(Cols.Name.col().is_in(methods))
        .select(
            Cols.Name,
            Cols.TimeStamp,
            param.first().cast(pl.String).alias(Cols.Size),
            param.get(1).cast(Lib).alias(Cols.Lib),
            # Additional params besides size and library
            param.slice(2, param.len() - 2).list.join("-").alias(Cols.Param),
            pl.col("stats").struct.field(Cols.Min),
            Cols.Commit,
        )
        .pipe(
            lambda lf: (
                lf
                .filter(Cols.Lib.col().eq(Lib.Pyochain))
                .select(
                    Cols.TimeStamp,
                    *GROUP,
                    Cols.Commit,
                    Cols.Min.col().alias(Lib.Pyochain),
                )
                .join(
                    lf
                    .filter(Cols.Lib.col().eq(Lib.SortedContainers))
                    .group_by(GROUP)
                    .agg(Cols.Min.col().median().alias(Lib.SortedContainers)),
                    on=GROUP,
                    how="left",
                )
            )
        )
        .with_columns(
            Lib.SortedContainers
            .col()
            .truediv(Lib.Pyochain)
            .round(3)
            .alias(Cols.Relative),
            Lib.Pyochain.col().mul(SEC_TO_MS_FACTOR),
            Lib.SortedContainers.col().mul(SEC_TO_MS_FACTOR),
        )
        .filter(Cols.Param.col().str.contains(param_filter, literal=True))
        .sort(Cols.TimeStamp, Cols.Size)
        .pipe(maybe_agg_by_commit, agg_by_commit)
        .pipe(
            lambda lf: (
                lf.filter(run_nb.add(last).gt(run_nb.max().over(GROUP)))
                if last > 0 and not agg_by_commit
                else lf
            )
        )
        .collect()
    )


def read_jsons(unnest: bool) -> pl.LazyFrame:
    cols = _selected_cols() if unnest else pl.all()
    return (
        iterator
        .from_iter(GET_PATH.glob("*.json"))
        .map(lambda path: pl.read_json(path).lazy().select(cols))
        .collect(pl.concat)
    )


def maybe_agg_by_commit(lf: pl.LazyFrame, agg_by_commit: bool) -> pl.LazyFrame:
    if agg_by_commit:
        return lf.group_by(Cols.Commit, *GROUP, maintain_order=True).agg(
            Cols.TimeStamp.col().first(),
            pl.selectors.numeric().median().name.keep(),
        )
    else:
        return lf.with_columns(
            Cols.TimeStamp.col().cum_count().over(GROUP).alias(Cols.Run)
        )


def _selected_cols() -> Sequence[pl.Expr]:
    benchmark = pl.col("benchmarks").list.explode().struct.field
    return (
        # format is `path/to/file.py::test_func[param]`
        benchmark("fullname")
        .str.split("/")
        .list.last()
        .str.split("[")
        .list.first()
        .alias(Cols.Name),
        benchmark(Cols.Param).str.split("-"),
        benchmark("stats"),
        pl.col("commit_info").struct.field("id").alias(Cols.Commit),
        pl
        .col("datetime")
        .str.to_datetime(time_unit="ms", time_zone="UTC")
        .alias(Cols.TimeStamp),
    )
