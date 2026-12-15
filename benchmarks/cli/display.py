import polars as pl
from rich.markdown import Markdown

from ._common import CONSOLE
from .query import Cols, maybe_agg_by_commit

cfg = pl.Config(
    tbl_formatting="MARKDOWN",
    tbl_hide_column_data_types=True,
    fmt_str_lengths=200,
    tbl_hide_dataframe_shape=True,
    set_tbl_rows=1000,
    tbl_width_chars=-1,
)


@cfg
def terminal(df: pl.DataFrame, *, raw: bool) -> None:
    show(df, "All results details", raw=raw)
    _ = (
        df
        .lazy()
        .pipe(maybe_agg_by_commit, True)
        .drop(Cols.Run, Cols.TimeStamp)
        .collect()
        .pipe(show, "Aggregated by commit", raw=raw)
    )


def show(df: pl.DataFrame, title: str, *, raw: bool) -> None:
    CONSOLE.rule(title)
    df_repr = str(df)
    if raw:
        return CONSOLE.print(df_repr)
    else:
        return CONSOLE.print(Markdown(df_repr))
