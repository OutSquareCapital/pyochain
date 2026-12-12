import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from rich.markdown import Markdown

from .._utils import Lib
from ._common import CONSOLE
from .query import Cols, maybe_agg_by_commit

cfg = pl.Config(
    tbl_formatting="MARKDOWN",
    tbl_hide_column_data_types=True,
    fmt_str_lengths=200,
    tbl_hide_dataframe_shape=True,
    set_tbl_rows=1000,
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


def absolute(df: pl.DataFrame, method: str, x_axis: Cols) -> None:
    return _chart(
        df,
        x_axis,
        f"{method}: absolute speed across runs",
        Lib.Pyochain,
        log_y=True,
    ).show()


def relative(df: pl.DataFrame, method: str, x_axis: Cols) -> None:
    return (
        _chart(
            df,
            x_axis,
            f"{method}: speedup of pyochain vs sortedcontainers across runs",
            Cols.Relative,
            log_y=False,
        )
        .add_hline(y=1)
        .show()
    )


def _chart(
    df: pl.DataFrame, x_axis: Cols, title: str, y: str, *, log_y: bool
) -> go.Figure:
    match df.get_column(x_axis).n_unique():
        case 1:
            return px.bar(  # pyright: ignore[reportUnknownMemberType]
                df,
                title=title,
                x=x_axis,
                y=y,
                color=Cols.Size,
                facet_col=Cols.Param,
                log_y=log_y,
                template="plotly_dark",
                barmode="group",
            )
        case _:
            return px.line(  # pyright: ignore[reportUnknownMemberType]
                df,
                title=title,
                x=x_axis,
                y=y,
                color=Cols.Size,
                facet_col=Cols.Param,
                log_y=log_y,
                template="plotly_dark",
            )
