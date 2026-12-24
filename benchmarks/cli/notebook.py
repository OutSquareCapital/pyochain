# pyrefly: ignore-errors
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    import marimo as mo
    import plotly.express as px
    import plotly.graph_objects as go
    import polars as pl

    import benchmarks.cli._common as common
    from benchmarks._utils import Lib
    from benchmarks.cli import query
    from pyochain import iterator
    from pyochain.builtins import Vec

    def absolute(
        df: pl.DataFrame, title: str, x_axis: query.Cols
    ) -> go.Figure:
        return chart(
            df,
            x_axis,
            f"{title}: absolute speed across runs",
            Lib.Pyochain,
            log_y=True,
        )

    def relative(
        df: pl.DataFrame, title: str, x_axis: query.Cols
    ) -> go.Figure:
        return chart(
            df,
            x_axis,
            f"{title}: speedup of pyochain vs sortedcontainers across runs",
            query.Cols.Relative,
            log_y=False,
        ).add_hline(y=1)

    def chart(
        df: pl.DataFrame,
        x_axis: query.Cols,
        title: str,
        y: str,
        *,
        log_y: bool,
    ) -> go.Figure:
        match df.get_column(x_axis).n_unique():
            case 1:
                return px.bar(
                    df,
                    title=title,
                    x=x_axis,
                    y=y,
                    color=query.Cols.Size,
                    log_y=log_y,
                    template="plotly_dark",
                    barmode="group",
                )
            case _:
                return px.line(
                    df,
                    title=title,
                    x=x_axis,
                    y=y,
                    color=query.Cols.Size,
                    log_y=log_y,
                    template="plotly_dark",
                )


@app.cell(hide_code=True)
def _():
    methods: mo.ui.multiselect = mo.ui.multiselect(
        options=common.get_test_funcs(), label="Benchmarks"
    )
    charts: mo.ui.multiselect = mo.ui.multiselect(
        options={"relative": relative, "absolute": absolute},
        value=["relative"],
        label="Charts",
    )
    group_by_commit: mo.ui.switch = mo.ui.switch(label="Group by commit")
    mo.hstack((methods, charts, group_by_commit), justify="start")
    return charts, group_by_commit, methods


@app.cell(hide_code=True)
def _(methods: mo.ui.multiselect):
    mo.stop(not methods.value, mo.md("Select at least one benchmark."))
    results: pl.DataFrame = query.run(*methods.value)
    options = (
        results
        .get_column(query.Cols.Param)
        .unique(maintain_order=True)
        .to_list()
    )
    params: mo.ui.multiselect = mo.ui.multiselect(
        options=options, value=options[:1], label="Params"
    )
    params
    return params, results


@app.cell(hide_code=True)
def _(
    charts: mo.ui.multiselect,
    group_by_commit: mo.ui.switch,
    params: mo.ui.multiselect,
    results: pl.DataFrame,
) -> None:
    x_axis = query.Cols.Commit if group_by_commit.value else query.Cols.Run
    (
        results
        .lazy()
        .filter(query.Cols.Param.col().is_in(params.value))
        .pipe(query.maybe_agg_by_commit, group_by_commit.value)
        .collect()
        .pipe(
            lambda r: iterator.from_iter(
                r.partition_by(
                    query.Cols.Name,
                    query.Cols.Param,
                    maintain_order=True,
                    as_dict=True,
                ).items()
            )
        )
        .flat_map_star(
            lambda key, df: iterator.from_iter(charts.value).map(
                lambda chart: chart(df, f"{key[0]} [{key[1]}]", x_axis)
            )
        )
        .collect(Vec)
        .pipe(mo.vstack)
    )


if __name__ == "__main__":
    app.run()
