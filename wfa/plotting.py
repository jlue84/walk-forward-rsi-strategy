"""Plotly figure builders for the dashboard."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TRAIN_COLOR = "#1f77b4"   # blue
TEST_COLOR = "#ff7f0e"    # orange


def gantt_chart(fold_results: list) -> go.Figure:
    """Horizontal timeline: blue training windows, orange blind-test windows, per fold."""
    rows = []
    for fr in fold_results:
        label = f"Fold {fr.fold}"
        rows.append(dict(Fold=label, Start=fr.train_start, Finish=fr.train_end, Window="Training (in-sample)"))
        rows.append(dict(Fold=label, Start=fr.test_start, Finish=fr.test_end, Window="Blind test (out-of-sample)"))

    gdf = pd.DataFrame(rows)
    fig = px.timeline(
        gdf,
        x_start="Start",
        x_end="Finish",
        y="Fold",
        color="Window",
        color_discrete_map={
            "Training (in-sample)": TRAIN_COLOR,
            "Blind test (out-of-sample)": TEST_COLOR,
        },
    )
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Date")
    fig.update_layout(
        title="Walk-Forward Windows — Training vs. Blind Out-of-Sample",
        legend_title=None,
        height=max(320, 26 * len(fold_results) + 120),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def equity_comparison_chart(
    retail_equity: pd.Series,
    oos_equity: pd.Series,
    buyhold_equity: pd.Series = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=retail_equity.index, y=retail_equity.values,
            name="Retail In-Sample (curve-fit on full history)",
            line=dict(color="#d62728", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos_equity.index, y=oos_equity.values,
            name="Walk-Forward Out-of-Sample (stitched, realistic)",
            line=dict(color=TRAIN_COLOR, width=3),
        )
    )
    if buyhold_equity is not None:
        fig.add_trace(
            go.Scatter(
                x=buyhold_equity.index, y=buyhold_equity.values,
                name="Buy & Hold Benchmark",
                line=dict(color="#7f7f7f", width=1.5, dash="dash"),
            )
        )
    fig.update_layout(
        title="Equity Curve: Retail In-Sample vs. Walk-Forward Out-of-Sample",
        xaxis_title="Date",
        yaxis_title="Growth of $1",
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=60, b=10),
        hovermode="x unified",
    )
    return fig


def param_stability_chart(fold_results: list) -> go.Figure:
    folds = [fr.fold for fr in fold_results]
    periods = [fr.best_params["rsi_period"] for fr in fold_results]
    oversold = [fr.best_params["oversold"] for fr in fold_results]
    overbought = [fr.best_params["overbought"] for fr in fold_results]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=folds, y=periods, name="RSI Period", mode="lines+markers", yaxis="y1"))
    fig.add_trace(go.Scatter(x=folds, y=oversold, name="Oversold Level", mode="lines+markers", yaxis="y2"))
    fig.add_trace(go.Scatter(x=folds, y=overbought, name="Overbought Level", mode="lines+markers", yaxis="y2"))

    fig.update_layout(
        title="Optimal Parameter Drift Across Folds (a sign of overfitting if noisy)",
        xaxis_title="Fold",
        yaxis=dict(title="RSI Period"),
        yaxis2=dict(title="RSI Level", overlaying="y", side="right", range=[0, 100]),
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig
