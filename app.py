"""
Walk-Forward RSI Strategy Lab
==============================
A professional walk-forward testing dashboard for a retail RSI-crossover /
20-SMA trend-filter strategy, built with Streamlit + Plotly + yfinance.

The core idea: optimizing a strategy's parameters and testing it on the SAME
data it was optimized on ("in-sample") produces curve-fit, unrealistically
good results. This app trains RSI parameters on a rolling 12-month window and
tests them, completely blind, on the following 3-month window -- then stitches
ONLY those out-of-sample segments together to show what the strategy would
have actually earned in real time.
"""

from datetime import date

import pandas as pd
import streamlit as st

from wfa.data import load_price_data
from wfa.indicators import rsi_wilder, sma
from wfa.engine import run_walk_forward, run_retail_insample, stitch_oos
from wfa.metrics import summarize
from wfa.plotting import gantt_chart, equity_comparison_chart, param_stability_chart

st.set_page_config(page_title="Walk-Forward RSI Strategy Lab", layout="wide")


def parse_int_list(text: str) -> list:
    return sorted({int(x.strip()) for x in text.split(",") if x.strip()})


def parse_float_list(text: str) -> list:
    return sorted({float(x.strip()) for x in text.split(",") if x.strip()})


# --------------------------------------------------------------------------
# Sidebar — configuration
# --------------------------------------------------------------------------
st.sidebar.header("Asset & Period")
ticker = st.sidebar.text_input("Ticker", value="SPY").strip().upper()
start_date = st.sidebar.date_input("Start date", value=date(2018, 1, 1))
end_date = st.sidebar.date_input("End date", value=date.today())
initial_capital = st.sidebar.number_input("Initial capital ($)", min_value=100.0, value=10_000.0, step=1000.0)

st.sidebar.header("Strategy: RSI Crossover + SMA Filter")
sma_period = st.sidebar.number_input("Trend filter SMA period", min_value=5, max_value=200, value=20, step=1)
rsi_period_grid = st.sidebar.text_input("RSI period grid", value="7, 9, 14, 21")
oversold_grid = st.sidebar.text_input("Oversold level grid", value="20, 25, 30, 35")
overbought_grid = st.sidebar.text_input("Overbought level grid", value="65, 70, 75, 80")

st.sidebar.header("Walk-Forward Windows")
train_months = st.sidebar.number_input("Training window (months)", min_value=1, max_value=60, value=12)
test_months = st.sidebar.number_input("Blind test window (months)", min_value=1, max_value=24, value=3)
opt_metric = st.sidebar.selectbox(
    "Optimization objective (in-sample)",
    ["Sharpe Ratio", "CAGR", "Total Return", "Calmar Ratio"],
    index=0,
)
min_trades = st.sidebar.number_input(
    "Min. in-sample trades to qualify", min_value=0, max_value=50, value=3, step=1,
    help="A parameter combo that never trades scores a 'clean' 0.0 Sharpe, which can "
    "beat combos that traded and lost slightly — a degenerate 'do nothing' result. "
    "Combos below this trade count are disqualified whenever a qualifying combo exists.",
)

st.sidebar.header("Risk Management")
fee_pct = st.sidebar.number_input("Exchange fee per trade (%)", min_value=0.0, value=0.10, step=0.01, format="%.2f")
slippage_pct = st.sidebar.number_input("Slippage per trade (%)", min_value=0.0, value=0.05, step=0.01, format="%.2f")
cost_pct = (fee_pct + slippage_pct) / 100.0

run_clicked = st.sidebar.button("Run Walk-Forward Analysis", type="primary", width="stretch")

st.title("Walk-Forward RSI Strategy Lab")
st.caption(
    "Retail RSI-crossover strategy, filtered by a 20-period SMA uptrend gate, "
    "stress-tested with rolling walk-forward optimization to guard against curve-fitting."
)

if not run_clicked and "wf_results" not in st.session_state:
    st.info(
        "Configure the strategy in the sidebar and click **Run Walk-Forward Analysis** "
        "to fetch data, optimize the RSI parameters fold-by-fold, and stitch the "
        "out-of-sample equity curve."
    )
    st.stop()

# --------------------------------------------------------------------------
# Run pipeline
# --------------------------------------------------------------------------
if run_clicked:
    try:
        param_grid = {
            "rsi_period": parse_int_list(rsi_period_grid),
            "oversold": parse_float_list(oversold_grid),
            "overbought": parse_float_list(overbought_grid),
        }
        if not all(param_grid.values()):
            st.error("Every parameter grid must contain at least one value.")
            st.stop()
    except ValueError:
        st.error("Parameter grids must be comma-separated numbers, e.g. `7, 9, 14, 21`.")
        st.stop()

    with st.spinner(f"Downloading {ticker} price history from yfinance..."):
        try:
            df = load_price_data(ticker, str(start_date), str(end_date))
        except ValueError as e:
            st.error(str(e))
            st.stop()

    close = df["Close"]
    trend_sma = sma(close, sma_period)
    rsi_by_period = {p: rsi_wilder(close, p) for p in param_grid["rsi_period"]}

    progress_bar = st.progress(0.0, text="Starting walk-forward analysis...")

    def _progress_cb(i, total, msg):
        progress_bar.progress(i / total, text=msg)

    fold_results = run_walk_forward(
        df, rsi_by_period, trend_sma, param_grid,
        train_months, test_months, cost_pct, opt_metric,
        progress_callback=_progress_cb, min_trades=min_trades,
    )
    progress_bar.progress(1.0, text=f"Done — {len(fold_results)} folds processed.")

    if not fold_results:
        st.error(
            "No walk-forward folds could be built. Widen the date range or shorten "
            "the training/test windows."
        )
        st.stop()

    oos_returns, oos_equity_growth, oos_position = stitch_oos(fold_results, initial_capital=1.0)
    oos_equity = initial_capital * oos_equity_growth

    retail_params, retail_score, retail_returns, retail_equity_growth, retail_trades, retail_position = (
        run_retail_insample(
            df, rsi_by_period, trend_sma, param_grid, cost_pct, opt_metric,
            initial_capital=1.0, min_trades=min_trades,
        )
    )
    retail_equity = initial_capital * retail_equity_growth

    buyhold_growth = close.loc[oos_equity.index] / close.loc[oos_equity.index].iloc[0]
    buyhold_equity = initial_capital * buyhold_growth

    st.session_state["wf_results"] = dict(
        ticker=ticker,
        fold_results=fold_results,
        oos_returns=oos_returns,
        oos_position=oos_position,
        oos_equity=oos_equity,
        retail_params=retail_params,
        retail_returns=retail_returns,
        retail_equity=retail_equity,
        retail_trades=retail_trades,
        retail_position=retail_position,
        buyhold_equity=buyhold_equity,
        initial_capital=initial_capital,
        opt_metric=opt_metric,
        cost_pct=cost_pct,
    )

# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------
res = st.session_state["wf_results"]
fold_results = res["fold_results"]

st.divider()
st.subheader("1. Walk-Forward Windows")
st.plotly_chart(gantt_chart(fold_results), width="stretch")

st.divider()
st.subheader("2. Performance: Retail In-Sample vs. Walk-Forward Out-of-Sample")

retail_metrics = summarize(res["retail_returns"], res["retail_equity"], res["retail_position"], res["retail_trades"])
oos_n_trades = sum(fr.n_trades_test for fr in fold_results)
oos_metrics = summarize(res["oos_returns"], res["oos_equity"], res["oos_position"], oos_n_trades)

bh_ret = res["buyhold_equity"].pct_change().fillna(0.0)
bh_metrics = summarize(bh_ret, res["buyhold_equity"], pd.Series(1, index=bh_ret.index), 1)

metrics_df = pd.DataFrame(
    {
        "Retail In-Sample": retail_metrics,
        "Walk-Forward Out-of-Sample": oos_metrics,
        "Buy & Hold": bh_metrics,
    }
)

pct_rows = {"Total Return", "CAGR", "Ann. Volatility", "Max Drawdown", "Win Rate"}
ratio_rows = {"Sharpe Ratio", "Calmar Ratio"}


def _fmt_row(row: pd.Series) -> pd.Series:
    if row.name in pct_rows:
        return row.map(lambda x: f"{x:.2%}")
    if row.name in ratio_rows:
        return row.map(lambda x: f"{x:.2f}")
    return row.map(lambda x: f"{int(x)}")


display_df = metrics_df.apply(_fmt_row, axis=1)

c1, c2, c3 = st.columns(3)
c1.metric("Retail In-Sample Return", f"{retail_metrics['Total Return']:.2%}", f"Sharpe {retail_metrics['Sharpe Ratio']:.2f}")
c2.metric("Walk-Forward OOS Return", f"{oos_metrics['Total Return']:.2%}", f"Sharpe {oos_metrics['Sharpe Ratio']:.2f}")
c3.metric("Buy & Hold Return", f"{bh_metrics['Total Return']:.2%}", f"Sharpe {bh_metrics['Sharpe Ratio']:.2f}")

st.dataframe(display_df, width="stretch")

gap = retail_metrics["Total Return"] - oos_metrics["Total Return"]
if gap > 0.10:
    st.warning(
        f"The in-sample curve outperforms the walk-forward out-of-sample curve by "
        f"{gap:.1%} total return — a classic sign the single full-history fit is curve-fit "
        f"to its own data and would not have held up trading in real time."
    )

st.plotly_chart(
    equity_comparison_chart(res["retail_equity"], res["oos_equity"], res["buyhold_equity"]),
    width="stretch",
)

st.divider()
st.subheader("3. Parameter Stability Across Folds")
st.plotly_chart(param_stability_chart(fold_results), width="stretch")

st.divider()
st.subheader("4. Fold-by-Fold Detail")
fold_table = pd.DataFrame(
    [
        dict(
            Fold=fr.fold,
            Train_Start=fr.train_start.date(),
            Train_End=fr.train_end.date(),
            Test_Start=fr.test_start.date(),
            Test_End=fr.test_end.date(),
            RSI_Period=fr.best_params["rsi_period"],
            Oversold=fr.best_params["oversold"],
            Overbought=fr.best_params["overbought"],
            **{f"In-Sample {res['opt_metric']}": round(fr.train_score, 3)},
            OOS_Return=f"{(fr.test_equity_growth.iloc[-1] - 1):.2%}" if len(fr.test_equity_growth) else "n/a",
            OOS_Trades=fr.n_trades_test,
        )
        for fr in fold_results
    ]
)
st.dataframe(fold_table, width="stretch", hide_index=True)

st.caption(
    f"Every trade — entry and exit — is charged {res['cost_pct']:.2%} "
    f"(exchange fee + slippage) against that bar's return. "
    f"Retail in-sample params: {res['retail_params']}."
)

csv = res["oos_equity"].rename("equity").to_frame().join(res["oos_returns"].rename("return")).to_csv()
st.download_button(
    "Download OOS equity curve (CSV)", data=csv,
    file_name=f"{res['ticker']}_walk_forward_oos.csv", mime="text/csv",
)
