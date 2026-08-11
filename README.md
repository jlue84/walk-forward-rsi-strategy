# Walk-Forward RSI Strategy Lab

A walk-forward testing dashboard for a retail RSI-crossover / 20-SMA
trend-filter strategy, built with Streamlit, Plotly, and yfinance.

## The strategy

- **Long entry**: RSI crosses up through the oversold level while price is
  above its SMA(20) (buying a dip in an uptrend).
- **Exit**: RSI crosses up through the overbought level, or price closes
  below the SMA(20) (trend filter breaks).

## Why walk-forward

Grid-searching RSI parameters and testing on the same data you optimized on
produces curve-fit, unrealistically good results. This app instead:

1. Trains (grid-searches) RSI parameters on a rolling **12-month** window.
2. Applies the winning parameters, completely blind, to the following
   **3-month** window.
3. Rolls forward and repeats.
4. Stitches together **only the out-of-sample segments** into the final
   equity curve — no bar of that curve was ever used to fit a parameter.

For contrast, the dashboard also shows the "retail" way: fit parameters once
on the entire history and trust that single fit — the classic overfitting
trap the walk-forward test is built to expose.

Every trade (entry or exit) is charged a 0.10% exchange fee + 0.05%
slippage (both configurable) against that bar's return.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (defaults to http://localhost:8501).

## Project layout

```
app.py              Streamlit UI / dashboard
wfa/data.py          yfinance download + caching
wfa/indicators.py    RSI (Wilder) and SMA
wfa/strategy.py      Signal generation + vectorized long/flat backtest with costs
wfa/engine.py        Walk-forward fold generation, grid search, OOS stitching
wfa/metrics.py       Sharpe, CAGR, max drawdown, Calmar, win rate
wfa/plotting.py      Gantt chart, equity comparison, parameter stability
```
