"""
Walk-forward optimization engine.

Rolling scheme: a 12-month training ("in-sample") window is used to grid-search
the RSI parameters, and the winning parameters are then applied, completely
unseen, to the following 3-month "blind" test window. The window then rolls
forward by the test length and repeats. Only the out-of-sample segments are
stitched together into the final equity curve, so no bar of the OOS curve was
ever used to fit a parameter.
"""

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Optional

import pandas as pd

from . import metrics as m
from .strategy import backtest


@dataclass
class FoldResult:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: dict
    train_score: float
    test_returns: pd.Series
    test_position: pd.Series
    test_equity_growth: pd.Series  # growth factor within this fold, starts at 1.0
    train_returns: pd.Series
    train_equity_growth: pd.Series
    n_trades_test: int
    n_trades_train: int


def make_folds(data_start: pd.Timestamp, data_end: pd.Timestamp, train_months: int, test_months: int) -> list:
    folds = []
    train_start = pd.Timestamp(data_start)
    while True:
        train_end = train_start + pd.DateOffset(months=train_months)
        test_start = train_end
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_start >= pd.Timestamp(data_end):
            break
        folds.append(
            dict(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=min(test_end, pd.Timestamp(data_end)),
            )
        )
        if test_end >= pd.Timestamp(data_end):
            break
        train_start = train_start + pd.DateOffset(months=test_months)
    return folds


def _grid_search(
    close: pd.Series,
    rsi_by_period: dict,
    trend_sma: pd.Series,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    param_grid: dict,
    cost_pct: float,
    metric: str,
    min_trades: int = 3,
):
    """
    Search the parameter grid on a single window; return (best_params, best_score, best_result).

    A parameter combo that never trades in-sample scores a "clean" 0.0 Sharpe, which
    can beat every combo that actually traded and lost slightly -- a degenerate
    "do nothing" solution that isn't a real test of the strategy. Combos are ranked
    (qualifies_by_trade_count, score) so any combo clearing `min_trades` always beats
    one that doesn't; only if NO combo in the grid clears the bar do we fall back to
    the combo with the most in-sample trades.
    """
    mask = (close.index >= window_start) & (close.index < window_end)
    close_w = close.loc[mask]

    candidates = []
    for period, oversold, overbought in product(
        param_grid["rsi_period"], param_grid["oversold"], param_grid["overbought"]
    ):
        rsi_w = rsi_by_period[period].loc[mask]
        sma_w = trend_sma.loc[mask]
        result = backtest(close_w, rsi_w, sma_w, oversold, overbought, cost_pct)
        s = m.score(result["returns"], result["equity"], metric)
        n_trades = result["n_trades"]
        qualifies = n_trades >= min_trades
        rank_key = (1, s) if qualifies else (0, n_trades)
        candidates.append(((period, oversold, overbought), s, result, rank_key))

    params, score_val, result, _ = max(candidates, key=lambda c: c[3])
    return {"rsi_period": params[0], "oversold": params[1], "overbought": params[2]}, score_val, result


def run_walk_forward(
    df: pd.DataFrame,
    rsi_by_period: dict,
    trend_sma: pd.Series,
    param_grid: dict,
    train_months: int,
    test_months: int,
    cost_pct: float,
    metric: str,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    min_trades: int = 3,
) -> list:
    close = df["Close"]
    folds = make_folds(close.index.min(), close.index.max(), train_months, test_months)
    results = []

    for i, f in enumerate(folds, start=1):
        if progress_callback:
            progress_callback(
                i, len(folds),
                f"Fold {i}/{len(folds)} — training on "
                f"{f['train_start'].date()} to {f['train_end'].date()}",
            )

        best_params, train_score, train_result = _grid_search(
            close, rsi_by_period, trend_sma, f["train_start"], f["train_end"],
            param_grid, cost_pct, metric, min_trades,
        )

        test_mask = (close.index >= f["test_start"]) & (close.index < f["test_end"])
        close_test = close.loc[test_mask]
        rsi_test = rsi_by_period[best_params["rsi_period"]].loc[test_mask]
        sma_test = trend_sma.loc[test_mask]
        test_result = backtest(
            close_test, rsi_test, sma_test,
            best_params["oversold"], best_params["overbought"], cost_pct,
        )

        if len(test_result["returns"]) == 0:
            continue

        results.append(
            FoldResult(
                fold=i,
                train_start=f["train_start"],
                train_end=f["train_end"],
                test_start=f["test_start"],
                test_end=f["test_end"],
                best_params=best_params,
                train_score=train_score,
                test_returns=test_result["returns"],
                test_position=test_result["position"],
                test_equity_growth=test_result["equity"],
                train_returns=train_result["returns"],
                train_equity_growth=train_result["equity"],
                n_trades_test=test_result["n_trades"],
                n_trades_train=train_result["n_trades"],
            )
        )

    return results


def stitch_oos(fold_results: list, initial_capital: float = 1.0) -> tuple:
    """Chain out-of-sample fold returns into one continuous equity curve."""
    all_returns = []
    all_positions = []
    equity_levels = []
    capital = initial_capital
    for fr in fold_results:
        all_returns.append(fr.test_returns)
        all_positions.append(fr.test_position)
        seg_equity = capital * fr.test_equity_growth
        equity_levels.append(seg_equity)
        capital = seg_equity.iloc[-1]
    if not all_returns:
        return pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
    returns = pd.concat(all_returns)
    positions = pd.concat(all_positions)
    equity = pd.concat(equity_levels)
    return returns, equity, positions


def run_retail_insample(
    df: pd.DataFrame,
    rsi_by_period: dict,
    trend_sma: pd.Series,
    param_grid: dict,
    cost_pct: float,
    metric: str,
    initial_capital: float = 1.0,
    min_trades: int = 3,
):
    """
    The 'naive retail' approach: fit parameters once on the FULL history and
    trust that single fit for the whole period -- the classic curve-fitting trap
    the walk-forward test is designed to expose.
    """
    close = df["Close"]
    best_params, score_val, result = _grid_search(
        close, rsi_by_period, trend_sma, close.index.min(), close.index.max() + pd.Timedelta(days=1),
        param_grid, cost_pct, metric, min_trades,
    )
    equity = initial_capital * result["equity"]
    return best_params, score_val, result["returns"], equity, result["n_trades"], result["position"]
