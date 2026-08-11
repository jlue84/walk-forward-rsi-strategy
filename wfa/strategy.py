"""
Retail RSI-crossover + SMA trend-filter strategy, and the vectorized
long/flat backtest engine that prices in fees + slippage on every trade.

Rules
-----
Long entry : RSI crosses UP through the oversold level while price > SMA(trend_period)
Exit       : RSI crosses UP through the overbought level, OR price closes below
             the SMA (trend filter breaks -> stop out)

Position is decided using information available at the close of bar t and is
held starting bar t+1 (no lookahead). Every position change (entry or exit)
is charged `cost_pct` (exchange fee + slippage) against that bar's return.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RsiParams:
    period: int
    oversold: float
    overbought: float


def build_position(
    close: pd.Series,
    rsi: pd.Series,
    trend_sma: pd.Series,
    oversold: float,
    overbought: float,
) -> pd.Series:
    """Turn RSI/SMA signals into a 0/1 long-flat position series, restarting flat."""
    uptrend = close > trend_sma
    rsi_prev = rsi.shift(1)

    long_entry = (rsi_prev < oversold) & (rsi >= oversold) & uptrend
    exit_signal = ((rsi_prev < overbought) & (rsi >= overbought)) | (~uptrend)

    sig = pd.Series(np.nan, index=close.index)
    sig[long_entry] = 1.0
    sig[exit_signal] = 0.0  # exit takes priority on a same-bar collision

    position = sig.ffill().fillna(0.0)
    position[rsi.isna() | trend_sma.isna()] = 0.0
    return position


def backtest(
    close: pd.Series,
    rsi: pd.Series,
    trend_sma: pd.Series,
    oversold: float,
    overbought: float,
    cost_pct: float,
) -> dict:
    """Run the strategy over a slice of data and return returns/equity/trade stats."""
    position = build_position(close, rsi, trend_sma, oversold, overbought)
    held_position = position.shift(1).fillna(0.0)

    raw_ret = close.pct_change().fillna(0.0)
    trades = held_position.diff().abs().fillna(0.0)
    n_trades = int(trades.sum())

    costs = trades * cost_pct
    strat_ret = held_position * raw_ret - costs
    equity = (1.0 + strat_ret).cumprod()

    return {
        "position": position,
        "returns": strat_ret,
        "equity": equity,
        "n_trades": n_trades,
    }
