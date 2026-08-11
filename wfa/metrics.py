"""Performance metrics shared by the in-sample and out-of-sample curves."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe_ratio(returns: pd.Series) -> float:
    if returns.std(ddof=0) == 0 or returns.empty:
        return 0.0
    return float(returns.mean() / returns.std(ddof=0) * np.sqrt(TRADING_DAYS))


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    n_years = len(equity) / TRADING_DAYS
    if n_years <= 0:
        return 0.0
    total = equity.iloc[-1] / equity.iloc[0]
    if total <= 0:
        return -1.0
    return float(total ** (1.0 / n_years) - 1.0)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return float(dd.min())


def calmar_ratio(equity: pd.Series) -> float:
    mdd = max_drawdown(equity)
    if mdd == 0:
        return 0.0
    return float(cagr(equity) / abs(mdd))


def win_rate(returns: pd.Series, position: pd.Series) -> float:
    held = position.shift(1).fillna(0.0)
    invested = returns[held > 0]
    if invested.empty:
        return 0.0
    return float((invested > 0).mean())


def summarize(returns: pd.Series, equity: pd.Series, position: pd.Series, n_trades: int) -> dict:
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) else 0.0
    return {
        "Total Return": total_return,
        "CAGR": cagr(equity),
        "Ann. Volatility": float(returns.std(ddof=0) * np.sqrt(TRADING_DAYS)) if len(returns) else 0.0,
        "Sharpe Ratio": sharpe_ratio(returns),
        "Max Drawdown": max_drawdown(equity),
        "Calmar Ratio": calmar_ratio(equity),
        "Win Rate": win_rate(returns, position),
        "# Trades": n_trades,
    }


def score(returns: pd.Series, equity: pd.Series, metric: str) -> float:
    """Objective used to rank parameter combos during in-sample optimization."""
    if metric == "Sharpe Ratio":
        return sharpe_ratio(returns)
    if metric == "CAGR":
        return cagr(equity)
    if metric == "Total Return":
        return float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) else -np.inf
    if metric == "Calmar Ratio":
        return calmar_ratio(equity)
    raise ValueError(f"Unknown optimization metric: {metric}")
