import numpy as np
import pandas as pd

from portfolio.capm import capm
from portfolio.data import TRADING_DAYS


def sharpe(returns, rf):
    excess = returns - rf
    return excess.mean() / excess.std() * np.sqrt(TRADING_DAYS)


def drawdown(returns):
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax().clip(lower=1) - 1


def performance(returns, market, rf, turnover=0.0):
    years = len(returns) / TRADING_DAYS
    excess = returns - rf
    total = (1 + returns).prod() - 1
    cagr = (1 + total) ** (1 / years) - 1
    downside = np.sqrt((excess.clip(upper=0) ** 2).mean() * TRADING_DAYS)
    max_dd = drawdown(returns).min()
    reg = capm(returns, market, rf)
    active = returns - market
    tracking_error = active.std() * np.sqrt(TRADING_DAYS)
    stats = {
        "Annual return": returns.mean() * TRADING_DAYS,
        "CAGR": cagr,
        "Volatility": returns.std() * np.sqrt(TRADING_DAYS),
        "Cumulative return": total,
        "Sharpe": sharpe(returns, rf),
        "Sortino": excess.mean() * TRADING_DAYS / downside,
        "Max drawdown": max_dd,
        "Calmar": cagr / abs(max_dd),
        "Beta": reg["beta"],
        "Alpha": reg["alpha"],
        "Alpha t-stat": reg["alpha_t"],
        "Tracking error": tracking_error,
        "Information ratio": active.mean() * TRADING_DAYS / tracking_error,
        "Turnover": turnover,
    }
    if total <= -1:                  # lost everything, so averages don't mean anything
        for name in stats:
            if name not in ("CAGR", "Cumulative return", "Max drawdown"):
                stats[name] = np.nan
    return stats


def bootstrap_sharpe_diff(a, b, rf, n_samples=2000, block=21, seed=42):
    """Is the Sharpe ratio of a different from b, or could it be luck?

    Resamples random one-month blocks of days (the same days for both strategies) and
    recalculates the difference each time. Blocks keep volatile days together.
    Returns (difference, low end of 95% interval, high end, p-value).
    """
    rng = np.random.default_rng(seed)
    x, y = (a - rf).to_numpy(), (b - rf).to_numpy()
    n = len(x)

    def difference(days):
        sharpe_x = x[days].mean() / x[days].std()
        sharpe_y = y[days].mean() / y[days].std()
        return (sharpe_x - sharpe_y) * np.sqrt(TRADING_DAYS)

    actual = difference(np.arange(n))
    diffs = []
    for _ in range(n_samples):
        starts = rng.integers(0, n - block, n // block + 1)
        days = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        diffs.append(difference(days))
    diffs = np.array(diffs)
    low, high = np.percentile(diffs, [2.5, 97.5])
    p_value = np.mean(np.abs(diffs - actual) >= abs(actual))
    return actual, low, high, p_value


CRASHES = {
    "2008 financial crisis": ("2007-10-09", "2009-03-09"),
    "COVID-19 crash": ("2020-02-19", "2020-03-23"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
}


def crash_returns(returns):
    """Total return of each strategy from the S&P 500's peak to its bottom."""
    rows = {}
    for name, (peak, bottom) in CRASHES.items():
        if returns.index[0] <= pd.Timestamp(peak) and returns.index[-1] >= pd.Timestamp(bottom):
            days = returns[(returns.index > peak) & (returns.index <= bottom)]
            rows[name] = (1 + days).prod() - 1
    return pd.DataFrame(rows).T
