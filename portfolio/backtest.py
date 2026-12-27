"""Rolling backtest. Every decision only uses data from before the trade."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from portfolio import markowitz as mk
from portfolio.data import TRADING_DAYS
from portfolio.stats import performance

STRATEGIES = ["Equal weight", "Min variance", "Max Sharpe", "Target return", "Risk parity"]


def estimate(window, shrink=False):
    mu = window.mean().to_numpy() * TRADING_DAYS
    if shrink:
        cov = LedoitWolf().fit(window.to_numpy()).covariance_ * TRADING_DAYS
    else:
        cov = window.cov().to_numpy() * TRADING_DAYS
    return mu, cov


def choose_weights(strategy, window, rf, low=0, high=0.25, target=0.10, shrink=False):
    n = window.shape[1]
    if strategy == "Equal weight":
        return np.ones(n) / n
    mu, cov = estimate(window, shrink)
    if strategy == "Risk parity":
        return mk.risk_parity(cov)
    if strategy == "Tangency formula":           # no limits at all
        try:
            return mk.tangency_formula(mu, cov, rf)
        except ValueError:
            return mk.gmv_formula(cov)
    if strategy == "Min variance":
        return mk.min_variance(cov, low, high)
    if strategy == "Max Sharpe":
        return mk.max_sharpe(mu, cov, rf, low, high)
    if strategy == "Target return":
        gmv = mk.min_variance(cov, low, high)
        best = mk.max_return(mu, low, high)
        if target <= gmv @ mu:       # GMV already earns more than the target with less risk
            return gmv
        if target >= best @ mu:      # can't reach the target, so get as close as possible
            return best
        return mk.min_variance_target(mu, cov, target, low, high)
    raise ValueError(f"Unknown strategy: {strategy}")


def run_backtest(returns, rf, strategy, window=756, freq="M", cost=0.001, **settings):
    """Simulate one strategy day by day.

    On the last day of each month, pick new weights from the past `window` days.
    Trade at the NEXT day's close, paying `cost` per dollar traded.
    Returns (daily returns after costs, table of weights, yearly turnover).
    """
    dates = returns.index
    n_days, n = returns.shape
    r = returns.to_numpy()

    weights = np.zeros(n)
    new_weights = None           # weights waiting to be traded tomorrow
    invested = False
    daily, trades, history = {}, [], {}

    for i in range(window - 1, n_days):
        # 1. earn today's return on what we already hold
        port_ret = weights @ r[i]
        if port_ret <= -1:
            daily[dates[i]] = -1.0
            for date in dates[i + 1:]:
                daily[date] = 0.0
            break
        if invested:
            weights = weights * (1 + r[i]) / (1 + port_ret)     # weights drift with prices

        # 2. trade at the close if we decided to yesterday
        if new_weights is not None:
            traded = np.abs(new_weights - weights).sum()
            port_ret = (1 + port_ret) * (1 - cost * traded) - 1
            trades.append(traded)
            weights, new_weights, invested = new_weights, None, True
        if invested:
            daily[dates[i]] = port_ret

        # 3. if it's the end of the month (or quarter), choose tomorrow's weights
        if i < n_days - 2:
            month_end = dates[i].month != dates[i + 1].month
            if month_end and (freq == "M" or dates[i].month % 3 == 0):
                past = returns.iloc[i - window + 1:i + 1]
                new_weights = choose_weights(strategy, past, rf.iloc[i] * TRADING_DAYS, **settings)
                history[dates[i]] = new_weights

    if not daily:
        raise ValueError("Not enough data for this window. Pick a longer date range.")
    daily = pd.Series(daily, name=strategy)
    history = pd.DataFrame(history, index=returns.columns).T
    # one-way turnover per year, not counting the first purchase
    turnover = sum(trades[1:]) / 2 / (len(daily) / TRADING_DAYS)
    return daily, history, turnover


def compare(returns, market, rf, strategies=STRATEGIES, **settings):
    """Backtest several strategies plus SPY.

    Returns (daily returns, statistics table, dictionary of weight histories).
    """
    daily, turnover, weights = {}, {}, {}
    for s in strategies:
        daily[s], weights[s], turnover[s] = run_backtest(returns, rf, s, **settings)
    daily = pd.DataFrame(daily)
    spy = market.loc[daily.index].copy()
    spy.iloc[0] = -settings.get("cost", 0.001)
    daily["SPY"], turnover["SPY"] = spy, 0.0
    stats = {s: performance(daily[s], market.loc[daily.index], rf.loc[daily.index], turnover[s]) for s in daily}
    stats = pd.DataFrame(stats).T
    stats.loc["SPY", ["Alpha", "Alpha t-stat", "Tracking error", "Information ratio"]] = np.nan
    return daily, stats, weights
