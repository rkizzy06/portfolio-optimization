import numpy as np
import pandas as pd
from scipy.stats import linregress

from portfolio.data import TRADING_DAYS


def capm(stock, market, rf):
    """Regress a stock's excess returns on the market's excess returns.

    slope = beta, intercept = Jensen's alpha
    """
    y, x = stock - rf, market - rf
    fit = linregress(x, y)
    return {
        "beta": fit.slope,
        "alpha": fit.intercept * TRADING_DAYS,
        "alpha_t": fit.intercept / fit.intercept_stderr,
        "r_squared": fit.rvalue**2,
        "total_risk": y.std() * np.sqrt(TRADING_DAYS),
        # total variance = systematic variance + unsystematic variance
        "systematic_risk": abs(fit.slope) * x.std() * np.sqrt(TRADING_DAYS),
        "unsystematic_risk": np.sqrt(1 - fit.rvalue**2) * y.std() * np.sqrt(TRADING_DAYS),
    }


def capm_table(returns, market, rf):
    table = pd.DataFrame({t: capm(returns[t], market, rf) for t in returns}).T
    rf_annual = rf.mean() * TRADING_DAYS
    premium = market.mean() * TRADING_DAYS - rf_annual
    table["actual_return"] = returns.mean() * TRADING_DAYS
    table["capm_return"] = rf_annual + table["beta"] * premium
    return table
