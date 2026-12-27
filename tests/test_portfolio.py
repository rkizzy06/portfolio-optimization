import numpy as np
import pandas as pd
import pytest

from portfolio import backtest as bt
from portfolio import data, stats
from portfolio import markowitz as mk
from portfolio.capm import capm, capm_table

prices, returns, market, rf = data.fake_data(list("ABCDEFGH"))
cov = returns.cov().to_numpy() * 252
mu = np.array([0.05, 0.12, 0.07, 0.10, 0.03, 0.09, 0.14, 0.06])
RF = 0.02


def test_two_stock_min_variance():
    # by hand: w1 = (0.09 - 0.015) / (0.04 + 0.09 - 2 * 0.015) = 0.75
    two = np.array([[0.04, 0.015], [0.015, 0.09]])
    assert np.allclose(mk.gmv_formula(two), [0.75, 0.25])


def test_covariance_matrix_is_valid():
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_formulas_match_scipy():
    assert np.allclose(mk.gmv_formula(cov), mk.min_variance(cov, -5, 5), atol=1e-3)
    assert np.allclose(mk.target_formula(mu, cov, 0.1), mk.min_variance_target(mu, cov, 0.1, -5, 5), atol=1e-3)
    assert np.allclose(mk.tangency_formula(mu, cov, RF), mk.max_sharpe(mu, cov, RF, -5, 5), atol=1e-3)


def test_frontier_equation():
    A, B, C, D = mk.markowitz_constants(mu, cov)
    w = mk.target_formula(mu, cov, 0.1)
    assert w.sum() == pytest.approx(1)
    assert w @ mu == pytest.approx(0.1)
    assert w @ cov @ w == pytest.approx((A * 0.1**2 - 2 * B * 0.1 + C) / D)
    assert mk.port_vol(mk.gmv_formula(cov), cov) == pytest.approx(1 / np.sqrt(A))


def test_tangency_fails_when_rf_is_too_high():
    A, B, _, _ = mk.markowitz_constants(mu, cov)
    with pytest.raises(ValueError):
        mk.tangency_formula(mu, cov, B / A + 0.01)


@pytest.mark.parametrize("low, high", [(0, 1), (0, 0.2), (-0.2, 0.4)])
def test_limits_are_respected(low, high):
    for w in [mk.min_variance(cov, low, high), mk.max_sharpe(mu, cov, RF, low, high),
              mk.min_variance_target(mu, cov, 0.08, low, high)]:
        assert w.sum() == pytest.approx(1)
        assert w.min() >= low - 1e-6 and w.max() <= high + 1e-6


def test_impossible_limits():
    with pytest.raises(ValueError):
        mk.min_variance(cov, 0, 0.1)       # 8 stocks at 10% is only 80%


def test_random_portfolios_dont_beat_the_optimizer():
    rets, vols, sharpes = mk.random_portfolios(mu, cov, RF, 20_000)
    assert sharpes.max() <= mk.sharpe_ratio(mk.max_sharpe(mu, cov, RF), mu, cov, RF) + 1e-6
    assert vols.min() >= mk.port_vol(mk.min_variance(cov), cov) - 1e-6


def test_risk_parity():
    w = mk.risk_parity(cov)
    assert w.sum() == pytest.approx(1)
    assert np.allclose(mk.risk_contributions(w, cov), 1 / 8, atol=1e-4)


def test_capm_finds_the_right_beta():
    stock = rf + 0.0001 + 1.3 * (market - rf) + np.random.default_rng(0).normal(0, 1e-6, len(rf))
    result = capm(stock, market, rf)
    assert result["beta"] == pytest.approx(1.3, abs=0.001)
    assert result["alpha"] == pytest.approx(0.0252, abs=0.001)


def test_capm_table():
    t = capm_table(returns, market, rf)
    assert np.allclose(t["actual_return"] - t["capm_return"], t["alpha"])
    assert np.allclose(t["systematic_risk"]**2 + t["unsystematic_risk"]**2, t["total_risk"]**2)
    w = np.ones(8) / 8       # portfolio beta = average of the betas
    assert capm(returns @ w, market, rf)["beta"] == pytest.approx(t["beta"].mean())


def test_drawdown():
    assert np.allclose(stats.drawdown(pd.Series([0.10, -0.50, 0.20])), [0, -0.5, -0.4])


def test_performance():
    s = stats.performance(returns["A"], market, rf)
    total = prices["A"].iloc[-1] / 100 - 1
    assert s["Cumulative return"] == pytest.approx(total)
    assert s["CAGR"] == pytest.approx((1 + total) ** (252 / len(returns)) - 1)


def test_bootstrap():
    a = returns["A"]
    assert stats.bootstrap_sharpe_diff(a + 0.002, a, rf, 300)[3] < 0.05
    noise = np.random.default_rng(1).normal(0, 0.0005, len(a))
    assert stats.bootstrap_sharpe_diff(a + noise, a, rf, 300)[3] > 0.05


@pytest.mark.parametrize("strategy", bt.STRATEGIES + ["Tangency formula"])
def test_no_look_ahead(strategy):
    """Replace the future with random numbers. Weights chosen before that can't change."""
    changed = returns.copy()
    changed.iloc[700:] = np.random.default_rng(1).normal(0.01, 0.05, changed.iloc[700:].shape)
    _, w1, _ = bt.run_backtest(returns, rf, strategy, window=252, high=0.4)
    _, w2, _ = bt.run_backtest(changed, rf, strategy, window=252, high=0.4)
    before = w1.index < returns.index[700]
    assert before.sum() >= 10
    assert np.allclose(w1[before], w2[before])


def test_backtest_against_share_counting():
    """Do the same backtest a different way: track the number of shares and their value."""
    daily, weights, _ = bt.run_backtest(returns, rf, "Max Sharpe", window=252, high=0.4, cost=0.002)
    money, shares = 1.0, np.zeros(8)
    trade_days = {returns.index[returns.index.get_loc(d) + 1]: w.to_numpy() for d, w in weights.iterrows()}
    for day in daily.index:
        p = prices.loc[day].to_numpy()
        if shares.any():
            money = shares @ p
        if day in trade_days:
            money -= 0.002 * np.abs(trade_days[day] * money - shares * p).sum()
            shares = trade_days[day] * money / p
    assert (1 + daily).prod() == pytest.approx(money)


def test_higher_costs_lower_returns():
    cheap = bt.run_backtest(returns, rf, "Max Sharpe", window=252, cost=0)[0]
    pricey = bt.run_backtest(returns, rf, "Max Sharpe", window=252, cost=0.01)[0]
    assert (1 + cheap).prod() > (1 + pricey).prod()


def test_clean_prices():
    days = pd.bdate_range("2020-01-01", periods=200)
    p = pd.DataFrame({"A": np.arange(200.0) + 1, "B": 5.0, "SPY": 10.0}, index=days)
    p.iloc[10, 0] = np.nan
    p.iloc[:100, 1] = np.nan
    clean = data.clean_prices(p)
    assert clean["A"].iloc[10] == clean["A"].iloc[9]     # filled from the past
    assert "B" not in clean


def test_risk_free_uses_yesterdays_rate():
    days = pd.bdate_range("2020-01-01", periods=5)
    rate = pd.Series([0.01, 0.01, 0.05, 0.05, 0.05], index=days)
    daily = data.daily_risk_free(rate, days)
    assert daily.iloc[2] == pytest.approx(1.01 ** (1 / 252) - 1)
    assert daily.iloc[3] == pytest.approx(1.05 ** (1 / 252) - 1)
