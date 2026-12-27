"""Runs the whole analysis and saves the tables and charts used in the README and report.

    python run_analysis.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from portfolio import markowitz as mk
from portfolio.backtest import choose_weights, compare, estimate, run_backtest
from portfolio.capm import capm_table
from portfolio.data import STOCKS, TRADING_DAYS, WINNERS, load_data
from portfolio.stats import bootstrap_sharpe_diff, crash_returns, drawdown, sharpe

plt.rcParams.update({"figure.figsize": (9, 5), "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"Equal weight": "tab:blue", "Min variance": "tab:orange", "Max Sharpe": "tab:green",
          "Target return": "tab:olive", "Risk parity": "tab:purple", "SPY": "gray"}


def save_table(table, name):
    table.to_csv(f"results/{name}.csv")
    print(f"\n--- {name} ---")
    print(table.round(4).to_string())


def save_chart(name):
    plt.tight_layout()
    plt.savefig(f"results/figures/{name}.png")
    plt.close()


prices, returns, market, rf = load_data(STOCKS)
tickers = list(returns.columns)
mu, cov = estimate(returns)
rf_annual = rf.mean() * TRADING_DAYS
print(f"{len(returns)} days, {returns.index[0].date()} to {returns.index[-1].date()}, rf = {rf_annual:.2%}")


A, B, C, D = mk.markowitz_constants(mu, cov)
print(f"A = {A:.3f}, B = {B:.3f}, C = {C:.3f}, D = {D:.3f}")

# do the formulas and scipy give the same answer? (limits of +-500% so they never matter)
formula = {"Min variance": mk.gmv_formula(cov),
           "15% target": mk.target_formula(mu, cov, 0.15),
           "Tangency": mk.tangency_formula(mu, cov, rf_annual)}
scipy_answer = {"Min variance": mk.min_variance(cov, -5, 5),
                "15% target": mk.min_variance_target(mu, cov, 0.15, -5, 5),
                "Tangency": mk.max_sharpe(mu, cov, rf_annual, -5, 5)}
save_table(pd.DataFrame({name: {"return": formula[name] @ mu,
                                "volatility": mk.port_vol(formula[name], cov),
                                "biggest weight difference": np.abs(formula[name] - scipy_answer[name]).max()}
                         for name in formula}).T, "formula_vs_scipy")

portfolios = {
    "Equal weight": np.ones(len(mu)) / len(mu),
    "Min variance (long only)": mk.min_variance(cov),
    "Max Sharpe (long only)": mk.max_sharpe(mu, cov, rf_annual),
    "Max Sharpe (25% cap)": mk.max_sharpe(mu, cov, rf_annual, 0, 0.25),
    "Max Sharpe (shorting allowed)": formula["Tangency"],
    "Risk parity": mk.risk_parity(cov),
}
save_table(pd.DataFrame(portfolios, index=tickers), "weights")
save_table(pd.DataFrame({name: {"return": w @ mu, "volatility": mk.port_vol(w, cov),
                                "sharpe": mk.sharpe_ratio(w, mu, cov, rf_annual)}
                         for name, w in portfolios.items()}).T, "portfolios")

spy_ret, spy_vol = market.mean() * TRADING_DAYS, market.std() * np.sqrt(TRADING_DAYS)
rand_ret, rand_vol, rand_sharpe = mk.random_portfolios(mu, cov, rf_annual)
front_ret, front_vol, gmv_ret = mk.efficient_frontier(mu, cov)
tangency = portfolios["Max Sharpe (long only)"]
tan_ret, tan_vol = tangency @ mu, mk.port_vol(tangency, cov)

plt.figure(figsize=(10, 6.5))
plt.scatter(rand_vol, rand_ret, c=rand_sharpe, s=1, cmap="Blues", vmin=0, rasterized=True)
plt.colorbar(label="Sharpe ratio")
top = front_ret >= gmv_ret
plt.plot(front_vol[top], front_ret[top], "k-", lw=2.5, label="Efficient frontier")
plt.plot(front_vol[~top], front_ret[~top], "k:", lw=2, label="Inefficient frontier")
x = np.array([0, 0.24])
plt.plot(x, rf_annual + (tan_ret - rf_annual) / tan_vol * x, color="tab:green", label="Capital Allocation Line")
x = np.array([0, 0.45])
plt.plot(x, rf_annual + (spy_ret - rf_annual) / spy_vol * x, "--", color="gray", label="Capital Market Line (using SPY)")
plt.scatter(np.sqrt(np.diag(cov)), mu, color="white", edgecolor="black", s=25, zorder=4)
for i, t in enumerate(tickers):
    offset = (5, -10) if t in ["DUK", "XOM", "JPM"] else (5, 3)      # these overlap with something above them
    plt.annotate(t, (np.sqrt(cov[i, i]), mu[i]), xytext=offset, textcoords="offset points", fontsize=8,
                 bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.5))
plt.scatter(mk.port_vol(portfolios["Min variance (long only)"], cov), gmv_ret, marker="D", s=70,
            color="tab:orange", zorder=5, label="Minimum variance")
plt.scatter(tan_vol, tan_ret, marker="*", s=220, color="tab:green", zorder=5, label="Tangency portfolio")
plt.scatter(spy_vol, spy_ret, marker="s", s=60, color="gray", edgecolor="white", zorder=5, label="SPY")
plt.xlim(0, 0.6)
plt.ylim(0, 0.27)
plt.gca().xaxis.set_major_formatter(PercentFormatter(1))
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xlabel("Volatility (annual)")
plt.ylabel("Expected return (annual)")
plt.title("Efficient frontier with 100,000 random portfolios")
plt.legend(loc="lower right", fontsize=8)
save_chart("frontier")


table = capm_table(returns, market, rf)
save_table(table, "capm")
plt.figure()
x = np.array([0, 1.8])
plt.plot(x, rf_annual + x * (spy_ret - rf_annual), "k-", label="Security Market Line")
plt.scatter(table["beta"], table["actual_return"], color="tab:blue")
for t, row in table.iterrows():
    plt.annotate(t, (row["beta"], row["actual_return"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
plt.scatter(1, spy_ret, marker="s", color="gray", s=60, label="SPY")
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xlabel("Beta")
plt.ylabel("Average annual return")
plt.title("Security Market Line")
plt.legend()
save_chart("sml")


daily, stats, weights = compare(returns, market, rf)
save_table(stats, "backtest")
save_table(crash_returns(daily), "crashes")

tests = {s: bootstrap_sharpe_diff(daily[s], daily["Equal weight"], rf.loc[daily.index])
         for s in daily if s != "Equal weight"}
save_table(pd.DataFrame(tests, index=["difference", "ci_low", "ci_high", "p_value"]).T, "sharpe_tests")

wealth = (1 + daily).cumprod()
plt.figure()
for s in wealth:
    plt.plot(wealth[s], label=s, color=COLORS[s], lw=1.3)
plt.yscale("log")
plt.yticks([0.5, 1, 2, 4, 8], ["$0.50", "$1", "$2", "$4", "$8"])
plt.minorticks_off()
plt.title("Growth of $1 in the backtest (after costs, log scale)")
plt.legend()
save_chart("growth")

plt.figure()
for s in ["Equal weight", "Min variance", "Max Sharpe", "SPY"]:
    plt.plot(drawdown(daily[s]), label=s, color=COLORS[s], lw=1)
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.title("Drawdowns")
plt.legend()
save_chart("drawdowns")

# What Sharpe ratio did the optimizer expect on each date, and what did it actually get?
rows = {}
for s, history in weights.items():
    expected = []
    for date, w in history.iterrows():
        i = returns.index.get_loc(date)
        m, c = estimate(returns.iloc[i - 755:i + 1])
        expected.append(mk.sharpe_ratio(w.to_numpy(), m, c, rf.loc[date] * TRADING_DAYS))
    rows[s] = {"expected": np.mean(expected), "actual": stats.loc[s, "Sharpe"]}
expected_vs_actual = pd.DataFrame(rows).T
save_table(expected_vs_actual, "expected_vs_actual_sharpe")
expected_vs_actual.plot.bar(color=["tab:orange", "tab:blue"], rot=0)
plt.ylabel("Sharpe ratio")
plt.title("What the optimizer expected vs. what it got")
save_chart("expected_vs_actual")


settings = {
    "Base case": {},
    "5-year window": {"window": 1260},
    "Quarterly rebalancing": {"freq": "Q"},
    "No costs": {"cost": 0},
    "0.50% costs": {"cost": 0.005},
    "10% cap": {"high": 0.10},
    "No cap": {"high": 1},
    "Shorting to -25%": {"low": -0.25},
    "Ledoit-Wolf": {"shrink": True},
}
runs = {name: {s: run_backtest(returns, rf, s, **kw)[0] for s in ["Equal weight", "Min variance", "Max Sharpe"]}
        for name, kw in settings.items()}
start = runs["5-year window"]["Max Sharpe"].index[0]
save_table(pd.DataFrame({name: {s: sharpe(d.loc[start:], rf.loc[d.loc[start:].index]) for s, d in run.items()}
                         for name, run in runs.items()}).T, "different_settings")

# the textbook tangency formula with no limits on the weights
ruin, ruin_weights, _ = run_backtest(returns, rf, "Tangency formula")
if (ruin == -1).any():
    day = ruin.index[ruin == -1][0]
    size = ruin_weights.iloc[-1].abs().sum()
    print(f"\nTangency formula lost everything on {day.date()} with positions of {size:.0f}x its money")

# same backtest with stocks we already know did well
_, win_returns, win_market, win_rf = load_data(WINNERS)
win_daily, win_stats, _ = compare(win_returns, win_market, win_rf, ["Equal weight", "Min variance", "Max Sharpe"])
save_table(win_stats, "backtest_winners")


print("\nAverage standard error of a stock's mean return:")
print(f"  full sample: {np.mean(np.sqrt(np.diag(cov)) / np.sqrt(len(returns) / 252)):.1%}")
print(f"  3 years:     {np.mean(np.sqrt(np.diag(cov)) / np.sqrt(3)):.1%}")

# raise one stock's expected return by 1% and see how much the weights move
changes = {}
for i, t in enumerate(tickers):
    new_mu = mu.copy()
    new_mu[i] += 0.01
    changes[t] = {"no limits": mk.tangency_formula(new_mu, cov, rf_annual)[i] - formula["Tangency"][i],
                  "long only, 25% cap": mk.max_sharpe(new_mu, cov, rf_annual, 0, 0.25)[i]
                  - portfolios["Max Sharpe (25% cap)"][i]}
changes = pd.DataFrame(changes).T
changes.loc["Average"] = changes.mean()
save_table(changes, "sensitivity")

# bootstrap: reshuffle the last 3 years of days and re-optimize each time
rng = np.random.default_rng(42)
last3 = returns.iloc[-756:]
boot = {"Min variance": [], "Max Sharpe": []}
for _ in range(500):
    sample = last3.iloc[rng.integers(0, 756, 756)]
    for s in boot:
        boot[s].append(choose_weights(s, sample, rf_annual))
fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True, sharex=True)
ranges = {}
for ax, s in zip(axes, boot):
    w = pd.DataFrame(boot[s], columns=tickers)
    ranges[s] = w.quantile(0.95) - w.quantile(0.05)
    ax.boxplot(w.to_numpy(), orientation="horizontal", showfliers=False)
    ax.set_yticks(range(1, len(tickers) + 1), tickers)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(s)
fig.suptitle("Best weights in 500 bootstrap samples of the last 3 years")
save_chart("bootstrap_weights")
ranges = pd.DataFrame(ranges)
ranges.loc["Average"] = ranges.mean()
save_table(ranges, "bootstrap_ranges")

# Ledoit-Wolf vs. the normal covariance matrix, with short and long windows.
# Uses min variance with no limits because it only depends on the covariance matrix.
rows = {}
for window in [42, 63, 126, 252, 756]:
    vols = {}
    for shrink in [False, True]:
        trimmed = returns.iloc[756 - window:]            # so every window starts on the same date
        d, _, _ = run_backtest(trimmed, rf.loc[trimmed.index], "Min variance", window=window,
                               low=-5, high=5, cost=0, shrink=shrink)
        vols["Ledoit-Wolf" if shrink else "Sample"] = d.std() * np.sqrt(TRADING_DAYS)
    rows[window] = vols
save_table(pd.DataFrame(rows).T, "ledoit_wolf")
print("\nDone. Everything is saved in results/")
