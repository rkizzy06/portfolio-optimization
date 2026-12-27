import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from portfolio import charts, data
from portfolio import markowitz as mk
from portfolio.backtest import STRATEGIES, choose_weights, compare, estimate
from portfolio.capm import capm, capm_table
from portfolio.stats import bootstrap_sharpe_diff, crash_returns, drawdown

st.set_page_config(page_title="Portfolio Optimization & CAPM", layout="wide")

load_data = st.cache_data(data.load_data, show_spinner="Downloading prices...")
run_compare = st.cache_data(compare, show_spinner="Running the backtest...")
PERCENT_STATS = ["Annual return", "CAGR", "Volatility", "Cumulative return", "Max drawdown", "Alpha",
                 "Tracking error", "Turnover"]


def show_stats(stats):
    formats = {c: "{:.1%}" if c in PERCENT_STATS else "{:.2f}" for c in stats}
    st.dataframe(stats.style.format(formats, na_rep="-"))


def download(table, label, filename):
    st.download_button(label, table.to_csv(), ("FAKE_DATA_" if fake else "") + filename)


page = st.sidebar.radio("Page", [
    "Portfolio Overview", "Asset Analysis", "Efficient Frontier", "Portfolio Optimization", "CAPM Analysis",
    "Risk Analysis", "Historical Backtesting", "Model Comparison", "Sensitivity Analysis", "Mathematical Methodology"])

st.sidebar.header("Data")
tickers = st.sidebar.multiselect("Stocks", sorted(set(data.STOCKS) | set(data.WINNERS)), list(data.STOCKS),
                                 accept_new_options=True, help="You can type any Yahoo Finance ticker")
start = st.sidebar.date_input("Start", dt.date.fromisoformat(data.START), min_value=dt.date(1993, 2, 1))
end = st.sidebar.date_input("End", dt.date.fromisoformat(data.END), min_value=dt.date(1994, 2, 1))
fake = st.sidebar.checkbox("Use made-up data (works offline)")

st.sidebar.header("Investor")
money = st.sidebar.number_input("Investment ($)", 100, 100_000_000, 100_000, 1000)
gamma = st.sidebar.slider("Risk aversion", 1.0, 15.0, 5.0, 0.5)
target = st.sidebar.slider("Target return (%)", 0.0, 40.0, 13.0, 0.5) / 100
custom_rf = st.sidebar.checkbox("Set my own risk-free rate")
if custom_rf:
    my_rf = st.sidebar.number_input("Risk-free rate (%)", 0.0, 20.0, 4.0, 0.25) / 100

st.sidebar.header("Limits")
shorting = st.sidebar.checkbox("Allow short selling")
low = -st.sidebar.slider("Max short per stock (%)", 5, 100, 25, 5) / 100 if shorting else 0.0
high = st.sidebar.slider("Max weight per stock (%)", 5, 100, 25, 5) / 100
shrink = st.sidebar.checkbox("Use Ledoit-Wolf covariance")

st.sidebar.header("Backtest")
window = st.sidebar.selectbox("Years of data to estimate from", [3, 4, 5]) * 252
freq = st.sidebar.selectbox("Rebalance", ["Monthly", "Quarterly"])[0]
cost = st.sidebar.number_input("Trading cost (%)", 0.0, 2.0, 0.10, 0.05) / 100
backtest_target = st.sidebar.slider("Backtest target return (%)", 0, 40, 10) / 100


tickers = [t.strip().upper() for t in tickers]
if len(set(tickers)) < 2 or start >= end:
    st.error("Pick at least two stocks and a start date before the end date.")
    st.stop()
if fake:
    st.warning("This is MADE-UP data, not real prices.")
    prices, returns, market, rf = data.fake_data(tickers, start, end)
else:
    try:
        prices, returns, market, rf = load_data(tickers, str(start), str(end))
    except Exception as error:
        st.error(f"Couldn't load the data: {error}. You can check 'Use made-up data' in the sidebar.")
        st.stop()
dropped = set(tickers) - set(returns.columns) - {"SPY"}
if dropped:
    st.warning(f"Dropped because of missing data: {', '.join(sorted(dropped))}")
if len(returns) < 252 or returns.shape[1] < 2:
    st.error("Not enough data. Try different dates or stocks.")
    st.stop()
if custom_rf:
    rf = pd.Series((1 + my_rf) ** (1 / 252) - 1, index=rf.index)

names = list(returns.columns)
mu, cov = estimate(returns, shrink)
rf_annual = rf.mean() * 252
spy_ret, spy_vol = market.mean() * 252, market.std() * np.sqrt(252)

try:
    weights = {"Min variance": mk.min_variance(cov, low, high),
               "Risk parity": mk.risk_parity(cov),
               "Equal weight": np.ones(len(names)) / len(names)}
    if mk.max_return(mu, low, high) @ mu <= rf_annual:
        st.error("No portfolio beats the risk-free rate with these settings.")
        st.stop()
    weights = {"Max Sharpe": mk.max_sharpe(mu, cov, rf_annual, low, high), **weights}
except ValueError as error:
    st.error(str(error))
    st.stop()
try:
    weights["Target return"] = mk.min_variance_target(mu, cov, target, low, high)
except ValueError:
    st.info(f"A {target:.1%} return can't be reached with these limits, so that portfolio is left out.")
weights = pd.DataFrame(weights, index=names)

summary = pd.DataFrame({name: {
    "Expected return": w @ mu,
    "Volatility": mk.port_vol(w.to_numpy(), cov),
    "Sharpe": mk.sharpe_ratio(w.to_numpy(), mu, cov, rf_annual),
    "Beta": capm(returns @ w, market, rf)["beta"],
    "Biggest weight": w.max()} for name, w in weights.items()}).T
summary_style = summary.style.format("{:.1%}").format("{:.2f}", subset=["Sharpe", "Beta"])


def pick_portfolio():
    name = st.selectbox("Portfolio", list(weights))
    return name, weights[name]


def backtest(strategies=STRATEGIES, **changes):
    settings = {"window": window, "freq": freq, "cost": cost, "low": low, "high": high,
                "target": backtest_target, "shrink": shrink} | changes
    try:
        return run_compare(returns, market, rf, strategies, **settings)
    except ValueError as error:
        st.error(f"The backtest didn't work: {error}")
        st.stop()


st.title(page)

if page == "Portfolio Overview":
    name, w = pick_portfolio()
    cols = st.columns(4)
    cols[0].metric("Expected return", f"{summary.loc[name, 'Expected return']:.1%}")
    cols[1].metric("Volatility", f"{summary.loc[name, 'Volatility']:.1%}")
    cols[2].metric("Sharpe ratio", f"{summary.loc[name, 'Sharpe']:.2f}")
    cols[3].metric("Beta", f"{summary.loc[name, 'Beta']:.2f}")
    st.warning("These numbers use the same data to pick the weights and to measure them, so they look better than "
               "real life. The Historical Backtesting page has the fair test.")
    left, right = st.columns(2)
    left.plotly_chart(charts.bars(w, "Weights"))
    sectors = w.groupby([data.STOCKS.get(t, "Other") for t in names]).sum()
    right.plotly_chart(charts.bars(sectors, "Weights by sector"))
    st.dataframe(summary_style)

elif page == "Asset Analysis":
    vol = np.sqrt(np.diag(cov))
    table = pd.DataFrame({
        "Mean return": mu, "Standard error": vol / np.sqrt(len(returns) / 252), "Volatility": vol,
        "Sharpe": (mu - rf_annual) / vol, "Max drawdown": drawdown(returns).min()}, index=names)
    st.dataframe(table.style.format("{:.1%}").format("{:.2f}", subset=["Sharpe"]))
    st.write("The standard error shows how uncertain each average return is. It's big even with a lot of years, "
             "which is the main problem with using past returns to pick a portfolio.")
    picks = st.multiselect("Stocks to plot", names, names[:4])
    if picks:
        st.plotly_chart(charts.growth((1 + returns[picks]).cumprod(), "Growth of $1 (log scale)"))
    cov_table = pd.DataFrame(cov, names, names)
    st.plotly_chart(charts.heatmap(cov_table / np.outer(vol, vol), "Correlation matrix", zmin=-1, zmax=1,
                                   color_continuous_scale="RdBu"))
    st.plotly_chart(charts.heatmap(cov_table, "Covariance matrix (annual)", 3, color_continuous_scale="Blues"))

elif page == "Efficient Frontier":
    st.plotly_chart(charts.frontier(names, mu, cov, rf_annual, low, high, spy_ret, spy_vol))
    st.write("The black line comes from the optimizer, one target return at a time. The dots are only there to show "
             "what's possible. The Capital Allocation Line goes through the best portfolio of *these* stocks. The "
             "Capital Market Line should go through the market portfolio, which nobody can observe, so I use SPY.")
    st.subheader("Do the formulas match scipy?")
    A, B, C, D = mk.markowitz_constants(mu, cov)
    st.write(f"A = {A:.3f}, B = {B:.3f}, C = {C:.3f}, D = {D:.3f} (short selling allowed, no limits)")
    pairs = {"Min variance": (mk.gmv_formula(cov), mk.min_variance(cov, -5, 5)),
             "Target return": (mk.target_formula(mu, cov, target), mk.min_variance_target(mu, cov, target, -5, 5))}
    if rf_annual < B / A:
        pairs["Tangency"] = (mk.tangency_formula(mu, cov, rf_annual), mk.max_sharpe(mu, cov, rf_annual, -5, 5))
    st.dataframe(pd.DataFrame({k: {"Volatility (formula)": f"{mk.port_vol(a, cov):.3%}",
                                   "Volatility (scipy)": f"{mk.port_vol(b, cov):.3%}",
                                   "Biggest weight difference": f"{np.abs(a - b).max():.5f}"}
                               for k, (a, b) in pairs.items()}).T)
    left, right = st.columns(2)
    left.plotly_chart(charts.shorting_effect(mu, cov, high))
    right.plotly_chart(charts.rf_effect(mu, cov, low, high))

elif page == "Portfolio Optimization":
    st.dataframe(summary_style)
    st.dataframe(weights.style.format("{:.1%}"), height=300)
    download(weights, "Download weights", "weights.csv")

    st.subheader("How much to buy")
    name, w = pick_portfolio()
    share = 1.0
    if st.checkbox("Keep some money in T-bills based on my risk aversion"):
        best = mk.risky_share(summary.loc[name, "Expected return"], summary.loc[name, "Volatility"], rf_annual, gamma)
        share = min(max(best, 0), 1)
        st.write(f"The formula says to put {best:.0%} in stocks. Without borrowing that means {share:.0%}.")
    plan = pd.DataFrame({"Weight": w * share, "Dollars": w * share * money, "Price": prices.iloc[-1]})
    plan["Shares"] = plan["Dollars"] / plan["Price"]
    plan = plan[plan["Weight"].abs() > 0.0005].sort_values("Weight", ascending=False)
    if share < 1:
        plan.loc["T-bills"] = [1 - share, (1 - share) * money, np.nan, np.nan]
    st.dataframe(plan.style.format({"Weight": "{:.1%}", "Dollars": "${:,.0f}", "Price": "${:,.2f}",
                                    "Shares": "{:,.1f}"}, na_rep="-"))
    st.caption(f"Prices are from {prices.index[-1].date()}.")
    download(plan, "Download this plan", "plan.csv")

elif page == "CAPM Analysis":
    table = capm_table(returns, market, rf)
    st.plotly_chart(charts.sml(table, rf_annual, spy_ret))
    st.write("Stocks above the line did better than the CAPM says they should have (positive alpha). A t-stat above "
             "about 2 is usually called significant, but with 20 stocks you'd expect one of those by pure luck.")
    st.dataframe(table.style.format("{:.1%}").format("{:.2f}", subset=["beta", "alpha_t", "r_squared"]))
    download(table, "Download CAPM table", "capm.csv")
    split = pd.DataFrame({"Systematic (market)": table["r_squared"], "Unsystematic (company)": 1 - table["r_squared"]})
    fig = px.bar(split.sort_values("Systematic (market)"), orientation="h", color_discrete_sequence=["#1f77b4", "#d0d0d0"])
    st.plotly_chart(charts.tidy(fig, "Where each stock's variance comes from", height=550))
    st.subheader("Three portfolios that are easy to mix up")
    st.markdown("""
- **Market portfolio:** every risky asset in the world, weighted by value. The CAPM is about this one, but nobody can observe it.
- **Tangency portfolio:** the best mix of *these* stocks according to past data. In theory it equals the market portfolio. In practice it's full of estimation error.
- **SPY:** 500 big US companies. It's a stand-in for the market.""")

elif page == "Risk Analysis":
    name, w = pick_portfolio()
    vol = summary.loc[name, "Volatility"]
    average = w.abs() @ np.sqrt(np.diag(cov))
    cols = st.columns(3)
    cols[0].metric("Portfolio volatility", f"{vol:.1%}")
    cols[1].metric("Average volatility of its stocks", f"{average:.1%}")
    cols[2].metric("Risk removed by diversifying", f"{1 - vol / average:.0%}")
    both = pd.DataFrame({"Share of money": w, "Share of risk": mk.risk_contributions(w.to_numpy(), cov)})
    both = both[both["Share of money"].abs() > 0.0005].sort_values("Share of money")
    fig = charts.tidy(px.bar(both, barmode="group", orientation="h"), "Money vs. risk", height=500)
    st.plotly_chart(fig.update_xaxes(tickformat=".0%"))

    n = np.arange(1, len(names) + 1)
    avg_var = np.diag(cov).mean()
    avg_cov = (cov.sum() - np.trace(cov)) / (len(names) * (len(names) - 1))
    curve = pd.DataFrame({"Volatility": np.sqrt(avg_var / n + (1 - 1 / n) * avg_cov)}, index=n)
    fig = charts.tidy(px.line(curve), "Adding more stocks lowers risk, up to a point",
                      "Number of stocks (equal weights)", "Volatility", showlegend=False)
    st.plotly_chart(fig.update_yaxes(tickformat=".0%"))

    st.write("The charts below pretend you held these exact weights the whole time.")
    pair = pd.DataFrame({name: returns @ w, "SPY": market})
    st.plotly_chart(charts.lines(pair.rolling(252).std() * np.sqrt(252), "1-year rolling volatility"))
    beta = pair[name].rolling(252).cov(market) / market.rolling(252).var()
    st.plotly_chart(charts.lines(beta.to_frame(name), "1-year rolling beta", ".2f"))
    st.plotly_chart(charts.lines(drawdown(pair), "Drawdowns"))

elif page == "Historical Backtesting":
    daily, stats, history = backtest()
    st.write(f"At the end of each {'month' if freq == 'M' else 'quarter'}, pick weights using only the past "
             f"{window // 252} years, trade the next day, and pay {cost:.2%} on every dollar traded.")
    show_stats(stats)
    left, right = st.columns(2)
    with left:
        download(stats, "Download statistics", "performance.csv")
    with right:
        download(daily, "Download daily returns", "daily_returns.csv")
    st.plotly_chart(charts.growth((1 + daily).cumprod(), "Growth of $1 (log scale)", 500))
    st.plotly_chart(charts.lines(drawdown(daily), "Drawdowns"))
    crashes = crash_returns(daily)
    if len(crashes):
        fig = px.bar(crashes, barmode="group", color_discrete_map=charts.COLORS, text_auto=".0%")
        fig = charts.tidy(fig, "Market crashes (S&P 500 peak to bottom)")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig)
    st.plotly_chart(charts.lines(daily.rolling(252).std() * np.sqrt(252), "1-year rolling volatility"))
    pick = st.selectbox("Weights over time", STRATEGIES, index=2)
    st.plotly_chart(charts.weights_over_time(history[pick], f"{pick}: weights over time"))
    if shorting:
        st.caption("This chart leaves out short positions.")
    st.markdown("""
**Things to keep in mind**
- All of these stocks still exist today. Companies that went bankrupt aren't here, so every stock strategy looks a bit too good (survivorship bias).
- Costs are a simple percentage. Real trading also has taxes and price impact.""")

elif page == "Model Comparison":
    st.write("**Does Markowitz optimization beat just splitting the money equally?**")
    daily, stats, _ = backtest()
    diff, ci_low, ci_high, p = bootstrap_sharpe_diff(daily["Max Sharpe"], daily["Equal weight"], rf.loc[daily.index])
    st.info(f"Max Sharpe minus equal weight: {diff:+.2f} in Sharpe ratio. 95% interval {ci_low:+.2f} to {ci_high:+.2f}, "
            f"p-value {p:.2f}. " + ("That's a significant difference." if p < 0.05 else "That could easily be luck."))
    rows = {"Equal weight": stats.loc["Equal weight"]}
    options = {"your settings": {}, "normal covariance": {"shrink": False}, "Ledoit-Wolf": {"shrink": True},
               "no weight cap": {"low": 0, "high": 1}, "shorting to -25%": {"low": -0.25, "high": max(high, 0.25)}}
    for label, changes in options.items():
        _, s, _ = backtest(["Min variance", "Max Sharpe"], **changes)
        for strategy in ["Min variance", "Max Sharpe"]:
            rows[f"{strategy}, {label}"] = s.loc[strategy]
    rows["Max Sharpe formula, no limits at all"] = backtest(["Tangency formula"])[1].loc["Tangency formula"]
    rows["SPY"] = stats.loc["SPY"]
    table = pd.DataFrame(rows).T
    fig = charts.bars(table["Sharpe"].dropna().astype(float), "Sharpe ratio after costs", 500)
    fig.update_traces(texttemplate="%{x:.2f}")
    fig.update_xaxes(tickformat=".1f")
    st.plotly_chart(fig)
    show_stats(table)
    if table["CAGR"].min() <= -1:
        st.warning("A -100% return means the strategy lost all its money. That happens when there are no limits and "
                   "the formula takes huge short positions.")
    download(table, "Download comparison", "comparison.csv")

elif page == "Sensitivity Analysis":
    left, right = st.columns(2)
    left.plotly_chart(charts.rf_effect(mu, cov, low, high))
    s = summary.loc["Max Sharpe"]
    right.plotly_chart(charts.risk_aversion_effect(s["Expected return"], s["Volatility"], rf_annual, gamma))

    st.subheader("What if one expected return is a little off?")
    stock = st.selectbox("Stock", names)
    bump = st.slider("Change its expected return by (%)", -5.0, 5.0, 1.0, 0.5) / 100
    new_mu = mu.copy()
    new_mu[names.index(stock)] += bump
    try:
        both = pd.DataFrame({"Before": weights["Max Sharpe"], "After": mk.max_sharpe(new_mu, cov, rf_annual, low, high)})
        fig = charts.tidy(px.bar(both, barmode="group"), "Max Sharpe weights")
        st.plotly_chart(fig.update_yaxes(tickformat=".0%"))
    except ValueError as error:
        st.error(str(error))

    st.subheader("What if the covariances are a little off?")
    noise = st.slider("Random error in each covariance (%)", 0, 20, 5) / 100
    errors = np.random.default_rng(42).normal(0, noise, cov.shape)
    new_cov = cov * (1 + (errors + errors.T) / 2)
    if np.linalg.eigvalsh(new_cov).min() <= 0:
        st.info("With that much error it's no longer a valid covariance matrix. Try a smaller number.")
    else:
        both = pd.DataFrame({"Before": weights["Max Sharpe"], "After": mk.max_sharpe(mu, new_cov, rf_annual, low, high)})
        fig = charts.tidy(px.bar(both, barmode="group"), "Max Sharpe weights")
        st.plotly_chart(fig.update_yaxes(tickformat=".0%"))

    st.subheader("Bootstrap")
    st.write("Resample the days in the estimation window and optimize again, 200 times. If the best weights "
             "jump around, the data can't really tell us what they are.")
    strategy = st.selectbox("Strategy", ["Max Sharpe", "Min variance", "Risk parity"])
    if st.button("Run bootstrap"):
        rng = np.random.default_rng(42)
        recent = returns.iloc[-window:]
        results = []
        with st.spinner("Working on it..."):
            for _ in range(200):
                sample = recent.iloc[rng.integers(0, len(recent), len(recent))]
                results.append(choose_weights(strategy, sample, rf_annual, low, high))
        fig = charts.tidy(px.box(pd.DataFrame(results, columns=names)), f"{strategy}: weights in 200 samples")
        st.plotly_chart(fig.update_yaxes(tickformat=".0%"))

elif page == "Mathematical Methodology":
    st.write("Short version. The full derivations are in docs/math.md.")
    st.subheader("Return and risk of a portfolio")
    st.latex(r"E[r_p] = w^T\mu \qquad \sigma_p^2 = w^T\Sigma w")
    st.subheader("Markowitz constants")
    st.latex(r"A = 1^T\Sigma^{-1}1 \quad B = 1^T\Sigma^{-1}\mu \quad C = \mu^T\Sigma^{-1}\mu \quad D = AC - B^2")
    st.subheader("Efficient frontier")
    st.latex(r"\sigma^2(m) = \frac{Am^2 - 2Bm + C}{D} \qquad w = \frac{C - Bm}{D}\Sigma^{-1}1 + \frac{Am - B}{D}\Sigma^{-1}\mu")
    st.subheader("Global minimum variance portfolio")
    st.latex(r"w = \frac{\Sigma^{-1}1}{A} \qquad \text{return} = \frac{B}{A} \qquad \text{variance} = \frac{1}{A}")
    st.subheader("Tangency (max Sharpe) portfolio")
    st.latex(r"w = \frac{\Sigma^{-1}(\mu - r_f 1)}{B - A r_f} \qquad \text{only if } r_f < B/A")
    st.subheader("How much to put in stocks")
    st.latex(r"y^* = \frac{E[r_p] - r_f}{\gamma\sigma_p^2}")
    st.subheader("CAPM")
    st.latex(r"E[r_i] = r_f + \beta_i(E[r_m] - r_f) \qquad \beta_i = \frac{Cov(r_i, r_m)}{Var(r_m)}")
    st.latex(r"\sigma_i^2 = \beta_i^2\sigma_m^2 + \sigma_\epsilon^2 \quad \text{(systematic + unsystematic)}")
    st.subheader("Risk contributions")
    st.latex(r"\text{share}_i = \frac{w_i(\Sigma w)_i}{w^T\Sigma w}")
    st.subheader("Ledoit-Wolf")
    st.latex(r"\hat\Sigma = \delta F + (1 - \delta)S")
    st.write("S is the normal covariance matrix, F is a very simple one, and delta says how much to mix in.")
