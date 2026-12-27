import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from portfolio import markowitz as mk

COLORS = {"Equal weight": "#1f77b4", "Min variance": "#ff7f0e", "Max Sharpe": "#2ca02c",
          "Target return": "#bcbd22", "Risk parity": "#9467bd", "SPY": "#7f7f7f"}


def tidy(fig, title, x=None, y=None, height=450, **options):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=height, template="plotly_white",
                      legend_title_text="", **options)
    return fig


def lines(table, title, y_format=".0%", **options):
    fig = px.line(table, color_discrete_map=COLORS)
    fig.update_traces(line_width=1.5)
    fig = tidy(fig, title, hovermode="x unified", **options)
    fig.update_yaxes(tickformat=y_format)
    return fig


def bars(series, title, height=450):
    series = series[series.abs() > 0.0005].sort_values()
    fig = px.bar(x=series, y=series.index, orientation="h", text=[f"{v:.1%}" for v in series])
    fig = tidy(fig, title, height=height)
    fig.update_xaxes(tickformat=".0%")
    return fig


def growth(table, title, height=450):
    fig = lines(table, title, "$.2f", height=height)
    fig.update_yaxes(type="log", dtick="D2")      # D2 = label only 1, 2, 5, 10...
    return fig


def weights_over_time(table, title):
    table = table.clip(lower=0)
    biggest = table.mean().nlargest(8).index
    shown = table[biggest].copy()
    if len(biggest) < table.shape[1]:
        shown["All others"] = table.drop(columns=biggest).sum(axis=1)
    fig = tidy(px.area(shown, color_discrete_sequence=px.colors.qualitative.T10), title)
    fig.update_traces(line_width=0)
    fig.update_yaxes(tickformat=".0%")
    return fig


def heatmap(table, title, digits=2, **options):
    fig = px.imshow(table, text_auto=f".{digits}f", aspect="auto", **options)
    return tidy(fig, title, height=650)


def frontier(tickers, mu, cov, rf, low, high, spy_ret, spy_vol):
    fig = go.Figure()

    def line(x, y, name, color, dash="solid", width=2):
        fig.add_trace(go.Scattergl(x=x, y=y, name=name, mode="lines", line=dict(color=color, dash=dash, width=width)))

    def point(x, y, name, color, symbol, size=14):
        fig.add_trace(go.Scattergl(x=[x], y=[y], name=name, mode="markers",
                                   marker=dict(color=color, symbol=symbol, size=size, line=dict(color="white", width=1))))

    rets, vols, sharpes = mk.random_portfolios(mu, cov, rf, low=low, high=high)
    fig.add_trace(go.Scattergl(x=vols.astype("float32"), y=rets.astype("float32"), mode="markers", showlegend=False,
                               hoverinfo="skip", marker=dict(size=2, color=sharpes.astype("float32"), colorscale="Blues",
                                                             cmin=0, colorbar=dict(title="Sharpe", len=0.6))))

    targets, front_vols, gmv_ret = mk.efficient_frontier(mu, cov, low, high)
    top = targets >= gmv_ret
    line(front_vols[top], targets[top], "Efficient frontier", "black", width=3)
    line(front_vols[~top], targets[~top], "Inefficient frontier", "black", "dot")

    stock_vols = np.sqrt(np.diag(cov))
    fig.add_trace(go.Scattergl(x=stock_vols, y=mu, mode="markers", name="Stocks", text=tickers,
                               hovertemplate="%{text}: vol %{x:.1%}, return %{y:.1%}<extra></extra>",
                               marker=dict(color="white", size=8, line=dict(color="black", width=1.5))))
    for ticker, x, y in zip(tickers, stock_vols, mu):
        fig.add_annotation(x=x, y=y, text=ticker, showarrow=False, xshift=6, xanchor="left", font_size=10,
                           bgcolor="rgba(255,255,255,0.7)")

    longest = stock_vols.max() * 1.1
    gmv = mk.min_variance(cov, low, high)
    best = mk.max_sharpe(mu, cov, rf, low, high)
    best_vol, best_ret = mk.port_vol(best, cov), best @ mu
    x = np.array([0, best_vol * 1.5])
    line(x, rf + (best_ret - rf) / best_vol * x, "Capital Allocation Line", "#2ca02c")
    x = np.array([0, longest])
    line(x, rf + (spy_ret - rf) / spy_vol * x, "Capital Market Line (SPY as market)", "#7f7f7f", "dash")
    point(mk.port_vol(gmv, cov), gmv @ mu, "Minimum variance", "#ff7f0e", "diamond")
    point(best_vol, best_ret, "Tangency portfolio", "#2ca02c", "star", 18)
    point(spy_vol, spy_ret, "SPY", "#7f7f7f", "square", 12)
    point(0, rf, "Risk-free asset", "black", "circle", 9)

    tidy(fig, "Efficient frontier with 100,000 random portfolios", "Volatility", "Expected return", 650,
         legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(tickformat=".0%", range=[-0.005, longest])
    fig.update_yaxes(tickformat=".0%")
    return fig


def shorting_effect(mu, cov, high):
    A, B, C, D = mk.markowitz_constants(mu, cov)
    m = np.linspace(B / A, mu.max(), 60)
    fig = go.Figure(go.Scatter(x=np.sqrt((A * m**2 - 2 * B * m + C) / D), y=m, name="Shorting allowed (formula)"))
    for name, cap in [("Long only", 1), (f"Long only, max {high:.0%} each", high)]:
        targets, vols, gmv_ret = mk.efficient_frontier(mu, cov, 0, cap, 40)
        top = targets >= gmv_ret
        fig.add_trace(go.Scatter(x=vols[top], y=targets[top], name=name))
    tidy(fig, "Effect of short selling and weight limits", "Volatility", "Expected return",
         legend=dict(orientation="h", y=-0.25))
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return fig


def rf_effect(mu, cov, low, high):
    targets, vols, gmv_ret = mk.efficient_frontier(mu, cov, low, high)
    top = targets >= gmv_ret
    fig = go.Figure(go.Scatter(x=vols[top], y=targets[top], name="Efficient frontier", line_color="black"))
    for rf in [0, 0.02, 0.04, 0.06]:
        if mk.max_return(mu, low, high) @ mu <= rf:
            continue
        w = mk.max_sharpe(mu, cov, rf, low, high)
        vol, ret = mk.port_vol(w, cov), w @ mu
        end = 1.4 * vol
        fig.add_trace(go.Scatter(x=[0, vol, end], y=[rf, ret, rf + (ret - rf) / vol * end], name=f"rf = {rf:.0%}",
                                 mode="lines+markers", marker_size=[0, 10, 0]))
    tidy(fig, "Effect of the risk-free rate", "Volatility", "Expected return", legend=dict(orientation="h", y=-0.25))
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return fig


def risk_aversion_effect(ret, vol, rf, gamma):
    x = np.linspace(1, 15, 100)
    fig = go.Figure(go.Scatter(x=x, y=mk.risky_share(ret, vol, rf, x), showlegend=False))
    fig.add_trace(go.Scatter(x=[gamma], y=[mk.risky_share(ret, vol, rf, gamma)], mode="markers", marker_size=12,
                             showlegend=False))
    fig.add_hline(y=1, line_dash="dash", annotation_text="above this line you're borrowing")
    tidy(fig, "Effect of risk aversion", "Risk aversion", "Share in the risky portfolio")
    fig.update_yaxes(tickformat=".0%")
    return fig


def sml(table, rf, market_ret):
    x = np.array([0, max(table["beta"].max(), 1) * 1.1])
    fig = go.Figure(go.Scatter(x=x, y=rf + x * (market_ret - rf), name="Security Market Line", line_color="black"))
    fig.add_trace(go.Scatter(x=table["beta"], y=table["actual_return"], text=table.index, mode="markers+text",
                             textposition="top center", name="Actual return", marker_size=9))
    fig.add_trace(go.Scatter(x=table["beta"], y=table["capm_return"], text=table.index, mode="markers",
                             name="CAPM return", marker=dict(size=6, color="gray")))
    fig.add_trace(go.Scatter(x=[1], y=[market_ret], mode="markers", name="SPY",
                             marker=dict(size=12, symbol="square", color="#7f7f7f")))
    tidy(fig, "Security Market Line", "Beta", "Annual return", 550)
    fig.update_yaxes(tickformat=".0%")
    return fig
