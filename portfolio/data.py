import os

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252
START, END = "2003-01-01", "2026-11-30"
CACHE = "data/cache"

# 20 stocks that were already big companies in early 2003.
# Some of them did badly afterwards (AIG, Citi, GE, Intel) and that's on purpose:
# picking only stocks we know did well would be cheating.
STOCKS = {
    "MSFT": "Technology", "INTC": "Technology",
    "VZ": "Communication", "DIS": "Communication",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "PG": "Consumer Staples", "WMT": "Consumer Staples",
    "JNJ": "Health Care", "PFE": "Health Care",
    "JPM": "Financials", "C": "Financials", "AIG": "Financials",
    "GE": "Industrials", "BA": "Industrials",
    "XOM": "Energy", "CVX": "Energy",
    "DUK": "Utilities", "NEM": "Materials", "SPG": "Real Estate",
}

# Stocks we know today were winners. Only used to show how much hindsight matters.
WINNERS = ["AAPL", "NVDA", "MSFT", "NFLX", "DIS", "AMZN", "HD", "COST", "PG", "LLY",
           "UNH", "JPM", "GS", "CAT", "UNP", "XOM", "CVX", "NEE", "LIN", "AMT"]


def download_price(ticker, start, end):
    path = f"{CACHE}/{ticker.replace('/', '-')}_{start}_{end}.csv"
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    # yfinance leaves out the end date, so add a day
    end_plus_1 = pd.Timestamp(end) + pd.Timedelta(days=1)
    # auto_adjust handles splits and dividends, so returns are total returns
    data = yf.download(ticker, start=start, end=end_plus_1, auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise ValueError(f"No data found for {ticker}")
    price = data["Close"].squeeze("columns").rename(ticker)
    os.makedirs(CACHE, exist_ok=True)
    price.to_csv(path)
    return price


def download_risk_free(start, end):
    """3-month Treasury yield from FRED, as a decimal (0.05 = 5% per year)."""
    path = f"{CACHE}/treasury_{start}_{end}.csv"
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    # start 10 days early so the first trading day has a rate
    early = (pd.Timestamp(start) - pd.Timedelta(days=10)).date()
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd={early}&coed={end}"
    rate = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0].dropna() / 100
    os.makedirs(CACHE, exist_ok=True)
    rate.to_csv(path)
    return rate


def clean_prices(prices):
    """Fix missing values. `prices` must have a SPY column."""
    prices = prices[prices["SPY"].notna()]
    enough_data = prices.notna().mean() > 0.98
    prices = prices.loc[:, enough_data]
    # Fill small gaps with the last known price. Never fill backwards: that would use the future.
    return prices.ffill(limit=5).dropna()


def daily_risk_free(rate, dates):
    """Turn the annual yield into a daily return, using yesterday's yield."""
    rate = rate.reindex(dates, method="ffill").shift(1).bfill()
    return (1 + rate) ** (1 / TRADING_DAYS) - 1


def load_data(tickers, start=START, end=END):
    """Returns (stock prices, stock returns, SPY returns, daily risk-free rate)."""
    tickers = [t for t in dict.fromkeys(tickers) if t != "SPY"]
    prices = pd.concat([download_price(t, start, end) for t in tickers + ["SPY"]], axis=1)
    prices = clean_prices(prices)
    returns = prices.pct_change().dropna()
    rf = daily_risk_free(download_risk_free(start, end), prices.index).loc[returns.index]
    return prices.drop(columns="SPY"), returns.drop(columns="SPY"), returns["SPY"], rf


def fake_data(tickers, start="2012-01-01", end="2019-12-31", seed=42):
    """MADE-UP data for testing and for using the app offline. Not used in any result.

    Each stock follows the CAPM: r = rf + beta * (market - rf) + noise
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    rf = pd.Series(0.02 / TRADING_DAYS, index=dates)
    market = pd.Series(rng.normal(0.10 / TRADING_DAYS, 0.01, len(dates)), index=dates, name="SPY")
    returns = pd.DataFrame(index=dates)
    for ticker in tickers:
        beta = rng.uniform(0.5, 1.5)
        noise = rng.normal(0, rng.uniform(0.008, 0.018), len(dates))
        returns[ticker] = rf + beta * (market - rf) + noise
    prices = 100 * (1 + returns).cumprod()
    return prices, returns, market, rf
