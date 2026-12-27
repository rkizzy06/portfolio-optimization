# Modern Portfolio Theory, Portfolio Optimization & CAPM Analysis

Markowitz's theory says there's a mathematically best way to split money between stocks. I wanted to see if that works with real data, or if you'd do just as well splitting the money equally.

**What I found:** the "optimal" (max Sharpe) portfolio did not beat equal weighting. From 2006 to 2026 its Sharpe ratio was 0.52 and equal weighting got 0.57. That gap is small enough to be luck (p-value 0.76). Optimization did help with risk, though: the minimum variance portfolio was 26% less volatile than equal weighting.

![Efficient frontier](results/figures/frontier.png)

## Results

I used 20 large US stocks. Every month, each strategy picks its weights using only the previous 3 years of data, trades the next day, and pays 0.10% on every dollar traded.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Beta | Turnover per year |
|---|---|---|---|---|---|---|
| Equal weight | 11.4% | 19.2% | 0.57 | -57% | 0.91 | 28% |
| Min variance | 8.7% | 14.2% | 0.53 | -33% | 0.56 | 48% |
| Max Sharpe | 9.6% | 17.0% | 0.52 | -35% | 0.73 | 172% |
| Target return (10%) | 8.5% | 14.1% | 0.53 | -32% | 0.56 | 73% |
| Risk parity | 10.6% | 17.0% | 0.57 | -49% | 0.80 | 27% |
| S&P 500 (SPY) | 10.7% | 19.3% | 0.54 | -55% | 1.00 | 0% |

![Growth of $1](results/figures/growth.png)

The main problem is that nobody knows a stock's true expected return. You have to estimate it, and 3 years of data gives a very rough estimate. The optimizer treats that estimate as if it were exact. On average it expected a Sharpe ratio of 1.48 and actually got 0.52.

The full write-up is in [report.md](report.md).

## How to run it

```
git clone https://github.com/rkizzy06/portfolio-optimization.git
cd portfolio-optimization
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py               # the dashboard
python run_analysis.py             # makes all the tables and charts in results/
pytest                             # the tests
```

Prices come from Yahoo Finance and the risk-free rate (3-month Treasury) comes from FRED. They download the first time you run it. If you're offline, check "Use made-up data" in the dashboard sidebar.

![Dashboard](results/figures/dashboard.png)

## What's in here

```
app.py                  dashboard (Streamlit)
run_analysis.py         runs everything and saves the results
portfolio/data.py       downloads and cleans prices
portfolio/markowitz.py  portfolio formulas and the scipy optimizer
portfolio/capm.py       beta and alpha regressions
portfolio/backtest.py   the rolling backtest
portfolio/stats.py      Sharpe, Sortino, drawdown, etc.
portfolio/charts.py     dashboard charts
notebooks/              step-by-step examples
tests/                  tests
docs/math.md            where the formulas come from
```

## The math, briefly

With covariance matrix S and expected returns mu, define A = 1'S⁻¹1, B = 1'S⁻¹mu, C = mu'S⁻¹mu, and D = AC - B². Then:

- the lowest variance for an expected return m is (Am² - 2Bm + C) / D
- the minimum variance portfolio is S⁻¹1 / A
- the max Sharpe (tangency) portfolio is S⁻¹(mu - rf) / (B - A·rf)

I coded these formulas and also solved the same problems with `scipy.optimize`. The weights match to about 0.0001. scipy is still needed once there are limits like "no short selling," because then there's no formula. The derivations are in [docs/math.md](docs/math.md).

## How I checked it

- The formulas and scipy give the same portfolios.
- To make sure the backtest never sees the future, one test replaces all future returns with random numbers and checks that the earlier weights don't change.
- Another test redoes the backtest by counting shares and dollars, and ends with the same amount of money.

## Limitations

- **Survivorship bias.** All 20 stocks still exist. I picked companies that were already big in 2003, including some that did badly later (AIG, Citi, GE, Intel), but companies that went bankrupt aren't here.
- **Not enough data to be sure.** Even 21 years can only detect big differences in Sharpe ratio. I can say there's no evidence that optimizing helps, not that the two are equal.
- **Simple costs.** No taxes, no price impact, and no fee for borrowing shares.
- **Simple return estimates.** I used past averages. Better forecasts might give a different answer.

## Ideas for later

- Data that includes companies that went bankrupt
- Black-Litterman, for better expected returns
- Bonds and other assets, not just stocks

This is a school-level research project, not investment advice.
