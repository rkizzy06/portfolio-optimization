# Does portfolio optimization beat splitting your money equally?

## The short answer

Not in my test. From February 2006 to November 2026, the max Sharpe portfolio had a Sharpe ratio of 0.52 after costs. Putting the same amount in all 20 stocks got 0.57. The difference is too small to rule out luck (p = 0.76), so I can't say equal weighting is better either.

Optimization was good at one thing: lowering risk. The minimum variance portfolio had 14.2% volatility compared to 19.2% for equal weighting, and its worst drop was 33% instead of 57%.

## Setup

- **Stocks:** 20 large US companies from 11 sectors. All were already well known in early 2003, and I kept ones that did badly later, like AIG and Citi.
- **Data:** daily prices from January 2003 to November 2026 from Yahoo Finance, adjusted for dividends and splits. The risk-free rate is the 3-month Treasury yield from FRED.
- **Method:** at the end of each month, estimate returns and covariances from the last 756 trading days (3 years), choose the weights, and trade at the next day's close. That's 250 rebalances.
- **Costs:** 0.10% of every dollar bought or sold.
- **Limits:** no short selling, and at most 25% in one stock.

I didn't change these settings to make the results look better. Part 4 shows what happens when they're different.

## 1. What the theory promises

![Efficient frontier](results/figures/frontier.png)

Using all the data at once, the best long-only portfolio has a Sharpe ratio of 0.86, compared to 0.61 for equal weights and 0.57 for SPY. If short selling is allowed it goes up to 1.05.

That looks great, but it isn't a fair test. These portfolios were picked using the same data that's being used to grade them.

**CAPM.** Most stocks land fairly close to the Security Market Line once you account for how noisy the data is. Only McDonald's has a statistically significant alpha (8.5% a year, t = 2.4). With 20 stocks and a 5% cutoff, you'd expect about one of those by chance, so I wouldn't read much into it.

![Security Market Line](results/figures/sml.png)

## 2. What actually happened

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Alpha (t-stat) |
|---|---|---|---|---|---|---|
| Equal weight | 11.4% | 19.2% | 0.57 | 0.81 | -57% | 1.4% (0.8) |
| Min variance | 8.7% | 14.2% | 0.53 | 0.76 | -33% | 1.8% (0.9) |
| Max Sharpe | 9.6% | 17.0% | 0.52 | 0.74 | -35% | 1.4% (0.6) |
| Target return (10%) | 8.5% | 14.1% | 0.53 | 0.75 | -32% | 1.6% (0.8) |
| Risk parity | 10.6% | 17.0% | 0.57 | 0.81 | -49% | 1.4% (0.9) |
| SPY | 10.7% | 19.3% | 0.54 | 0.75 | -55% | |

![Growth of $1](results/figures/growth.png)

None of the alphas are significant. To test the Sharpe ratios, I resampled the daily returns in one-month blocks 2,000 times (a bootstrap) and looked at how much the difference moved around. For max Sharpe minus equal weight, the 95% interval is -0.32 to +0.23, so zero is well inside it. The same is true for every other strategy.

**Crashes**

| | Equal weight | Min variance | Max Sharpe | Risk parity | SPY |
|---|---|---|---|---|---|
| 2008 financial crisis | -57% | -30% | -34% | -49% | -55% |
| COVID-19 crash | -37% | -33% | -27% | -35% | -34% |
| 2022 bear market | -20% | -17% | -28% | -20% | -24% |

Min variance held up best in 2008 because it owned few bank stocks. Max Sharpe did the worst in 2022. It buys whatever went up in the last 3 years. At the end of 2021 about 90% of it was in Microsoft, Newmont, Home Depot, and Procter & Gamble, and all four fell between 22% and 32%.

![Drawdowns](results/figures/drawdowns.png)

## 3. Why didn't it work?

**Expected returns are really hard to estimate.** The standard error of an average return is volatility divided by the square root of the number of years. For a typical stock here, that's about 17% per year with 3 years of data, which is bigger than the average return itself.

**The optimizer believes its inputs.** A stock that got lucky for 3 years looks like a great stock, so the optimizer buys a lot of it. On average it expected a Sharpe ratio of 1.48. It got 0.52.

![Expected vs. actual](results/figures/expected_vs_actual.png)

**Small changes move the weights a lot.** Raising one stock's expected return by just 1% changes its weight by 5.4 percentage points on average if there are no limits, and by as much as 10.7.

**The data can't pin the weights down.** I resampled the last 3 years 500 times and optimized again each time. The max Sharpe weights moved around a lot (a typical stock's weight had a range of 15 percentage points). The min variance weights moved about a third as much, because they don't depend on expected returns at all.

![Bootstrap weights](results/figures/bootstrap_weights.png)

## 4. Does the answer depend on my settings?

These are Sharpe ratios for the same period (starting in 2008), changing one thing at a time:

| | Equal weight | Min variance | Max Sharpe |
|---|---|---|---|
| Base case | 0.59 | 0.55 | 0.54 |
| 5-year window | 0.59 | 0.59 | 0.64 |
| Quarterly rebalancing | 0.60 | 0.56 | 0.55 |
| No costs | 0.59 | 0.55 | 0.56 |
| 0.50% costs | 0.58 | 0.52 | 0.46 |
| 10% cap | 0.59 | 0.58 | 0.58 |
| No cap | 0.59 | 0.52 | 0.61 |
| Shorting up to 25% per stock | 0.59 | 0.47 | 0.34 |
| Ledoit-Wolf covariance | 0.59 | 0.54 | 0.54 |

Max Sharpe wins in two of the nine rows, with a 5-year window and with no cap. I could have reported only one of those, but the wins are much smaller than the margin of error (about 0.27 either way).

**Costs aren't the main problem.** Max Sharpe still loses with no costs at all.

**Limits matter a lot.** With the textbook formula and no limits on the weights, the strategy lost all of its money in March 2009. It was holding positions worth 18 times what it had.

**Ledoit-Wolf** mixes the covariance matrix with a simpler one to reduce noise. With 3 years of data it barely changed anything. With only 42 days it helped a lot, cutting the volatility of the min variance portfolio (no limits) from 17.9% to 14.1%. With 20 stocks and 756 days, the covariance matrix was already fine. The expected returns were the problem.

**Picking stocks with hindsight.** I ran the same backtest with 20 stocks that we know today did well, like Apple and Nvidia. Equal weighting then gets a Sharpe ratio of 0.91 and a "significant" alpha (t = 6.1) with no skill at all. Even there, max Sharpe only ties it (0.91). It's a good reason to be careful with any backtest where someone picked the stocks, including mine.

## 5. Limitations

1. All 20 stocks survived until today, so the stock strategies probably look better than they should compared to SPY. Comparing the strategies to each other is fairer, since they all use the same stocks.
2. The margin of error is large. It would take a Sharpe difference of about 0.4 to show up reliably in 21 years.
3. The target return strategy is mostly the same as min variance. In most months the min variance portfolio already had an estimated return above 10%.
4. I ignored taxes, price impact, and the cost of borrowing shares to short.
5. I only used past averages as expected returns. Someone with better forecasts could get a different answer.

## Conclusion

Optimization works when you know the inputs, and with stocks you don't. Past returns weren't good enough to make the optimal portfolio better than a simple one. Covariances are easier to estimate, so using optimization to lower risk makes more sense than using it to chase returns. This matches DeMiguel, Garlappi and Uppal (2009), who tested many optimization methods and found that none consistently beat equal weighting.

To get the same numbers, run `python run_analysis.py`.

## Sources

- Markowitz (1952), *Portfolio Selection*
- Sharpe (1964), *Capital Asset Prices*
- Roll (1977), *A Critique of the Asset Pricing Theory's Tests*
- Ledoit and Wolf (2004), *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*
- DeMiguel, Garlappi and Uppal (2009), *Optimal Versus Naive Diversification*
