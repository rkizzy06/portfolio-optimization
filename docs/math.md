# Where the formulas come from

Notation:

- $\mu$ = vector of expected annual returns
- $\Sigma$ = annual covariance matrix
- $w$ = vector of weights
- $\mathbf{1}$ = vector of ones
- $r_f$ = risk-free rate

I use simple daily returns and multiply both the average and the covariance by 252 to make them annual. Multiplying the variance by 252 assumes that returns on different days are uncorrelated.

## Return and risk of a portfolio

The portfolio return is a weighted sum of random variables, so

$$E[r_p] = w^T\mu \qquad \text{and} \qquad \sigma_p^2 = w^T\Sigma w$$

**Why diversification works.** With equal weights $1/N$, the variance simplifies to

$$\sigma_p^2 = \frac{1}{N}(\text{average variance}) + \left(1 - \frac{1}{N}\right)(\text{average covariance})$$

As $N$ grows, the first part goes to zero but the second doesn't. For my 20 stocks, the volatility goes from 31% with one stock to 18.7% with all 20, and it could never go below 17.8%.

## Minimum variance portfolio

Minimize $\frac{1}{2}w^T\Sigma w$ subject to $\mathbf{1}^Tw = 1$. The Lagrangian is

$$L = \frac{1}{2}w^T\Sigma w - \lambda(\mathbf{1}^Tw - 1)$$

Setting the gradient to zero gives $\Sigma w = \lambda\mathbf{1}$, so $w = \lambda\Sigma^{-1}\mathbf{1}$. The weights have to sum to 1, which means $\lambda = 1/(\mathbf{1}^T\Sigma^{-1}\mathbf{1})$. So

$$w_{gmv} = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^T\Sigma^{-1}\mathbf{1}}$$

$\Sigma$ is positive definite, so the function is convex and this is the global minimum.

## The efficient frontier

Now also require an expected return of $m$, so there are two constraints: $\mathbf{1}^Tw = 1$ and $\mu^Tw = m$. With two multipliers,

$$\Sigma w = \lambda\mathbf{1} + \theta\mu \quad\Rightarrow\quad w = \lambda\Sigma^{-1}\mathbf{1} + \theta\Sigma^{-1}\mu$$

Define four numbers:

$$A = \mathbf{1}^T\Sigma^{-1}\mathbf{1} \qquad B = \mathbf{1}^T\Sigma^{-1}\mu \qquad C = \mu^T\Sigma^{-1}\mu \qquad D = AC - B^2$$

Plugging $w$ into the constraints gives two equations with two unknowns:

$$A\lambda + B\theta = 1 \qquad\qquad B\lambda + C\theta = m$$

$$\Rightarrow\quad \lambda = \frac{C - Bm}{D} \qquad \theta = \frac{Am - B}{D}$$

Multiplying $\Sigma w = \lambda\mathbf{1} + \theta\mu$ by $w^T$ gives the variance:

$$\sigma^2(m) = \lambda + \theta m = \frac{Am^2 - 2Bm + C}{D}$$

This is a parabola if you plot variance against return. If you plot volatility instead, it's a hyperbola, which is the "Markowitz bullet." The tip is the minimum variance portfolio, with return $B/A$ and variance $1/A$. Everything above the tip is efficient. Everything below it is inefficient, because there's a portfolio with the same risk and a higher return.

With my data, $A = 54.33$, $B = 6.335$, $C = 1.300$, and $D = 30.51$. That puts the minimum variance portfolio at an 11.7% return and 13.6% volatility.

(Some books switch the letters A and B, so check the definitions before comparing.)

## Tangency portfolio and the Capital Allocation Line

Mixing a risky portfolio with T-bills gives a straight line from $r_f$ on the risk-return graph. That's the Capital Allocation Line, and its slope is the Sharpe ratio $(E[r_p] - r_f)/\sigma_p$. The best portfolio is the one with the steepest line.

Setting the gradient of the Sharpe ratio to zero shows that $\Sigma w$ has to be proportional to $\mu - r_f\mathbf{1}$. After making the weights sum to 1,

$$w_{tan} = \frac{\Sigma^{-1}(\mu - r_f\mathbf{1})}{B - Ar_f}$$

This only works if $r_f < B/A$. If $r_f$ is higher, the denominator is negative and the formula gives the *worst* Sharpe ratio. If $r_f$ is just below $B/A$, the denominator is almost zero and the weights get huge. The code raises an error in the first case. The second case is how the no-limits strategy lost everything in my backtest.

## How much to put in stocks

Suppose you like return and dislike variance, with $\gamma$ measuring how much: $U = E[r] - \frac{\gamma}{2}\sigma^2$. If you put a fraction $y$ in the risky portfolio and the rest in T-bills,

$$U(y) = r_f + y(E[r_p] - r_f) - \frac{\gamma}{2}y^2\sigma_p^2$$

Taking the derivative and setting it to zero:

$$y^* = \frac{E[r_p] - r_f}{\gamma\sigma_p^2}$$

So everyone holds the same risky portfolio, and risk aversion only changes how much of it they hold. For my max Sharpe portfolio with the 25% cap, $\gamma = 5$ gives 111% (borrow a little) and $\gamma = 10$ gives 56%.

## CAPM

If every investor follows the steps above with the same information, they all hold the same tangency portfolio. Then it has to be the whole market, and

$$E[r_i] = r_f + \beta_i(E[r_m] - r_f) \qquad \beta_i = \frac{Cov(r_i, r_m)}{Var(r_m)}$$

I estimate beta with a regression on daily excess returns:

$$r_i - r_f = \alpha_i + \beta_i(r_m - r_f) + \epsilon_i$$

The intercept $\alpha_i$ is Jensen's alpha, the return beyond what the CAPM predicts. The residuals are uncorrelated with the market, so the variance splits into two parts:

$$\sigma_i^2 = \beta_i^2\sigma_m^2 + \sigma_\epsilon^2$$

The first is systematic risk (from the market). The second is unsystematic risk (from the company), which goes away when you diversify.

**CML vs. SML.** The Capital Market Line is the Capital Allocation Line through the market portfolio. It uses total risk and only applies to efficient portfolios. The Security Market Line uses beta and applies to any stock.

**Market portfolio vs. tangency portfolio vs. SPY.** The real market portfolio includes every risky asset in the world, so nobody can observe it (this is Roll's critique). My tangency portfolio is only the best mix of 20 stocks using past data. SPY is what I use as a stand-in for the market.

## Adding limits

With limits like "no short selling," there's no formula, because you don't know ahead of time which weights will be zero. I use SLSQP from `scipy.optimize` and give it the gradient. For the Sharpe ratio, the quotient rule gives

$$\nabla SR = \frac{\mu - r_f\mathbf{1}}{\sigma_p} - \frac{(w^T\mu - r_f)\,\Sigma w}{\sigma_p^3}$$

(The constraint $\mathbf{1}^Tw = 1$ is handled by the solver.)

## Risk contributions and risk parity

Each stock's share of the portfolio variance is

$$\frac{w_i(\Sigma w)_i}{w^T\Sigma w}$$

and the shares add up to 1. Risk parity picks weights that make all the shares equal. To find them, I minimize

$$\frac{1}{2}x^T\Sigma x - \frac{1}{N}\sum_i \ln x_i$$

The derivative with respect to $x_i$ is zero when $x_i(\Sigma x)_i = 1/N$, which is exactly what we want. Then I divide by the sum so the weights add to 1.

## Ledoit-Wolf

The sample covariance matrix $S$ is noisy when you don't have much data. Ledoit and Wolf mix it with a simple matrix $F$ (same variance for every stock, no correlation):

$$\hat\Sigma = \delta F + (1 - \delta)S$$

There's a formula for the $\delta$ that minimizes the expected squared error. The noisier the data, the bigger $\delta$ is. I use the version in scikit-learn.

## Why expected returns are the hard part

If yearly returns have standard deviation $\sigma$, the average over $n$ years has a standard error of $\sigma/\sqrt{n}$. With $\sigma = 30\%$ and 3 years, that's 17%. Daily data doesn't help, because the average return basically depends only on the first and last price. Variance is different: more frequent data does give a better estimate.

## The backtest

On the last trading day of each month:

1. Take the last 756 days of returns, including today.
2. Estimate $\mu$ and $\Sigma$ and choose the new weights.
3. Trade at tomorrow's close. The old weights still earn tomorrow's return.
4. Pay 0.10% times the total amount bought and sold.

Between trades the weights drift. If a stock goes up more than the others, it becomes a bigger part of the portfolio.

**Testing the Sharpe ratios.** To see if two Sharpe ratios are really different, I resample blocks of 21 days (the same days for both strategies), recalculate the difference, and repeat 2,000 times. If the 95% interval includes zero, the difference could be luck. I use blocks instead of single days because volatile days tend to come in groups.

## Performance statistics

| Statistic | Formula |
|---|---|
| CAGR | $(\text{ending value} / \text{starting value})^{1/\text{years}} - 1$ |
| Sharpe | average excess return / standard deviation of excess returns, times $\sqrt{252}$ |
| Sortino | like Sharpe, but only counts downside moves as risk |
| Max drawdown | biggest drop from a previous high |
| Calmar | CAGR / max drawdown |
| Tracking error | standard deviation of (strategy - SPY), annualized |
| Information ratio | average of (strategy - SPY) / tracking error |
| Turnover | half of all buying and selling in a year, as a share of the portfolio |
