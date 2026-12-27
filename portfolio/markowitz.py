"""Mean-variance optimization: the matrix formulas and the scipy versions.

Notation: mu = expected annual returns, cov = annual covariance matrix, w = weights.
The formulas are derived in docs/math.md.
"""
import numpy as np
from scipy.optimize import linprog, minimize


def port_return(w, mu):
    return w @ mu


def port_vol(w, cov):
    return np.sqrt(w @ cov @ w)


def sharpe_ratio(w, mu, cov, rf):
    return (port_return(w, mu) - rf) / port_vol(w, cov)


def markowitz_constants(mu, cov):
    """A = 1'S^-1 1,  B = 1'S^-1 mu,  C = mu'S^-1 mu,  D = AC - B^2"""
    ones = np.ones(len(mu))
    inv = np.linalg.inv(cov)
    A = ones @ inv @ ones
    B = ones @ inv @ mu
    C = mu @ inv @ mu
    return A, B, C, A * C - B**2


def gmv_formula(cov):
    """Global minimum variance portfolio: S^-1 1 / A"""
    w = np.linalg.inv(cov) @ np.ones(len(cov))
    return w / w.sum()


def target_formula(mu, cov, target):
    A, B, C, D = markowitz_constants(mu, cov)
    lam = (C - B * target) / D
    theta = (A * target - B) / D
    return np.linalg.inv(cov) @ (lam * np.ones(len(mu)) + theta * mu)


def tangency_formula(mu, cov, rf):
    """Maximum Sharpe portfolio: S^-1 (mu - rf) / (B - A rf)"""
    A, B, _, _ = markowitz_constants(mu, cov)
    if rf >= B / A:
        # past this point the formula gives the WORST Sharpe ratio instead of the best
        raise ValueError("No tangency portfolio: rf is above the GMV portfolio's return")
    return np.linalg.inv(cov) @ (mu - rf) / (B - A * rf)


def solve(objective, gradient, n, low, high, constraints=()):
    """Minimize the objective with weights that sum to 1 and stay between low and high.

    Giving scipy the gradient makes it faster and more accurate than letting it guess.
    """
    if n * high < 1 or n * low > 1:
        raise ValueError(f"{n} stocks with weights from {low:.0%} to {high:.0%} can't add up to 100%")
    sum_to_one = {"type": "eq", "fun": lambda w: w.sum() - 1}
    for tolerance in [1e-10, 1e-8]:      # if the strict one fails, try a looser one
        result = minimize(objective, np.ones(n) / n, jac=gradient, method="SLSQP",
                          bounds=[(low, high)] * n, constraints=[sum_to_one, *constraints],
                          options={"ftol": tolerance, "maxiter": 1000})
        if result.success:
            return result.x
    raise ValueError("Optimizer failed: " + result.message)


def min_variance(cov, low=0, high=1):
    return solve(lambda w: w @ cov @ w, lambda w: 2 * cov @ w, len(cov), low, high)


def min_variance_target(mu, cov, target, low=0, high=1):
    hits_target = {"type": "eq", "fun": lambda w: w @ mu - target}
    return solve(lambda w: w @ cov @ w, lambda w: 2 * cov @ w, len(mu), low, high, [hits_target])


def max_sharpe(mu, cov, rf, low=0, high=1):
    """Maximizing the Sharpe ratio is the same as minimizing its negative."""
    def gradient(w):
        vol = port_vol(w, cov)
        return -((mu - rf) / vol - (w @ mu - rf) * (cov @ w) / vol**3)

    return solve(lambda w: -sharpe_ratio(w, mu, cov, rf), gradient, len(mu), low, high)


def max_return(mu, low=0, high=1):
    n = len(mu)
    return linprog(-mu, A_eq=np.ones((1, n)), b_eq=[1], bounds=[(low, high)] * n).x


def efficient_frontier(mu, cov, low=0, high=1, points=40):
    """Solve for the lowest volatility at each target return.

    Returns (returns, vols, gmv_return). Points below gmv_return are inefficient.
    """
    lowest = max_return(-mu, low, high) @ mu
    highest = max_return(mu, low, high) @ mu
    gap = (highest - lowest) * 1e-6     # stay just inside the ends so the solver is happy
    targets = np.linspace(lowest + gap, highest - gap, points)
    vols = [port_vol(min_variance_target(mu, cov, t, low, high), cov) for t in targets]
    return targets, np.array(vols), min_variance(cov, low, high) @ mu


def risk_contributions(w, cov):
    """Share of portfolio variance that comes from each stock. Adds up to 1."""
    return w * (cov @ w) / (w @ cov @ w)


def risk_parity(cov):
    """Weights where every stock contributes the same amount of risk.

    Minimizing x'Sx/2 - sum(log x)/n gives x_i * (Sx)_i = 1/n for every stock, which is
    exactly "equal risk contributions". Then rescale x to sum to 1.
    """
    n = len(cov)
    scaled = cov / np.diag(cov).mean()      # helps the solver, doesn't change the answer
    result = minimize(lambda x: x @ scaled @ x / 2 - np.log(x).sum() / n,
                      np.ones(n) / np.sqrt(n), jac=lambda x: scaled @ x - 1 / (n * x),
                      method="L-BFGS-B", bounds=[(1e-6, None)] * n,
                      options={"ftol": 1e-15, "gtol": 1e-9})
    return result.x / result.x.sum()


def random_portfolios(mu, cov, rf, n_portfolios=100_000, low=0, high=1, seed=42):
    """Random portfolios for the scatter plot. Returns (returns, vols, sharpes)."""
    rng = np.random.default_rng(seed)
    n = len(mu)
    if low < 0:
        w = rng.normal(1 / n, 0.12, (n_portfolios, n))
        w += (1 - w.sum(axis=1, keepdims=True)) / n
    else:
        # plain uniform weights all end up close to 1/n, so raise them to a random
        # power, which makes some portfolios concentrated in a few stocks
        w = rng.random((n_portfolios, n)) ** rng.uniform(1, 30, (n_portfolios, 1))
        w /= w.sum(axis=1, keepdims=True)
    w = w[(w.min(axis=1) >= low) & (w.max(axis=1) <= high)]
    rets = w @ mu
    vols = np.sqrt(((w @ cov) * w).sum(axis=1))    # same as w'Sw for every row
    return rets, vols, (rets - rf) / vols


def risky_share(ret, vol, rf, gamma):
    """How much to put in the risky portfolio (the rest goes in T-bills)."""
    return (ret - rf) / (gamma * vol**2)
