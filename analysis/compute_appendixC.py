"""Appendix C convergence values at 1M paths for ALL THREE calibrations:
GBM-terminal, Gamma-terminal, Gamma-increment.
Reports optimal-policy expected cost (mean), CVaR95, CVaR99.
Validates against existing table (GBM mean ~14,435; Gamma-inc mean ~3,589).
"""
import numpy as np
from scipy.stats import norm

E, S_0, T = 0.70, 0.05, 19
C_R, C_F, SIG_HSN, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.3, 3
COV_T, COV_INC = 0.40, 0.3812
N = 1_000_000


def price(S, seed):
    rng = np.random.default_rng(seed)
    probs = norm.cdf((S - 1.0) / SIG_HSN)
    failed = rng.uniform(size=probs.shape) < probs
    has = failed.any(axis=1)
    tau = np.where(has, failed.argmax(axis=1), S.shape[1])
    cf = np.where(has, C_F, 0.0).astype(float)
    for t in range(S.shape[1] - 2, -1, -1):
        itm = (tau > t) & (S[:, t] >= SCREEN)
        if itm.sum() < DEG + 1:
            continue
        A = np.vander(S[itm, t], DEG + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = C_R < (A @ coef)
        if ex.any():
            cf[np.where(itm)[0][ex]] = C_R
    return cf, has.mean()


def stats(cf):
    s = np.sort(cf)
    cvar95 = s[-int(0.05 * len(s)):].mean()
    cvar99 = s[-int(0.01 * len(s)):].mean()
    return cf.mean(), cvar95, cvar99


def gbm(cov, seed):
    mu = np.log(E / S_0) / T
    sig = np.sqrt(np.log(1 + cov**2) / T)
    Z = np.random.default_rng(seed).standard_normal((N, T))
    return np.hstack([np.full((N, 1), S_0), S_0 * np.exp(np.cumsum((mu - 0.5*sig**2) + sig*Z, axis=1))])


def gamma_term(cov, seed):
    Ta = ((E - S_0) / (cov * E))**2
    a, b = Ta / T, Ta / (E - S_0)
    d = np.random.default_rng(seed).gamma(a, 1/b, (N, T))
    return np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(d, axis=1)])


def gamma_inc(cov, seed):
    md = (E - S_0) / T; sd = cov * md
    a = (md/sd)**2; b = md/sd**2
    d = np.random.default_rng(seed).gamma(a, 1/b, (N, T))
    return np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(d, axis=1)])


for name, S, fseed in [("GBM-terminal",   gbm(COV_T, 42),        2024),
                       ("Gamma-terminal", gamma_term(COV_T, 43),  2026),
                       ("Gamma-increment",gamma_inc(COV_INC, 42),  2025)]:
    cf, fr = price(S, fseed)
    m, c95, c99 = stats(cf)
    print(f"{name:16s} mean=£{m:,.0f}  CVaR95=£{c95:,.0f}  CVaR99=£{c99:,.0f}  (failure {fr*100:.2f}%)")
