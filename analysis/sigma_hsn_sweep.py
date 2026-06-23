"""Robustness of the priced option to the hazard width sigma_HSN (reviewer fix #2).
Sweeps sigma_HSN over a plausible range; reports option value, never-replace failure rate,
and optimal-policy residual failure rate, for GBM-terminal and Gamma-terminal (CoV 0.40).
Production seeds, N=500k.
"""
import numpy as np
from scipy.stats import norm

E, S_0, T, COV = 0.70, 0.05, 19, 0.40
C_R, C_F, SCREEN, DEG = 40_000.0, 500_000.0, 0.3, 3
N = 500_000


def price(S, seed, sig_hsn):
    rng = np.random.default_rng(seed)
    probs = norm.cdf((S - 1.0) / sig_hsn)
    failed = rng.uniform(size=probs.shape) < probs
    has = failed.any(axis=1)
    tau = np.where(has, failed.argmax(axis=1), S.shape[1])
    cf = np.where(has, C_F, 0.0).astype(float)
    replaced = np.zeros(S.shape[0], dtype=bool)
    for t in range(S.shape[1] - 2, -1, -1):
        itm = (tau > t) & (S[:, t] >= SCREEN)
        if itm.sum() < DEG + 1:
            continue
        A = np.vander(S[itm, t], DEG + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = C_R < (A @ coef)
        if ex.any():
            idx = np.where(itm)[0][ex]
            cf[idx] = C_R
    passive = np.where(has, C_F, 0.0)
    # residual failures under optimal policy = paths that fail and were NOT replaced before tau
    resid = has & (cf == C_F)
    ov = passive.mean() - cf.mean()
    return ov, has.mean(), resid.mean()


def gbm(seed):
    mu = np.log(E / S_0) / T
    sig = np.sqrt(np.log(1 + COV**2) / T)
    Z = np.random.default_rng(seed).standard_normal((N, T))
    return np.hstack([np.full((N, 1), S_0), S_0 * np.exp(np.cumsum((mu - 0.5*sig**2) + sig*Z, axis=1))])


def gamma_term(seed):
    Ta = ((E - S_0) / (COV * E))**2
    a, b = Ta / T, Ta / (E - S_0)
    d = np.random.default_rng(seed).gamma(a, 1/b, (N, T))
    return np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(d, axis=1)])


Sg, Sgt = gbm(42), gamma_term(43)
print(f"{'sigma_HSN':>9} | {'GBM option val':>14} {'(fail%)':>8} | {'Gamma option val':>16} {'(fail%)':>8}")
print("-" * 70)
for sh in [0.05, 0.075, 0.10, 0.125, 0.15]:
    g, gf, gr = price(Sg, 2024, sh)
    a, af, ar = price(Sgt, 2026, sh)
    mark = "  <- baseline" if abs(sh - 0.10) < 1e-9 else ""
    print(f"{sh:>9.3f} | £{g:>12,.0f} {gr*100:>7.1f}% | £{a:>14,.0f} {ar*100:>7.1f}%{mark}")
