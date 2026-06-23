"""Flag #11: how much of the Gamma-terminal price comes from the weekly-increment right tail?
Cap each weekly increment at various levels, re-price, compare to uncapped £76,019.
Gamma-terminal calibration (CoV 0.40), production seeds, N=500k. Mirrors make_report_figures.
"""
import numpy as np
from scipy.stats import norm

E, S_0, T, COV = 0.70, 0.05, 19, 0.40
C_R, C_F, SIG_HSN, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.3, 3
N = 500_000


def reprice(S, seed):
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
    return np.where(has, C_F, 0.0).mean() - cf.mean(), has.mean()


Ta = ((E - S_0) / (COV * E))**2
a_t, b_t = Ta / T, Ta / (E - S_0)
mu_delta = (E - S_0) / T
deltas = np.random.default_rng(43).gamma(a_t, 1 / b_t, (N, T))
print(f"per-weekend shape a_t = {a_t:.4f}   mean increment = {mu_delta:.4f}")

base = np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(deltas, axis=1)])
v0, f0 = reprice(base, 2026)
print(f"uncapped Gamma-terminal: £{v0:,.0f}  (failure {f0*100:.1f}%)\n")

for k in [5, 3, 2]:
    cap = k * mu_delta
    binds = (deltas > cap).mean()
    Sc = np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(np.minimum(deltas, cap), axis=1)])
    v, f = reprice(Sc, 2026)
    print(f"cap = {k}x mean ({cap:.4f}): binds {binds*100:4.1f}% of weeks -> "
          f"£{v:,.0f}  (collapse {100*(1-v/v0):.1f}%, failure {f*100:.1f}%)")
