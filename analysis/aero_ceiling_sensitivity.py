"""S6.7 verification: does imposing the aero-ceiling cap on the damage state change the price?
Reproduces the headline baseline (terminal CoV 0.40, production seeds, N=500k) then reprices
with S capped at several Smax. Mirrors make_report_figures.py calibration + reprice exactly.
"""
import numpy as np
from scipy.stats import norm

TARGET_E_ST, S_0, T, COV = 0.70, 0.05, 19, 0.40
C_R, C_F, SIG_HSN, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.3, 3
N = 500_000


def reprice(S, seed):
    rng = np.random.default_rng(seed)
    probs = norm.cdf((S - 1.0) / SIG_HSN)
    failed = rng.uniform(size=probs.shape) < probs
    has = failed.any(axis=1)
    tau = np.where(has, failed.argmax(axis=1), S.shape[1])
    cf = np.where(has, C_F, 0.0).astype(float)
    Ti = S.shape[1] - 1
    for t in range(Ti - 1, -1, -1):
        itm = (tau > t) & (S[:, t] >= SCREEN)
        if itm.sum() < DEG + 1:
            continue
        A = np.vander(S[itm, t], DEG + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = C_R < (A @ coef)
        if ex.any():
            cf[np.where(itm)[0][ex]] = C_R
    return np.where(has, C_F, 0.0).mean() - cf.mean(), has.mean()


# --- terminal-pinned calibration, CoV = 0.40 ---
mu = np.log(TARGET_E_ST / S_0) / T
sig = np.sqrt(np.log(1 + COV**2) / T)
Sg = np.hstack([np.full((N, 1), S_0),
                S_0 * np.exp(np.cumsum((mu - 0.5*sig**2)
                + sig*np.random.default_rng(42).standard_normal((N, T)), axis=1))])
Ta = ((TARGET_E_ST - S_0)/(COV*TARGET_E_ST))**2
a_t, b_t = Ta/T, Ta/(TARGET_E_ST - S_0)
Sgt = np.hstack([np.full((N, 1), S_0),
                 S_0 + np.cumsum(np.random.default_rng(43).gamma(a_t, 1/b_t, (N, T)), axis=1)])

print(f"GBM   max state sampled = {Sg.max():.3f}   |  Gamma-term max state = {Sgt.max():.3f}")
print(f"fraction of states above 1.25:  GBM {100*(Sg>1.25).mean():.4f}%   Gamma {100*(Sgt>1.25).mean():.4f}%")
print()
print(f"{'cap Smax':>10} | {'GBM value':>12} {'(fail%)':>8} | {'Gamma value':>12} {'(fail%)':>8}")
print("-"*60)
for Smax in [None, 1.50, 1.25, 1.10]:
    if Smax is None:
        g, fg = reprice(Sg, 2024); a, fa = reprice(Sgt, 2026); tag = "uncapped"
    else:
        g, fg = reprice(np.minimum(Sg, Smax), 2024)
        a, fa = reprice(np.minimum(Sgt, Smax), 2026); tag = f"{Smax:.2f}"
    print(f"{tag:>10} | £{g:>10,.0f} {fg*100:>7.2f}% | £{a:>10,.0f} {fa*100:>7.2f}%")
