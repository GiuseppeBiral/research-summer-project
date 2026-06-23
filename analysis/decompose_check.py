"""Independent run of the §6.2 decomposition: price all three calibration worlds and
confirm the naive ~290x gap factors into timescale (~355x) and process-family (~1.23x).
Uses the paper's reprice logic (soft-hazard cost-min LSM) and production seeds, N=500k.
"""
import numpy as np
from scipy.stats import norm

E, S_0, T, COV = 0.70, 0.05, 19, 0.40
C_R, C_F, SIG_HSN, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.3, 3
COV_OP = 0.3812
N = 500_000

def reprice(S, seed):
    rng = np.random.default_rng(seed)
    failed = rng.uniform(size=S.shape) < norm.cdf((S - 1.0) / SIG_HSN)
    has = failed.any(axis=1)
    tau = np.where(has, failed.argmax(axis=1), S.shape[1])
    cf = np.where(has, C_F, 0.0).astype(float)
    for t in range(S.shape[1] - 2, -1, -1):
        itm = (tau > t) & (S[:, t] >= SCREEN)
        if itm.sum() < DEG + 1: continue
        A = np.vander(S[itm, t], DEG + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = C_R < (A @ coef)
        if ex.any(): cf[np.where(itm)[0][ex]] = C_R
    passive = np.where(has, C_F, 0.0).mean()
    return passive - cf.mean()          # option value = never-replace - optimal

def gbm(cov, seed):
    mu = np.log(E/S_0)/T; sig = np.sqrt(np.log(1+cov**2)/T)
    Z = np.random.default_rng(seed).standard_normal((N, T))
    return np.hstack([np.full((N,1), S_0), S_0*np.exp(np.cumsum((mu-0.5*sig**2)+sig*Z, axis=1))])

def gamma_term(cov, seed):
    Ta = ((E-S_0)/(cov*E))**2; a, b = Ta/T, Ta/(E-S_0)
    return np.hstack([np.full((N,1), S_0), S_0+np.cumsum(np.random.default_rng(seed).gamma(a,1/b,(N,T)), axis=1)])

def gamma_inc(cov, seed):
    md=(E-S_0)/T; sd=cov*md; a=(md/sd)**2; b=md/sd**2
    return np.hstack([np.full((N,1), S_0), S_0+np.cumsum(np.random.default_rng(seed).gamma(a,1/b,(N,T)), axis=1)])

v_gbm = reprice(gbm(COV, 42), 2024)                 # GBM-terminal  (finance default)
v_gi  = reprice(gamma_inc(COV_OP, 42), 2025)        # Gamma-increment (reliability default)
v_gt  = reprice(gamma_term(COV, 43), 2026)          # Gamma-terminal (convention-corrected)

print(f"GBM-terminal     option value = £{v_gbm:,.0f}")
print(f"Gamma-increment  option value = £{v_gi:,.0f}")
print(f"Gamma-terminal   option value = £{v_gt:,.0f}")
print("-"*46)
print(f"naive gap (GBM-term / Gamma-inc)      = {v_gbm/v_gi:.0f}x   (paper: ~290)")
print(f"timescale (Gamma-term / Gamma-inc)    = {v_gt/v_gi:.0f}x   (paper: ~355)")
print(f"process family (Gamma-term / GBM-term)= {v_gt/v_gbm:.2f}x  (paper: 1.23)")
print(f"check: timescale / family = {(v_gt/v_gi)/(v_gt/v_gbm):.0f}x  (should ~= naive gap)")
