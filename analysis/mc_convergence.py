"""How many MC paths do we actually need? Re-price GBM & Gamma LSM at
N = 50k, 200k, 1M and report bootstrap standard errors on mean, CVaR95, CVaR99.
Calibration reproduced verbatim from CP4."""
import numpy as np
from scipy.stats import norm as scipy_norm

# --- calibration (CP4, deterministic) ---
TARGET_E_ST, S_0, T = 0.70, 0.05, 19
cov_op = 0.3812                      # data-derived (CP4)
mu_GBM    = np.log(TARGET_E_ST/S_0)/T
sigma_GBM = np.sqrt(np.log(1.0+0.40**2)/T)      # CP6 headline uses CoV=0.40
mu_d  = (TARGET_E_ST-S_0)/T
sig_d = cov_op*mu_d
alpha_G = (mu_d/sig_d)**2
beta_G  = mu_d/sig_d**2
C_R, C_F, HSN_SD, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.30, 3

def p_fail(s): return scipy_norm.cdf((s-1.0)/HSN_SD)

def sim_gbm(n, rng):
    Z = rng.standard_normal((n,T))
    logS = np.log(S_0)+np.cumsum((mu_GBM-0.5*sigma_GBM**2)+sigma_GBM*Z,axis=1)
    return np.hstack([np.full((n,1),S_0), np.exp(logS)])

def sim_gamma(n, rng):
    d = rng.gamma(alpha_G, 1.0/beta_G, size=(n,T))
    return np.hstack([np.full((n,1),S_0), S_0+np.cumsum(d,axis=1)])

def failures(S, rng):
    pr = p_fail(S); fl = rng.uniform(size=pr.shape) < pr
    has = fl.any(1); tau = np.where(has, fl.argmax(1), S.shape[1])
    return has, tau

def lsm_cashflow(S, has, tau):
    n, nn = S.shape; Ti = nn-1
    cf = np.where(has, C_F, 0.0).astype(float)
    for t in range(Ti-1, -1, -1):
        alive = tau > t
        itm = alive & (S[:,t] >= SCREEN)
        if itm.sum() < DEG+1: continue
        A = np.vander(S[itm,t], DEG+1, increasing=True)
        coef,*_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = C_R < (A@coef)
        if ex.any(): cf[np.where(itm)[0][ex]] = C_R
    return cf

def cvar(x, a):
    x = np.sort(x); k = int(np.ceil(a*len(x)))
    return x[k:].mean()

def boot_se(x, fn, B=200, seed=0):
    rng = np.random.default_rng(seed); n=len(x)
    return np.std([fn(x[rng.integers(0,n,n)]) for _ in range(B)], ddof=1)

print(f"{'model':>6} {'N':>9} {'mean£':>9} {'SE':>6} {'CVaR95£':>9} {'SE':>6} {'CVaR99£':>9} {'SE':>6}")
print('-'*70)
for N in (50_000, 200_000, 1_000_000):
    for name, sim, sfail in (('GBM',sim_gbm,7001),('Gamma',sim_gamma,7002)):
        S = sim(N, np.random.default_rng(42))
        has,tau = failures(S, np.random.default_rng(sfail))
        cf = lsm_cashflow(S, has, tau)
        m, se_m = cf.mean(), cf.std(ddof=1)/np.sqrt(N)
        c95 = cvar(cf,0.95); c99 = cvar(cf,0.99)
        B = 200 if N<=200_000 else 80
        se95 = boot_se(cf, lambda z: cvar(z,0.95), B)
        se99 = boot_se(cf, lambda z: cvar(z,0.99), B)
        print(f"{name:>6} {N:>9,} {m:>9,.0f} {se_m:>6,.0f} {c95:>9,.0f} {se95:>6,.0f} {c99:>9,.0f} {se99:>6,.0f}")
