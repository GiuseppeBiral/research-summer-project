"""Independent run of the European-option validator (§5.2) using the EXACT functions
from build_notebook.py, copied verbatim. Confirms BS == MC-European == LSM(disabled)
and American-call(LSM, enabled) == European call. This is the correctness anchor.
"""
import numpy as np
from scipy.stats import norm as scipy_norm

# ---- functions copied verbatim from build_notebook.py ----
def black_scholes(S0, K, r, sigma, T, option="call"):
    if T <= 0:
        return max(S0 - K, 0.0) if option == "call" else max(K - S0, 0.0)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if option == "call":
        return S0 * scipy_norm.cdf(d1) - K * np.exp(-r * T) * scipy_norm.cdf(d2)
    elif option == "put":
        return K * np.exp(-r * T) * scipy_norm.cdf(-d2) - S0 * scipy_norm.cdf(-d1)
    raise ValueError

def mc_estimate(pv, antithetic):
    pv = np.asarray(pv, dtype=float)
    if antithetic:
        m = len(pv) // 2
        pair = 0.5 * (pv[:m] + pv[m:])
        return pair.mean(), pair.std(ddof=1) / np.sqrt(m)
    return pv.mean(), pv.std(ddof=1) / np.sqrt(len(pv))

def gbm_terminal(S0, r, sigma, T, n_paths, rng, antithetic=True):
    if antithetic:
        m = n_paths // 2
        Z = rng.standard_normal(m); Z = np.concatenate([Z, -Z])
    else:
        Z = rng.standard_normal(n_paths)
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

def gbm_paths(S0, r, sigma, T, n_steps, n_paths, rng, antithetic=True):
    dt = T / n_steps
    if antithetic:
        m = n_paths // 2
        Z = rng.standard_normal((m, n_steps)); Z = np.concatenate([Z, -Z], axis=0)
    else:
        Z = rng.standard_normal((n_paths, n_steps))
    incr = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    logS = np.log(S0) + np.cumsum(incr, axis=1); S = np.exp(logS)
    return np.hstack([np.full((S.shape[0], 1), S0), S])

def mc_european(S0, K, r, sigma, T, n_paths, rng, option="call", antithetic=True):
    ST = gbm_terminal(S0, r, sigma, T, n_paths, rng, antithetic)
    payoff = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    pv = np.exp(-r * T) * payoff
    return mc_estimate(pv, antithetic)

def longstaff_schwartz(S, K, r, dt, option="put", allow_early_exercise=True, basis_degree=3):
    n_paths, n_nodes = S.shape; n_steps = n_nodes - 1
    disc = np.exp(-r * dt)
    g = ((lambda x: np.maximum(K - x, 0.0)) if option == "put"
         else (lambda x: np.maximum(x - K, 0.0)))
    cashflow = g(S[:, -1]).astype(float)
    t_stop = np.full(n_paths, n_steps)
    if allow_early_exercise:
        for t in range(n_steps - 1, 0, -1):
            ev = g(S[:, t]); itm = ev > 0.0
            if itm.sum() < basis_degree + 1:
                continue
            disc_cf = cashflow[itm] * disc ** (t_stop[itm] - t)
            x = S[itm, t]; A = np.vander(x, basis_degree + 1, increasing=True)
            coef, *_ = np.linalg.lstsq(A, disc_cf, rcond=None)
            cont = A @ coef; ex = ev[itm] > cont
            idx = np.where(itm)[0][ex]
            cashflow[idx] = ev[itm][ex]; t_stop[idx] = t
    pv = cashflow * disc ** t_stop
    return mc_estimate(pv, n_paths % 2 == 0)

# ---- battery ----
N_PATHS_EU, N_PATHS_LSM, N_STEPS_LSM = 200_000, 100_000, 50
test_cases = [
    dict(S0=100,K=100,r=0.05,sigma=0.20,T=1.0,option="call",tag="ATM call"),
    dict(S0=100,K=90, r=0.05,sigma=0.20,T=1.0,option="call",tag="ITM call"),
    dict(S0=100,K=110,r=0.05,sigma=0.20,T=1.0,option="call",tag="OTM call"),
    dict(S0=100,K=100,r=0.05,sigma=0.20,T=1.0,option="put", tag="ATM put"),
    dict(S0=100,K=100,r=0.00,sigma=0.40,T=2.0,option="put", tag="r=0 hi-vol put"),
    dict(S0=100,K=100,r=0.03,sigma=0.15,T=0.5,option="call",tag="short-dated call"),
]
rng = np.random.default_rng(42)
print(f"{'case':<18}{'BS':>10}{'MC':>10}{'z_MC':>7}{'LSM-Eur':>11}{'z_LSM':>7}")
print("-"*63); maxz = 0
for c in test_cases:
    bs = black_scholes(c["S0"],c["K"],c["r"],c["sigma"],c["T"],c["option"])
    mc_p,mc_se = mc_european(c["S0"],c["K"],c["r"],c["sigma"],c["T"],N_PATHS_EU,rng,c["option"])
    S = gbm_paths(c["S0"],c["r"],c["sigma"],c["T"],N_STEPS_LSM,N_PATHS_LSM,rng,True)
    lsm_p,lsm_se = longstaff_schwartz(S,c["K"],c["r"],c["T"]/N_STEPS_LSM,c["option"],allow_early_exercise=False)
    zmc=(mc_p-bs)/mc_se; zl=(lsm_p-bs)/lsm_se; maxz=max(maxz,abs(zmc),abs(zl))
    print(f"{c['tag']:<18}{bs:>10.4f}{mc_p:>10.4f}{zmc:>7.2f}{lsm_p:>11.4f}{zl:>7.2f}")
print(f"max |z| across all comparisons: {maxz:.2f}")

print("\nAmerican call (LSM, early-exercise ENABLED) must equal European call:")
rng = np.random.default_rng(7); maxz2=0
for c in [t for t in test_cases if t["option"]=="call"]:
    bs = black_scholes(c["S0"],c["K"],c["r"],c["sigma"],c["T"],"call")
    S = gbm_paths(c["S0"],c["r"],c["sigma"],c["T"],N_STEPS_LSM,N_PATHS_LSM,rng,True)
    am_p,am_se = longstaff_schwartz(S,c["K"],c["r"],c["T"]/N_STEPS_LSM,"call",allow_early_exercise=True)
    z=(am_p-bs)/am_se; maxz2=max(maxz2,abs(z))
    print(f"  {c['tag']:<18} BS={bs:.4f}  LSM-Am={am_p:.4f}  z={z:+.2f}")
print(f"max |z| (American-call test): {maxz2:.2f}")
