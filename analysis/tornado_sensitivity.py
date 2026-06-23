"""S6.6 - DoE sigma-sensitivity tornado (F12) + moneyness/discount robustness (F13).
Drives the FULL pipeline: GP surrogate -> operational HSNMTCRT dispersion (cov_op)
-> calibrate BOTH processes at TERMINAL scale to that data dispersion -> LSM reprice.
Reported quantity = OPTION VALUE = E[never-replace] - E[optimal]  (savings vs passive).
Both processes data-calibrated (terminal CoV = cov_op) so each responds to the DoE sigma.
Self-contained; reproduces the notebook GP spec exactly (verified cov_op = 0.3812).
Outputs: F14_tornado.png, F15_moneyness.png
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import warnings; warnings.filterwarnings("ignore")

# ---------------- pricing constants (notebook-consistent) ----------------
S_0, T, TARGET_E_ST = 0.05, 19, 0.70
C_R, C_F, SIG_HSN, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.3, 3
N_PRICE = 200_000          # paths per repricing (mean option value is stable here)
N_CAL   = 50_000           # GP+MC calibration sweep

# baseline operational marginals
LOAD_MU, LOAD_SD0   = 20_000.0, 6_000.0
THICK_MU, THICK_SD0 = 0.006,    0.0003
STR_MU,  STR_SD0    = 1.0,      0.05

# ---------------- fit GP surrogate (exact notebook spec) ----------------
FEATURES = ["load_Pa", "thickness_m", "strength_multiplier"]; TARGET = "HSNMTCRT"
df = pd.read_csv("floor_results_combined.csv")
X, y = df[FEATURES].values, df[TARGET].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
scaler = StandardScaler().fit(X_tr)
kernel = (ConstantKernel(1.0, (1e-3, 1e3))
          * Matern(length_scale=[1., 1., 1.], length_scale_bounds=(1e-2, 1e4), nu=2.5)
          + WhiteKernel(1e-5, (1e-12, 1e-1)))
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                              n_restarts_optimizer=10, random_state=42).fit(scaler.transform(X_tr), y_tr)
# training hull (for extrapolation flag)
LOAD_LO, LOAD_HI = df["load_Pa"].min(), df["load_Pa"].max()


def cov_op_for(load_sd, thick_sd, str_sd):
    """Operational HSNMTCRT CoV under given DoE dispersions, via GP+MC."""
    rng = np.random.default_rng(123)
    load  = rng.normal(LOAD_MU,  load_sd,  N_CAL)
    thick = rng.normal(THICK_MU, thick_sd, N_CAL)
    strn  = rng.normal(STR_MU,   str_sd,   N_CAL)
    hsn = gp.predict(scaler.transform(np.column_stack([load, thick, strn])))
    return hsn.std() / hsn.mean()


def sim_gbm(cov, n, seed):
    mu  = np.log(TARGET_E_ST / S_0) / T
    sig = np.sqrt(np.log(1 + cov**2) / T)
    Z = np.random.default_rng(seed).standard_normal((n, T))
    inc = (mu - 0.5 * sig**2) + sig * Z
    return np.hstack([np.full((n, 1), S_0), S_0 * np.exp(np.cumsum(inc, axis=1))])


def sim_gamma_terminal(cov, n, seed):
    Ta = ((TARGET_E_ST - S_0) / (cov * TARGET_E_ST))**2
    a_t, b_t = Ta / T, Ta / (TARGET_E_ST - S_0)
    d = np.random.default_rng(seed).gamma(a_t, 1 / b_t, (n, T))
    return np.hstack([np.full((n, 1), S_0), S_0 + np.cumsum(d, axis=1)])


def option_value(S, seed, r=0.0):
    """LSM optimal stopping. Returns (option_value, failure_rate).
    option_value = E[never-replace cost] - E[optimal cost]; r = annual discount (weekends/52)."""
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * np.arange(S.shape[1]) / 52.0)        # per-weekend discount factor
    probs = norm.cdf((S - 1.0) / SIG_HSN)
    failed = rng.uniform(size=probs.shape) < probs
    has = failed.any(axis=1)
    tau = np.where(has, failed.argmax(axis=1), S.shape[1])
    # passive (never-replace): pay C_F at the failure weekend, discounted
    passive = np.where(has, C_F * disc[np.minimum(tau, S.shape[1]-1)], 0.0)
    # optimal: backward induction; cf holds discounted-to-now cost under current policy
    cf = passive.copy().astype(float)
    Ti = S.shape[1] - 1
    for t in range(Ti - 1, -1, -1):
        itm = (tau > t) & (S[:, t] >= SCREEN)
        if itm.sum() < DEG + 1:
            continue
        A = np.vander(S[itm, t], DEG + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = (C_R * disc[t]) < (A @ coef)
        if ex.any():
            cf[np.where(itm)[0][ex]] = C_R * disc[t]
    return passive.mean() - cf.mean(), has.mean()


# ---------------- tornado scenarios ----------------
# (label, load_sd, thick_sd, str_sd, leaves_hull)
scen = [
    ("sigma_load = 4000",  4000.0, THICK_SD0, STR_SD0, False),
    ("sigma_load = 8000",  8000.0, THICK_SD0, STR_SD0, False),
    ("sigma_str = 0.03",   LOAD_SD0, THICK_SD0, 0.03,  False),
    ("sigma_str = 0.08",   LOAD_SD0, THICK_SD0, 0.08,  True),
    ("sigma_thick = 0.0002", LOAD_SD0, 0.0002, STR_SD0, False),
    ("sigma_thick = 0.0004", LOAD_SD0, 0.0004, STR_SD0, False),
]
ratios = np.linspace(0.02, 0.40, 14)
rates = [0.0, 0.05, 0.10, 0.20]

import os, pickle
CACHE = "tornado_cache.pkl"
if os.path.exists(CACHE):
    with open(CACHE, "rb") as fh:
        D = pickle.load(fh)
    cov0, ov_gbm0, fr_gbm0, ov_gam0, fr_gam0 = D["cov0"], D["ov_gbm0"], D["fr_gbm0"], D["ov_gam0"], D["fr_gam0"]
    rows, Sg_fix, Sgt_fix = D["rows"], D["Sg_fix"], D["Sgt_fix"]
    print("loaded cache")
else:
    # baseline
    cov0 = cov_op_for(LOAD_SD0, THICK_SD0, STR_SD0)
    Sg_fix = sim_gbm(cov0, N_PRICE, 2024)
    Sgt_fix = sim_gamma_terminal(cov0, N_PRICE, 2026)
    ov_gbm0, fr_gbm0 = option_value(Sg_fix, 11)
    ov_gam0, fr_gam0 = option_value(Sgt_fix, 13)
    print(f"BASELINE cov_op={cov0:.4f} | GBM OV=£{ov_gbm0:,.0f} ({fr_gbm0*100:.1f}%) | "
          f"Gamma OV=£{ov_gam0:,.0f} ({fr_gam0*100:.1f}%)")
    rows = []
    for lab, lsd, tsd, ssd, hull in scen:
        cov = cov_op_for(lsd, tsd, ssd)
        ovg, _ = option_value(sim_gbm(cov, N_PRICE, 2024), 11)
        ova, _ = option_value(sim_gamma_terminal(cov, N_PRICE, 2026), 13)
        rows.append((lab, cov, ovg - ov_gbm0, ova - ov_gam0, hull))
        print(f"{lab:24s} cov_op={cov:.4f}  dGBM=£{ovg-ov_gbm0:+,.0f}  dGamma=£{ova-ov_gam0:+,.0f}"
              + ("  *hull" if hull else ""))
    with open(CACHE, "wb") as fh:
        pickle.dump(dict(cov0=cov0, ov_gbm0=ov_gbm0, fr_gbm0=fr_gbm0, ov_gam0=ov_gam0,
                         fr_gam0=fr_gam0, rows=rows, Sg_fix=Sg_fix, Sgt_fix=Sgt_fix), fh)

# ---------------- F12: tornado (canonical: one span-bar per variable, sorted by length) ----------------
def tornado_panel(ax, key, title, color_lo="#4682b4", color_hi="#c0504d"):
    j = 2 if key == "gbm" else 3        # rows = (label, cov, dGBM, dGamma, hull)
    # one variable per row: (name, sigma-range string, low-sigma delta, high-sigma delta, hull-on-high)
    variables = [
        ("load",      "σ: 4000 ↔ 8000 Pa",       rows[0][j], rows[1][j], False),
        ("strength",  "σ: 0.03 ↔ 0.08",           rows[2][j], rows[3][j], True),
        ("thickness", "σ: 0.0002 ↔ 0.0004 m",     rows[4][j], rows[5][j], False),
    ]
    # sort by total span (low..high extent across the baseline), longest at top -> funnel
    variables.sort(key=lambda v: -(max(v[2], v[3], 0) - min(v[2], v[3], 0)))
    n = len(variables)
    mx = max(max(abs(v[2]), abs(v[3])) for v in variables)
    yticklabels = []
    for k, (name, rng, lo, hi, hull) in enumerate(variables):
        y = n - 1 - k                    # first (largest) on top
        ax.barh(y, lo, color=color_lo, height=0.62, zorder=3)   # low-sigma side
        ax.barh(y, hi, color=color_hi, height=0.62, zorder=3)   # high-sigma side
        ax.text(lo - mx * 0.02, y, f"£{lo:+,.0f}", va="center", ha="right",
                fontsize=8.3, fontweight="bold")
        ax.text(hi + mx * 0.02, y, f"£{hi:+,.0f}" + ("  *" if hull else ""),
                va="center", ha="left", fontsize=8.3, fontweight="bold")
        yticklabels.append(f"{name}\n{rng}")
    ax.set_yticks(list(range(n - 1, -1, -1))); ax.set_yticklabels(yticklabels, fontsize=9)
    ax.axvline(0, color="black", lw=1.0)
    ax.set_xlabel("change in replacement-option value vs baseline  [£]")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3, zorder=0)
    ax.set_xlim(-mx * 1.45, mx * 1.45); ax.set_ylim(-0.6, n - 0.4)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
tornado_panel(axes[0], "gbm",
              f"GBM (terminal, data-calibrated CoV)\nbaseline option value £{ov_gbm0:,.0f}")
tornado_panel(axes[1], "gamma",
              f"Gamma (terminal, data-calibrated CoV)\nbaseline option value £{ov_gam0:,.0f}")
fig.suptitle("DoE dispersion sensitivity of the replacement-option value\n"
             "load spread dominates; thickness negligible  "
             "(blue = tighter σ (−33%), red = wider σ (+33%); * = draws leave training hull)",
             fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("F14_tornado.png", dpi=160); plt.close()
print("saved F14_tornado.png")

# ---------------- F13: moneyness + discount robustness ----------------
# moneyness = replacement / failure cost ratio (C_R/C_F); vary it, reprice; overlay discount rates.
def ov_ratio(S, seed, ratio, r):
    global C_R
    C_R_save = C_R; C_R = ratio * C_F
    try:
        return option_value(S, seed, r=r)[0]
    finally:
        C_R = C_R_save

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, S, sd, name, col in [(axes[0], Sg_fix, 2024, "GBM (terminal)", "#4682b4"),
                             (axes[1], Sgt_fix, 2026, "Gamma (terminal)", "#e07b39")]:
    for r in rates:
        ys = [ov_ratio(S, sd, q, r) for q in ratios]
        ax.plot(ratios, ys, marker="o", ms=3, lw=1.4,
                label=f"r = {int(r*100)}% / yr", alpha=0.9)
    ax.axvline(C_R / C_F, color="grey", ls=":", lw=1.0)
    ax.text(C_R / C_F, ax.get_ylim()[1], "  baseline 0.08", fontsize=8, va="top", color="grey")
    ax.set_xlabel("moneyness  =  replacement cost / failure cost")
    ax.set_title(name, fontsize=10); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
axes[0].set_ylabel("replacement-option value  [£]")
fig.suptitle("Option value vs moneyness across discount rates: "
             "monotone in cost ratio, essentially insensitive to r over one season", fontsize=10.5)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("F15_moneyness.png", dpi=160); plt.close()
print("saved F15_moneyness.png")

# discount-rate spread at baseline moneyness (for the text)
base_g = [ov_ratio(Sg_fix, 2024, C_R / C_F, r) for r in rates]
base_a = [ov_ratio(Sgt_fix, 2026, C_R / C_F, r) for r in rates]
print(f"GBM   option value across r {rates}: " + ", ".join(f"£{v:,.0f}" for v in base_g)
      + f"  (spread {100*(max(base_g)-min(base_g))/base_g[0]:.1f}%)")
print(f"Gamma option value across r {rates}: " + ", ".join(f"£{v:,.0f}" for v in base_a)
      + f"  (spread {100*(max(base_a)-min(base_a))/base_a[0]:.1f}%)")
