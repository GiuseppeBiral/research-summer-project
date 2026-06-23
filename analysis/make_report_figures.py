"""Generate the two convention-decomposition figures for the report (§6.2, §6.3).
Self-contained; reproduces CP4/CP5 calibration. sigma_HSN=0.10 (notebook value).
Outputs: fig_convention_decomposition.png, fig_convention_trajectories.png
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

TARGET_E_ST, S_0, T, cov_op = 0.70, 0.05, 19, 0.3812
C_R, C_F, SIG_HSN, SCREEN, DEG = 40_000.0, 500_000.0, 0.10, 0.3, 3
N = 500_000

def reprice(S, seed):
    rng = np.random.default_rng(seed)
    probs = norm.cdf((S - 1.0) / SIG_HSN)
    failed = rng.uniform(size=probs.shape) < probs
    has = failed.any(axis=1); tau = np.where(has, failed.argmax(axis=1), S.shape[1])
    cf = np.where(has, C_F, 0.0).astype(float); Ti = S.shape[1] - 1
    for t in range(Ti - 1, -1, -1):
        itm = (tau > t) & (S[:, t] >= SCREEN)
        if itm.sum() < DEG + 1: continue
        A = np.vander(S[itm, t], DEG + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        ex = C_R < (A @ coef)
        if ex.any(): cf[np.where(itm)[0][ex]] = C_R
    return np.where(has, C_F, 0.0).mean() - cf.mean(), has.mean()

# --- calibrate + simulate the three worlds ---
mu = np.log(TARGET_E_ST / S_0) / T; sig = np.sqrt(np.log(1 + 0.40**2) / T)
Sg = np.hstack([np.full((N, 1), S_0),
      S_0 * np.exp(np.cumsum((mu - 0.5*sig**2) + sig*np.random.default_rng(42).standard_normal((N, T)), axis=1))])
md = (TARGET_E_ST - S_0)/T; sd = cov_op*md; a_i = (md/sd)**2; b_i = md/sd**2
Sgi = np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(np.random.default_rng(42).gamma(a_i, 1/b_i, (N, T)), axis=1)])
Ta = ((TARGET_E_ST - S_0)/(0.40*TARGET_E_ST))**2; a_t = Ta/T; b_t = Ta/(TARGET_E_ST - S_0)
Sgt = np.hstack([np.full((N, 1), S_0), S_0 + np.cumsum(np.random.default_rng(43).gamma(a_t, 1/b_t, (N, T)), axis=1)])

v_gbm, f_gbm = reprice(Sg, 2024)
v_gi,  f_gi  = reprice(Sgi, 2025)
v_gt,  f_gt  = reprice(Sgt, 2026)
print(f"GBM-term  £{v_gbm:,.0f} ({f_gbm*100:.2f}%) | Gamma-inc £{v_gi:,.0f} ({f_gi*100:.2f}%) | Gamma-term £{v_gt:,.0f} ({f_gt*100:.2f}%)")
print(f"naive gap {v_gbm/v_gi:.0f}x ; residual family {v_gt/v_gbm:.2f}x")

# ===== FIGURE A: decomposition =====
fig, ax = plt.subplots(figsize=(8.6, 5.2))
labels = ["Gamma\n(increment-pinned)\nCoV_T = 0.08", "GBM\n(terminal-pinned)\nCoV_T = 0.40", "Gamma\n(terminal-pinned)\nCoV_T = 0.40"]
vals = [v_gi, v_gbm, v_gt]; colors = ["#d9a441", "#4682b4", "#e07b39"]
x = np.arange(3)
bars = ax.bar(x, vals, color=colors, width=0.58, zorder=3)
ax.set_yscale("log"); ax.set_ylim(80, 600_000)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("replacement-option value  [£]  (log scale)")
ax.set_title("Decomposing the model-uncertainty gap:\ncalibration convention dominates; process family is second-order")
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v*1.07, f"£{v:,.0f}", ha="center", fontsize=10.5, fontweight="bold")
# big arrow: the naive cross-convention gap (increment-Gamma vs terminal-GBM)
ax.annotate("", xy=(1, v_gbm*0.66), xytext=(0, v_gi*1.7),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8))
ax.text(0.5, np.sqrt(v_gi*v_gbm)*0.58,
        f"NAIVE GAP ~{v_gbm/v_gi:.0f}x\n(two models pinned at\ndifferent timescales)\n= calibration artifact",
        ha="center", va="center", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round", fc="white", ec="black"))
# small bracket: same-timescale family effect (GBM-term vs Gamma-term)
ax.annotate("", xy=(2, v_gt*1.9), xytext=(1, v_gbm*1.9),
            arrowprops=dict(arrowstyle="<|-|>", color="dimgray", lw=1.4))
ax.text(1.5, v_gt*2.1,
        f"SAME timescale: only {v_gt/v_gbm:.2f}x apart\n(true family effect: irreversibility)",
        ha="center", va="bottom", fontsize=8.3, style="italic", color="dimgray")
ax.text(0.02, 0.97, f"~290x naive gap  ->  collapses to {v_gt/v_gbm:.2f}x once both\n"
        f"models are pinned to the SAME (terminal) timescale,\n"
        f"which matches the empirical FEA dispersion (CoV = 0.39).",
        transform=ax.transAxes, va="top", fontsize=8.3,
        bbox=dict(boxstyle="round", fc="#f5f5f5", ec="gray"))
ax.grid(axis="y", alpha=0.3, zorder=0)
plt.tight_layout(); plt.savefig("fig_convention_decomposition.png", dpi=160); plt.close()
print("saved fig_convention_decomposition.png")

# ===== FIGURE B: convention-corrected trajectories =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
weeks = np.arange(T + 1); rng = np.random.default_rng(7)
idx = rng.choice(N, 90, replace=False)
for ax, S, name, col, fr in [(axes[0], Sg, "GBM (reversible)", "#4682b4", f_gbm),
                              (axes[1], Sgt, "Gamma (monotone / irreversible)", "#e07b39", f_gt)]:
    for i in idx:
        ax.plot(weeks, S[i], color=col, alpha=0.18, lw=0.7)
    # highlight: GBM paths that peak >0.8 then retreat; Gamma paths that reach >0.8 and stick
    if name.startswith("GBM"):
        peaked = [i for i in idx if S[i].max() > 0.85 and S[i, -1] < S[i].max() - 0.12]
        for i in peaked[:3]:
            ax.plot(weeks, S[i], color="navy", lw=1.8, alpha=0.9)
        ax.text(0.03, 0.95, "highlighted: damage rises then\n'heals' back down (unphysical for\ncomposite damage)",
                transform=ax.transAxes, va="top", fontsize=8, color="navy")
    else:
        stuck = [i for i in idx if S[i].max() > 0.85]
        for i in stuck[:3]:
            ax.plot(weeks, S[i], color="darkred", lw=1.8, alpha=0.9)
        ax.text(0.03, 0.95, "highlighted: once near the boundary,\ndamage stays there and keeps\naccruing failure hazard",
                transform=ax.transAxes, va="top", fontsize=8, color="darkred")
    ax.axhline(1.0, color="darkred", lw=1.0, label="failure boundary S=1.0")
    ax.axhline(0.7, color="red", ls="--", lw=0.9, label="exercise edge S=0.7")
    ax.plot(weeks, S[idx].mean(0), color="black", lw=1.6, label="sample mean")
    ax.set_xlabel("race weekend  t"); ax.set_title(f"{name}   —   path failure rate {fr*100:.1f}%")
    ax.legend(fontsize=7.5, loc="lower right")
axes[0].set_ylabel("latent damage state  S_t  [-]"); axes[0].set_ylim(0, 1.25)
fig.suptitle("Convention-corrected trajectories (both at terminal CoV = 0.40): "
             "irreversibility, not terminal shape, drives the residual ~23% price gap", fontsize=10.5)
plt.tight_layout(); plt.savefig("fig_convention_trajectories.png", dpi=160); plt.close()
print("saved fig_convention_trajectories.png")
