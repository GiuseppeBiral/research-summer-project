"""Figure 16 (S6.8): option value vs failure-hazard width sigma_HSN. Verified sweep values."""
import numpy as np
import matplotlib.pyplot as plt

sig = np.array([0.05, 0.075, 0.10, 0.125, 0.15])
gbm = np.array([56922, 58745, 61682, 65906, 71320])
gam = np.array([59052, 66522, 76019, 87729, 101089])

fig, ax = plt.subplots(figsize=(8.4, 4.8))
ax.plot(sig, gam, "o-", color="#e07b39", lw=1.8, ms=5, label="Gamma (terminal)")
ax.plot(sig, gbm, "s-", color="#4682b4", lw=1.8, ms=5, label="GBM (terminal)")
ax.axvline(0.10, color="grey", ls=":", lw=1.0)
ax.text(0.10, ax.get_ylim()[0], "  baseline σ_HSN = 0.10", fontsize=8, va="bottom", color="grey")
for x, y in zip(sig, gam):
    ax.annotate(f"£{y/1000:.0f}k", (x, y), textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=7.5, color="#b5611f")
for x, y in zip(sig, gbm):
    ax.annotate(f"£{y/1000:.0f}k", (x, y), textcoords="offset points", xytext=(0, -12),
                ha="center", fontsize=7.5, color="#2f5d80")
ax.set_xlabel("failure-hazard width  σ_HSN")
ax.set_ylabel("replacement-option value  [£]")
ax.set_title("Sensitivity of the option value to the failure-hazard width\n"
             "(value moves materially; optimal-policy residual failure rate stays ≈ 1.6% throughout)",
             fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="upper left")
plt.tight_layout()
plt.savefig("F16_sigma_hsn.png", dpi=160)
print("saved F16_sigma_hsn.png")
