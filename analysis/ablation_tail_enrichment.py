"""
Ablation: does Stage-2 tail enrichment inflate the predicted damage tail?

Channel analysis (from the notebook):
  - GBM calibration uses NO GP output (E[S_T]=0.70, CoV=0.40 hardcoded) -> immune.
  - Gamma calibration uses GP only through cov_op = sigma_op/mu_op.
So we compare cov_op (and the resulting Gamma crossing/failure rate) for:
  (A) production GP  : trained on Stage 1 + Stage 2  (tail-enriched)
  (B) ablation GP    : trained on Stage 1 ONLY
"""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from scipy.stats import norm as scipy_norm

FEATURES = ["load_Pa", "thickness_m", "strength_multiplier"]
TARGET   = "HSNMTCRT"
df = pd.read_csv("floor_results_combined.csv")

def build_kernel():
    return (ConstantKernel(1.0, (1e-3, 1e3))
            * Matern([1.0, 1.0, 1.0], (1e-2, 1e4), nu=2.5)
            + WhiteKernel(1e-5, (1e-12, 1e-1)))

def fit_gp(train_df):
    X = train_df[FEATURES].values
    y = train_df[TARGET].values
    scaler = StandardScaler().fit(X)
    gp = GaussianProcessRegressor(kernel=build_kernel(), normalize_y=True,
                                  n_restarts_optimizer=10, random_state=42)
    gp.fit(scaler.transform(X), y)
    return gp, scaler

# ---- (A) production: same split as notebook (Stage1+Stage2, 80% train) ----
X_all, y_all = df[FEATURES].values, df[TARGET].values
stage_all = (df["batch_id"] == 55).astype(int).values
X_tr, X_te, y_tr, y_te, stg_tr, stg_te = train_test_split(
    X_all, y_all, stage_all, test_size=0.20, random_state=42)
scaler_A = StandardScaler().fit(X_tr)
gp_A = GaussianProcessRegressor(kernel=build_kernel(), normalize_y=True,
                                n_restarts_optimizer=10, random_state=42)
gp_A.fit(scaler_A.transform(X_tr), y_tr)

# ---- (B) ablation: Stage 1 ONLY (drop batch_id 55) ----
df_s1 = df[df["batch_id"] != 55].copy()
# keep an 80% train split on Stage-1 only so train size is comparable
s1_tr = df_s1.sample(frac=0.80, random_state=42)
gp_B, scaler_B = fit_gp(s1_tr)

# ---- operational moment sweep, identical RNG for both ----
LOAD_MU, LOAD_SD = 20_000.0, 6_000.0
THICK_MU, THICK_SD = 0.006, 0.0003
STR_MU, STR_SD = 1.0, 0.05
N = 50_000

def op_moments(gp, scaler):
    rng = np.random.default_rng(123)  # same seed as notebook cell 57
    load  = rng.normal(LOAD_MU, LOAD_SD, N)
    thick = rng.normal(THICK_MU, THICK_SD, N)
    strg  = rng.normal(STR_MU, STR_SD, N)
    X = scaler.transform(np.column_stack([load, thick, strg]))
    h = gp.predict(X)
    return float(h.mean()), float(h.std())

muA, sdA = op_moments(gp_A, scaler_A)
muB, sdB = op_moments(gp_B, scaler_B)
covA, covB = sdA/muA, sdB/muB

print("="*64)
print("OPERATIONAL HSNMTCRT MOMENTS (the only GP->tail channel)")
print(f"  (A) tail-enriched GP : mu_op={muA:.4f}  sigma_op={sdA:.4f}  CoV={covA:.4f}")
print(f"  (B) Stage-1-only GP  : mu_op={muB:.4f}  sigma_op={sdB:.4f}  CoV={covB:.4f}")
print(f"  delta CoV (B-A)      : {covB-covA:+.4f}  ({100*(covB-covA)/covA:+.2f}% rel)")
print("="*64)

# ---- propagate to Gamma calibration + crossing/failure rate ----
TARGET_E_ST, S_0, T = 0.70, 0.05, 19
HSN_SD = 0.10

def gamma_tail(cov_op, seed=42):
    mu_d = (TARGET_E_ST - S_0)/T
    sig_d = cov_op*mu_d
    alpha = (mu_d/sig_d)**2
    beta  = mu_d/sig_d**2
    rng = np.random.default_rng(seed)
    inc = rng.gamma(alpha, 1.0/beta, size=(N, T))
    S = np.concatenate([np.full((N,1), S_0), S_0 + np.cumsum(inc, axis=1)], axis=1)
    # how many paths EVER cross 1.0 (damage tail)
    ever_cross = (S[:,1:] >= 1.0).any(axis=1).mean()
    # expected catastrophic failures: per-weekend p_fail = Phi((s-1)/HSN_SD)
    pf = scipy_norm.cdf((S[:,1:] - 1.0)/HSN_SD)
    # prob a path has at least one failure (independent weekend draws)
    p_no_fail_path = np.prod(1.0 - pf, axis=1)
    exp_fail_rate = (1.0 - p_no_fail_path).mean()
    return alpha, beta, ever_cross, exp_fail_rate

aA, bA, crossA, failA = gamma_tail(covA)
aB, bB, crossB, failB = gamma_tail(covB)
print("GAMMA DAMAGE-TAIL CONSEQUENCES")
print(f"  (A) tail-enriched : alpha={aA:.3f} beta={bA:.2f}  "
      f"P(ever cross 1.0)={crossA*100:.3f}%  P(>=1 failure)={failA*100:.3f}%")
print(f"  (B) Stage-1-only  : alpha={aB:.3f} beta={bB:.2f}  "
      f"P(ever cross 1.0)={crossB*100:.3f}%  P(>=1 failure)={failB*100:.3f}%")
print("="*64)
print("GBM check: calibration uses NO GP output -> tail IDENTICAL by construction.")
