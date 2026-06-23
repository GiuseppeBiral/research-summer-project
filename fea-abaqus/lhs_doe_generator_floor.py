"""
LHS DoE generator for the 2017 F1 flat-floor composite panel.

All units SI. load_Pa is the magnitude of uniform pressure (positive in
the CSV; the runner applies it as NEGATIVE -- downforce on the top
surface of the panel).

Produces:
  floor_batch_1.csv ... floor_batch_10.csv  -- 100 rows each, full DoE
  floor_smoke.csv                           -- 3 rows for pipeline test
  floor_pilot.csv                           -- 20 rows for convergence pilot
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SEED      = 42
N_SAMPLES = 1000
N_BATCHES = 10
N_PILOT   = 20

# DoE centred at 6 kPa (user instruction). std=1000 Pa gives +/-3sigma
# = [3000, 9000] Pa, which brackets the macro's tested -4000 Pa baseline.
VARIABLES = [
    ("load_Pa",             20000.0,  6000.0),    # downforce magnitude [Pa]
    ("thickness_m",             0.006,    0.0003), # total laminate thickness [m]
    ("strength_multiplier",     1.0,     0.05),   # dimensionless
]
# ----------------------------------------------------------------------


def generate_lhs_unit_cube(n, d, seed):
    return LatinHypercube(d=d, scramble=True, seed=seed).random(n=n)


def apply_normal_quantile_transform(u, variables):
    samples = np.empty_like(u)
    for j, (_, mu, sigma) in enumerate(variables):
        samples[:, j] = norm.ppf(u[:, j], loc=mu, scale=sigma)
    return samples


def build_dataframe(samples, variables):
    cols = [name for name, _, _ in variables]
    df = pd.DataFrame(samples, columns=cols)
    df.insert(0, "sample_id", range(1, len(df) + 1))
    return df


def export_batches(df, n_batches):
    rows = len(df) // n_batches
    for i in range(n_batches):
        chunk = df.iloc[i * rows:(i + 1) * rows].copy()
        chunk.insert(1, "batch_id", i + 1)
        chunk.to_csv("floor_batch_%d.csv" % (i + 1), index=False)
        print("  floor_batch_%d.csv   sample_ids %d-%d"
              % (i + 1, i * rows + 1, (i + 1) * rows))


def export_smoke(df, variables):
    load_col = variables[0][0]
    picks = [df[load_col].idxmin(),
             (df[load_col] - df[load_col].median()).abs().idxmin(),
             df[load_col].idxmax()]
    smoke = df.loc[picks].copy()
    smoke["sample_id"] = [9001, 9002, 9003]
    smoke.insert(1, "batch_id", 0)
    smoke.to_csv("floor_smoke.csv", index=False)
    print("  floor_smoke.csv   3 rows (lowest / median / highest load)")


def export_pilot(df, variables, n_pilot):
    load_col = variables[0][0]
    df_sorted = df.sort_values(load_col).reset_index(drop=True)
    idx = [int(round(i * (len(df_sorted) - 1) / (n_pilot - 1)))
           for i in range(n_pilot)]
    pilot = df_sorted.iloc[idx].copy()
    pilot["sample_id"] = list(range(8001, 8001 + n_pilot))
    pilot.insert(1, "batch_id", 99)
    pilot.to_csv("floor_pilot.csv", index=False)
    print("  floor_pilot.csv   %d rows spanning the load range" % n_pilot)


def print_summary(df, variables):
    print("\n-- Floor DoE Marginal Statistics -------------------------------")
    for name, mu, sigma in variables:
        c = df[name]
        print("  %-22s target mu=%-10.5g sigma=%-10.5g"
              % (name, mu, sigma))
        print("  %-22s actual mu=%-10.5g sigma=%-10.5g"
              % ("", c.mean(), c.std()))
    print("----------------------------------------------------------------\n")


if __name__ == "__main__":
    print("Generating %d LHS samples (seed=%d) for the F1 floor panel...\n"
          % (N_SAMPLES, SEED))
    u       = generate_lhs_unit_cube(N_SAMPLES, len(VARIABLES), SEED)
    samples = apply_normal_quantile_transform(u, VARIABLES)
    df      = build_dataframe(samples, VARIABLES)

    print_summary(df, VARIABLES)

    print("Writing 10 batch files:")
    export_batches(df, N_BATCHES)
    print("Writing smoke + pilot files:")
    export_smoke(df, VARIABLES)
    export_pilot(df, VARIABLES, N_PILOT)

    print("\nSuggested workflow:")
    print("  1. Smoke (3 rows)  -> confirm sign + pipeline.")
    print("  2. Pilot (20 rows) -> confirm convergence rate >= 98%%.")
    print("  3. PC-A -> floor_batch_1..5.csv   (sample_ids 1-500)")
    print("     PC-B -> floor_batch_6..10.csv  (sample_ids 501-1000)")
    print("\nDone. SEED=%d -- record this in your project notebook." % SEED)
