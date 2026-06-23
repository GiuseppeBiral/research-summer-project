"""
Tail-focused enrichment generator for the F1 flat-floor DoE.

Augments the primary LHS (N=1000, Normal marginals centred at the
operational distribution) with a second-stage adaptive batch (N=100,
UNIFORM marginals over a tightened input window covering the
decision-relevant failure-onset region).

Methodology: two-stage adaptive sequential design (Jones, Schonlau &
Welch 1998). The primary DoE characterises the average response
envelope; the augmentation strengthens the Gaussian Process surrogate
near the optimal stopping boundary by densely sampling the region where
HSN_MTCRT crosses 0.7 -- 1.0.

This does NOT defeat the LHS guarantee on the primary DoE: it is an
independent complementary design. The augmentation does NOT bias the
Phase 2 Monte Carlo because the MC will draw operational loads from the
original Normal distribution; the augmentation only sharpens the GP's
predictions in the rare-event region the MC may visit.

Output: floor_augment.csv (100 rows, sample_ids 5001-5100, batch_id=55).
"""

import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SEED      = 100        # different from primary DoE seed (42)
N         = 100
BATCH_ID  = 55         # tail-enrichment marker (not 1..10, not 99 pilot)

# Tail window. Chosen from the ceiling-finder + the primary DoE:
#  - load: upper-pressure regime that reliably produces HSN > 0.5
#  - thickness: lower half of operational range (thinner = higher index)
#  - strength_multiplier: lower half (weaker = higher index)
# UNIFORM marginals (not Normal) -- we deliberately oversample the tail.
LOAD_LO,      LOAD_HI      = 25000.0, 45000.0    # Pa
THICKNESS_LO, THICKNESS_HI = 0.0049,  0.0061     # m
STRENGTH_LO,  STRENGTH_HI  = 0.85,    1.05       # dimensionless
# ----------------------------------------------------------------------


def main():
    sampler = LatinHypercube(d=3, scramble=True, seed=SEED)
    u = sampler.random(n=N)   # uniform [0,1]^3 with LHS stratification

    load      = LOAD_LO      + (LOAD_HI      - LOAD_LO)      * u[:, 0]
    thickness = THICKNESS_LO + (THICKNESS_HI - THICKNESS_LO) * u[:, 1]
    strength  = STRENGTH_LO  + (STRENGTH_HI  - STRENGTH_LO)  * u[:, 2]

    df = pd.DataFrame({
        "sample_id":            range(5001, 5001 + N),
        "batch_id":             BATCH_ID,
        "load_Pa":              load,
        "thickness_m":          thickness,
        "strength_multiplier":  strength,
    })

    print("\n-- Augmentation DoE -- UNIFORM marginals over tail window --")
    for c, lo, hi in [("load_Pa", LOAD_LO, LOAD_HI),
                      ("thickness_m", THICKNESS_LO, THICKNESS_HI),
                      ("strength_multiplier", STRENGTH_LO, STRENGTH_HI)]:
        s = df[c]
        print("  %-22s  window=[%.5g, %.5g]  actual range=[%.5g, %.5g]"
              % (c, lo, hi, s.min(), s.max()))
    print()
    df.to_csv("floor_augment.csv", index=False)
    print("Wrote floor_augment.csv (N=%d, sample_ids 5001-5100, batch_id=%d)"
          % (N, BATCH_ID))
    print("Seed=%d -- record this in the project notebook." % SEED)


if __name__ == "__main__":
    main()
