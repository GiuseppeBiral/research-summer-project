# Real-Options Pricing of a Formula 1 Floor-Replacement Decision

A self-directed summer research project that prices the timing of a Formula 1 composite
floor replacement as an American-style optimal-stopping problem, combining
cumulative-damage modelling (reliability engineering) with American-option pricing
(quantitative finance).

**Headline finding:** when a stochastic model is carried between fields, the *calibration
timescale* governs the answer far more than the choice of process. An apparent ~290× gap
between the two disciplinary defaults collapses to ~1.23× once both are calibrated on the
same terminal timescale, giving a convention-corrected option value of about **£62k–£76k
per season**. Full write-up in `paper/`.

## Pipeline

`Abaqus FEA (1100 runs) -> Gaussian-process surrogate -> Longstaff-Schwartz pricing`

## Structure

```
fea-abaqus/   Phase-1 finite-element pipeline (runs inside Abaqus/CAE)
analysis/     Phase-2 analysis, robustness checks, plotting (standard Python)
data/         floor_results_combined.csv  (the 1100-run FEA dataset)
paper/        the final PDF
```

## Running

Phase 1 (FEA) runs in Abaqus' own interpreter:
`abaqus cae noGUI=abaqus_floor_runner.py -- <batch>.csv`

Phase 2 (analysis) is standard Python:
```
pip install -r requirements.txt
python analysis/verify_lsm.py        # validates the pricing engine vs Black-Scholes
python analysis/decompose_check.py   # reproduces the headline decomposition
```

Note: the analysis scripts read `floor_results_combined.csv` by bare filename, so run them
from a directory containing it (provided in `data/`).

## Reproducibility

All stochastic stages seed their generators explicitly, so every reported number is
reproducible end to end. `verify_lsm.py` and `decompose_check.py` independently re-derive
the two most load-bearing results.

Giuseppe Biral
