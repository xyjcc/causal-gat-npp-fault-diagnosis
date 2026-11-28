# Normalized Simulation Database

Normalized transient simulation data for five typical NPP accidents:
**LOCA, SGTR, SBO, MFLB, SLB** (1,187 CSV files, one CSV per transient).

## File layout

```
data/
├── LOCA/   # e.g. 1finalLOCA1.csv
├── SGTR/
├── SBO/
├── MFLB/
└── SLB/
```

## CSV format

- **Columns** (25): `Time` (unscaled) + 24 monitored plant parameters
  (`core_power`, `SG_power`, `SG1PriFlow`, ..., `przWtTemp`).
- **Rows**: row 1 = steady state, following rows = accident transient.

## Normalization scheme

Per-parameter z-score computed against the **steady-state statistics of
the whole database**:

1. For each of the 24 parameters, the mean `mu` and standard deviation
   `sigma` are estimated from the steady-state row (row 1) of all 1,187
   files;
2. Every value is transformed as `x_norm = (x - mu) / max(sigma, 0.01*|mu|, 1e-6)`;
   the floor prevents division blow-up for nearly constant parameters;
3. Values are clipped to `[-20, 20]` and rounded to 6 decimals;
4. The `Time` column is kept unscaled.

After normalization, `0` corresponds to the nominal (steady-state) level;
positive/negative values denote deviations from nominal in the respective
direction. Large transients (e.g. core power during LOCA) saturate at the
clip bound `-20`, which encodes the magnitude of the deviation.

## Usage

- Stage 1 (`causal_discovery/pcmci_causal_graph.py`): point `DATA_ROOT`
  to this folder and `ACCIDENT_TYPES` to the five folder names.
- Stage 2 (`classification/causal_gat_classifier.py`): derive the
  classifier input files (steady state + 5 transient rows per CSV) from
  these transients.
