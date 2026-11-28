# Causal-GAT: Causal-Constrained Graph Attention Network for NPP Fault Diagnosis

Source code for the paper:

> **Graph Attention Network for Nuclear Power Plant Fault Diagnosis Constrained by State-Parameter Causal Graphs**

The repository contains two stages of the proposed method:

1. **Causal graph construction** — building accident-specific state-parameter causal graphs from transient time-series data with SHAP-based variable ranking and PCMCI causal discovery ([Tigramite](https://github.com/jakobrunge/tigramite)).
2. **Causal-constrained classification** — a two-layer graph attention network (PyTorch Geometric) whose message-passing topology is constrained by the causal graph, for 5-way accident diagnosis: LOCA, SGTR, SBO, MFLB, SLB.

## Repository Layout

```
├── causal_discovery/
│   └── pcmci_causal_graph.py     # Stage 1: SHAP ranking + adaptive window + PCMCI + stable-edge selection
└── classification/
    └── causal_gat_classifier.py  # Stage 2: CausalGAT model, training, evaluation, robustness tests
```

## Method Overview

- **State-parameter causal graph**: each of the 24 monitored plant parameters is a graph node; edges come from the union of accident-specific causal relations discovered by PCMCI over transient windows.
- **Graph attention with causal constraints**: node features are short time series of each parameter; two GAT layers propagate information only along causally plausible edges, which acts as an inductive bias against overfitting.
- **Ablation baselines**: `graph_mode='full'` (fully connected) and `graph_mode='none'` (self-loops only) are provided for the fair comparison reported in the paper.

## Requirements

- Python 3.9+
- PyTorch 1.13+ / PyTorch Geometric (install following the [official guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) to match your CUDA version)
- Tigramite 4.x
- See `requirements.txt` for the full list.

```bash
pip install -r requirements.txt
```

## Data Format

Both scripts expect one folder per accident type, with one CSV per transient:

```
DATA_ROOT/
├── LOCA/        # or accident1 ... accident5 for the discovery stage
│   ├── sample_001.csv
│   └── ...
├── SGTR/
├── SBO/
├── MFLB/
└── SLB/
```

- Each CSV: **first row = steady state**, next `TIME_STEPS` (= 5) rows = accident transient.
- Columns: the 24 monitored parameters (see `classification/causal_gat_classifier.py` → `NuclearFeatures.CSV_TO_FEATURE`).

## Usage

```bash
# Stage 1: causal graph discovery (edit DATA_ROOT / ACCIDENT_TYPES at the top of the file first)
python causal_discovery/pcmci_causal_graph.py

# Stage 2: train / evaluate the three configurations (edit DATA_ROOT in train_and_save_model first)
python classification/causal_gat_classifier.py
```

Stage 2 trains the three configurations in sequence (Causal-Bi, Fully Connected, Self-loops) and saves per-run model weights (`*.pth`), training curves and confusion matrices as PNG.

## Citation

If you use this code, please cite the paper (citation entry to be added upon publication).

## License

This project is released under the [MIT License](LICENSE).
