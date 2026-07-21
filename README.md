# Explainable spatiotemporal graph learning for infectious disease forecasting

This repository contains the model-training, evaluation, comparison, and explainability code associated with the manuscript **“Explainable spatiotemporal graph learning for early identification of localized infectious disease risk.”** The study uses fine-grained Swedish Demographic Statistical Areas (DeSO) and evaluates forecasting under both offline and online learning protocols.

## Models

The repository includes:

- STGCN and STGCN with adaptive gating (STGCN-AG)
- STGAT and STGAT with adaptive gating (STGAT-AG)
- LSTM, Random Forest, and XGBoost baselines
- Graph WaveNet with fixed geographic support, SGP, and MSGNN advanced baselines
- Gradient-based temporal, static, and spatial sensitivity analyses

## Repository structure

```text
.
├── offline/       # Chronological train-validation-test experiments
├── online/        # Prequential predict-before-update experiments
├── data/          # Local data files (not tracked by Git)
├── docs/          # Reproducibility and script map
├── scripts/       # Repository validation utilities
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python 3.10 or 3.11 is recommended. A GPU is strongly recommended for the full graph-neural-network experiments.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA acceleration, install the PyTorch build appropriate for the system's CUDA version before or instead of the generic `torch` requirement.

## Data preparation

The study data are not distributed here because part of the dataset is derived from restricted Swedish national registers and the SWECOV project. Place the five required input files in `data/` using the exact filenames documented in [`data/README.md`](data/README.md).

## Check the repository

```bash
python scripts/check_setup.py
```

The command checks Python syntax, installed dependencies, and the expected data filenames. Missing study data are reported but do not prevent a source-only syntax check.

## Run the offline experiments

Run commands from the repository root. The following order trains the primary models and baselines:

```bash
python offline/train_stgcn.py
python offline/train_stgcn_ag.py
python offline/train_stgat.py
python offline/train_stgat_ag.py
python offline/train_lstm.py
python offline/train_ml_baselines.py
```

Advanced offline baselines:

```bash
python offline/train_graph_wavenet.py
python offline/train_sgp.py
python offline/train_msgnn.py
```

Evaluation scripts:

```bash
python offline/evaluate_stgcn.py
python offline/evaluate_stgcn_ag.py
python offline/evaluate_stgat.py
python offline/evaluate_stgat_ag.py
python offline/evaluate_lstm.py
python offline/evaluate_graph_wavenet.py
python offline/evaluate_sgp.py
python offline/evaluate_msgnn.py
```

Comparison and explainability outputs:

```bash
python offline/plot_standard_comparison.py
python offline/plot_advanced_comparison.py
python offline/explain_stgcn_ag.py
```

## Run the online experiments

```bash
python online/train_stgcn.py
python online/train_stgcn_ag.py
python online/train_stgat.py
python online/train_stgat_ag.py
python online/train_lstm.py
python online/train_ml_baselines.py
```

Then evaluate and compare:

```bash
python online/evaluate_stgcn.py
python online/evaluate_stgcn_ag.py
python online/evaluate_stgat.py
python online/evaluate_stgat_ag.py
python online/evaluate_lstm.py
python online/plot_comparison.py
```

## Configuration

The manuscript settings are defined near the beginning or in the main entry point of each script. Key shared settings are:

- 14-day historical input window
- 3-, 7-, 14-, and 21-day forecasting horizons
- random seeds 0, 1, and 2 for neural-model experiments
- gate regularization coefficient `2e-5`
- daily forecasting with weekly-sum evaluation

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the detailed script map.

## Outputs and large files

Checkpoints, predictions, cached embeddings, metrics, maps, and figures are intentionally ignored by Git through `.gitignore`. This avoids committing restricted data derivatives and large generated files. Archive approved outputs separately when needed for reproducibility.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Update the file with the article DOI and final bibliographic details after publication.

## License

The source code is released under the [MIT License](LICENSE). The license applies to the code only and does not grant access to or permission to redistribute the underlying study data.
