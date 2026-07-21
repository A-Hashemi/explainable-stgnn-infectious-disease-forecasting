# Reproducibility guide

## Experimental settings represented in the code

- Historical input window: 14 days
- Forecast horizons: 3, 7, 14, and 21 days
- Neural-model seeds: 0, 1, and 2
- Offline split: chronological 70% training, 10% validation, and 20% held-out test
- Online protocol: prequential predict-before-update with causal expanding-window normalization
- Adaptive-gate regularization: `2e-5`
- Evaluation aggregation: complete calendar-week sums ending on Sunday

## Script map

### Offline models

| Task | Script |
|---|---|
| Train STGCN | `offline/train_stgcn.py` |
| Train STGCN-AG | `offline/train_stgcn_ag.py` |
| Train STGAT | `offline/train_stgat.py` |
| Train STGAT-AG | `offline/train_stgat_ag.py` |
| Train LSTM | `offline/train_lstm.py` |
| Train RF/XGBoost | `offline/train_ml_baselines.py` |
| Train Graph WaveNet-Fixed | `offline/train_graph_wavenet.py` |
| Train SGP | `offline/train_sgp.py` |
| Train MSGNN | `offline/train_msgnn.py` |
| Evaluate models | `offline/evaluate_*.py` |
| Standard comparison plots | `offline/plot_standard_comparison.py` |
| Advanced-model table and plots | `offline/plot_advanced_comparison.py` |
| Local STGCN-AG explanation | `offline/explain_stgcn_ag.py` |

### Online models

| Task | Script |
|---|---|
| Train STGCN | `online/train_stgcn.py` |
| Train STGCN-AG | `online/train_stgcn_ag.py` |
| Train STGAT | `online/train_stgat.py` |
| Train STGAT-AG | `online/train_stgat_ag.py` |
| Train LSTM | `online/train_lstm.py` |
| Train RF/XGBoost | `online/train_ml_baselines.py` |
| Evaluate models | `online/evaluate_*.py` |
| Online comparison plots | `online/plot_comparison.py` |
| Online local explanation utility | `online/explain_stgcn.py` |

The training and evaluation scripts write checkpoints and derived CSV/figure files to the current working directory. Run all commands from the repository root so that downstream scripts find the expected outputs.

## Runtime validation

The repository can be syntax-checked without access to the restricted data:

```bash
python scripts/check_setup.py --skip-imports
```

A complete numerical reproduction requires the data files listed in `data/README.md` and sufficient memory/GPU resources for the full DeSO graph.
