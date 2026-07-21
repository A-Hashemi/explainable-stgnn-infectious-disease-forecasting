from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from torch_geometric.nn import GATConv

from data_loading import load_dynamic_features, load_static_features


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEEDS = [0, 1, 2]
PRED_HORIZONS = [3, 7, 14, 21]

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
DESO_NODES_CSV = str(DATA_DIR / "deso_nodes.csv")
EDGE_INDEX_NPY = str(DATA_DIR / "edge_index.npy")
GEOJSON_PATH = str(DATA_DIR / "DeSO_2025_fixed.geojson")

TIME_COL = "date"
DESO_COL = "DeSO"
MODEL_PREFIX = "1_stgat_ag"

# Weekly evaluation settings used for the manuscript metrics.
# "sum" corresponds to weekly incidence. Keep this identical for all models.
WEEKLY_AGGREGATION = "sum"  # Allowed: "sum" or "mean".
WEEKLY_RULE = "W-SUN"       # Calendar weeks ending on Sunday.
REQUIRE_COMPLETE_WEEKS = True

# Plotting a random subset avoids rendering millions of scatter points.
MAX_SCATTER_POINTS = 100_000


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# STGAT-AG architecture: must exactly match the training script
# ---------------------------------------------------------------------
class STGAT_AG(nn.Module):
    """
    Adaptive-gated counterpart of the STGAT baseline.

    This definition must remain identical to the architecture used by
    ``offline_stgat_ag_corrected.py``.
    """

    def __init__(
        self,
        dyn_in_dim: int,
        static_in_dim: int,
        gat_hidden: int = 64,
        gat_heads: int = 2,
        temporal_hidden: int = 64,
        out_hidden: int = 64,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        self.in_dim = dyn_in_dim + static_in_dim
        self.spatial_dim = gat_hidden * gat_heads

        # Same graph-attention encoder as the non-gated STGAT baseline.
        self.gat1 = GATConv(
            in_channels=self.in_dim,
            out_channels=gat_hidden,
            heads=gat_heads,
            concat=True,
            dropout=dropout,
        )
        self.gat2 = GATConv(
            in_channels=self.spatial_dim,
            out_channels=self.spatial_dim,
            heads=1,
            concat=False,
            dropout=dropout,
        )

        self.norm = nn.LayerNorm(self.spatial_dim)
        self.dropout = nn.Dropout(dropout)

        # Same shared GRU used before and after adaptive gating.
        self.gru = nn.GRU(
            input_size=self.spatial_dim,
            hidden_size=temporal_hidden,
            batch_first=True,
        )

        # The only architectural addition relative to STGAT.
        self.st_gate = nn.Sequential(
            nn.Linear(
                self.spatial_dim + temporal_hidden,
                self.spatial_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                self.spatial_dim,
                self.spatial_dim,
            ),
            nn.Sigmoid(),
        )

        # Same prediction head as the non-gated STGAT baseline.
        self.fc_out = nn.Sequential(
            nn.Linear(temporal_hidden, out_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_hidden, 1),
        )

        # Updated on each forward pass; shape [N, L, spatial_dim].
        self.latest_gates: Optional[torch.Tensor] = None

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq:
            Dynamic features with shape [L, N, F_dyn].
        x_static:
            Static node features with shape [N, F_static].
        edge_index:
            Graph connectivity with shape [2, E].

        Returns
        -------
        torch.Tensor
            Node-level predictions with shape [N].
        """
        input_len, _, _ = x_seq.shape

        # Repeat static node features across the input window and concatenate
        # them with the dynamic features.
        x_static_rep = x_static.unsqueeze(0).expand(input_len, -1, -1)
        x = torch.cat([x_seq, x_static_rep], dim=-1)

        # Spatial graph-attention encoding at each input lag.
        gat_outputs: List[torch.Tensor] = []
        for t in range(input_len):
            x_t = torch.relu(self.gat1(x[t], edge_index))
            x_t = torch.relu(self.gat2(x_t, edge_index))
            x_t = self.norm(x_t)
            x_t = self.dropout(x_t)
            gat_outputs.append(x_t)

        # [L, N, H] -> [N, L, H]
        gat_seq = torch.stack(gat_outputs, dim=0).permute(1, 0, 2)

        # First temporal pass supplies the evolving temporal context used
        # to condition the adaptive gate.
        temporal_context, _ = self.gru(gat_seq)

        gate_values: List[torch.Tensor] = []
        gated_values: List[torch.Tensor] = []

        for t in range(input_len):
            spatial_t = gat_seq[:, t, :]
            temporal_t = temporal_context[:, t, :]

            gate_t = self.st_gate(
                torch.cat([spatial_t, temporal_t], dim=-1)
            )
            gated_t = spatial_t + gate_t * spatial_t

            gate_values.append(gate_t)
            gated_values.append(gated_t)

        # [N, L, H]
        self.latest_gates = torch.stack(gate_values, dim=1)
        gated_seq = torch.stack(gated_values, dim=1)

        # Second temporal pass processes the adaptively modulated sequence
        # using the same shared GRU module.
        gru_out2, _ = self.gru(gated_seq)
        h_last = gru_out2[:, -1, :]

        return self.fc_out(h_last).squeeze(-1)


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------
def load_checkpoint(path: Path, device: torch.device) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(path, map_location=device)

    required_keys = {
        "model_state_dict",
        "dyn_mean",
        "dyn_std",
        "static_mean",
        "static_std",
        "target_feature_name",
        "input_len",
        "pred_horizon",
        "t_train_end",
        "t_val_end",
    }
    missing = sorted(required_keys.difference(checkpoint.keys()))
    if missing:
        raise KeyError(
            "Checkpoint is missing required fields: " + ", ".join(missing)
        )

    return checkpoint


def validate_checkpoint_against_data(
    checkpoint: Dict,
    X_dyn: np.ndarray,
    dyn_cols: Iterable[str],
    X_static: np.ndarray,
    static_cols: Iterable[str],
    expected_horizon: int,
) -> None:
    if int(checkpoint["pred_horizon"]) != int(expected_horizon):
        raise ValueError(
            "Checkpoint horizon does not match the requested horizon: "
            f"{checkpoint['pred_horizon']} != {expected_horizon}."
        )

    if "model_name" in checkpoint and checkpoint["model_name"] != "STGAT-AG":
        raise ValueError(
            f"Expected an STGAT-AG checkpoint, found {checkpoint['model_name']!r}."
        )

    if "num_nodes" in checkpoint and int(checkpoint["num_nodes"]) != X_dyn.shape[1]:
        raise ValueError(
            "Node count does not match checkpoint: "
            f"{X_dyn.shape[1]} != {checkpoint['num_nodes']}."
        )

    if (
        "num_dynamic_features" in checkpoint
        and int(checkpoint["num_dynamic_features"]) != X_dyn.shape[2]
    ):
        raise ValueError("Dynamic feature count does not match checkpoint.")

    if (
        "num_static_features" in checkpoint
        and int(checkpoint["num_static_features"]) != X_static.shape[1]
    ):
        raise ValueError("Static feature count does not match checkpoint.")

    saved_dyn_cols = checkpoint.get("dynamic_feature_names")
    if saved_dyn_cols is not None and list(saved_dyn_cols) != list(dyn_cols):
        raise ValueError("Dynamic feature names/order do not match checkpoint.")

    saved_static_cols = checkpoint.get("static_feature_names")
    if saved_static_cols is not None and list(saved_static_cols) != list(static_cols):
        raise ValueError("Static feature names/order do not match checkpoint.")


def phase_from_target_index(
    target_index: int,
    t_train_end: int,
    t_val_end: int,
) -> str:
    if target_index < t_train_end:
        return "train"
    if target_index < t_val_end:
        return "validation"
    return "test"


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) < 2 or np.allclose(y_true, y_true[0]):
        return float("nan")
    return float(r2_score(y_true, y_pred))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have identical shapes.")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty array.")

    error = y_pred - y_true
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "R2": safe_r2(y_true, y_pred),
        "N_samples": int(y_true.size),
    }


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)

    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and (precision + recall) > 0
        else float("nan")
    )
    accuracy = (tp + tn) / max(1, tp + fp + fn + tn)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Accuracy": float(accuracy),
    }


# ---------------------------------------------------------------------
# Prediction generation
# ---------------------------------------------------------------------
def generate_daily_predictions(
    model: nn.Module,
    X_dyn: np.ndarray,
    X_dyn_norm: np.ndarray,
    X_static_norm: np.ndarray,
    edge_index: np.ndarray,
    times: Iterable,
    deso_list: np.ndarray,
    target_idx: int,
    target_mean: float,
    target_std: float,
    input_len: int,
    pred_horizon: int,
    t_train_end: int,
    t_val_end: int,
    device: torch.device,
    hotspot_abs_threshold: Optional[float],
    hotspot_topk_value: Optional[float],
) -> pd.DataFrame:
    model.eval()

    X_dyn_norm_t = torch.as_tensor(
        X_dyn_norm,
        dtype=torch.float32,
        device=device,
    )
    X_static_norm_t = torch.as_tensor(
        X_static_norm,
        dtype=torch.float32,
        device=device,
    )
    edge_index_t = torch.as_tensor(
        edge_index,
        dtype=torch.long,
        device=device,
    )

    times = pd.to_datetime(np.asarray(times))
    total_time = X_dyn.shape[0]
    max_start = total_time - input_len - pred_horizon + 1

    chunks: List[pd.DataFrame] = []

    with torch.inference_mode():
        for start_index in range(max_start):
            target_index = start_index + input_len + pred_horizon - 1
            phase = phase_from_target_index(
                target_index,
                t_train_end,
                t_val_end,
            )

            x_seq = X_dyn_norm_t[start_index : start_index + input_len]
            y_pred_norm = model(x_seq, X_static_norm_t, edge_index_t)
            y_pred = y_pred_norm.detach().cpu().numpy() * target_std + target_mean
            y_true = X_dyn[target_index, :, target_idx]

            chunk = pd.DataFrame(
                {
                    "time": np.repeat(times[target_index], len(deso_list)),
                    "target_index": np.repeat(target_index, len(deso_list)),
                    "phase": np.repeat(phase, len(deso_list)),
                    DESO_COL: deso_list,
                    "y_true": y_true.astype(float),
                    "y_pred": y_pred.astype(float),
                }
            )

            if hotspot_abs_threshold is not None and np.isfinite(hotspot_abs_threshold):
                chunk["hotspot_true_abs"] = chunk["y_true"] >= hotspot_abs_threshold
                chunk["hotspot_pred_abs"] = chunk["y_pred"] >= hotspot_abs_threshold

            if hotspot_topk_value is not None and np.isfinite(hotspot_topk_value):
                chunk["hotspot_true_topk"] = chunk["y_true"] >= hotspot_topk_value
                chunk["hotspot_pred_topk"] = chunk["y_pred"] >= hotspot_topk_value

            chunks.append(chunk)

    if not chunks:
        raise RuntimeError("No valid prediction windows were generated.")

    pred_df = pd.concat(chunks, ignore_index=True)
    pred_df["time"] = pd.to_datetime(pred_df["time"])
    return pred_df


# ---------------------------------------------------------------------
# Weekly aggregation and metrics
# ---------------------------------------------------------------------
def aggregate_weekly_predictions(
    daily_predictions: pd.DataFrame,
    aggregation: str,
    weekly_rule: str,
    require_complete_weeks: bool,
) -> pd.DataFrame:
    if aggregation not in {"sum", "mean"}:
        raise ValueError("WEEKLY_AGGREGATION must be either 'sum' or 'mean'.")

    df = daily_predictions.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["week_start"] = df["time"].dt.to_period(weekly_rule).dt.start_time

    grouped = (
        df.groupby(["phase", DESO_COL, "week_start"], as_index=False)
        .agg(
            y_true=("y_true", aggregation),
            y_pred=("y_pred", aggregation),
            n_days=("time", "nunique"),
        )
    )

    if require_complete_weeks:
        grouped = grouped[grouped["n_days"] == 7].copy()

    if grouped.empty:
        raise RuntimeError(
            "Weekly aggregation produced no rows. Check the weekly rule and "
            "complete-week requirement."
        )

    grouped["week_end"] = grouped["week_start"] + pd.Timedelta(days=6)
    return grouped.reset_index(drop=True)


def compute_micro_metrics(
    prediction_df: pd.DataFrame,
    seed: int,
    pred_horizon: int,
    resolution: str,
) -> pd.DataFrame:
    rows: List[Dict] = []

    for phase in ["train", "validation", "test"]:
        phase_df = prediction_df[prediction_df["phase"] == phase]
        if phase_df.empty:
            continue

        metrics = regression_metrics(
            phase_df["y_true"].to_numpy(),
            phase_df["y_pred"].to_numpy(),
        )
        rows.append(
            {
                "model": "STGAT-AG",
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": phase,
                **metrics,
            }
        )

    return pd.DataFrame(rows)


def compute_deso_and_macro_metrics(
    prediction_df: pd.DataFrame,
    seed: int,
    pred_horizon: int,
    resolution: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    per_deso_rows: List[Dict] = []
    macro_rows: List[Dict] = []

    for phase in ["train", "validation", "test"]:
        phase_df = prediction_df[prediction_df["phase"] == phase]
        if phase_df.empty:
            continue

        phase_deso_metrics: List[Dict] = []
        for deso, group in phase_df.groupby(DESO_COL, sort=False):
            metrics = regression_metrics(
                group["y_true"].to_numpy(),
                group["y_pred"].to_numpy(),
            )
            row = {
                "model": "STGAT-AG",
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": phase,
                DESO_COL: deso,
                **metrics,
            }
            per_deso_rows.append(row)
            phase_deso_metrics.append(row)

        if phase_deso_metrics:
            macro_rows.append(
                {
                    "model": "STGAT-AG",
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "resolution": resolution,
                    "phase": phase,
                    "RMSE_macro": float(
                        np.nanmean([row["RMSE"] for row in phase_deso_metrics])
                    ),
                    "MAE_macro": float(
                        np.nanmean([row["MAE"] for row in phase_deso_metrics])
                    ),
                    "R2_macro": float(
                        np.nanmean([row["R2"] for row in phase_deso_metrics])
                    ),
                    "N_desos": len(phase_deso_metrics),
                }
            )

    return pd.DataFrame(per_deso_rows), pd.DataFrame(macro_rows)


def compute_hotspot_metrics(
    daily_predictions: pd.DataFrame,
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    rows: List[Dict] = []

    definitions = {
        "absolute": ("hotspot_true_abs", "hotspot_pred_abs"),
        "training_percentile": ("hotspot_true_topk", "hotspot_pred_topk"),
    }

    for definition, (true_col, pred_col) in definitions.items():
        if true_col not in daily_predictions or pred_col not in daily_predictions:
            continue

        for phase in ["train", "validation", "test"]:
            phase_df = daily_predictions[daily_predictions["phase"] == phase]
            if phase_df.empty:
                continue

            metrics = binary_metrics(
                phase_df[true_col].to_numpy(),
                phase_df[pred_col].to_numpy(),
            )
            rows.append(
                {
                    "model": "STGAT-AG",
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "phase": phase,
                    "hotspot_definition": definition,
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------
def save_scatter_true_vs_pred(
    weekly_predictions: pd.DataFrame,
    out_file: Path,
    seed: int,
) -> None:
    plot_df = weekly_predictions.copy()
    if len(plot_df) > MAX_SCATTER_POINTS:
        plot_df = plot_df.sample(
            n=MAX_SCATTER_POINTS,
            random_state=seed,
        )

    plt.figure(figsize=(7, 7))
    for phase in ["train", "validation", "test"]:
        phase_df = plot_df[plot_df["phase"] == phase]
        if phase_df.empty:
            continue
        plt.scatter(
            phase_df["y_true"],
            phase_df["y_pred"],
            s=4,
            alpha=0.25,
            label=phase,
        )

    min_value = float(min(plot_df["y_true"].min(), plot_df["y_pred"].min()))
    max_value = float(max(plot_df["y_true"].max(), plot_df["y_pred"].max()))
    plt.plot([min_value, max_value], [min_value, max_value], "--", linewidth=1)
    plt.xlabel("Observed weekly incidence")
    plt.ylabel("Predicted weekly incidence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_daily_mean_timeseries(
    daily_predictions: pd.DataFrame,
    out_file: Path,
) -> None:
    daily = (
        daily_predictions.groupby(["phase", "time"], as_index=False)
        .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
        .sort_values("time")
    )

    plt.figure(figsize=(11, 5))
    for phase in ["train", "validation", "test"]:
        phase_df = daily[daily["phase"] == phase]
        if phase_df.empty:
            continue
        plt.plot(
            phase_df["time"],
            phase_df["y_true"],
            label=f"Observed — {phase}",
            linewidth=1.4,
        )
        plt.plot(
            phase_df["time"],
            phase_df["y_pred"],
            label=f"Predicted — {phase}",
            linewidth=1.2,
            alpha=0.8,
        )

    plt.xlabel("Date")
    plt.ylabel("Mean incidence per 100k across DeSOs")
    plt.legend(ncol=2)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_test_daily_rmse(
    daily_predictions: pd.DataFrame,
    out_file: Path,
) -> None:
    test_df = daily_predictions[daily_predictions["phase"] == "test"].copy()
    if test_df.empty:
        return

    test_df["squared_error"] = (
        test_df["y_true"] - test_df["y_pred"]
    ) ** 2
    daily_rmse = (
        test_df.groupby("time", as_index=False)["squared_error"]
        .mean()
        .rename(columns={"squared_error": "MSE"})
    )
    daily_rmse["RMSE"] = np.sqrt(daily_rmse["MSE"])

    plt.figure(figsize=(10, 5))
    plt.plot(daily_rmse["time"], daily_rmse["RMSE"], linewidth=1.5)
    plt.xlabel("Date")
    plt.ylabel("Daily RMSE across DeSOs")
    plt.title("STGAT-AG held-out test-period RMSE")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_example_test_map(
    daily_predictions: pd.DataFrame,
    geojson_path: str,
    out_file: Path,
) -> None:
    try:
        import geopandas as gpd
    except ImportError:
        print("Skipping map: geopandas is not installed.")
        return

    geojson = Path(geojson_path)
    if not geojson.exists():
        print(f"Skipping map: GeoJSON not found at {geojson}.")
        return

    test_df = daily_predictions[daily_predictions["phase"] == "test"]
    if test_df.empty:
        return

    example_time = pd.to_datetime(test_df["time"].min())
    slice_df = test_df[test_df["time"] == example_time][[DESO_COL, "y_pred"]]

    gdf = gpd.read_file(geojson)
    gdf[DESO_COL] = gdf[DESO_COL].astype(str)
    slice_df = slice_df.copy()
    slice_df[DESO_COL] = slice_df[DESO_COL].astype(str)

    map_df = gdf.merge(slice_df, on=DESO_COL, how="left")

    fig, ax = plt.subplots(figsize=(8, 10))
    map_df.plot(column="y_pred", ax=ax, legend=True)
    ax.set_title(f"STGAT-AG prediction on {example_time.date()}")
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


# ---------------------------------------------------------------------
# Main evaluation for one horizon and seed
# ---------------------------------------------------------------------
def run_evaluation(seed: int, pred_horizon: int) -> pd.DataFrame:
    set_seed(seed)
    print(
        f"\n===== Offline STGAT-AG evaluation | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    checkpoint_path = Path(
        f"./1_stgat_ag_best_model_h{pred_horizon}_seed_{seed}.pt"
    )
    output_stem = f"{MODEL_PREFIX}_h{pred_horizon}_seed_{seed}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    checkpoint = load_checkpoint(checkpoint_path, device)

    X_static, static_cols, nodes_df = load_static_features(
        STATIC_CSV,
        DESO_NODES_CSV,
        deso_col=DESO_COL,
    )
    X_dyn, dyn_cols, times = load_dynamic_features(
        dynamic_csv=DYNAMIC_CSV,
        nodes_csv=DESO_NODES_CSV,
        deso_col=DESO_COL,
        time_col=TIME_COL,
    )
    edge_index = np.load(EDGE_INDEX_NPY)

    validate_checkpoint_against_data(
        checkpoint=checkpoint,
        X_dyn=X_dyn,
        dyn_cols=dyn_cols,
        X_static=X_static,
        static_cols=static_cols,
        expected_horizon=pred_horizon,
    )

    target_feature_name = checkpoint["target_feature_name"]
    if target_feature_name not in dyn_cols:
        raise ValueError(
            f"Target feature {target_feature_name!r} was not found in dyn_cols."
        )
    target_idx = dyn_cols.index(target_feature_name)

    input_len = int(checkpoint["input_len"])
    t_train_end = int(checkpoint["t_train_end"])
    t_val_end = int(checkpoint["t_val_end"])

    total_time = X_dyn.shape[0]
    if not (0 < t_train_end < t_val_end < total_time):
        raise ValueError("Invalid split boundaries stored in checkpoint.")

    print(
        "Target-index phases | "
        f"train: < {t_train_end}, "
        f"validation: {t_train_end}-{t_val_end - 1}, "
        f"test: {t_val_end}-{total_time - 1}"
    )

    dyn_mean = np.asarray(checkpoint["dyn_mean"])
    dyn_std = np.asarray(checkpoint["dyn_std"])
    static_mean = np.asarray(checkpoint["static_mean"])
    static_std = np.asarray(checkpoint["static_std"])

    X_dyn_norm = (X_dyn - dyn_mean) / dyn_std
    X_static_norm = (X_static - static_mean) / static_std

    # Read optional architecture settings when available; otherwise use
    # the exact defaults from the corrected STGAT-AG training script.
    model = STGAT_AG(
        dyn_in_dim=X_dyn.shape[2],
        static_in_dim=X_static.shape[1],
        gat_hidden=int(checkpoint.get("gat_hidden", 64)),
        gat_heads=int(checkpoint.get("gat_heads", 2)),
        temporal_hidden=int(checkpoint.get("temporal_hidden", 64)),
        out_hidden=int(checkpoint.get("out_hidden", 64)),
        dropout=float(checkpoint.get("dropout", 0.4)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    target_mean = float(dyn_mean[0, 0, target_idx])
    target_std = float(dyn_std[0, 0, target_idx])
    deso_list = nodes_df[DESO_COL].astype(str).to_numpy()

    daily_predictions = generate_daily_predictions(
        model=model,
        X_dyn=X_dyn,
        X_dyn_norm=X_dyn_norm,
        X_static_norm=X_static_norm,
        edge_index=edge_index,
        times=times,
        deso_list=deso_list,
        target_idx=target_idx,
        target_mean=target_mean,
        target_std=target_std,
        input_len=input_len,
        pred_horizon=pred_horizon,
        t_train_end=t_train_end,
        t_val_end=t_val_end,
        device=device,
        hotspot_abs_threshold=checkpoint.get("hotspot_abs_threshold"),
        hotspot_topk_value=checkpoint.get("hotspot_topk_value"),
    )

    daily_path = Path(f"{output_stem}_daily_predictions.csv")
    daily_predictions.to_csv(daily_path, index=False)
    print(f"Saved daily predictions: {daily_path}")

    weekly_predictions = aggregate_weekly_predictions(
        daily_predictions=daily_predictions,
        aggregation=WEEKLY_AGGREGATION,
        weekly_rule=WEEKLY_RULE,
        require_complete_weeks=REQUIRE_COMPLETE_WEEKS,
    )
    weekly_path = Path(f"{output_stem}_weekly_predictions.csv")
    weekly_predictions.to_csv(weekly_path, index=False)
    print(f"Saved weekly predictions: {weekly_path}")

    # Daily metrics are diagnostic; weekly metrics are the primary
    # manuscript metrics.
    daily_micro = compute_micro_metrics(
        prediction_df=daily_predictions,
        seed=seed,
        pred_horizon=pred_horizon,
        resolution="daily",
    )
    daily_micro.to_csv(
        f"{output_stem}_daily_micro_metrics.csv",
        index=False,
    )

    weekly_micro = compute_micro_metrics(
        prediction_df=weekly_predictions,
        seed=seed,
        pred_horizon=pred_horizon,
        resolution=f"weekly_{WEEKLY_AGGREGATION}",
    )
    weekly_micro_path = Path(f"{output_stem}_weekly_micro_metrics.csv")
    weekly_micro.to_csv(weekly_micro_path, index=False)

    weekly_deso, weekly_macro = compute_deso_and_macro_metrics(
        prediction_df=weekly_predictions,
        seed=seed,
        pred_horizon=pred_horizon,
        resolution=f"weekly_{WEEKLY_AGGREGATION}",
    )
    weekly_deso.to_csv(
        f"{output_stem}_weekly_deso_metrics.csv",
        index=False,
    )
    weekly_macro.to_csv(
        f"{output_stem}_weekly_macro_metrics.csv",
        index=False,
    )

    hotspot_metrics = compute_hotspot_metrics(
        daily_predictions=daily_predictions,
        seed=seed,
        pred_horizon=pred_horizon,
    )
    if not hotspot_metrics.empty:
        hotspot_metrics.to_csv(
            f"{output_stem}_daily_hotspot_metrics.csv",
            index=False,
        )

    # Print the held-out test result used for the model comparison.
    test_metrics = weekly_micro[weekly_micro["phase"] == "test"]
    if not test_metrics.empty:
        row = test_metrics.iloc[0]
        print(
            "Held-out weekly test metrics | "
            f"RMSE={row['RMSE']:.6f} | "
            f"MAE={row['MAE']:.6f} | "
            f"R2={row['R2']:.6f} | "
            f"N={int(row['N_samples'])}"
        )

    save_scatter_true_vs_pred(
        weekly_predictions=weekly_predictions,
        out_file=Path(f"{output_stem}_weekly_scatter.png"),
        seed=seed,
    )
    save_daily_mean_timeseries(
        daily_predictions=daily_predictions,
        out_file=Path(f"{output_stem}_daily_mean_timeseries.png"),
    )
    save_test_daily_rmse(
        daily_predictions=daily_predictions,
        out_file=Path(f"{output_stem}_test_daily_rmse.png"),
    )
    save_example_test_map(
        daily_predictions=daily_predictions,
        geojson_path=GEOJSON_PATH,
        out_file=Path(f"{output_stem}_example_test_map.png"),
    )

    return weekly_micro


# ---------------------------------------------------------------------
# Multi-seed / multi-horizon driver
# ---------------------------------------------------------------------
if __name__ == "__main__":
    start_time = time.time()
    all_metric_frames: List[pd.DataFrame] = []

    for horizon in PRED_HORIZONS:
        for seed in SEEDS:
            metric_frame = run_evaluation(
                seed=seed,
                pred_horizon=horizon,
            )
            all_metric_frames.append(metric_frame)

    if all_metric_frames:
        combined_metrics = pd.concat(all_metric_frames, ignore_index=True)
        combined_metrics.to_csv(
            f"{MODEL_PREFIX}_all_runs_weekly_micro_metrics.csv",
            index=False,
        )

        test_only = combined_metrics[combined_metrics["phase"] == "test"].copy()
        if not test_only.empty:
            summary = (
                test_only.groupby(["model", "pred_horizon", "resolution"], as_index=False)
                .agg(
                    RMSE_mean=("RMSE", "mean"),
                    RMSE_min=("RMSE", "min"),
                    RMSE_max=("RMSE", "max"),
                    MAE_mean=("MAE", "mean"),
                    MAE_min=("MAE", "min"),
                    MAE_max=("MAE", "max"),
                    R2_mean=("R2", "mean"),
                    R2_min=("R2", "min"),
                    R2_max=("R2", "max"),
                    N_seeds=("seed", "nunique"),
                )
            )
            summary.to_csv(
                f"{MODEL_PREFIX}_test_summary_across_seeds.csv",
                index=False,
            )

    print(f"\nAll evaluations finished in {time.time() - start_time:.2f} seconds")