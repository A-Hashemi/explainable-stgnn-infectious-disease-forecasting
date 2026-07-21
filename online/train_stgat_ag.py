from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

from data_loading import load_dynamic_features, load_static_features


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEEDS = [0, 1, 2]
PRED_HORIZONS = [3, 7, 14, 21]

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
NODES_CSV = str(DATA_DIR / "deso_nodes.csv")
EDGE_INDEX_NPY = str(DATA_DIR / "edge_index.npy")

TARGET_FEATURE_NAME = "incidence_per_100k"
DESO_COL = "DeSO"

INPUT_LEN = 14

# Identical to the finalized offline STGAT-AG.
GAT_HIDDEN = 64
GAT_HEADS = 2
TEMPORAL_HIDDEN = 64
OUT_HIDDEN = 64
DROPOUT = 0.4

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_GRAD_NORM = 3.0
GATE_REG_LAMBDA = 2e-5

# One gradient update when each delayed target becomes available.
UPDATE_STEPS_PER_AVAILABLE_TARGET = 1

OUTPUT_PREFIX = "1_stgat_ag_online"


# ---------------------------------------------------------------------
# Reproducibility — identical to the offline code
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------
# STGAT-AG — EXACT copy of the finalized offline model
# ---------------------------------------------------------------------
class STGAT_AG(nn.Module):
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

        # Same GAT encoder as the non-gated STGAT baseline.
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

        # Same shared GRU module as STGAT.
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

        # Same output head as STGAT.
        self.fc_out = nn.Sequential(
            nn.Linear(temporal_hidden, out_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_hidden, 1),
        )

        # Populated during forward(). Shape: [N, L, spatial_dim].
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
            Dynamic inputs with shape [L, N, F_dyn].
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

        # Concatenate dynamic and static node features at each input lag.
        x_static_rep = x_static.unsqueeze(0).expand(
            input_len,
            -1,
            -1,
        )
        x = torch.cat(
            [x_seq, x_static_rep],
            dim=-1,
        )

        # Spatial graph-attention encoding at every input time.
        gat_outputs: List[torch.Tensor] = []

        for t in range(input_len):
            x_t = torch.relu(
                self.gat1(
                    x[t],
                    edge_index,
                )
            )
            x_t = torch.relu(
                self.gat2(
                    x_t,
                    edge_index,
                )
            )
            x_t = self.norm(x_t)
            x_t = self.dropout(x_t)
            gat_outputs.append(x_t)

        # [L, N, H] -> [N, L, H]
        gat_seq = torch.stack(
            gat_outputs,
            dim=0,
        ).permute(1, 0, 2)

        # First temporal pass supplies evolving temporal context.
        temporal_context, _ = self.gru(gat_seq)

        # Adaptive residual gating at every node and every input lag.
        gate_values: List[torch.Tensor] = []
        gated_values: List[torch.Tensor] = []

        for t in range(input_len):
            spatial_t = gat_seq[:, t, :]
            temporal_t = temporal_context[:, t, :]

            gate_t = self.st_gate(
                torch.cat(
                    [spatial_t, temporal_t],
                    dim=-1,
                )
            )

            gated_t = (
                spatial_t
                + gate_t * spatial_t
            )

            gate_values.append(gate_t)
            gated_values.append(gated_t)

        # [N, L, H]
        self.latest_gates = torch.stack(
            gate_values,
            dim=1,
        )
        gated_seq = torch.stack(
            gated_values,
            dim=1,
        )

        # Second temporal pass through the same shared GRU.
        gru_out2, _ = self.gru(gated_seq)
        h_last = gru_out2[:, -1, :]

        return self.fc_out(h_last).squeeze(-1)


# ---------------------------------------------------------------------
# Causal expanding-window normalization
# ---------------------------------------------------------------------
def compute_causal_dynamic_statistics(
    X_dyn: np.ndarray,
    last_observed_index: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate feature-wise mean and standard deviation using only dynamic
    observations available through last_observed_index, inclusive.
    """
    if not 0 <= last_observed_index < X_dyn.shape[0]:
        raise ValueError(
            f"last_observed_index={last_observed_index} is outside "
            f"[0, {X_dyn.shape[0] - 1}]."
        )

    observed_data = X_dyn[: last_observed_index + 1]

    dyn_mean = observed_data.mean(
        axis=(0, 1),
        keepdims=True,
    )
    dyn_std = observed_data.std(
        axis=(0, 1),
        keepdims=True,
    ) + 1e-6

    return dyn_mean, dyn_std


def normalize_dynamic_window(
    X_dyn: np.ndarray,
    start_index: int,
    end_index: int,
    dyn_mean: np.ndarray,
    dyn_std: np.ndarray,
) -> np.ndarray:
    """
    Normalize the inclusive dynamic interval [start_index, end_index].
    """
    if start_index < 0 or end_index >= X_dyn.shape[0]:
        raise ValueError(
            "Requested dynamic window is outside the data range."
        )

    if start_index > end_index:
        raise ValueError(
            "start_index must not exceed end_index."
        )

    return (
        X_dyn[start_index : end_index + 1]
        - dyn_mean
    ) / dyn_std


# ---------------------------------------------------------------------
# Prediction at a forecast origin
# ---------------------------------------------------------------------
def predict_at_forecast_origin(
    model: STGAT_AG,
    X_dyn: np.ndarray,
    X_static_t: torch.Tensor,
    edge_index_t: torch.Tensor,
    target_idx: int,
    input_len: int,
    pred_horizon: int,
    forecast_origin: int,
    device: torch.device,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    int,
    float,
    float,
    float,
    float,
    float,
]:
    """
    Given observations through forecast_origin, predict the target at:

        target_index = forecast_origin + pred_horizon

    The input window is:

        [forecast_origin - input_len + 1, ..., forecast_origin]

    Returns prediction values, true values, timing information, target
    normalization statistics, and summary statistics of the adaptive gate.
    """
    input_start = forecast_origin - input_len + 1
    target_index = forecast_origin + pred_horizon

    if input_start < 0:
        raise ValueError(
            "Forecast origin has no complete input window."
        )

    if target_index >= X_dyn.shape[0]:
        raise ValueError(
            "Forecast target lies outside the available data."
        )

    dyn_mean, dyn_std = compute_causal_dynamic_statistics(
        X_dyn=X_dyn,
        last_observed_index=forecast_origin,
    )

    x_seq_np = normalize_dynamic_window(
        X_dyn=X_dyn,
        start_index=input_start,
        end_index=forecast_origin,
        dyn_mean=dyn_mean,
        dyn_std=dyn_std,
    )

    x_seq_t = torch.as_tensor(
        x_seq_np,
        dtype=torch.float32,
        device=device,
    )

    # Deterministic prediction:
    # disable GAT attention dropout and all other dropout layers.
    model.eval()

    with torch.no_grad():
        y_pred_norm_t = model(
            x_seq_t,
            X_static_t,
            edge_index_t,
        )

        if model.latest_gates is None:
            raise RuntimeError(
                "Gate values were not produced during prediction."
            )

        gate_mean = float(
            model.latest_gates.mean().item()
        )
        gate_min = float(
            model.latest_gates.min().item()
        )
        gate_max = float(
            model.latest_gates.max().item()
        )

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )

    y_pred = (
        y_pred_norm_t.detach().cpu().numpy()
        * target_std
        + target_mean
    )

    y_true = X_dyn[
        target_index,
        :,
        target_idx,
    ].astype(float)

    return (
        y_pred.astype(float),
        y_true,
        target_index,
        target_mean,
        target_std,
        gate_mean,
        gate_min,
        gate_max,
    )


# ---------------------------------------------------------------------
# Delayed online update
# ---------------------------------------------------------------------
def update_with_newly_available_target(
    model: STGAT_AG,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    X_dyn: np.ndarray,
    X_static_t: torch.Tensor,
    edge_index_t: torch.Tensor,
    target_idx: int,
    input_len: int,
    pred_horizon: int,
    available_target_index: int,
    device: torch.device,
    update_steps: int,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Update using a target only when its target date becomes available.

    If y[q] becomes available at current time q, it belongs to the forecast
    originally issued at q - h. The associated original input window is:

        [q - h - L + 1, ..., q - h]

    The normalization used for this training sample is reconstructed from
    observations available through its original forecast origin.

    Returns
    -------
    tuple or None
        Final total objective, predictive MSE, gate penalty, and mean gate
        value for the update. Returns None before the first delayed target
        is available.
    """
    original_forecast_origin = (
        available_target_index
        - pred_horizon
    )
    input_start = (
        original_forecast_origin
        - input_len
        + 1
    )

    # No valid earlier forecasting sample exists yet.
    if input_start < 0:
        return None

    dyn_mean, dyn_std = compute_causal_dynamic_statistics(
        X_dyn=X_dyn,
        last_observed_index=original_forecast_origin,
    )

    x_seq_np = normalize_dynamic_window(
        X_dyn=X_dyn,
        start_index=input_start,
        end_index=original_forecast_origin,
        dyn_mean=dyn_mean,
        dyn_std=dyn_std,
    )

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )

    y_true_norm_np = (
        X_dyn[
            available_target_index,
            :,
            target_idx,
        ]
        - target_mean
    ) / target_std

    x_seq_t = torch.as_tensor(
        x_seq_np,
        dtype=torch.float32,
        device=device,
    )
    y_true_norm_t = torch.as_tensor(
        y_true_norm_np,
        dtype=torch.float32,
        device=device,
    )

    final_values: Optional[
        Tuple[float, float, float, float]
    ] = None

    for _ in range(update_steps):
        # Same training mode as offline:
        # GAT attention dropout and all other dropout are enabled.
        model.train()
        optimizer.zero_grad(set_to_none=True)

        y_pred_norm_t = model(
            x_seq_t,
            X_static_t,
            edge_index_t,
        )

        if model.latest_gates is None:
            raise RuntimeError(
                "Gate values were not produced during online updating."
            )

        predictive_mse = loss_fn(
            y_pred_norm_t,
            y_true_norm_t,
        )

        # Identical gate penalty to the offline STGAT-AG.
        gate_penalty = (
            model.latest_gates
            * (1.0 - model.latest_gates)
        ).mean()

        objective = (
            predictive_mse
            + GATE_REG_LAMBDA * gate_penalty
        )

        if not torch.isfinite(objective):
            raise FloatingPointError(
                "Non-finite objective encountered during online updating."
            )

        objective.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
        )

        optimizer.step()

        final_values = (
            float(objective.item()),
            float(predictive_mse.item()),
            float(gate_penalty.item()),
            float(
                model.latest_gates
                .detach()
                .mean()
                .item()
            ),
        )

    return final_values


# ---------------------------------------------------------------------
# Main online run
# ---------------------------------------------------------------------
def main(
    seed: int,
    pred_horizon: int = 3,
) -> None:
    set_seed(seed)

    print(
        f"\n===== Online STGAT-AG | exact offline model | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Using device:", device)

    # ------------------ Load data ------------------
    X_static, static_cols, nodes_df = load_static_features(
        STATIC_CSV,
        NODES_CSV,
    )
    X_dyn, dyn_cols, times = load_dynamic_features(
        DYNAMIC_CSV,
        NODES_CSV,
    )
    edge_index = np.load(EDGE_INDEX_NPY)

    if TARGET_FEATURE_NAME not in dyn_cols:
        raise ValueError(
            f"Target feature '{TARGET_FEATURE_NAME}' was not found "
            "in dyn_cols."
        )

    target_idx = dyn_cols.index(
        TARGET_FEATURE_NAME
    )

    T, N, F_dyn = X_dyn.shape

    first_forecast_origin = INPUT_LEN - 1
    last_forecast_origin = (
        T - pred_horizon - 1
    )

    if last_forecast_origin < first_forecast_origin:
        raise ValueError(
            "The time series is too short for the selected input length "
            "and prediction horizon."
        )

    times = pd.DatetimeIndex(
        pd.to_datetime(times)
    )

    nodes_df = (
        nodes_df
        .reset_index(drop=True)
        .copy()
    )
    nodes_df[DESO_COL] = (
        nodes_df[DESO_COL]
        .astype(str)
    )
    deso_list = nodes_df[
        DESO_COL
    ].to_numpy()

    # ------------------ Static normalization ------------------
    # Identical to the offline code: standardized across fixed DeSO nodes.
    static_mean = X_static.mean(
        axis=0,
        keepdims=True,
    )
    static_std = X_static.std(
        axis=0,
        keepdims=True,
    ) + 1e-6

    X_static_norm = (
        X_static - static_mean
    ) / static_std

    X_static_t = torch.as_tensor(
        X_static_norm,
        dtype=torch.float32,
        device=device,
    )
    edge_index_t = torch.as_tensor(
        edge_index,
        dtype=torch.long,
        device=device,
    )

    # ------------------ Randomly initialized exact offline model ------------------
    model = STGAT_AG(
        dyn_in_dim=F_dyn,
        static_in_dim=X_static.shape[1],
        gat_hidden=GAT_HIDDEN,
        gat_heads=GAT_HEADS,
        temporal_hidden=TEMPORAL_HIDDEN,
        out_hidden=OUT_HIDDEN,
        dropout=DROPOUT,
    ).to(device)

    # Identical optimizer and predictive loss settings to the offline code.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_fn = nn.MSELoss()

    prediction_rows: List[Dict] = []
    update_rows: List[Dict] = []

    update_count = 0

    # -----------------------------------------------------------------
    # Online prequential loop
    # -----------------------------------------------------------------
    for forecast_origin in range(
        first_forecast_origin,
        last_forecast_origin + 1,
    ):
        # -------------------------------------------------------------
        # 1. Predict first using the current model state.
        # -------------------------------------------------------------
        (
            y_pred,
            y_true,
            target_index,
            target_mean,
            target_std,
            prediction_gate_mean,
            prediction_gate_min,
            prediction_gate_max,
        ) = predict_at_forecast_origin(
            model=model,
            X_dyn=X_dyn,
            X_static_t=X_static_t,
            edge_index_t=edge_index_t,
            target_idx=target_idx,
            input_len=INPUT_LEN,
            pred_horizon=pred_horizon,
            forecast_origin=forecast_origin,
            device=device,
        )

        if (
            not np.all(np.isfinite(y_pred))
            or not np.all(np.isfinite(y_true))
        ):
            raise FloatingPointError(
                "Non-finite prediction or target values were encountered."
            )

        for node_idx in range(N):
            prediction_rows.append(
                {
                    "model": "STGAT-AG",
                    "setting": "online_prequential_random_start",
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "input_len": INPUT_LEN,
                    "forecast_origin_time": times[
                        forecast_origin
                    ],
                    "forecast_origin_index": forecast_origin,
                    "time": times[
                        target_index
                    ],
                    "target_index": target_index,
                    "phase": "online",
                    DESO_COL: deso_list[
                        node_idx
                    ],
                    "y_true": float(
                        y_true[node_idx]
                    ),
                    "y_pred": float(
                        y_pred[node_idx]
                    ),
                    "updates_before_prediction": update_count,
                    "target_normalization_mean": target_mean,
                    "target_normalization_std": target_std,
                    "prediction_gate_mean": prediction_gate_mean,
                    "prediction_gate_min": prediction_gate_min,
                    "prediction_gate_max": prediction_gate_max,
                }
            )

        # -------------------------------------------------------------
        # 2. Update after prediction using the target currently available.
        #
        # At current time q=forecast_origin, y[q] is available and can be
        # used for the earlier sample originally issued at q-h.
        # -------------------------------------------------------------
        update_result = update_with_newly_available_target(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            X_dyn=X_dyn,
            X_static_t=X_static_t,
            edge_index_t=edge_index_t,
            target_idx=target_idx,
            input_len=INPUT_LEN,
            pred_horizon=pred_horizon,
            available_target_index=forecast_origin,
            device=device,
            update_steps=(
                UPDATE_STEPS_PER_AVAILABLE_TARGET
            ),
        )

        if update_result is not None:
            (
                update_objective,
                update_predictive_mse,
                update_gate_penalty,
                update_gate_mean,
            ) = update_result

            update_count += 1

            original_forecast_origin = (
                forecast_origin
                - pred_horizon
            )

            update_rows.append(
                {
                    "model": "STGAT-AG",
                    "setting": "online_prequential_random_start",
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "available_target_time": times[
                        forecast_origin
                    ],
                    "available_target_index": forecast_origin,
                    "original_forecast_origin_time": times[
                        original_forecast_origin
                    ],
                    "original_forecast_origin_index": (
                        original_forecast_origin
                    ),
                    "update_objective": update_objective,
                    "update_predictive_mse": update_predictive_mse,
                    "update_gate_penalty": update_gate_penalty,
                    "update_gate_mean": update_gate_mean,
                    "update_count": update_count,
                }
            )

    # ------------------ Save outputs ------------------
    output_stem = (
        f"{OUTPUT_PREFIX}_h{pred_horizon}_seed_{seed}"
    )

    predictions_df = pd.DataFrame(
        prediction_rows
    )
    predictions_path = Path(
        f"{output_stem}_daily_predictions.csv"
    )
    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    updates_df = pd.DataFrame(
        update_rows
    )
    updates_path = Path(
        f"{output_stem}_update_log.csv"
    )
    updates_df.to_csv(
        updates_path,
        index=False,
    )

    final_model_path = Path(
        f"{output_stem}_final_model.pt"
    )

    torch.save(
        {
            "model_name": "STGAT-AG",
            "setting": "online_prequential_random_start",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "seed": seed,
            "input_len": INPUT_LEN,
            "pred_horizon": pred_horizon,
            "gat_hidden": GAT_HIDDEN,
            "gat_heads": GAT_HEADS,
            "spatial_dim": GAT_HIDDEN * GAT_HEADS,
            "temporal_hidden": TEMPORAL_HIDDEN,
            "out_hidden": OUT_HIDDEN,
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
            "gate_reg_lambda": GATE_REG_LAMBDA,
            "update_steps_per_available_target": (
                UPDATE_STEPS_PER_AVAILABLE_TARGET
            ),
            "num_online_updates": update_count,
            "first_forecast_origin": first_forecast_origin,
            "last_forecast_origin": last_forecast_origin,
            "first_target_index": (
                first_forecast_origin
                + pred_horizon
            ),
            "last_target_index": (
                last_forecast_origin
                + pred_horizon
            ),
            "static_mean": static_mean,
            "static_std": static_std,
            "dynamic_feature_names": list(dyn_cols),
            "static_feature_names": list(static_cols),
            "target_feature_name": TARGET_FEATURE_NAME,
            "num_nodes": int(N),
            "num_dynamic_features": int(F_dyn),
            "num_static_features": int(X_static.shape[1]),
        },
        final_model_path,
    )

    print(
        f"Saved predictions: {predictions_path}\n"
        f"Saved update log: {updates_path}\n"
        f"Saved final model: {final_model_path}\n"
        f"Predicted target days: "
        f"{predictions_df['time'].nunique()}\n"
        f"Applied online updates: {update_count}"
    )


# ---------------------------------------------------------------------
# Multi-seed / multi-horizon runner
# ---------------------------------------------------------------------
if __name__ == "__main__":
    total_start = time.time()

    for horizon in PRED_HORIZONS:
        for seed in SEEDS:
            run_start = time.time()

            main(
                seed=seed,
                pred_horizon=horizon,
            )

            print(
                f"Horizon {horizon}, seed {seed} finished in "
                f"{time.time() - run_start:.2f} seconds"
            )

    print(
        f"All online STGAT-AG runs finished in "
        f"{time.time() - total_start:.2f} seconds"
    )