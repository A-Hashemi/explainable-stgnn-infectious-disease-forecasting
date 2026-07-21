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

from data_loading import load_dynamic_features, load_static_features


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEEDS = [0, 1, 2]
PRED_HORIZONS = [3, 7, 14, 21]

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
NODES_CSV = str(DATA_DIR / "deso_nodes.csv")

TARGET_FEATURE_NAME = "incidence_per_100k"
DESO_COL = "DeSO"

INPUT_LEN = 14

# Identical to the finalized offline LSTM.
TEMPORAL_HIDDEN = 64
OUT_HIDDEN = 64
DROPOUT = 0.4

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_GRAD_NORM = 3.0

# One gradient update when each delayed target becomes available.
UPDATE_STEPS_PER_AVAILABLE_TARGET = 1

OUTPUT_PREFIX = "1_lstm_online"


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
# Global temporal LSTM — EXACT copy of the finalized offline model
# ---------------------------------------------------------------------
class TemporalLSTM(nn.Module):
    """
    One global LSTM is shared across all DeSO areas.

    Each DeSO is treated as an independent temporal sequence. Therefore,
    this baseline uses temporal and static node-level information but no
    graph connectivity or neighboring-node features.
    """

    def __init__(
        self,
        dyn_in_dim: int,
        static_in_dim: int,
        temporal_hidden: int = 64,
        out_hidden: int = 64,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        self.in_dim = dyn_in_dim + static_in_dim

        self.lstm = nn.LSTM(
            input_size=self.in_dim,
            hidden_size=temporal_hidden,
            num_layers=1,
            batch_first=True,
        )

        # Same node-wise output-head structure as the graph models.
        self.fc_out = nn.Sequential(
            nn.Linear(temporal_hidden, out_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_hidden, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq:
            Dynamic features with shape [B, L, N, F_dyn].
        x_static:
            Static features with shape [B, N, F_static].

        Returns
        -------
        torch.Tensor
            Node-level forecasts with shape [B, N].
        """
        batch_size, input_len, num_nodes, _ = x_seq.shape

        # Repeat static features across the temporal input window.
        x_static_rep = x_static.unsqueeze(1).expand(
            -1,
            input_len,
            -1,
            -1,
        )

        # [B, L, N, F_dyn + F_static]
        x = torch.cat([x_seq, x_static_rep], dim=-1)

        # Treat each node as an independent sequence while sharing one LSTM.
        # [B, L, N, F] -> [B, N, L, F] -> [B*N, L, F]
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(batch_size * num_nodes, input_len, -1)

        lstm_out, _ = self.lstm(x)
        h_last = lstm_out[:, -1, :]

        # [B*N, 1] -> [B, N]
        y = self.fc_out(h_last).squeeze(-1)
        y = y.view(batch_size, num_nodes)

        return y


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
    model: TemporalLSTM,
    X_dyn: np.ndarray,
    X_static_t: torch.Tensor,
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
]:
    """
    Given observations through forecast_origin, predict the target at:

        target_index = forecast_origin + pred_horizon

    The input window is:

        [forecast_origin - input_len + 1, ..., forecast_origin]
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

    # Add the batch dimension expected by the exact offline model.
    x_seq_t = torch.as_tensor(
        x_seq_np,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    # Deterministic prediction: disable output-head dropout.
    model.eval()

    with torch.no_grad():
        y_pred_norm_t = model(
            x_seq_t,
            X_static_t,
        )

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )

    y_pred = (
        y_pred_norm_t.squeeze(0).detach().cpu().numpy()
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
    )


# ---------------------------------------------------------------------
# Delayed online update
# ---------------------------------------------------------------------
def update_with_newly_available_target(
    model: TemporalLSTM,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    X_dyn: np.ndarray,
    X_static_t: torch.Tensor,
    target_idx: int,
    input_len: int,
    pred_horizon: int,
    available_target_index: int,
    device: torch.device,
    update_steps: int,
) -> Optional[float]:
    """
    Update using a target only when its target date becomes available.

    If y[q] becomes available at current time q, it belongs to the forecast
    originally issued at q - h. The associated original input window is:

        [q - h - L + 1, ..., q - h]

    The normalization used for this training sample is reconstructed from
    observations available through its original forecast origin.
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
    ).unsqueeze(0)

    y_true_norm_t = torch.as_tensor(
        y_true_norm_np,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    last_loss: Optional[float] = None

    for _ in range(update_steps):
        # Identical training behavior to the offline model:
        # output-head dropout enabled, MSE loss, Adam, and clipping.
        model.train()
        optimizer.zero_grad(set_to_none=True)

        y_pred_norm_t = model(
            x_seq_t,
            X_static_t,
        )

        loss = loss_fn(
            y_pred_norm_t,
            y_true_norm_t,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite loss encountered during online updating."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
        )

        optimizer.step()
        last_loss = float(loss.item())

    return last_loss


# ---------------------------------------------------------------------
# Main online run
# ---------------------------------------------------------------------
def main(
    seed: int,
    pred_horizon: int = 3,
) -> None:
    set_seed(seed)

    print(
        f"\n===== Online LSTM | exact offline model | "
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

    # Add the batch dimension expected by the exact offline model.
    X_static_t = torch.as_tensor(
        X_static_norm,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    # ------------------ Randomly initialized exact offline model ------------------
    model = TemporalLSTM(
        dyn_in_dim=F_dyn,
        static_in_dim=X_static.shape[1],
        temporal_hidden=TEMPORAL_HIDDEN,
        out_hidden=OUT_HIDDEN,
        dropout=DROPOUT,
    ).to(device)

    # Identical optimizer and loss settings to the offline code.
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
        ) = predict_at_forecast_origin(
            model=model,
            X_dyn=X_dyn,
            X_static_t=X_static_t,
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
                    "model": "LSTM",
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
                }
            )

        # -------------------------------------------------------------
        # 2. Update after prediction using the target currently available.
        #
        # At current time q=forecast_origin, y[q] is available and can be
        # used for the earlier sample originally issued at q-h.
        # -------------------------------------------------------------
        update_loss = update_with_newly_available_target(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            X_dyn=X_dyn,
            X_static_t=X_static_t,
            target_idx=target_idx,
            input_len=INPUT_LEN,
            pred_horizon=pred_horizon,
            available_target_index=forecast_origin,
            device=device,
            update_steps=(
                UPDATE_STEPS_PER_AVAILABLE_TARGET
            ),
        )

        if update_loss is not None:
            update_count += 1

            original_forecast_origin = (
                forecast_origin
                - pred_horizon
            )

            update_rows.append(
                {
                    "model": "LSTM",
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
                    "update_loss_normalized": update_loss,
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
            "model_name": "LSTM",
            "setting": "online_prequential_random_start",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "seed": seed,
            "input_len": INPUT_LEN,
            "pred_horizon": pred_horizon,
            "temporal_hidden": TEMPORAL_HIDDEN,
            "out_hidden": OUT_HIDDEN,
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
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
            "num_static_features": int(
                X_static.shape[1]
            ),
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
        f"All online LSTM runs finished in "
        f"{time.time() - total_start:.2f} seconds"
    )