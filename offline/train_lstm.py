from repository_paths import DATA_DIR
import copy
import random
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data_loading import load_dynamic_features, load_static_features


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------
# Dataset with explicit chronological target boundaries
# ---------------------------------------------------------------------
class TemporalSpatioTemporalDataset(Dataset):
    """
    Construct temporal forecasting samples according to target time.

    For a sample starting at s:
        input window = [s, ..., s + input_len - 1]
        target index = s + input_len + pred_horizon - 1
    """

    def __init__(
        self,
        X_dyn: np.ndarray,
        X_static: np.ndarray,
        input_len: int,
        pred_horizon: int,
        target_feature_idx: int,
        t_min_target: int,
        t_max_target: int,
    ) -> None:
        super().__init__()

        self.X_dyn = torch.as_tensor(X_dyn, dtype=torch.float32)
        self.X_static = torch.as_tensor(X_static, dtype=torch.float32)

        self.input_len = int(input_len)
        self.pred_horizon = int(pred_horizon)
        self.target_feature_idx = int(target_feature_idx)

        T = X_dyn.shape[0]
        first_valid_target = input_len + pred_horizon - 1
        last_valid_target = T - 1

        if t_min_target < first_valid_target:
            raise ValueError(
                f"t_min_target={t_min_target} is earlier than the first "
                f"valid target index {first_valid_target}."
            )
        if t_max_target > last_valid_target:
            raise ValueError(
                f"t_max_target={t_max_target} exceeds the final valid "
                f"target index {last_valid_target}."
            )
        if t_min_target > t_max_target:
            raise ValueError("t_min_target must not exceed t_max_target.")

        start_indices = []
        for s in range(T - input_len - pred_horizon + 1):
            t_y = s + input_len + pred_horizon - 1
            if t_min_target <= t_y <= t_max_target:
                start_indices.append(s)

        self.start_indices = np.asarray(start_indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.start_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = int(self.start_indices[idx])
        t_y = s + self.input_len + self.pred_horizon - 1

        return {
            "x_seq": self.X_dyn[s : s + self.input_len],      # [L, N, F_dyn]
            "x_static": self.X_static,                         # [N, F_static]
            "y": self.X_dyn[t_y, :, self.target_feature_idx],  # [N]
            "t_y": torch.tensor(t_y, dtype=torch.long),
        }


# ---------------------------------------------------------------------
# Global temporal LSTM baseline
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
# Training and validation
# ---------------------------------------------------------------------
def train_one_epoch(
    model: TemporalLSTM,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    max_grad_norm: float,
) -> float:
    model.train()
    total_mse = 0.0

    for batch in dataloader:
        x_seq = batch["x_seq"].to(device)          # [B, L, N, F_dyn]
        x_static = batch["x_static"].to(device)    # [B, N, F_static]
        y_true = batch["y"].to(device)             # [B, N]

        optimizer.zero_grad(set_to_none=True)

        y_pred = model(x_seq, x_static)
        loss = loss_fn(y_pred, y_true)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
        )

        optimizer.step()
        total_mse += float(loss.item())

    return total_mse / max(1, len(dataloader))


def eval_one_epoch(
    model: TemporalLSTM,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_mse = 0.0

    with torch.no_grad():
        for batch in dataloader:
            x_seq = batch["x_seq"].to(device)
            x_static = batch["x_static"].to(device)
            y_true = batch["y"].to(device)

            y_pred = model(x_seq, x_static)
            total_mse += float(loss_fn(y_pred, y_true).item())

    return total_mse / max(1, len(dataloader))


# ---------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------
def main(seed: int, pred_horizon: int = 3) -> None:
    set_seed(seed)

    print(
        f"\n===== Offline LSTM | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    # ------------------ Files ------------------
    static_csv = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
    dynamic_csv = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
    nodes_csv = str(DATA_DIR / "deso_nodes.csv")

    save_path = (
        f"./1_lstm_best_model_h{pred_horizon}_seed_{seed}.pt"
    )

    # ------------------ Forecasting configuration ------------------
    input_len = 14

    # Chronological split: 70% train, 10% validation, 20% test.
    train_ratio = 0.70
    val_ratio = 0.10
    test_ratio = 0.20

    # ------------------ Architecture ------------------
    temporal_hidden = 64
    out_hidden = 64
    dropout = 0.4

    # ------------------ Optimization ------------------
    num_epochs = 40
    batch_size = 1
    learning_rate = 1e-3
    weight_decay = 1e-5
    max_grad_norm = 3.0

    # ------------------ Optional hotspot metadata ------------------
    hotspot_abs_threshold = 100.0
    hotspot_topk_p = 0.90

    if not np.isclose(
        train_ratio + val_ratio + test_ratio,
        1.0,
    ):
        raise ValueError(
            "train_ratio + val_ratio + test_ratio must equal 1."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Using device:", device)

    # ------------------ Load data ------------------
    X_static, static_cols, nodes_df = load_static_features(
        static_csv,
        nodes_csv,
    )
    X_dyn, dyn_cols, times = load_dynamic_features(
        dynamic_csv,
        nodes_csv,
    )

    target_feature_name = "incidence_per_100k"
    if target_feature_name not in dyn_cols:
        raise ValueError(
            f"Target feature '{target_feature_name}' was not found."
        )
    target_idx = dyn_cols.index(target_feature_name)

    T, N, F_dyn = X_dyn.shape
    first_valid_target = input_len + pred_horizon - 1

    # Cumulative chronological boundaries:
    # train:      [0, t_train_end)
    # validation: [t_train_end, t_val_end)
    # test:       [t_val_end, T)
    t_train_end = int(T * train_ratio)
    t_val_end = int(T * (train_ratio + val_ratio))

    if t_train_end <= first_valid_target:
        raise ValueError(
            "The training period is too short for the selected input "
            "length and forecasting horizon."
        )

    if not (t_train_end < t_val_end < T):
        raise ValueError("Invalid chronological split boundaries.")

    print(
        "Target-index ranges | "
        f"train: {first_valid_target}-{t_train_end - 1}, "
        f"validation: {t_train_end}-{t_val_end - 1}, "
        f"test: {t_val_end}-{T - 1}"
    )

    # ------------------ Leakage-free normalization ------------------
    # Dynamic statistics are estimated only from the 70% training period.
    dyn_mean = X_dyn[:t_train_end].mean(
        axis=(0, 1),
        keepdims=True,
    )
    dyn_std = X_dyn[:t_train_end].std(
        axis=(0, 1),
        keepdims=True,
    ) + 1e-6
    X_dyn_norm = (X_dyn - dyn_mean) / dyn_std

    # Static features describe the same fixed DeSO nodes across all times.
    static_mean = X_static.mean(axis=0, keepdims=True)
    static_std = X_static.std(axis=0, keepdims=True) + 1e-6
    X_static_norm = (X_static - static_mean) / static_std

    # ------------------ Datasets ------------------
    train_dataset = TemporalSpatioTemporalDataset(
        X_dyn=X_dyn_norm,
        X_static=X_static_norm,
        input_len=input_len,
        pred_horizon=pred_horizon,
        target_feature_idx=target_idx,
        t_min_target=first_valid_target,
        t_max_target=t_train_end - 1,
    )

    val_dataset = TemporalSpatioTemporalDataset(
        X_dyn=X_dyn_norm,
        X_static=X_static_norm,
        input_len=input_len,
        pred_horizon=pred_horizon,
        target_feature_idx=target_idx,
        t_min_target=t_train_end,
        t_max_target=t_val_end - 1,
    )

    test_dataset = TemporalSpatioTemporalDataset(
        X_dyn=X_dyn_norm,
        X_static=X_static_norm,
        input_len=input_len,
        pred_horizon=pred_horizon,
        target_feature_idx=target_idx,
        t_min_target=t_val_end,
        t_max_target=T - 1,
    )

    if (
        len(train_dataset) == 0
        or len(val_dataset) == 0
        or len(test_dataset) == 0
    ):
        raise RuntimeError(
            "At least one temporal split contains no valid samples."
        )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    print(
        f"Samples | train={len(train_dataset)}, "
        f"validation={len(val_dataset)}, "
        f"test={len(test_dataset)}"
    )

    # ------------------ Model ------------------
    model = TemporalLSTM(
        dyn_in_dim=F_dyn,
        static_in_dim=X_static.shape[1],
        temporal_hidden=temporal_hidden,
        out_hidden=out_hidden,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    loss_fn = nn.MSELoss()

    best_val_mse = float("inf")
    best_epoch = -1
    best_state_dict = None

    # ------------------ Training ------------------
    for epoch in range(1, num_epochs + 1):
        train_mse = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            max_grad_norm=max_grad_norm,
        )

        val_mse = eval_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Train MSE: {train_mse:.6f} | "
            f"Validation MSE: {val_mse:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

    if best_state_dict is None:
        raise RuntimeError("No valid checkpoint was selected.")

    model.load_state_dict(best_state_dict)

    # The held-out test period is intentionally not evaluated here.
    # It is evaluated later using the common offline evaluation protocol.

    # ------------------ Training-only hotspot threshold ------------------
    train_target_values = X_dyn[
        first_valid_target:t_train_end,
        :,
        target_idx,
    ].reshape(-1)

    hotspot_topk_value = float(
        np.percentile(
            train_target_values,
            hotspot_topk_p * 100.0,
        )
    )

    # ------------------ Save checkpoint ------------------
    torch.save(
        {
            "model_name": "LSTM",
            "model_state_dict": model.state_dict(),
            "dyn_mean": dyn_mean,
            "dyn_std": dyn_std,
            "static_mean": static_mean,
            "static_std": static_std,
            "dynamic_feature_names": list(dyn_cols),
            "static_feature_names": list(static_cols),
            "target_feature_name": target_feature_name,
            "input_len": input_len,
            "pred_horizon": pred_horizon,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "t_train_end": t_train_end,
            "t_val_end": t_val_end,
            "best_epoch": best_epoch,
            "best_val_mse_normalized": best_val_mse,
            "hotspot_abs_threshold": hotspot_abs_threshold,
            "hotspot_topk_p": hotspot_topk_p,
            "hotspot_topk_value": hotspot_topk_value,
            "num_nodes": int(N),
            "num_dynamic_features": int(F_dyn),
            "num_static_features": int(X_static.shape[1]),
            "temporal_hidden": temporal_hidden,
            "out_hidden": out_hidden,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
        },
        save_path,
    )

    print(
        f"Saved: {save_path}\n"
        f"Best epoch: {best_epoch}\n"
        f"Best validation MSE (normalized): {best_val_mse:.6f}\n"
        "Held-out test period was not evaluated during training."
    )


# ---------------------------------------------------------------------
# Multi-seed and multi-horizon runner
# ---------------------------------------------------------------------
if __name__ == "__main__":
    SEEDS = [0, 1, 2]
    PRED_HORIZONS = [3, 7, 14, 21]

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
        f"All LSTM runs finished in "
        f"{time.time() - total_start:.2f} seconds"
    )