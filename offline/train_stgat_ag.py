from repository_paths import DATA_DIR
import copy
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch_geometric.nn import GATConv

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
    Construct forecasting samples according to the target time index.

    For a sample starting at s:
        input window = [s, ..., s + input_len - 1]
        target index = s + input_len + pred_horizon - 1
    """

    def __init__(
        self,
        X_dyn: np.ndarray,
        X_static: np.ndarray,
        edge_index: np.ndarray,
        input_len: int,
        pred_horizon: int,
        target_feature_idx: int,
        t_min_target: int,
        t_max_target: int,
    ) -> None:
        super().__init__()

        self.X_dyn = torch.as_tensor(X_dyn, dtype=torch.float32)
        self.X_static = torch.as_tensor(X_static, dtype=torch.float32)
        self.edge_index = torch.as_tensor(edge_index, dtype=torch.long)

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
            "edge_index": self.edge_index,                     # [2, E]
            "y": self.X_dyn[t_y, :, self.target_feature_idx],  # [N]
            "t_y": torch.tensor(t_y, dtype=torch.long),
        }


# ---------------------------------------------------------------------
# STGAT-AG: exact gated counterpart of STGAT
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
            nn.Linear(self.spatial_dim + temporal_hidden, self.spatial_dim),
            nn.ReLU(),
            nn.Linear(self.spatial_dim, self.spatial_dim),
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
        self.latest_gates = None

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
        x_static_rep = x_static.unsqueeze(0).expand(input_len, -1, -1)
        x = torch.cat([x_seq, x_static_rep], dim=-1)

        # Spatial graph-attention encoding at every input time.
        gat_outputs = []
        for t in range(input_len):
            x_t = torch.relu(self.gat1(x[t], edge_index))
            x_t = torch.relu(self.gat2(x_t, edge_index))
            x_t = self.norm(x_t)
            x_t = self.dropout(x_t)
            gat_outputs.append(x_t)

        # [L, N, H] -> [N, L, H]
        gat_seq = torch.stack(gat_outputs, dim=0).permute(1, 0, 2)

        # First temporal pass supplies the evolving temporal context.
        temporal_context, _ = self.gru(gat_seq)

        # Adaptive residual gating at every node and every input lag.
        gate_values = []
        gated_values = []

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

        # Same second temporal pass as STGAT, now using gated features.
        gru_out2, _ = self.gru(gated_seq)
        h_last = gru_out2[:, -1, :]

        return self.fc_out(h_last).squeeze(-1)


# ---------------------------------------------------------------------
# Training and validation
# ---------------------------------------------------------------------
def train_one_epoch(
    model: STGAT_AG,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    gate_reg_lambda: float,
    max_grad_norm: float,
) -> Tuple[float, float, float]:
    """
    Returns
    -------
    mean_objective:
        Mean predictive MSE plus gate penalty.
    mean_mse:
        Mean predictive MSE.
    mean_gate_penalty:
        Mean g(1-g) penalty.
    """
    model.train()

    total_objective = 0.0
    total_mse = 0.0
    total_gate_penalty = 0.0

    for batch in dataloader:
        x_seq = batch["x_seq"].squeeze(0).to(device)
        x_static = batch["x_static"].squeeze(0).to(device)
        edge_index = batch["edge_index"].squeeze(0).to(device)
        y_true = batch["y"].squeeze(0).to(device)

        optimizer.zero_grad(set_to_none=True)

        y_pred = model(x_seq, x_static, edge_index)

        if model.latest_gates is None:
            raise RuntimeError("Gate values were not produced during forward().")

        predictive_mse = loss_fn(y_pred, y_true)

        # Averaged across all nodes, lags, and gate dimensions.
        gate_penalty = (
            model.latest_gates * (1.0 - model.latest_gates)
        ).mean()

        objective = predictive_mse + gate_reg_lambda * gate_penalty

        objective.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
        )

        optimizer.step()

        total_objective += float(objective.item())
        total_mse += float(predictive_mse.item())
        total_gate_penalty += float(gate_penalty.item())

    denominator = max(1, len(dataloader))

    return (
        total_objective / denominator,
        total_mse / denominator,
        total_gate_penalty / denominator,
    )


def eval_one_epoch(
    model: STGAT_AG,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    """
    Checkpoint selection is based on predictive validation MSE only.

    Gate regularization is used only as a training regularizer and is not
    added to the validation forecasting loss.
    """
    model.eval()
    total_mse = 0.0

    with torch.no_grad():
        for batch in dataloader:
            x_seq = batch["x_seq"].squeeze(0).to(device)
            x_static = batch["x_static"].squeeze(0).to(device)
            edge_index = batch["edge_index"].squeeze(0).to(device)
            y_true = batch["y"].squeeze(0).to(device)

            y_pred = model(x_seq, x_static, edge_index)
            total_mse += float(loss_fn(y_pred, y_true).item())

    return total_mse / max(1, len(dataloader))


# ---------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------
def main(seed: int, pred_horizon: int = 3) -> None:
    set_seed(seed)

    print(
        f"\n===== Offline STGAT-AG | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    # ------------------ Files ------------------
    static_csv = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
    dynamic_csv = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
    nodes_csv = str(DATA_DIR / "deso_nodes.csv")
    edge_index_npy = str(DATA_DIR / "edge_index.npy")

    save_path = (
        f"./1_stgat_ag_best_model_h{pred_horizon}_seed_{seed}.pt"
    )

    # ------------------ Forecasting configuration ------------------
    input_len = 14

    # Chronological split: 70% train, 10% validation, 20% test.
    train_ratio = 0.70
    val_ratio = 0.10
    test_ratio = 0.20

    # ------------------ Architecture ------------------
    gat_hidden = 64
    gat_heads = 2
    temporal_hidden = 64
    out_hidden = 64
    dropout = 0.4

    # ------------------ Optimization ------------------
    num_epochs = 40
    batch_size = 1
    learning_rate = 1e-3
    weight_decay = 1e-5
    max_grad_norm = 3.0
    gate_reg_lambda = 0.00002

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
    edge_index = np.load(edge_index_npy)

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
        edge_index=edge_index,
        input_len=input_len,
        pred_horizon=pred_horizon,
        target_feature_idx=target_idx,
        t_min_target=first_valid_target,
        t_max_target=t_train_end - 1,
    )

    val_dataset = TemporalSpatioTemporalDataset(
        X_dyn=X_dyn_norm,
        X_static=X_static_norm,
        edge_index=edge_index,
        input_len=input_len,
        pred_horizon=pred_horizon,
        target_feature_idx=target_idx,
        t_min_target=t_train_end,
        t_max_target=t_val_end - 1,
    )

    test_dataset = TemporalSpatioTemporalDataset(
        X_dyn=X_dyn_norm,
        X_static=X_static_norm,
        edge_index=edge_index,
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
    model = STGAT_AG(
        dyn_in_dim=F_dyn,
        static_in_dim=X_static.shape[1],
        gat_hidden=gat_hidden,
        gat_heads=gat_heads,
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
        (
            train_objective,
            train_mse,
            train_gate_penalty,
        ) = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            gate_reg_lambda=gate_reg_lambda,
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
            f"Train objective: {train_objective:.6f} | "
            f"Train MSE: {train_mse:.6f} | "
            f"Gate penalty: {train_gate_penalty:.6f} | "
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
            "model_name": "STGAT-AG",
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
            "gat_hidden": gat_hidden,
            "gat_heads": gat_heads,
            "temporal_hidden": temporal_hidden,
            "out_hidden": out_hidden,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "gate_reg_lambda": gate_reg_lambda,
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
        f"All runs finished in "
        f"{time.time() - total_start:.2f} seconds"
    )