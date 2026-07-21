# -*- coding: utf-8 -*-
"""
Offline Graph WaveNet for DeSO-level infectious-disease forecasting.

This implementation adapts the original Graph WaveNet architecture from:
    https://github.com/nnzhan/Graph-WaveNet

Study-specific protocol:
- Same input features as the proposed STGNN models:
  dynamic daily features + static DeSO features repeated across input lags.
- 14-day historical input window.
- Separate direct models for 3-, 7-, 14-, and 21-day horizons.
- Chronological 70%/10%/20% train/validation/test split based on target dates.
- Dynamic normalization estimated from the training period only.
- Static normalization across DeSO nodes.
- Validation used only for checkpoint selection.
- Test period is not evaluated in this training script.
- A shared downstream evaluator should inverse-transform predictions and compute
  the final weekly aggregated RMSE, MAE, and R2 metrics.

Architecture retained from Graph WaveNet:
- gated dilated causal temporal convolutions;
- residual and skip connections;
- diffusion graph convolution of order 2;
- optional learned adaptive adjacency:
      softmax(relu(nodevec1 @ nodevec2)).

Important scalability note:
The canonical learned adaptive adjacency is dense N x N and has O(N^2)
memory/computation. It is generally unsuitable for a nationwide graph with
several thousand DeSO nodes. The code therefore supports:

    adaptive_adj_mode="dense":
        canonical Graph WaveNet adaptive adjacency; use only when feasible.

    adaptive_adj_mode="none":
        scalable fixed-adjacency Graph WaveNet variant using a sparse geographic
        random-walk support. Report it explicitly as the fixed-adjacency variant,
        not as the canonical dense-adaptive Graph WaveNet.

The original repository uses Conv1d declarations for some four-dimensional
operations. This version uses modern Conv2d layers while preserving the intended
node-by-time operations.
"""

from __future__ import annotations
from repository_paths import DATA_DIR

import copy
import random
import time
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data_loading import load_dynamic_features, load_static_features


AdaptiveAdjMode = Literal["dense", "none"]
LossMode = Literal["mse_normalized", "mae_original_scale"]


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
# Leakage-free forecasting dataset
# ---------------------------------------------------------------------
class TemporalSpatioTemporalDataset(Dataset):
    """
    Build samples according to the target time index.

    For a sample starting at s:
        input window = [s, ..., s + input_len - 1]
        target index = s + input_len + pred_horizon - 1

    Thus:
        target index - final input index = pred_horizon.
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

        if X_dyn.ndim != 3:
            raise ValueError(
                f"X_dyn must have shape [T, N, F_dyn], got {X_dyn.shape}."
            )
        if X_static.ndim != 2:
            raise ValueError(
                f"X_static must have shape [N, F_static], got {X_static.shape}."
            )
        if X_dyn.shape[1] != X_static.shape[0]:
            raise ValueError(
                "Dynamic and static arrays contain different numbers of nodes."
            )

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
                f"t_min_target={t_min_target} is earlier than the first valid "
                f"target index {first_valid_target}."
            )
        if t_max_target > last_valid_target:
            raise ValueError(
                f"t_max_target={t_max_target} exceeds the final valid target "
                f"index {last_valid_target}."
            )
        if t_min_target > t_max_target:
            raise ValueError("t_min_target must not exceed t_max_target.")

        starts: List[int] = []
        for s in range(T - input_len - pred_horizon + 1):
            t_y = s + input_len + pred_horizon - 1
            if t_min_target <= t_y <= t_max_target:
                starts.append(s)

        self.start_indices = np.asarray(starts, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.start_indices))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = int(self.start_indices[idx])
        t_y = s + self.input_len + self.pred_horizon - 1

        return {
            "x_seq": self.X_dyn[s : s + self.input_len],  # [L, N, F_dyn]
            "x_static": self.X_static,                     # [N, F_static]
            "y": self.X_dyn[t_y, :, self.target_feature_idx],  # [N]
            "t_y": torch.tensor(t_y, dtype=torch.long),
        }


# ---------------------------------------------------------------------
# Sparse geographic support
# ---------------------------------------------------------------------
def build_sparse_random_walk_support(
    edge_index: np.ndarray,
    num_nodes: int,
    make_undirected: bool = True,
) -> torch.Tensor:
    """
    Construct the row-normalized random-walk matrix D^{-1} A as sparse COO.

    The Graph WaveNet diffusion layer already concatenates the identity term x,
    so explicit self-loops are removed from A.
    """
    edge_index = np.asarray(edge_index)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape [2, E], got {edge_index.shape}."
        )

    src = edge_index[0].astype(np.int64, copy=False)
    dst = edge_index[1].astype(np.int64, copy=False)

    if src.size == 0:
        raise ValueError("edge_index contains no edges.")
    if src.min() < 0 or dst.min() < 0:
        raise ValueError("edge_index contains negative node indices.")
    if src.max() >= num_nodes or dst.max() >= num_nodes:
        raise ValueError("edge_index contains an index outside [0, num_nodes).")

    # Remove self-loops; identity is included separately by diffusion graph conv.
    keep = src != dst
    src = src[keep]
    dst = dst[keep]

    if make_undirected:
        src_original = src
        dst_original = dst
        src = np.concatenate([src_original, dst_original])
        dst = np.concatenate([dst_original, src_original])

    # Deduplicate directed edges.
    encoded = src * np.int64(num_nodes) + dst
    encoded = np.unique(encoded)
    src = encoded // np.int64(num_nodes)
    dst = encoded % np.int64(num_nodes)

    degree = np.bincount(src, minlength=num_nodes).astype(np.float32)
    nonzero = degree[src] > 0
    src = src[nonzero]
    dst = dst[nonzero]
    values = 1.0 / degree[src]

    indices = torch.as_tensor(
        np.vstack([src, dst]),
        dtype=torch.long,
    )
    values_tensor = torch.as_tensor(values, dtype=torch.float32)

    support = torch.sparse_coo_tensor(
        indices,
        values_tensor,
        size=(num_nodes, num_nodes),
        dtype=torch.float32,
    )
    return support.coalesce()


# ---------------------------------------------------------------------
# Graph WaveNet layers
# ---------------------------------------------------------------------
class NConv(nn.Module):
    """
    Node propagation matching the original operation:

        output[..., w, :] = sum_v input[..., v, :] * A[v, w]

    Supports may be dense or sparse COO tensors.
    """

    def forward(self, x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B, C, N, T], got {x.shape}.")

        if support.layout == torch.sparse_coo:
            B, C, N, T = x.shape
            if support.shape != (N, N):
                raise ValueError(
                    f"Support shape {support.shape} does not match N={N}."
                )

            # xA = (A^T x^T)^T, with all B/C/T vectors processed together.
            flat = x.permute(2, 0, 1, 3).reshape(N, -1)
            propagated = torch.sparse.mm(
                support.transpose(0, 1).coalesce(),
                flat,
            )
            return (
                propagated.reshape(N, B, C, T)
                .permute(1, 2, 0, 3)
                .contiguous()
            )

        return torch.einsum("bcnt,nm->bcmt", x, support).contiguous()


class PointwiseLinear(nn.Module):
    def __init__(self, channels_in: int, channels_out: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            channels_in,
            channels_out,
            kernel_size=(1, 1),
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class DiffusionGraphConv(nn.Module):
    """
    Graph WaveNet diffusion graph convolution.

    For every support A and diffusion order K=2, concatenate:
        x, xA, xA^2
    before a 1x1 channel projection.
    """

    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        dropout: float,
        support_len: int,
        order: int = 2,
    ) -> None:
        super().__init__()

        if support_len <= 0:
            raise ValueError("support_len must be positive.")
        if order <= 0:
            raise ValueError("order must be positive.")

        expanded_channels = (order * support_len + 1) * channels_in

        self.nconv = NConv()
        self.projection = PointwiseLinear(
            expanded_channels,
            channels_out,
        )
        self.dropout = float(dropout)
        self.order = int(order)

    def forward(
        self,
        x: torch.Tensor,
        supports: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        outputs = [x]

        for support in supports:
            x_k = self.nconv(x, support)
            outputs.append(x_k)

            for _ in range(2, self.order + 1):
                x_k = self.nconv(x_k, support)
                outputs.append(x_k)

        h = torch.cat(outputs, dim=1)
        h = self.projection(h)
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """
    Graph WaveNet with sparse predefined support and optional dense adaptive
    adjacency.

    Input:
        [B, input_channels, N, input_length]

    Output:
        [B, output_dim, N, 1]
    """

    def __init__(
        self,
        num_nodes: int,
        input_channels: int,
        fixed_supports: Sequence[torch.Tensor],
        output_dim: int = 1,
        dropout: float = 0.4,
        residual_channels: int = 64,
        dilation_channels: int = 64,
        skip_channels: int = 256,
        end_channels: int = 512,
        kernel_size: int = 2,
        blocks: int = 2,
        layers_per_block: int = 3,
        diffusion_order: int = 2,
        adaptive_adj_mode: AdaptiveAdjMode = "none",
        adaptive_embedding_dim: int = 10,
        max_dense_adaptive_nodes: int = 1500,      
    ) -> None:
        super().__init__()

        if num_nodes <= 0:
            raise ValueError("num_nodes must be positive.")
        if input_channels <= 0:
            raise ValueError("input_channels must be positive.")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")
        if kernel_size <= 1:
            raise ValueError("kernel_size must be greater than 1.")
        if adaptive_adj_mode not in ("dense", "none"):
            raise ValueError(
                "adaptive_adj_mode must be either 'dense' or 'none'."
            )

        if (
            adaptive_adj_mode == "dense"
            and num_nodes > max_dense_adaptive_nodes
        ):
            estimated_mb = (
                num_nodes * num_nodes * 4 / (1024.0 ** 2)
            )
            raise RuntimeError(
                "Canonical Graph WaveNet adaptive adjacency is dense N x N. "
                f"For N={num_nodes}, one float32 adjacency alone is about "
                f"{estimated_mb:.1f} MiB, while every graph-convolution layer "
                "also performs dense N x N propagation. This is generally "
                "computationally impractical for a nationwide DeSO graph. "
                "Set adaptive_adj_mode='none' and report a fixed-adjacency "
                "Graph WaveNet variant, or select another scalable advanced "
                "baseline. Increase max_dense_adaptive_nodes only after a "
                "deliberate feasibility assessment."
            )

        self.num_nodes = int(num_nodes)
        self.input_channels = int(input_channels)
        self.output_dim = int(output_dim)
        self.dropout = float(dropout)
        self.blocks = int(blocks)
        self.layers_per_block = int(layers_per_block)
        self.adaptive_adj_mode = adaptive_adj_mode

        # Fixed supports are graph data, not learned parameters. Register them
        # as non-persistent buffers so model.to(device) moves them, while the
        # checkpoint remains independent of a particular edge file.
        self._support_names: List[str] = []
        for idx, support in enumerate(fixed_supports):
            name = f"_fixed_support_{idx}"
            self.register_buffer(name, support.coalesce(), persistent=False)
            self._support_names.append(name)

        fixed_support_count = len(self._support_names)
        adaptive_support_count = int(adaptive_adj_mode == "dense")
        support_len = fixed_support_count + adaptive_support_count

        if support_len == 0:
            raise ValueError(
                "Graph WaveNet requires at least one fixed or adaptive support."
            )

        if adaptive_adj_mode == "dense":
            self.nodevec1 = nn.Parameter(
                torch.randn(num_nodes, adaptive_embedding_dim)
            )
            self.nodevec2 = nn.Parameter(
                torch.randn(adaptive_embedding_dim, num_nodes)
            )
        else:
            self.register_parameter("nodevec1", None)
            self.register_parameter("nodevec2", None)

        self.start_conv = nn.Conv2d(
            input_channels,
            residual_channels,
            kernel_size=(1, 1),
        )

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.graph_convs = nn.ModuleList()

        receptive_field = 1

        for _block in range(blocks):
            dilation = 1

            for _layer in range(layers_per_block):
                self.filter_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.residual_convs.append(
                    nn.Conv2d(
                        dilation_channels,
                        residual_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.skip_convs.append(
                    nn.Conv2d(
                        dilation_channels,
                        skip_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.batch_norms.append(
                    nn.BatchNorm2d(residual_channels)
                )
                self.graph_convs.append(
                    DiffusionGraphConv(
                        channels_in=dilation_channels,
                        channels_out=residual_channels,
                        dropout=dropout,
                        support_len=support_len,
                        order=diffusion_order,
                    )
                )

                receptive_field += (kernel_size - 1) * dilation
                dilation *= 2

        self.end_conv_1 = nn.Conv2d(
            skip_channels,
            end_channels,
            kernel_size=(1, 1),
            bias=True,
        )
        self.end_conv_2 = nn.Conv2d(
            end_channels,
            output_dim,
            kernel_size=(1, 1),
            bias=True,
        )

        self.receptive_field = int(receptive_field)

    def _fixed_supports(self) -> List[torch.Tensor]:
        return [getattr(self, name) for name in self._support_names]

    def current_adaptive_adjacency(self) -> Optional[torch.Tensor]:
        if self.adaptive_adj_mode != "dense":
            return None
        if self.nodevec1 is None or self.nodevec2 is None:
            raise RuntimeError("Adaptive node embeddings were not initialized.")

        return torch.softmax(
            torch.relu(self.nodevec1 @ self.nodevec2),
            dim=1,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(
                f"inputs must have shape [B, C, N, L], got {inputs.shape}."
            )
        if inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got "
                f"{inputs.shape[1]}."
            )
        if inputs.shape[2] != self.num_nodes:
            raise ValueError(
                f"Expected {self.num_nodes} nodes, got {inputs.shape[2]}."
            )

        input_length = int(inputs.shape[-1])

        # Causal left padding. With the study configuration:
        # input_length=14, blocks=2, layers_per_block=3, kernel_size=2
        # gives receptive_field=15, so one zero is prepended.
        if input_length < self.receptive_field:
            x = F.pad(
                inputs,
                (self.receptive_field - input_length, 0, 0, 0),
            )
        else:
            x = inputs

        x = self.start_conv(x)

        supports = self._fixed_supports()
        adaptive = self.current_adaptive_adjacency()
        if adaptive is not None:
            supports = supports + [adaptive]

        skip: Optional[torch.Tensor] = None

        total_layers = self.blocks * self.layers_per_block
        for layer_idx in range(total_layers):
            residual = x

            temporal_filter = torch.tanh(
                self.filter_convs[layer_idx](residual)
            )
            temporal_gate = torch.sigmoid(
                self.gate_convs[layer_idx](residual)
            )
            x = temporal_filter * temporal_gate

            skip_part = self.skip_convs[layer_idx](x)
            if skip is None:
                skip = skip_part
            else:
                skip = (
                    skip[:, :, :, -skip_part.size(3):] + skip_part
                )

            x = self.graph_convs[layer_idx](x, supports)

            x = x + residual[:, :, :, -x.size(3):]
            x = self.batch_norms[layer_idx](x)

        if skip is None:
            raise RuntimeError("No temporal layers were executed.")

        output = F.relu(skip)
        output = F.relu(self.end_conv_1(output))
        output = self.end_conv_2(output)

        if output.shape[-1] != 1:
            raise RuntimeError(
                "Graph WaveNet produced more than one temporal output "
                f"position (shape={tuple(output.shape)}). Configure the "
                "receptive field to be at least the input length so that "
                "direct single-horizon forecasting produces [B, C, N, 1]."
            )

        return output


# ---------------------------------------------------------------------
# Batch preparation, objective, and evaluation
# ---------------------------------------------------------------------
def prepare_model_input(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_dyn = batch["x_seq"].to(device)       # [B, L, N, F_dyn]
    x_static = batch["x_static"].to(device) # [B, N, F_static]
    y_true = batch["y"].to(device)          # [B, N]

    if x_dyn.ndim != 4:
        raise ValueError(f"Unexpected x_seq shape: {x_dyn.shape}.")
    if x_static.ndim != 3:
        raise ValueError(f"Unexpected x_static shape: {x_static.shape}.")

    B, L, N, _ = x_dyn.shape
    if x_static.shape[:2] != (B, N):
        raise ValueError(
            "The batched static feature shape is incompatible with x_seq."
        )

    x_static_repeated = x_static.unsqueeze(1).expand(-1, L, -1, -1)
    x_all = torch.cat([x_dyn, x_static_repeated], dim=-1)

    # Graph WaveNet format: [B, channels, nodes, time]
    x_model = x_all.permute(0, 3, 2, 1).contiguous()
    return x_model, y_true


def training_objective(
    y_pred_normalized: torch.Tensor,
    y_true_normalized: torch.Tensor,
    loss_mode: LossMode,
    target_mean: float,
    target_std: float,
) -> torch.Tensor:
    if loss_mode == "mse_normalized":
        return F.mse_loss(y_pred_normalized, y_true_normalized)

    if loss_mode == "mae_original_scale":
        y_pred = y_pred_normalized * target_std + target_mean
        y_true = y_true_normalized * target_std + target_mean
        return F.l1_loss(y_pred, y_true)

    raise ValueError(f"Unsupported loss_mode: {loss_mode}")


def train_one_epoch(
    model: GraphWaveNet,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_mode: LossMode,
    target_mean: float,
    target_std: float,
    max_grad_norm: float,
) -> Tuple[float, float]:
    """
    Returns:
        mean training objective,
        mean normalized predictive MSE.
    """
    model.train()
    objective_sum = 0.0
    mse_sum = 0.0

    for batch in dataloader:
        x_model, y_true = prepare_model_input(batch, device)

        optimizer.zero_grad(set_to_none=True)

        raw_output = model(x_model)             # [B, 1, N, 1]
        y_pred = raw_output[:, 0, :, 0]         # [B, N]

        objective = training_objective(
            y_pred_normalized=y_pred,
            y_true_normalized=y_true,
            loss_mode=loss_mode,
            target_mean=target_mean,
            target_std=target_std,
        )
        normalized_mse = F.mse_loss(y_pred, y_true)

        objective.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
        )
        optimizer.step()

        objective_sum += float(objective.item())
        mse_sum += float(normalized_mse.item())

    denominator = max(1, len(dataloader))
    return objective_sum / denominator, mse_sum / denominator


def eval_one_epoch(
    model: GraphWaveNet,
    dataloader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
) -> Tuple[float, float]:
    """
    Returns:
        normalized MSE,
        MAE on the original incidence scale.

    Checkpoint selection in this script uses normalized validation MSE to match
    the proposed-model training scripts.
    """
    model.eval()
    mse_sum = 0.0
    mae_original_sum = 0.0

    with torch.no_grad():
        for batch in dataloader:
            x_model, y_true_norm = prepare_model_input(batch, device)
            raw_output = model(x_model)
            y_pred_norm = raw_output[:, 0, :, 0]

            mse_sum += float(
                F.mse_loss(y_pred_norm, y_true_norm).item()
            )

            y_pred = y_pred_norm * target_std + target_mean
            y_true = y_true_norm * target_std + target_mean
            mae_original_sum += float(
                F.l1_loss(y_pred, y_true).item()
            )

    denominator = max(1, len(dataloader))
    return (
        mse_sum / denominator,
        mae_original_sum / denominator,
    )


# ---------------------------------------------------------------------
# Main offline training function
# ---------------------------------------------------------------------
def main(
    seed: int,
    pred_horizon: int = 3,
    adaptive_adj_mode: AdaptiveAdjMode = "none",
) -> None:
    set_seed(seed)

    model_label = (
        "GraphWaveNet"
        if adaptive_adj_mode == "dense"
        else "GraphWaveNet-FixedAdj"
    )
    print(
        f"\n===== Offline {model_label} | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    # ------------------ Files ------------------
    static_csv = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
    dynamic_csv = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
    nodes_csv = str(DATA_DIR / "deso_nodes.csv")
    edge_index_npy = str(DATA_DIR / "edge_index.npy")

    save_path = (
        f"./1_graph_wavenet_"
        f"{'adaptive' if adaptive_adj_mode == 'dense' else 'fixed'}"
        f"_best_model_h{pred_horizon}_seed_{seed}.pt"
    )

    # ------------------ Study protocol ------------------
    input_len = 14
    train_ratio = 0.70
    val_ratio = 0.10
    test_ratio = 0.20

    # Use the same normalized MSE objective as the proposed-model scripts.
    # To reproduce the original repository's MAE-style training more closely,
    # change this to "mae_original_scale".
    loss_mode: LossMode = "mse_normalized"

    num_epochs = 40
    batch_size = 1
    learning_rate = 1e-3
    weight_decay = 1e-5
    max_grad_norm = 3.0

    # ------------------ Graph WaveNet architecture ------------------
    # Original Graph WaveNet channel widths are retained.
    residual_channels = 64
    dilation_channels = 64
    skip_channels = 256
    end_channels = 512
    dropout = 0.4
    kernel_size = 2

    # The original 4 blocks x 2 layers configuration has receptive field 13.
    # For a 14-day study window, 2 blocks x 3 layers gives receptive field 15,
    # so all 14 observed days are retained and one causal zero is prepended.
    blocks = 2
    layers_per_block = 3
    diffusion_order = 2
    adaptive_embedding_dim = 10

    # Canonical dense adaptive adjacency is intentionally guarded.
    max_dense_adaptive_nodes = 1500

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
    F_static = X_static.shape[1]
    input_channels = F_dyn + F_static
    first_valid_target = input_len + pred_horizon - 1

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
        f"Data shape | T={T}, N={N}, "
        f"F_dyn={F_dyn}, F_static={F_static}"
    )
    print(
        "Target-index ranges | "
        f"train: {first_valid_target}-{t_train_end - 1}, "
        f"validation: {t_train_end}-{t_val_end - 1}, "
        f"test: {t_val_end}-{T - 1}"
    )

    # ------------------ Leakage-free normalization ------------------
    dyn_mean = X_dyn[:t_train_end].mean(
        axis=(0, 1),
        keepdims=True,
    )
    dyn_std = X_dyn[:t_train_end].std(
        axis=(0, 1),
        keepdims=True,
    ) + 1e-6
    X_dyn_norm = (X_dyn - dyn_mean) / dyn_std

    static_mean = X_static.mean(axis=0, keepdims=True)
    static_std = X_static.std(axis=0, keepdims=True) + 1e-6
    X_static_norm = (X_static - static_mean) / static_std

    target_mean = float(dyn_mean[0, 0, target_idx])
    target_std = float(dyn_std[0, 0, target_idx])

    # ------------------ Target-time datasets ------------------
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

    # ------------------ Geographic graph support ------------------
    geographic_support = build_sparse_random_walk_support(
        edge_index=edge_index,
        num_nodes=N,
        make_undirected=True,
    )

    print(
        "Geographic support | "
        f"directed nonzero entries={geographic_support._nnz()}"
    )

    # ------------------ Model ------------------
    model = GraphWaveNet(
        num_nodes=N,
        input_channels=input_channels,
        fixed_supports=[geographic_support],
        output_dim=1,
        dropout=dropout,
        residual_channels=residual_channels,
        dilation_channels=dilation_channels,
        skip_channels=skip_channels,
        end_channels=end_channels,
        kernel_size=kernel_size,
        blocks=blocks,
        layers_per_block=layers_per_block,
        diffusion_order=diffusion_order,
        adaptive_adj_mode=adaptive_adj_mode,
        adaptive_embedding_dim=adaptive_embedding_dim,
        max_dense_adaptive_nodes=max_dense_adaptive_nodes,
    ).to(device)

    print("Graph WaveNet receptive field:", model.receptive_field)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_mse = float("inf")
    best_val_mae_original = float("inf")
    best_epoch = -1
    best_state_dict = None

    # ------------------ Training ------------------
    for epoch in range(1, num_epochs + 1):
        train_objective, train_mse = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            loss_mode=loss_mode,
            target_mean=target_mean,
            target_std=target_std,
            max_grad_norm=max_grad_norm,
        )

        val_mse, val_mae_original = eval_one_epoch(
            model=model,
            dataloader=val_loader,
            device=device,
            target_mean=target_mean,
            target_std=target_std,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Train objective: {train_objective:.6f} | "
            f"Train normalized MSE: {train_mse:.6f} | "
            f"Validation normalized MSE: {val_mse:.6f} | "
            f"Validation MAE original scale: "
            f"{val_mae_original:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_val_mae_original = val_mae_original
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

    if best_state_dict is None:
        raise RuntimeError("No valid checkpoint was selected.")

    model.load_state_dict(best_state_dict)

    # The untouched test period is evaluated later using the common evaluator.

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
            "model_name": model_label,
            "model_state_dict": model.state_dict(),
            "adaptive_adj_mode": adaptive_adj_mode,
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
            "best_val_mae_original_scale": best_val_mae_original,
            "loss_mode": loss_mode,
            "hotspot_abs_threshold": hotspot_abs_threshold,
            "hotspot_topk_p": hotspot_topk_p,
            "hotspot_topk_value": hotspot_topk_value,
            "num_nodes": int(N),
            "num_dynamic_features": int(F_dyn),
            "num_static_features": int(F_static),
            "input_channels": int(input_channels),
            "output_dim": 1,
            "residual_channels": residual_channels,
            "dilation_channels": dilation_channels,
            "skip_channels": skip_channels,
            "end_channels": end_channels,
            "dropout": dropout,
            "kernel_size": kernel_size,
            "blocks": blocks,
            "layers_per_block": layers_per_block,
            "diffusion_order": diffusion_order,
            "adaptive_embedding_dim": adaptive_embedding_dim,
            "receptive_field": model.receptive_field,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "fixed_support_type": "sparse_random_walk",
            "make_undirected": True,
        },
        save_path,
    )

    print(
        f"Saved: {save_path}\n"
        f"Best epoch: {best_epoch}\n"
        f"Best validation MSE (normalized): "
        f"{best_val_mse:.6f}\n"
        f"Best validation MAE (original scale): "
        f"{best_val_mae_original:.6f}\n"
        "Held-out test period was not evaluated during training."
    )


# ---------------------------------------------------------------------
# Multi-seed and multi-horizon runner
# ---------------------------------------------------------------------
if __name__ == "__main__":
    SEEDS = [0, 1, 2]
    PRED_HORIZONS = [3, 7, 14, 21]

    # "dense" = canonical adaptive Graph WaveNet, generally infeasible for
    # several thousand nodes.
    #
    # "none" = scalable fixed-adjacency Graph WaveNet variant.
    ADAPTIVE_ADJ_MODE: AdaptiveAdjMode = "none"

    total_start = time.time()

    for horizon in PRED_HORIZONS:
        for seed in SEEDS:
            run_start = time.time()

            main(
                seed=seed,
                pred_horizon=horizon,
                adaptive_adj_mode=ADAPTIVE_ADJ_MODE,
            )

            print(
                f"Horizon {horizon}, seed {seed} finished in "
                f"{time.time() - run_start:.2f} seconds"
            )

    print(
        f"All runs finished in "
        f"{time.time() - total_start:.2f} seconds"
    )