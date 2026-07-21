# -*- coding: utf-8 -*-
"""
Offline evaluation for Graph WaveNet on the DeSO forecasting task.

Compatible with checkpoints produced by ``offline_graph_wavenet_deso.py``.

Evaluation design
-----------------
- Loads the validation-selected Graph WaveNet checkpoint.
- Reconstructs the exact geographic random-walk support used in training.
- Reads the 70%/10%/20% temporal boundaries and normalization statistics
  directly from the checkpoint.
- Never updates or fine-tunes the model during evaluation.
- Generates daily DeSO-level predictions for every valid target date.
- Computes the manuscript's primary RMSE, MAE, and R² after weekly temporal
  aggregation.
- Saves the same prediction tables, diagnostic metrics, hotspot metrics, and
  figures as the STGCN/STGCN-AG offline evaluators.
- Includes forecasting horizon and seed in every output filename.

Important
---------
Keep WEEKLY_AGGREGATION, WEEKLY_RULE, and REQUIRE_COMPLETE_WEEKS identical
for every model in the final comparison.

The default MODEL_VARIANT is ``fixed``, matching the scalable training script
configuration:
    adaptive_adj_mode = "none"

Set MODEL_VARIANT = "adaptive" only when checkpoints were actually trained
with the canonical dense adaptive adjacency:
    adaptive_adj_mode = "dense"
"""

from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score

from data_loading import load_dynamic_features, load_static_features


AdaptiveAdjMode = Literal["dense", "none"]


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

# Must match the checkpoints produced during training:
#   "fixed"    -> adaptive_adj_mode == "none"
#   "adaptive" -> adaptive_adj_mode == "dense"
MODEL_VARIANT = "fixed"
if MODEL_VARIANT not in {"fixed", "adaptive"}:
    raise ValueError("MODEL_VARIANT must be 'fixed' or 'adaptive'.")

MODEL_PREFIX = f"1_graph_wavenet_{MODEL_VARIANT}"

WEEKLY_AGGREGATION = "sum"
WEEKLY_RULE = "W-SUN"
REQUIRE_COMPLETE_WEEKS = True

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
        checkpoint = torch.load(path, map_location=device)

    required_keys = {
        "model_state_dict",
        "adaptive_adj_mode",
        "dyn_mean",
        "dyn_std",
        "static_mean",
        "static_std",
        "target_feature_name",
        "input_len",
        "pred_horizon",
        "t_train_end",
        "t_val_end",
        "num_nodes",
        "num_dynamic_features",
        "num_static_features",
        "input_channels",
    }
    missing = sorted(required_keys.difference(checkpoint.keys()))
    if missing:
        raise KeyError(
            "Checkpoint is missing required fields: " + ", ".join(missing)
        )

    return checkpoint


def expected_adaptive_mode(model_variant: str) -> AdaptiveAdjMode:
    if model_variant == "fixed":
        return "none"
    if model_variant == "adaptive":
        return "dense"
    raise ValueError(f"Unsupported model variant: {model_variant!r}")


def validate_checkpoint_against_data(
    checkpoint: Dict,
    X_dyn: np.ndarray,
    dyn_cols: Iterable[str],
    X_static: np.ndarray,
    static_cols: Iterable[str],
    expected_horizon: int,
    expected_variant: str,
) -> None:
    if int(checkpoint["pred_horizon"]) != int(expected_horizon):
        raise ValueError(
            "Checkpoint horizon does not match the requested horizon: "
            f"{checkpoint['pred_horizon']} != {expected_horizon}."
        )

    expected_mode = expected_adaptive_mode(expected_variant)
    actual_mode = str(checkpoint["adaptive_adj_mode"])
    if actual_mode != expected_mode:
        raise ValueError(
            "Checkpoint adaptive-adjacency mode does not match MODEL_VARIANT: "
            f"{actual_mode!r} != {expected_mode!r}."
        )

    allowed_names = {
        "none": {"GraphWaveNet-FixedAdj"},
        "dense": {"GraphWaveNet"},
    }
    saved_name = checkpoint.get("model_name")
    if saved_name is not None and saved_name not in allowed_names[expected_mode]:
        raise ValueError(
            f"Unexpected Graph WaveNet model name: {saved_name!r}."
        )

    if int(checkpoint["num_nodes"]) != X_dyn.shape[1]:
        raise ValueError(
            "Node count does not match checkpoint: "
            f"{X_dyn.shape[1]} != {checkpoint['num_nodes']}."
        )

    if int(checkpoint["num_dynamic_features"]) != X_dyn.shape[2]:
        raise ValueError("Dynamic feature count does not match checkpoint.")

    if int(checkpoint["num_static_features"]) != X_static.shape[1]:
        raise ValueError("Static feature count does not match checkpoint.")

    expected_input_channels = X_dyn.shape[2] + X_static.shape[1]
    if int(checkpoint["input_channels"]) != expected_input_channels:
        raise ValueError(
            "Combined input-channel count does not match checkpoint: "
            f"{expected_input_channels} != {checkpoint['input_channels']}."
        )

    saved_dyn_cols = checkpoint.get("dynamic_feature_names")
    if saved_dyn_cols is not None and list(saved_dyn_cols) != list(dyn_cols):
        raise ValueError("Dynamic feature names/order do not match checkpoint.")

    saved_static_cols = checkpoint.get("static_feature_names")
    if saved_static_cols is not None and list(saved_static_cols) != list(static_cols):
        raise ValueError("Static feature names/order do not match checkpoint.")

    support_type = checkpoint.get("fixed_support_type")
    if support_type is not None and support_type != "sparse_random_walk":
        raise ValueError(
            f"Unsupported fixed support type in checkpoint: {support_type!r}."
        )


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


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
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


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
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
    model: GraphWaveNet,
    X_dyn: np.ndarray,
    X_dyn_norm: np.ndarray,
    X_static_norm: np.ndarray,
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

    times = pd.to_datetime(np.asarray(times))
    total_time = X_dyn.shape[0]
    max_start = total_time - input_len - pred_horizon + 1

    chunks: List[pd.DataFrame] = []

    with torch.no_grad():
        for start_index in range(max_start):
            target_index = start_index + input_len + pred_horizon - 1
            phase = phase_from_target_index(
                target_index=target_index,
                t_train_end=t_train_end,
                t_val_end=t_val_end,
            )

            # [L, N, F_dyn]
            x_dyn_window = X_dyn_norm_t[
                start_index : start_index + input_len
            ]

            # Repeat static features across the historical input window.
            # [L, N, F_static]
            x_static_window = X_static_norm_t.unsqueeze(0).expand(
                input_len,
                -1,
                -1,
            )

            # [L, N, F_total] -> [1, F_total, N, L]
            x_all = torch.cat(
                [x_dyn_window, x_static_window],
                dim=-1,
            )
            x_model = (
                x_all.permute(2, 1, 0)
                .unsqueeze(0)
                .contiguous()
            )

            raw_output = model(x_model)       # [1, 1, N, 1]
            y_pred_norm = raw_output[0, 0, :, 0]
            y_pred = (
                y_pred_norm.detach().cpu().numpy()
                * target_std
                + target_mean
            )
            y_true = X_dyn[target_index, :, target_idx]

            chunk = pd.DataFrame(
                {
                    "time": np.repeat(
                        times[target_index],
                        len(deso_list),
                    ),
                    "target_index": np.repeat(
                        target_index,
                        len(deso_list),
                    ),
                    "phase": np.repeat(phase, len(deso_list)),
                    DESO_COL: deso_list,
                    "y_true": y_true.astype(float),
                    "y_pred": y_pred.astype(float),
                }
            )

            if (
                hotspot_abs_threshold is not None
                and np.isfinite(hotspot_abs_threshold)
            ):
                chunk["hotspot_true_abs"] = (
                    chunk["y_true"] >= hotspot_abs_threshold
                )
                chunk["hotspot_pred_abs"] = (
                    chunk["y_pred"] >= hotspot_abs_threshold
                )

            if (
                hotspot_topk_value is not None
                and np.isfinite(hotspot_topk_value)
            ):
                chunk["hotspot_true_topk"] = (
                    chunk["y_true"] >= hotspot_topk_value
                )
                chunk["hotspot_pred_topk"] = (
                    chunk["y_pred"] >= hotspot_topk_value
                )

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
        raise ValueError(
            "WEEKLY_AGGREGATION must be either 'sum' or 'mean'."
        )

    df = daily_predictions.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["week_start"] = (
        df["time"].dt.to_period(weekly_rule).dt.start_time
    )

    grouped = (
        df.groupby(
            ["phase", DESO_COL, "week_start"],
            as_index=False,
        )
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
            "Weekly aggregation produced no rows. Check the weekly rule "
            "and complete-week requirement."
        )

    grouped["week_end"] = (
        grouped["week_start"] + pd.Timedelta(days=6)
    )
    return grouped.reset_index(drop=True)


def compute_micro_metrics(
    prediction_df: pd.DataFrame,
    model_name: str,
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
                "model": model_name,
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
    model_name: str,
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
                "model": model_name,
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
                    "model": model_name,
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "resolution": resolution,
                    "phase": phase,
                    "RMSE_macro": float(
                        np.nanmean(
                            [
                                row["RMSE"]
                                for row in phase_deso_metrics
                            ]
                        )
                    ),
                    "MAE_macro": float(
                        np.nanmean(
                            [
                                row["MAE"]
                                for row in phase_deso_metrics
                            ]
                        )
                    ),
                    "R2_macro": float(
                        np.nanmean(
                            [
                                row["R2"]
                                for row in phase_deso_metrics
                            ]
                        )
                    ),
                    "N_desos": len(phase_deso_metrics),
                }
            )

    return pd.DataFrame(per_deso_rows), pd.DataFrame(macro_rows)


def compute_hotspot_metrics(
    daily_predictions: pd.DataFrame,
    model_name: str,
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    rows: List[Dict] = []

    definitions = {
        "absolute": (
            "hotspot_true_abs",
            "hotspot_pred_abs",
        ),
        "training_percentile": (
            "hotspot_true_topk",
            "hotspot_pred_topk",
        ),
    }

    for definition, (true_col, pred_col) in definitions.items():
        if (
            true_col not in daily_predictions
            or pred_col not in daily_predictions
        ):
            continue

        for phase in ["train", "validation", "test"]:
            phase_df = daily_predictions[
                daily_predictions["phase"] == phase
            ]
            if phase_df.empty:
                continue

            metrics = binary_metrics(
                phase_df[true_col].to_numpy(),
                phase_df[pred_col].to_numpy(),
            )
            rows.append(
                {
                    "model": model_name,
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

    min_value = float(
        min(
            plot_df["y_true"].min(),
            plot_df["y_pred"].min(),
        )
    )
    max_value = float(
        max(
            plot_df["y_true"].max(),
            plot_df["y_pred"].max(),
        )
    )
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        "--",
        linewidth=1,
    )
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
        daily_predictions.groupby(
            ["phase", "time"],
            as_index=False,
        )
        .agg(
            y_true=("y_true", "mean"),
            y_pred=("y_pred", "mean"),
        )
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
    model_name: str,
) -> None:
    test_df = daily_predictions[
        daily_predictions["phase"] == "test"
    ].copy()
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
    plt.plot(
        daily_rmse["time"],
        daily_rmse["RMSE"],
        linewidth=1.5,
    )
    plt.xlabel("Date")
    plt.ylabel("Daily RMSE across DeSOs")
    plt.title(f"{model_name} held-out test-period RMSE")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_example_test_map(
    daily_predictions: pd.DataFrame,
    geojson_path: str,
    out_file: Path,
    model_name: str,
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

    test_df = daily_predictions[
        daily_predictions["phase"] == "test"
    ]
    if test_df.empty:
        return

    example_time = pd.to_datetime(test_df["time"].min())
    slice_df = test_df[
        test_df["time"] == example_time
    ][[DESO_COL, "y_pred"]]

    gdf = gpd.read_file(geojson)
    gdf[DESO_COL] = gdf[DESO_COL].astype(str)

    slice_df = slice_df.copy()
    slice_df[DESO_COL] = slice_df[DESO_COL].astype(str)

    map_df = gdf.merge(
        slice_df,
        on=DESO_COL,
        how="left",
    )

    fig, ax = plt.subplots(figsize=(8, 10))
    map_df.plot(
        column="y_pred",
        ax=ax,
        legend=True,
    )
    ax.set_title(
        f"{model_name} prediction on {example_time.date()}"
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


# ---------------------------------------------------------------------
# Main evaluation for one horizon and seed
# ---------------------------------------------------------------------
def run_evaluation(
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    set_seed(seed)

    print(
        f"\n===== Offline Graph WaveNet evaluation | "
        f"variant={MODEL_VARIANT} | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    checkpoint_path = Path(
        f"./1_graph_wavenet_{MODEL_VARIANT}_best_model_"
        f"h{pred_horizon}_seed_{seed}.pt"
    )
    output_stem = (
        f"{MODEL_PREFIX}_h{pred_horizon}_seed_{seed}"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Using device:", device)

    checkpoint = load_checkpoint(
        path=checkpoint_path,
        device=device,
    )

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
        expected_variant=MODEL_VARIANT,
    )

    model_name = str(
        checkpoint.get(
            "model_name",
            (
                "GraphWaveNet"
                if checkpoint["adaptive_adj_mode"] == "dense"
                else "GraphWaveNet-FixedAdj"
            ),
        )
    )

    target_feature_name = checkpoint["target_feature_name"]
    if target_feature_name not in dyn_cols:
        raise ValueError(
            f"Target feature {target_feature_name!r} "
            "was not found in dyn_cols."
        )
    target_idx = dyn_cols.index(target_feature_name)

    input_len = int(checkpoint["input_len"])
    t_train_end = int(checkpoint["t_train_end"])
    t_val_end = int(checkpoint["t_val_end"])

    total_time, num_nodes, _ = X_dyn.shape
    if not (0 < t_train_end < t_val_end < total_time):
        raise ValueError(
            "Invalid split boundaries stored in checkpoint."
        )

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

    # The predefined graph support is intentionally not stored in the
    # state_dict because it is a non-persistent model buffer. Reconstruct
    # it exactly as in training.
    make_undirected = bool(
        checkpoint.get("make_undirected", True)
    )
    geographic_support = build_sparse_random_walk_support(
        edge_index=edge_index,
        num_nodes=num_nodes,
        make_undirected=make_undirected,
    )

    adaptive_mode = str(checkpoint["adaptive_adj_mode"])
    if adaptive_mode not in {"none", "dense"}:
        raise ValueError(
            f"Unsupported adaptive_adj_mode: {adaptive_mode!r}."
        )

    # Read the architecture from the checkpoint. Fallbacks match the
    # training script and are included only for backward compatibility.
    model = GraphWaveNet(
        num_nodes=num_nodes,
        input_channels=int(checkpoint["input_channels"]),
        fixed_supports=[geographic_support],
        output_dim=int(checkpoint.get("output_dim", 1)),
        dropout=float(checkpoint.get("dropout", 0.4)),
        residual_channels=int(
            checkpoint.get("residual_channels", 64)
        ),
        dilation_channels=int(
            checkpoint.get("dilation_channels", 64)
        ),
        skip_channels=int(
            checkpoint.get("skip_channels", 256)
        ),
        end_channels=int(
            checkpoint.get("end_channels", 512)
        ),
        kernel_size=int(checkpoint.get("kernel_size", 2)),
        blocks=int(checkpoint.get("blocks", 2)),
        layers_per_block=int(
            checkpoint.get("layers_per_block", 3)
        ),
        diffusion_order=int(
            checkpoint.get("diffusion_order", 2)
        ),
        adaptive_adj_mode=adaptive_mode,
        adaptive_embedding_dim=int(
            checkpoint.get("adaptive_embedding_dim", 10)
        ),
        # A dense checkpoint, if one exists, must be allowed to load.
        # This does not make dense inference scalable; it only avoids an
        # artificial reconstruction guard after successful training.
        max_dense_adaptive_nodes=max(1500, num_nodes),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    if "receptive_field" in checkpoint:
        saved_rf = int(checkpoint["receptive_field"])
        if model.receptive_field != saved_rf:
            raise ValueError(
                "Reconstructed receptive field does not match checkpoint: "
                f"{model.receptive_field} != {saved_rf}."
            )

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )
    deso_list = (
        nodes_df[DESO_COL].astype(str).to_numpy()
    )

    daily_predictions = generate_daily_predictions(
        model=model,
        X_dyn=X_dyn,
        X_dyn_norm=X_dyn_norm,
        X_static_norm=X_static_norm,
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
        hotspot_abs_threshold=checkpoint.get(
            "hotspot_abs_threshold"
        ),
        hotspot_topk_value=checkpoint.get(
            "hotspot_topk_value"
        ),
    )

    daily_path = Path(
        f"{output_stem}_daily_predictions.csv"
    )
    daily_predictions.to_csv(
        daily_path,
        index=False,
    )
    print(f"Saved daily predictions: {daily_path}")

    weekly_predictions = aggregate_weekly_predictions(
        daily_predictions=daily_predictions,
        aggregation=WEEKLY_AGGREGATION,
        weekly_rule=WEEKLY_RULE,
        require_complete_weeks=REQUIRE_COMPLETE_WEEKS,
    )
    weekly_path = Path(
        f"{output_stem}_weekly_predictions.csv"
    )
    weekly_predictions.to_csv(
        weekly_path,
        index=False,
    )
    print(f"Saved weekly predictions: {weekly_path}")

    # Daily metrics are diagnostic. Weekly micro metrics are the primary
    # manuscript comparison metrics.
    daily_micro = compute_micro_metrics(
        prediction_df=daily_predictions,
        model_name=model_name,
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
        model_name=model_name,
        seed=seed,
        pred_horizon=pred_horizon,
        resolution=f"weekly_{WEEKLY_AGGREGATION}",
    )
    weekly_micro_path = Path(
        f"{output_stem}_weekly_micro_metrics.csv"
    )
    weekly_micro.to_csv(
        weekly_micro_path,
        index=False,
    )

    weekly_deso, weekly_macro = (
        compute_deso_and_macro_metrics(
            prediction_df=weekly_predictions,
            model_name=model_name,
            seed=seed,
            pred_horizon=pred_horizon,
            resolution=f"weekly_{WEEKLY_AGGREGATION}",
        )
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
        model_name=model_name,
        seed=seed,
        pred_horizon=pred_horizon,
    )
    if not hotspot_metrics.empty:
        hotspot_metrics.to_csv(
            f"{output_stem}_daily_hotspot_metrics.csv",
            index=False,
        )

    test_metrics = weekly_micro[
        weekly_micro["phase"] == "test"
    ]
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
        out_file=Path(
            f"{output_stem}_weekly_scatter.png"
        ),
        seed=seed,
    )
    save_daily_mean_timeseries(
        daily_predictions=daily_predictions,
        out_file=Path(
            f"{output_stem}_daily_mean_timeseries.png"
        ),
    )
    save_test_daily_rmse(
        daily_predictions=daily_predictions,
        out_file=Path(
            f"{output_stem}_test_daily_rmse.png"
        ),
        model_name=model_name,
    )
    save_example_test_map(
        daily_predictions=daily_predictions,
        geojson_path=GEOJSON_PATH,
        out_file=Path(
            f"{output_stem}_example_test_map.png"
        ),
        model_name=model_name,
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
        combined_metrics = pd.concat(
            all_metric_frames,
            ignore_index=True,
        )
        combined_metrics.to_csv(
            f"{MODEL_PREFIX}_all_runs_weekly_micro_metrics.csv",
            index=False,
        )

        test_only = combined_metrics[
            combined_metrics["phase"] == "test"
        ].copy()

        if not test_only.empty:
            summary = (
                test_only.groupby(
                    ["model", "pred_horizon", "resolution"],
                    as_index=False,
                )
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

    print(
        f"\nAll evaluations finished in "
        f"{time.time() - start_time:.2f} seconds"
    )