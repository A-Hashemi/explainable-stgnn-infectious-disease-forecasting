# -*- coding: utf-8 -*-
"""
Offline evaluation for the Scalable Graph Predictor (SGP) on the DeSO
infectious-disease forecasting task.

Compatible with checkpoints produced by ``offline_sgp_deso.py``.

Evaluation design
-----------------
- Loads the validation-selected SGP checkpoint for each seed and horizon.
- Reconstructs the exact fixed randomized temporal encoder, sparse graph shift,
  and structured decoder used during training.
- Reads normalization statistics and the 70%/10%/20% target-time boundaries
  directly from the checkpoint.
- Never updates, fine-tunes, or re-selects the model during evaluation.
- Generates daily DeSO-level predictions for every valid target date.
- Computes the manuscript's primary RMSE, MAE, and R² after identical weekly
  temporal aggregation.
- Saves daily/weekly predictions, micro and DeSO-level metrics, macro metrics,
  optional hotspot metrics, and diagnostic figures.
- Includes the forecasting horizon and seed in every output filename.

Embedding cache
---------------
The evaluator first attempts to reuse the seed-specific SGP embedding cache
created by the training script. Reusing the cache is mathematically identical
and considerably faster because the SGP encoder is fixed. If the cache is
missing or inconsistent, embeddings are recomputed from the checkpoint's fixed
encoder and the normalized input windows.

Important
---------
Keep WEEKLY_AGGREGATION, WEEKLY_RULE, and REQUIRE_COMPLETE_WEEKS identical for
STGCN, STGCN-AG, STGAT, STGAT-AG, LSTM, Random Forest, XGBoost, Graph WaveNet,
SGP, and every other advanced forecasting baseline.
"""

from __future__ import annotations
from repository_paths import DATA_DIR

import json
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score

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
MODEL_PREFIX = "1_sgp"
MODEL_DISPLAY_NAME = "SGP"

WEEKLY_AGGREGATION = "sum"  # Allowed: "sum" or "mean".
WEEKLY_RULE = "W-SUN"       # Calendar weeks ending on Sunday.
REQUIRE_COMPLETE_WEEKS = True

# Reuse precomputed SGP embeddings when the cache from training exists.
USE_EXISTING_EMBEDDING_CACHE = True
SGP_CACHE_ROOT = Path("./sgp_embedding_cache")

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
# Sparse undirected graph shift
# ---------------------------------------------------------------------
def build_symmetric_normalized_support(
    edge_index: np.ndarray,
    num_nodes: int,
) -> torch.Tensor:
    """
    Construct sparse D^{-1/2} A D^{-1/2} for an undirected graph.

    Explicit self-loops are removed because spatial order 0 is retained as a
    separate identity representation in SGP.
    """
    edge_index = np.asarray(edge_index)

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            "edge_index must have shape [2, E], "
            f"got {edge_index.shape}."
        )
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive.")

    src = edge_index[0].astype(np.int64, copy=False)
    dst = edge_index[1].astype(np.int64, copy=False)

    if src.size == 0:
        raise ValueError("edge_index contains no edges.")
    if src.min() < 0 or dst.min() < 0:
        raise ValueError("edge_index contains negative indices.")
    if src.max() >= num_nodes or dst.max() >= num_nodes:
        raise ValueError(
            "edge_index contains an index outside [0, num_nodes)."
        )

    # Remove self-loops.
    keep = src != dst
    src = src[keep]
    dst = dst[keep]

    # Enforce undirected connectivity.
    src_original = src
    dst_original = dst
    src = np.concatenate([src_original, dst_original])
    dst = np.concatenate([dst_original, src_original])

    # Deduplicate directed entries.
    encoded = src * np.int64(num_nodes) + dst
    encoded = np.unique(encoded)
    row = encoded // np.int64(num_nodes)
    col = encoded % np.int64(num_nodes)

    degree = np.bincount(row, minlength=num_nodes).astype(np.float64)
    inv_sqrt_degree = np.zeros(num_nodes, dtype=np.float64)

    non_isolated = degree > 0
    inv_sqrt_degree[non_isolated] = (
        1.0 / np.sqrt(degree[non_isolated])
    )

    values = (
        inv_sqrt_degree[row] * inv_sqrt_degree[col]
    ).astype(np.float32)

    indices = torch.as_tensor(
        np.vstack([row, col]),
        dtype=torch.long,
    )
    values_tensor = torch.as_tensor(
        values,
        dtype=torch.float32,
    )

    support = torch.sparse_coo_tensor(
        indices=indices,
        values=values_tensor,
        size=(num_nodes, num_nodes),
        dtype=torch.float32,
    )
    return support.coalesce()


# ---------------------------------------------------------------------
# Fixed randomized temporal encoder (DeepESN)
# ---------------------------------------------------------------------
class FixedReservoirLayer(nn.Module):
    """
    One fixed leaky-integrator reservoir layer.

    Parameters are registered in the state dictionary but are never optimized.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        leaking_rate: float,
        spectral_radius: float,
        density: float,
        input_scaling: float,
        generator: torch.Generator,
    ) -> None:
        super().__init__()

        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                "input_dim and hidden_dim must be positive."
            )
        if not (0.0 < leaking_rate <= 1.0):
            raise ValueError(
                "leaking_rate must lie in (0, 1]."
            )
        if spectral_radius <= 0.0:
            raise ValueError(
                "spectral_radius must be positive."
            )
        if not (0.0 < density <= 1.0):
            raise ValueError("density must lie in (0, 1].")
        if input_scaling <= 0.0:
            raise ValueError("input_scaling must be positive.")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.leaking_rate = float(leaking_rate)

        input_weight = (
            2.0
            * torch.rand(
                hidden_dim,
                input_dim,
                generator=generator,
            )
            - 1.0
        ) * input_scaling

        recurrent_weight = (
            2.0
            * torch.rand(
                hidden_dim,
                hidden_dim,
                generator=generator,
            )
            - 1.0
        )

        sparsity_mask = (
            torch.rand(
                hidden_dim,
                hidden_dim,
                generator=generator,
            )
            < density
        )
        recurrent_weight = recurrent_weight * sparsity_mask

        # Ensure that a pathological all-zero draw does not occur.
        if torch.count_nonzero(recurrent_weight) == 0:
            recurrent_weight[0, 0] = 1.0

        eigenvalues = torch.linalg.eigvals(
            recurrent_weight.double()
        )
        current_radius = float(
            torch.max(torch.abs(eigenvalues)).real.item()
        )

        if not np.isfinite(current_radius) or current_radius < 1e-12:
            recurrent_weight = torch.eye(hidden_dim)
            current_radius = 1.0

        recurrent_weight = (
            recurrent_weight
            * (spectral_radius / current_radius)
        ).float()

        bias = (
            2.0
            * torch.rand(
                hidden_dim,
                generator=generator,
            )
            - 1.0
        ) * input_scaling

        self.input_weight = nn.Parameter(
            input_weight.float(),
            requires_grad=False,
        )
        self.recurrent_weight = nn.Parameter(
            recurrent_weight,
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            bias.float(),
            requires_grad=False,
        )

    def update(
        self,
        layer_input: torch.Tensor,
        previous_state: torch.Tensor,
    ) -> torch.Tensor:
        candidate = torch.tanh(
            F.linear(layer_input, self.input_weight, self.bias)
            + F.linear(previous_state, self.recurrent_weight)
        )

        return (
            (1.0 - self.leaking_rate) * previous_state
            + self.leaking_rate * candidate
        )


class FixedDeepESN(nn.Module):
    """
    Fixed randomized recurrent encoder.

    Input:
        x_seq [L, N, F_dyn]

    Output:
        temporal embedding [N, F_dyn + layers * reservoir_size]

    The output concatenates the latest raw dynamic observation with the final
    state from every reservoir layer, following SGP's hierarchical temporal
    representation.
    """

    def __init__(
        self,
        input_dim: int,
        reservoir_size: int,
        num_layers: int,
        leaking_rate: float,
        spectral_radius: float,
        density: float,
        input_scaling: float,
        alpha_decay: bool,
        reservoir_seed: int,
    ) -> None:
        super().__init__()

        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        self.input_dim = int(input_dim)
        self.reservoir_size = int(reservoir_size)
        self.num_layers = int(num_layers)
        self.alpha_decay = bool(alpha_decay)
        self.reservoir_seed = int(reservoir_seed)

        generator = torch.Generator(device="cpu")
        generator.manual_seed(reservoir_seed)

        layers: List[FixedReservoirLayer] = []

        for layer_index in range(num_layers):
            layer_input_dim = (
                input_dim if layer_index == 0 else reservoir_size
            )

            layer_leaking_rate = leaking_rate
            if alpha_decay:
                layer_leaking_rate = max(
                    0.1,
                    leaking_rate - 0.1 * layer_index,
                )

            layers.append(
                FixedReservoirLayer(
                    input_dim=layer_input_dim,
                    hidden_dim=reservoir_size,
                    leaking_rate=layer_leaking_rate,
                    spectral_radius=spectral_radius,
                    density=density,
                    input_scaling=input_scaling,
                    generator=generator,
                )
            )

        self.layers = nn.ModuleList(layers)

        self.output_dim = (
            input_dim + num_layers * reservoir_size
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if x_seq.ndim != 3:
            raise ValueError(
                "x_seq must have shape [L, N, F_dyn], "
                f"got {tuple(x_seq.shape)}."
            )
        if x_seq.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} dynamic features, "
                f"got {x_seq.shape[-1]}."
            )

        input_len, num_nodes, _ = x_seq.shape

        states = [
            torch.zeros(
                num_nodes,
                self.reservoir_size,
                dtype=x_seq.dtype,
                device=x_seq.device,
            )
            for _ in range(self.num_layers)
        ]

        for time_index in range(input_len):
            current = x_seq[time_index]

            for layer_index, layer in enumerate(self.layers):
                states[layer_index] = layer.update(
                    layer_input=current,
                    previous_state=states[layer_index],
                )
                current = states[layer_index]

        return torch.cat(
            [x_seq[-1]] + states,
            dim=-1,
        )


# ---------------------------------------------------------------------
# Training-free SGP spatiotemporal encoder
# ---------------------------------------------------------------------
class SGPEncoder(nn.Module):
    """
    Combine fixed temporal encoding with sparse multi-order graph propagation.

    Output shape:
        [N, number_of_scales, temporal_embedding_dim]
    """

    def __init__(
        self,
        temporal_encoder: FixedDeepESN,
        spatial_order: int,
        include_global_attribute: bool,
    ) -> None:
        super().__init__()

        if spatial_order < 0:
            raise ValueError(
                "spatial_order must be non-negative."
            )

        self.temporal_encoder = temporal_encoder
        self.spatial_order = int(spatial_order)
        self.include_global_attribute = bool(
            include_global_attribute
        )

        self.temporal_embedding_dim = (
            temporal_encoder.output_dim
        )
        self.num_scales = (
            spatial_order
            + 1
            + int(include_global_attribute)
        )

        # Explicitly confirm that the encoder is fixed.
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(
        self,
        x_seq: torch.Tensor,
        support: torch.Tensor,
    ) -> torch.Tensor:
        temporal_embedding = self.temporal_encoder(x_seq)

        scales = [temporal_embedding]
        propagated = temporal_embedding

        for _ in range(self.spatial_order):
            propagated = torch.sparse.mm(
                support,
                propagated,
            )
            scales.append(propagated)

        if self.include_global_attribute:
            global_attribute = temporal_embedding.mean(
                dim=0,
                keepdim=True,
            )
            global_attribute = global_attribute.expand(
                temporal_embedding.shape[0],
                -1,
            )
            scales.append(global_attribute)

        return torch.stack(scales, dim=1)


# ---------------------------------------------------------------------
# Structured trainable SGP decoder
# ---------------------------------------------------------------------
class ResidualMLPBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.linear_1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear_2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.silu(self.linear_1(x))
        x = self.dropout(x)
        x = self.linear_2(x)
        x = self.dropout(x)
        return self.norm(residual + x)


class StructuredSGPDecoder(nn.Module):
    """
    Node-level trainable decoder.

    A separate linear projection is learned for every spatiotemporal scale.
    This is equivalent in purpose to the grouped first decoder layer used in
    the official SGP implementation.
    """

    def __init__(
        self,
        num_nodes: int,
        num_scales: int,
        scale_input_dim: int,
        static_dim: int,
        structured_hidden_total: int,
        mlp_hidden: int,
        num_residual_layers: int,
        dropout: float,
        use_node_embedding: bool,
        node_embedding_dim: int,
    ) -> None:
        super().__init__()

        if num_nodes <= 0:
            raise ValueError("num_nodes must be positive.")
        if num_scales <= 0:
            raise ValueError("num_scales must be positive.")
        if scale_input_dim <= 0:
            raise ValueError(
                "scale_input_dim must be positive."
            )
        if structured_hidden_total < num_scales:
            raise ValueError(
                "structured_hidden_total must be at least num_scales."
            )

        self.num_nodes = int(num_nodes)
        self.num_scales = int(num_scales)
        self.scale_input_dim = int(scale_input_dim)
        self.static_dim = int(static_dim)
        self.use_node_embedding = bool(use_node_embedding)

        # Make the total structured width exactly divisible by scale count.
        self.hidden_per_scale = (
            structured_hidden_total // num_scales
        )
        self.structured_output_dim = (
            self.hidden_per_scale * num_scales
        )

        self.scale_weight = nn.Parameter(
            torch.empty(
                num_scales,
                scale_input_dim,
                self.hidden_per_scale,
            )
        )
        self.scale_bias = nn.Parameter(
            torch.zeros(
                num_scales,
                self.hidden_per_scale,
            )
        )

        nn.init.xavier_uniform_(self.scale_weight)

        if use_node_embedding:
            self.node_embedding = nn.Embedding(
                num_nodes,
                node_embedding_dim,
            )
            self.node_embedding_projection = nn.Linear(
                node_embedding_dim,
                self.structured_output_dim,
                bias=False,
            )
        else:
            self.node_embedding = None
            self.node_embedding_projection = None

        decoder_input_dim = (
            self.structured_output_dim + static_dim
        )

        self.input_projection = nn.Linear(
            decoder_input_dim,
            mlp_hidden,
        )
        self.input_norm = nn.LayerNorm(mlp_hidden)
        self.dropout = nn.Dropout(dropout)

        self.residual_blocks = nn.ModuleList(
            [
                ResidualMLPBlock(
                    hidden_dim=mlp_hidden,
                    dropout=dropout,
                )
                for _ in range(num_residual_layers)
            ]
        )

        self.readout = nn.Linear(mlp_hidden, 1)

    def forward(
        self,
        encoded_nodes: torch.Tensor,
        static_features: torch.Tensor,
        node_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        encoded_nodes:
            [B_nodes, num_scales, scale_input_dim]
        static_features:
            [B_nodes, static_dim]
        node_ids:
            [B_nodes]

        Returns:
            [B_nodes]
        """
        if encoded_nodes.ndim != 3:
            raise ValueError(
                "encoded_nodes must have shape [B, S, D], "
                f"got {tuple(encoded_nodes.shape)}."
            )
        if encoded_nodes.shape[1] != self.num_scales:
            raise ValueError(
                "The number of encoded scales does not match "
                "the decoder."
            )
        if encoded_nodes.shape[2] != self.scale_input_dim:
            raise ValueError(
                "The encoded feature dimension does not match "
                "the decoder."
            )

        # Independent projection for each spatial/temporal scale.
        structured = torch.einsum(
            "bsd,sdh->bsh",
            encoded_nodes,
            self.scale_weight,
        )
        structured = structured + self.scale_bias.unsqueeze(0)
        structured = F.silu(structured)
        structured = self.dropout(structured)
        structured = structured.flatten(start_dim=1)

        if self.use_node_embedding:
            if (
                self.node_embedding is None
                or self.node_embedding_projection is None
            ):
                raise RuntimeError(
                    "Node embedding modules were not initialized."
                )
            positional = self.node_embedding_projection(
                self.node_embedding(node_ids)
            )
            structured = structured + positional

        if self.static_dim > 0:
            if static_features.ndim != 2:
                raise ValueError(
                    "static_features must have shape [B, F_static]."
                )
            structured = torch.cat(
                [structured, static_features],
                dim=-1,
            )

        hidden = F.silu(
            self.input_projection(structured)
        )
        hidden = self.input_norm(hidden)
        hidden = self.dropout(hidden)

        for block in self.residual_blocks:
            hidden = block(hidden)

        return self.readout(hidden).squeeze(-1)


class SGPModel(nn.Module):
    def __init__(
        self,
        encoder: SGPEncoder,
        decoder: StructuredSGPDecoder,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    @torch.no_grad()
    def encode_window(
        self,
        x_seq: torch.Tensor,
        support: torch.Tensor,
    ) -> torch.Tensor:
        self.encoder.eval()
        return self.encoder(x_seq, support)

    def decode_nodes(
        self,
        encoded_nodes: torch.Tensor,
        static_features: torch.Tensor,
        node_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.decoder(
            encoded_nodes=encoded_nodes,
            static_features=static_features,
            node_ids=node_ids,
        )


# ---------------------------------------------------------------------
# Optional read-only access to the training-time embedding cache
# ---------------------------------------------------------------------
class SGPEmbeddingCacheReader:
    """Read precomputed embeddings created by ``offline_sgp_deso.py``."""

    def __init__(
        self,
        cache_root: Path,
        fingerprint: str,
        expected_shape: Sequence[int],
        dtype_name: str,
    ) -> None:
        self.cache_dir = cache_root / str(fingerprint)
        self.data_path = self.cache_dir / "embeddings.dat"
        self.metadata_path = self.cache_dir / "metadata.json"
        self.shape = tuple(int(value) for value in expected_shape)

        if dtype_name == "float32":
            self.numpy_dtype = np.float32
        elif dtype_name == "float16":
            self.numpy_dtype = np.float16
        else:
            raise ValueError(
                f"Unsupported cache dtype {dtype_name!r}; expected "
                "'float32' or 'float16'."
            )

        self.dtype_name = str(dtype_name)
        self._memmap: Optional[np.memmap] = None

    @property
    def expected_size_bytes(self) -> int:
        return int(
            np.prod(self.shape)
            * np.dtype(self.numpy_dtype).itemsize
        )

    def is_valid(self) -> bool:
        if not self.data_path.exists() or not self.metadata_path.exists():
            return False

        try:
            metadata = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return False

        if metadata.get("complete") is not True:
            return False
        if tuple(metadata.get("shape", [])) != self.shape:
            return False
        if metadata.get("dtype") != self.dtype_name:
            return False
        if self.data_path.stat().st_size != self.expected_size_bytes:
            return False

        return True

    def open(self) -> None:
        if not self.is_valid():
            raise RuntimeError(
                f"Invalid or incomplete SGP cache: {self.cache_dir}"
            )

        self._memmap = np.memmap(
            self.data_path,
            mode="r",
            dtype=self.numpy_dtype,
            shape=self.shape,
        )

    def get(
        self,
        start_index: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self._memmap is None:
            self.open()

        if not (0 <= start_index < self.shape[0]):
            raise IndexError(
                f"start_index={start_index} is outside cache range "
                f"[0, {self.shape[0] - 1}]."
            )

        # Copy the read-only memmap slice and restore float32 for decoding.
        encoded = np.array(
            self._memmap[start_index],
            dtype=np.float32,
            copy=True,
        )
        return torch.from_numpy(encoded).to(device)


def get_usable_embedding_cache(
    checkpoint: Dict,
) -> Optional[SGPEmbeddingCacheReader]:
    if not USE_EXISTING_EMBEDDING_CACHE:
        return None

    fingerprint = checkpoint.get("cache_fingerprint")
    shape = checkpoint.get("cache_shape")
    dtype_name = checkpoint.get("cache_dtype")

    if fingerprint is None or shape is None or dtype_name is None:
        print(
            "Checkpoint contains no complete cache metadata; "
            "embeddings will be recomputed."
        )
        return None

    try:
        reader = SGPEmbeddingCacheReader(
            cache_root=SGP_CACHE_ROOT,
            fingerprint=str(fingerprint),
            expected_shape=shape,
            dtype_name=str(dtype_name),
        )
    except (TypeError, ValueError) as exc:
        print(f"Cannot initialize SGP cache reader: {exc}")
        return None

    if not reader.is_valid():
        print(
            f"SGP cache not found or inconsistent at {reader.cache_dir}; "
            "embeddings will be recomputed."
        )
        return None

    reader.open()
    print(f"Using existing SGP embedding cache: {reader.cache_dir}")
    return reader


# ---------------------------------------------------------------------
# Checkpoint and validation helpers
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
        "reservoir_size",
        "reservoir_layers",
        "leaking_rate",
        "spectral_radius",
        "reservoir_density",
        "input_scaling",
        "alpha_decay",
        "reservoir_seed",
        "spatial_order",
        "include_global_attribute",
        "structured_hidden_total",
        "mlp_hidden",
        "num_residual_layers",
        "decoder_dropout",
        "use_node_embedding",
        "node_embedding_dim",
    }

    missing = sorted(required_keys.difference(checkpoint.keys()))
    if missing:
        raise KeyError(
            "Checkpoint is missing required fields: "
            + ", ".join(missing)
        )

    return checkpoint


def validate_checkpoint_against_data(
    checkpoint: Dict,
    X_dyn: np.ndarray,
    dyn_cols: Iterable[str],
    X_static: np.ndarray,
    static_cols: Iterable[str],
    expected_horizon: int,
    expected_seed: int,
) -> None:
    if int(checkpoint["pred_horizon"]) != int(expected_horizon):
        raise ValueError(
            "Checkpoint horizon does not match the requested horizon: "
            f"{checkpoint['pred_horizon']} != {expected_horizon}."
        )

    if checkpoint.get("model_name") not in {None, "SGP"}:
        raise ValueError(
            f"Expected an SGP checkpoint, found "
            f"{checkpoint.get('model_name')!r}."
        )

    if int(checkpoint["num_nodes"]) != X_dyn.shape[1]:
        raise ValueError(
            "Node count does not match checkpoint: "
            f"{X_dyn.shape[1]} != {checkpoint['num_nodes']}."
        )

    if int(checkpoint["num_dynamic_features"]) != X_dyn.shape[2]:
        raise ValueError(
            "Dynamic feature count does not match checkpoint."
        )

    if int(checkpoint["num_static_features"]) != X_static.shape[1]:
        raise ValueError(
            "Static feature count does not match checkpoint."
        )

    if int(checkpoint["reservoir_seed"]) != int(expected_seed):
        raise ValueError(
            "Checkpoint reservoir seed does not match the requested seed: "
            f"{checkpoint['reservoir_seed']} != {expected_seed}."
        )

    saved_dyn_cols = checkpoint.get("dynamic_feature_names")
    if saved_dyn_cols is not None and list(saved_dyn_cols) != list(dyn_cols):
        raise ValueError(
            "Dynamic feature names/order do not match checkpoint."
        )

    saved_static_cols = checkpoint.get("static_feature_names")
    if (
        saved_static_cols is not None
        and list(saved_static_cols) != list(static_cols)
    ):
        raise ValueError(
            "Static feature names/order do not match checkpoint."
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
        raise ValueError(
            "y_true and y_pred must have identical shapes."
        )
    if y_true.size == 0:
        raise ValueError(
            "Cannot compute metrics on an empty array."
        )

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
def decode_all_nodes(
    model: SGPModel,
    encoded: torch.Tensor,
    X_static_norm_t: torch.Tensor,
    all_node_ids: torch.Tensor,
    node_batch_size: int,
) -> torch.Tensor:
    num_nodes = int(encoded.shape[0])
    prediction_chunks: List[torch.Tensor] = []

    for node_start in range(0, num_nodes, node_batch_size):
        node_end = min(node_start + node_batch_size, num_nodes)
        node_slice = slice(node_start, node_end)

        chunk = model.decode_nodes(
            encoded_nodes=encoded[node_slice],
            static_features=X_static_norm_t[node_slice],
            node_ids=all_node_ids[node_slice],
        )
        prediction_chunks.append(chunk)

    return torch.cat(prediction_chunks, dim=0)


def generate_daily_predictions(
    model: SGPModel,
    support: torch.Tensor,
    embedding_cache: Optional[SGPEmbeddingCacheReader],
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
    node_batch_size: int,
    hotspot_abs_threshold: Optional[float],
    hotspot_topk_value: Optional[float],
) -> pd.DataFrame:
    model.eval()

    X_static_norm_t = torch.as_tensor(
        X_static_norm,
        dtype=torch.float32,
        device=device,
    )
    all_node_ids = torch.arange(
        X_dyn.shape[1],
        dtype=torch.long,
        device=device,
    )

    times = pd.to_datetime(np.asarray(times))
    total_time = int(X_dyn.shape[0])
    max_start = total_time - input_len - pred_horizon + 1

    chunks: List[pd.DataFrame] = []

    with torch.no_grad():
        for start_index in range(max_start):
            target_index = (
                start_index + input_len + pred_horizon - 1
            )
            phase = phase_from_target_index(
                target_index=target_index,
                t_train_end=t_train_end,
                t_val_end=t_val_end,
            )

            if embedding_cache is not None:
                encoded = embedding_cache.get(
                    start_index=start_index,
                    device=device,
                )
            else:
                x_seq = torch.as_tensor(
                    X_dyn_norm[
                        start_index : start_index + input_len
                    ],
                    dtype=torch.float32,
                    device=device,
                )
                encoded = model.encode_window(
                    x_seq=x_seq,
                    support=support,
                )

            y_pred_norm = decode_all_nodes(
                model=model,
                encoded=encoded,
                X_static_norm_t=X_static_norm_t,
                all_node_ids=all_node_ids,
                node_batch_size=node_batch_size,
            )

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
                    "phase": np.repeat(
                        phase,
                        len(deso_list),
                    ),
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

            if (
                (start_index + 1) % 25 == 0
                or start_index + 1 == max_start
            ):
                print(
                    f"Generated {start_index + 1}/{max_start} "
                    "forecast windows"
                )

            del encoded, y_pred_norm

    if not chunks:
        raise RuntimeError(
            "No valid SGP prediction windows were generated."
        )

    prediction_df = pd.concat(chunks, ignore_index=True)
    prediction_df["time"] = pd.to_datetime(
        prediction_df["time"]
    )
    return prediction_df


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
    seed: int,
    pred_horizon: int,
    resolution: str,
) -> pd.DataFrame:
    rows: List[Dict] = []

    for phase in ["train", "validation", "test"]:
        phase_df = prediction_df[
            prediction_df["phase"] == phase
        ]
        if phase_df.empty:
            continue

        metrics = regression_metrics(
            phase_df["y_true"].to_numpy(),
            phase_df["y_pred"].to_numpy(),
        )
        rows.append(
            {
                "model": MODEL_DISPLAY_NAME,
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
        phase_df = prediction_df[
            prediction_df["phase"] == phase
        ]
        if phase_df.empty:
            continue

        phase_deso_metrics: List[Dict] = []

        for deso, group in phase_df.groupby(
            DESO_COL,
            sort=False,
        ):
            metrics = regression_metrics(
                group["y_true"].to_numpy(),
                group["y_pred"].to_numpy(),
            )
            row = {
                "model": MODEL_DISPLAY_NAME,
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
                    "model": MODEL_DISPLAY_NAME,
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
                    "model": MODEL_DISPLAY_NAME,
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
        min(plot_df["y_true"].min(), plot_df["y_pred"].min())
    )
    max_value = float(
        max(plot_df["y_true"].max(), plot_df["y_pred"].max())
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
    plt.title("SGP held-out test-period RMSE")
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
    map_df.plot(column="y_pred", ax=ax, legend=True)
    ax.set_title(f"SGP prediction on {example_time.date()}")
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
        f"\n===== Offline SGP evaluation | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    checkpoint_path = Path(
        f"./1_sgp_best_model_h{pred_horizon}_seed_{seed}.pt"
    )
    output_stem = (
        f"{MODEL_PREFIX}_h{pred_horizon}_seed_{seed}"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Using device:", device)

    checkpoint = load_checkpoint(
        checkpoint_path,
        device,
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
        expected_seed=seed,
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
    total_time = int(X_dyn.shape[0])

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

    X_dyn_norm = (
        (X_dyn - dyn_mean) / dyn_std
    ).astype(np.float32)
    X_static_norm = (
        (X_static - static_mean) / static_std
    ).astype(np.float32)

    support = build_symmetric_normalized_support(
        edge_index=edge_index,
        num_nodes=X_dyn.shape[1],
    ).to(device)

    temporal_encoder = FixedDeepESN(
        input_dim=X_dyn.shape[2],
        reservoir_size=int(checkpoint["reservoir_size"]),
        num_layers=int(checkpoint["reservoir_layers"]),
        leaking_rate=float(checkpoint["leaking_rate"]),
        spectral_radius=float(checkpoint["spectral_radius"]),
        density=float(checkpoint["reservoir_density"]),
        input_scaling=float(checkpoint["input_scaling"]),
        alpha_decay=bool(checkpoint["alpha_decay"]),
        reservoir_seed=int(checkpoint["reservoir_seed"]),
    )

    encoder = SGPEncoder(
        temporal_encoder=temporal_encoder,
        spatial_order=int(checkpoint["spatial_order"]),
        include_global_attribute=bool(
            checkpoint["include_global_attribute"]
        ),
    )

    decoder = StructuredSGPDecoder(
        num_nodes=X_dyn.shape[1],
        num_scales=encoder.num_scales,
        scale_input_dim=encoder.temporal_embedding_dim,
        static_dim=X_static.shape[1],
        structured_hidden_total=int(
            checkpoint["structured_hidden_total"]
        ),
        mlp_hidden=int(checkpoint["mlp_hidden"]),
        num_residual_layers=int(
            checkpoint["num_residual_layers"]
        ),
        dropout=float(checkpoint["decoder_dropout"]),
        use_node_embedding=bool(
            checkpoint["use_node_embedding"]
        ),
        node_embedding_dim=int(
            checkpoint["node_embedding_dim"]
        ),
    )

    model = SGPModel(
        encoder=encoder,
        decoder=decoder,
    ).to(device)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    if (
        "temporal_embedding_dim" in checkpoint
        and int(checkpoint["temporal_embedding_dim"])
        != int(encoder.temporal_embedding_dim)
    ):
        raise ValueError(
            "Reconstructed temporal embedding dimension does not "
            "match the checkpoint."
        )
    if (
        "num_scales" in checkpoint
        and int(checkpoint["num_scales"])
        != int(encoder.num_scales)
    ):
        raise ValueError(
            "Reconstructed number of SGP scales does not match "
            "the checkpoint."
        )

    embedding_cache = get_usable_embedding_cache(checkpoint)

    target_mean = float(dyn_mean[0, 0, target_idx])
    target_std = float(dyn_std[0, 0, target_idx])
    deso_list = nodes_df[DESO_COL].astype(str).to_numpy()
    node_batch_size = int(
        checkpoint.get("node_batch_size", 2048)
    )

    daily_predictions = generate_daily_predictions(
        model=model,
        support=support,
        embedding_cache=embedding_cache,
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
        node_batch_size=node_batch_size,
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
    daily_predictions.to_csv(daily_path, index=False)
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
    weekly_predictions.to_csv(weekly_path, index=False)
    print(f"Saved weekly predictions: {weekly_path}")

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
    weekly_micro_path = Path(
        f"{output_stem}_weekly_micro_metrics.csv"
    )
    weekly_micro.to_csv(
        weekly_micro_path,
        index=False,
    )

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
    )
    save_example_test_map(
        daily_predictions=daily_predictions,
        geojson_path=GEOJSON_PATH,
        out_file=Path(
            f"{output_stem}_example_test_map.png"
        ),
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
        f"\nAll SGP evaluations finished in "
        f"{time.time() - start_time:.2f} seconds"
    )