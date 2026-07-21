# -*- coding: utf-8 -*-
"""
Offline MSGNN evaluation for DeSO-level infectious-disease forecasting.

Compatible with checkpoints produced by ``offline_msgnn_deso.py``.

Evaluation design
-----------------
- Loads the validation-selected MSGNN checkpoint.
- Reconstructs the exact DeSO-to-municipality hierarchy and within-municipality
  aggregation weights saved during training.
- Reconstructs the undirected queen-contiguity micro graph from edge_index.npy.
- Never updates, fine-tunes, or re-selects the model on the held-out test period.
- Generates daily DeSO-level predictions for every valid target date.
- Computes the manuscript's primary RMSE, MAE, and R2 after complete W-SUN
  weekly temporal aggregation.
- Saves daily and weekly predictions, micro and macro metrics, optional hotspot
  metrics, model-diagnostic summaries, and diagnostic plots.
- Includes forecasting horizon and seed in every output filename.

The same WEEKLY_AGGREGATION, WEEKLY_RULE, and REQUIRE_COMPLETE_WEEKS settings
must be used for every model in the comparison.
"""

from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch.utils.data import Dataset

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
MODEL_PREFIX = "1_msgnn"
MODEL_LABEL = "MSGNN"

WEEKLY_AGGREGATION = "sum"  # Allowed: "sum" or "mean".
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

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------
# Leakage-free target-time dataset
# ---------------------------------------------------------------------
class TemporalSpatioTemporalDataset(Dataset):
    """
    For a sample beginning at s:

        input window = [s, ..., s + input_len - 1]
        target index = s + input_len + pred_horizon - 1

    Therefore, target_index - final_input_index = pred_horizon.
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
                "Dynamic and static arrays have different node counts."
            )

        self.X_dyn = torch.as_tensor(X_dyn, dtype=torch.float32)
        self.X_static = torch.as_tensor(X_static, dtype=torch.float32)

        self.input_len = int(input_len)
        self.pred_horizon = int(pred_horizon)
        self.target_feature_idx = int(target_feature_idx)

        total_time = int(X_dyn.shape[0])
        first_valid_target = input_len + pred_horizon - 1

        if t_min_target < first_valid_target:
            raise ValueError(
                f"t_min_target={t_min_target} is before the first valid "
                f"target {first_valid_target}."
            )
        if t_max_target >= total_time:
            raise ValueError(
                f"t_max_target={t_max_target} exceeds T-1={total_time - 1}."
            )
        if t_min_target > t_max_target:
            raise ValueError("t_min_target must not exceed t_max_target.")

        starts: List[int] = []
        for start_index in range(
            total_time - input_len - pred_horizon + 1
        ):
            target_index = (
                start_index + input_len + pred_horizon - 1
            )
            if t_min_target <= target_index <= t_max_target:
                starts.append(start_index)

        self.start_indices = np.asarray(starts, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.start_indices))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start_index = int(self.start_indices[idx])
        target_index = (
            start_index + self.input_len + self.pred_horizon - 1
        )

        return {
            "x_seq": self.X_dyn[
                start_index : start_index + self.input_len
            ],  # [L, N, F_dyn]
            "x_static": self.X_static,  # [N, F_static]
            "y": self.X_dyn[
                target_index, :, self.target_feature_idx
            ],  # [N]
            "target_index": torch.tensor(
                target_index,
                dtype=torch.long,
            ),
        }


# ---------------------------------------------------------------------
# Hierarchy construction: DeSO -> municipality
# ---------------------------------------------------------------------
MUNICIPALITY_COLUMN_CANDIDATES = (
    "municipality_code",
    "municipality",
    "kommun_kod",
    "kommunkod",
    "kommun",
    "KOMMUNKOD",
    "KommunKod",
)


@dataclass(frozen=True)
class Hierarchy:
    micro_to_macro: np.ndarray
    macro_codes: np.ndarray
    mapping_source: str


def infer_deso_column(nodes_df, preferred: str = "DeSO") -> str:
    if preferred in nodes_df.columns:
        return preferred

    lower_to_original = {
        str(column).lower(): str(column)
        for column in nodes_df.columns
    }
    for candidate in ("deso", "deso_code", "desokod"):
        if candidate in lower_to_original:
            return lower_to_original[candidate]

    raise KeyError(
        "Could not identify the DeSO identifier column in nodes_df. "
        f"Available columns: {list(nodes_df.columns)}"
    )


def build_deso_municipality_hierarchy(
    nodes_df,
    deso_col: str,
) -> Hierarchy:
    municipality_col: Optional[str] = None

    for candidate in MUNICIPALITY_COLUMN_CANDIDATES:
        if candidate in nodes_df.columns:
            municipality_col = candidate
            break

    if municipality_col is None:
        lower_to_original = {
            str(column).lower(): str(column)
            for column in nodes_df.columns
        }
        for candidate in MUNICIPALITY_COLUMN_CANDIDATES:
            match = lower_to_original.get(candidate.lower())
            if match is not None:
                municipality_col = match
                break

    if municipality_col is not None:
        raw_codes = (
            nodes_df[municipality_col]
            .astype(str)
            .str.strip()
            .to_numpy()
        )
        mapping_source = f"column:{municipality_col}"
    else:
        deso_codes = (
            nodes_df[deso_col]
            .astype(str)
            .str.strip()
        )

        invalid = ~deso_codes.str.match(r"^[0-9]{4}.+")
        if bool(invalid.any()):
            examples = deso_codes[invalid].head(5).tolist()
            raise ValueError(
                "Municipality codes were not available explicitly and some "
                "DeSO identifiers do not begin with four digits. Cannot "
                f"derive the macro hierarchy. Examples: {examples}"
            )

        raw_codes = deso_codes.str[:4].to_numpy()
        mapping_source = "first_four_characters_of_DeSO"

    if any(code == "" or code.lower() == "nan" for code in raw_codes):
        raise ValueError("The municipality mapping contains missing codes.")

    macro_codes, inverse = np.unique(
        raw_codes.astype(str),
        return_inverse=True,
    )

    if len(macro_codes) < 2:
        raise ValueError(
            "The inferred hierarchy contains fewer than two municipalities."
        )

    counts = np.bincount(inverse, minlength=len(macro_codes))
    if np.any(counts == 0):
        raise RuntimeError("A macro group contains no DeSO nodes.")

    return Hierarchy(
        micro_to_macro=inverse.astype(np.int64),
        macro_codes=macro_codes.astype(str),
        mapping_source=mapping_source,
    )


def find_population_feature(
    static_cols: Sequence[str],
) -> Optional[int]:
    normalized = [
        str(column).strip().lower().replace(" ", "_")
        for column in static_cols
    ]

    preferred = (
        "population",
        "total_population",
        "population_total",
        "pop",
        "befolkning",
    )
    for name in preferred:
        if name in normalized:
            return normalized.index(name)

    for idx, name in enumerate(normalized):
        if "population" in name or "befolk" in name:
            return idx

    return None


def build_within_macro_weights(
    X_static_raw: np.ndarray,
    static_cols: Sequence[str],
    micro_to_macro: np.ndarray,
    num_macro_nodes: int,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Build positive DeSO weights summing to one within each municipality.

    Population weights are used when a population feature is identifiable;
    otherwise equal weights are used.
    """
    population_idx = find_population_feature(static_cols)

    if population_idx is None:
        raw_weights = np.ones(
            len(micro_to_macro),
            dtype=np.float64,
        )
        source = None
    else:
        raw_weights = np.asarray(
            X_static_raw[:, population_idx],
            dtype=np.float64,
        )
        raw_weights = np.where(
            np.isfinite(raw_weights) & (raw_weights > 0),
            raw_weights,
            0.0,
        )
        source = str(static_cols[population_idx])

        # Fall back to equal weights in groups where all population values
        # are missing or non-positive.
        macro_sums = np.bincount(
            micro_to_macro,
            weights=raw_weights,
            minlength=num_macro_nodes,
        )
        bad_groups = macro_sums <= 0
        if np.any(bad_groups):
            raw_weights = raw_weights.copy()
            raw_weights[
                bad_groups[micro_to_macro]
            ] = 1.0

    macro_sums = np.bincount(
        micro_to_macro,
        weights=raw_weights,
        minlength=num_macro_nodes,
    )
    weights = raw_weights / macro_sums[micro_to_macro]

    return weights.astype(np.float32), source


# ---------------------------------------------------------------------
# Graph preparation
# ---------------------------------------------------------------------
def prepare_undirected_edge_index(
    edge_index: np.ndarray,
    num_nodes: int,
) -> torch.Tensor:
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
        raise ValueError(
            "edge_index contains an index outside [0, num_nodes)."
        )

    keep = src != dst
    src = src[keep]
    dst = dst[keep]

    src_original = src
    dst_original = dst
    src = np.concatenate([src_original, dst_original])
    dst = np.concatenate([dst_original, src_original])

    encoded = src * np.int64(num_nodes) + dst
    encoded = np.unique(encoded)

    src = encoded // np.int64(num_nodes)
    dst = encoded % np.int64(num_nodes)

    return torch.as_tensor(
        np.vstack([src, dst]),
        dtype=torch.long,
    )


# ---------------------------------------------------------------------
# Tensor aggregation helpers
# ---------------------------------------------------------------------
def group_weighted_mean(
    values: torch.Tensor,
    group_index: torch.Tensor,
    within_group_weight: torch.Tensor,
    num_groups: int,
) -> torch.Tensor:
    """
    Aggregate values from micro nodes to macro nodes.

    values may have shape [N, ...]. The first axis is aggregated.
    within_group_weight must sum to one within each group.
    """
    if values.shape[0] != group_index.numel():
        raise ValueError(
            "values and group_index contain different node counts."
        )

    trailing_shape = values.shape[1:]
    flat = values.reshape(values.shape[0], -1)
    weighted = flat * within_group_weight.unsqueeze(-1)

    output = torch.zeros(
        num_groups,
        flat.shape[1],
        dtype=values.dtype,
        device=values.device,
    )
    output.index_add_(0, group_index, weighted)

    return output.reshape(num_groups, *trailing_shape)


def normalize_incoming_edge_weights(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    num_nodes: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Normalize edge weights so incoming weights sum to one for each target.
    """
    destination = edge_index[1]
    denominator = torch.zeros(
        num_nodes,
        dtype=edge_weight.dtype,
        device=edge_weight.device,
    )
    denominator.index_add_(0, destination, edge_weight)

    return edge_weight / (
        denominator[destination] + eps
    )


# ---------------------------------------------------------------------
# N-BEATS-style temporal encoder
# ---------------------------------------------------------------------
class NBeatsResidualBlock(nn.Module):
    def __init__(
        self,
        flat_input_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()

        layers: List[nn.Module] = []
        current_dim = flat_input_dim

        for _ in range(num_hidden_layers):
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim

        self.hidden_network = nn.Sequential(*layers)
        self.backcast = nn.Linear(hidden_dim, flat_input_dim)
        self.embedding = nn.Linear(hidden_dim, hidden_dim)
        self.forecast = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.hidden_network(residual)
        backcast = self.backcast(hidden)
        embedding = self.embedding(hidden)
        forecast = self.forecast(hidden).squeeze(-1)
        return backcast, embedding, forecast


class NBeatsStyleEncoder(nn.Module):
    """
    Shared temporal encoder applied independently to every node.

    Input:
        [N, L, F]

    Output:
        temporal embedding [N, H]
        temporal forecast  [N]
    """

    def __init__(
        self,
        input_len: int,
        input_dim: int,
        hidden_dim: int = 64,
        num_blocks: int = 3,
        num_hidden_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if input_len <= 0 or input_dim <= 0:
            raise ValueError(
                "input_len and input_dim must be positive."
            )

        self.input_len = int(input_len)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.flat_input_dim = input_len * input_dim

        self.input_norm = nn.LayerNorm(self.flat_input_dim)

        self.blocks = nn.ModuleList(
            [
                NBeatsResidualBlock(
                    flat_input_dim=self.flat_input_dim,
                    hidden_dim=hidden_dim,
                    num_hidden_layers=num_hidden_layers,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )

        self.embedding_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        sequence: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if sequence.ndim != 3:
            raise ValueError(
                "sequence must have shape [N, L, F], "
                f"got {tuple(sequence.shape)}."
            )
        if sequence.shape[1] != self.input_len:
            raise ValueError(
                f"Expected input length {self.input_len}, "
                f"got {sequence.shape[1]}."
            )
        if sequence.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected input dimension {self.input_dim}, "
                f"got {sequence.shape[2]}."
            )

        residual = sequence.reshape(
            sequence.shape[0],
            self.flat_input_dim,
        )
        residual = self.input_norm(residual)

        embeddings: List[torch.Tensor] = []
        forecast = torch.zeros(
            sequence.shape[0],
            dtype=sequence.dtype,
            device=sequence.device,
        )

        for block in self.blocks:
            backcast, embedding, block_forecast = block(residual)
            residual = residual - backcast
            embeddings.append(embedding)
            forecast = forecast + block_forecast

        stacked = torch.stack(embeddings, dim=-1)
        temporal_embedding = stacked.max(dim=-1).values
        temporal_embedding = self.embedding_norm(
            temporal_embedding
        )

        return temporal_embedding, forecast


# ---------------------------------------------------------------------
# Dynamic graph learners
# ---------------------------------------------------------------------
class MicroEdgeLearner(nn.Module):
    """
    Learn dynamic short-range weights only on geographic DeSO edges.
    """

    def __init__(
        self,
        num_nodes: int,
        temporal_dim: int,
        node_embedding_dim: int = 4,
        edge_hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.node_embedding = nn.Embedding(
            num_nodes,
            node_embedding_dim,
        )

        edge_input_dim = (
            2 * temporal_dim
            + 2 * node_embedding_dim
            + 1
        )

        self.edge_network = nn.Sequential(
            nn.Linear(edge_input_dim, edge_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(edge_hidden_dim, 1),
            nn.ReLU(),
        )

    def forward(
        self,
        node_representation: torch.Tensor,
        edge_index: torch.Tensor,
        micro_to_macro: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index

        source_id = self.node_embedding(src)
        target_id = self.node_embedding(dst)

        same_macro = (
            micro_to_macro[src] == micro_to_macro[dst]
        ).to(node_representation.dtype).unsqueeze(-1)

        edge_input = torch.cat(
            [
                node_representation[src],
                node_representation[dst],
                source_id,
                target_id,
                same_macro,
            ],
            dim=-1,
        )

        edge_weight = self.edge_network(
            edge_input
        ).squeeze(-1)

        # A tiny positive floor prevents all-zero neighborhoods at random
        # initialization while retaining ReLU-based edge shutdown behavior.
        edge_weight = edge_weight + 1e-6

        return normalize_incoming_edge_weights(
            edge_index=edge_index,
            edge_weight=edge_weight,
            num_nodes=node_representation.shape[0],
        )


class MacroLongRangeLearner(nn.Module):
    """
    Learn a dynamic sparse directed municipality graph.

    Pairwise scores are computed for all municipality pairs, then the strongest
    top-k incoming long-range connections per target municipality are retained.
    """

    def __init__(
        self,
        num_macro_nodes: int,
        temporal_dim: int,
        node_embedding_dim: int = 4,
        pair_hidden_dim: int = 64,
        top_k: int = 16,
    ) -> None:
        super().__init__()

        if num_macro_nodes < 2:
            raise ValueError(
                "At least two macro nodes are required."
            )

        self.num_macro_nodes = int(num_macro_nodes)
        self.top_k = int(
            min(max(1, top_k), num_macro_nodes - 1)
        )

        self.node_embedding = nn.Embedding(
            num_macro_nodes,
            node_embedding_dim,
        )

        combined_dim = temporal_dim + node_embedding_dim
        self.source_projection = nn.Linear(
            combined_dim,
            pair_hidden_dim,
            bias=False,
        )
        self.target_projection = nn.Linear(
            combined_dim,
            pair_hidden_dim,
            bias=False,
        )
        self.score_vector = nn.Parameter(
            torch.empty(pair_hidden_dim)
        )
        self.score_bias = nn.Parameter(torch.zeros(()))

        nn.init.xavier_uniform_(
            self.source_projection.weight
        )
        nn.init.xavier_uniform_(
            self.target_projection.weight
        )
        nn.init.normal_(
            self.score_vector,
            mean=0.0,
            std=1.0 / np.sqrt(pair_hidden_dim),
        )

    def forward(
        self,
        node_representation: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_nodes = node_representation.shape[0]
        if num_nodes != self.num_macro_nodes:
            raise ValueError(
                f"Expected {self.num_macro_nodes} macro nodes, "
                f"got {num_nodes}."
            )

        node_ids = torch.arange(
            num_nodes,
            dtype=torch.long,
            device=node_representation.device,
        )
        features = torch.cat(
            [
                node_representation,
                self.node_embedding(node_ids),
            ],
            dim=-1,
        )

        source = self.source_projection(features)
        target = self.target_projection(features)

        # score[target, source]
        pair_hidden = torch.tanh(
            target[:, None, :] + source[None, :, :]
        )
        score_matrix = F.relu(
            torch.einsum(
                "tsh,h->ts",
                pair_hidden,
                self.score_vector,
            )
            + self.score_bias
        )

        diagonal_mask = torch.eye(
            num_nodes,
            dtype=torch.bool,
            device=score_matrix.device,
        )
        score_matrix = score_matrix.masked_fill(
            diagonal_mask,
            float("-inf"),
        )

        top_values, top_sources = torch.topk(
            score_matrix,
            k=self.top_k,
            dim=1,
        )

        target_nodes = torch.arange(
            num_nodes,
            device=score_matrix.device,
        ).unsqueeze(1).expand_as(top_sources)

        finite_values = torch.where(
            torch.isfinite(top_values),
            top_values,
            torch.zeros_like(top_values),
        )
        positive_values = finite_values + 1e-6

        edge_index = torch.stack(
            [
                top_sources.reshape(-1),
                target_nodes.reshape(-1),
            ],
            dim=0,
        )
        edge_weight = positive_values.reshape(-1)

        edge_weight = normalize_incoming_edge_weights(
            edge_index=edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
        )

        return edge_index, edge_weight


# ---------------------------------------------------------------------
# Scale-specific max-aggregation graph convolution
# ---------------------------------------------------------------------
class MaxGraphConv(nn.Module):
    """
    Weighted max-message graph convolution with residual connection.

    This matches the official MSGNN choice of max aggregation while avoiding a
    dependency on torch_scatter.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.feature_map = nn.Linear(
            input_dim,
            output_dim,
        )
        self.residual_map = (
            nn.Identity()
            if input_dim == output_dim
            else nn.Linear(input_dim, output_dim)
        )
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        src, dst = edge_index

        mapped = self.feature_map(x)
        messages = (
            mapped[src] * edge_weight.unsqueeze(-1)
        )

        aggregated = torch.full(
            (num_nodes, mapped.shape[1]),
            -torch.inf,
            dtype=mapped.dtype,
            device=mapped.device,
        )

        expanded_dst = dst.unsqueeze(-1).expand_as(messages)
        aggregated.scatter_reduce_(
            dim=0,
            index=expanded_dst,
            src=messages,
            reduce="amax",
            include_self=False,
        )

        aggregated = torch.where(
            torch.isfinite(aggregated),
            aggregated,
            torch.zeros_like(aggregated),
        )

        output = (
            self.residual_map(x) + aggregated
        )
        output = F.relu(output)
        output = self.norm(output)
        return self.dropout(output)


class ScaleSpecificGNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least one.")

        layers: List[MaxGraphConv] = []
        current_dim = input_dim

        for _ in range(num_layers):
            layers.append(
                MaxGraphConv(
                    input_dim=current_dim,
                    output_dim=hidden_dim,
                    dropout=dropout,
                )
            )
            current_dim = hidden_dim

        self.layers = nn.ModuleList(layers)
        self.output_dim = hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(
                x=x,
                edge_index=edge_index,
                edge_weight=edge_weight,
            )
        return x


# ---------------------------------------------------------------------
# Scale-shared pattern learner and fusion
# ---------------------------------------------------------------------
class ScaleSharedPatternLearner(nn.Module):
    def __init__(
        self,
        temporal_dim: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()

        self.macro_query = nn.Linear(
            temporal_dim,
            hidden_dim,
            bias=False,
        )
        self.micro_key = nn.Linear(
            temporal_dim,
            hidden_dim,
            bias=False,
        )
        self.macro_value = nn.Linear(
            temporal_dim,
            hidden_dim,
        )
        self.micro_value = nn.Linear(
            temporal_dim,
            hidden_dim,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(
        self,
        macro_temporal: torch.Tensor,
        aggregated_micro_temporal: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        query = self.macro_query(macro_temporal)
        key = self.micro_key(aggregated_micro_temporal)

        correlation = torch.sigmoid(
            torch.sum(query * key, dim=-1)
            / np.sqrt(self.hidden_dim)
        )

        shared = (
            correlation.unsqueeze(-1)
            * self.micro_value(aggregated_micro_temporal)
            + (1.0 - correlation).unsqueeze(-1)
            * self.macro_value(macro_temporal)
        )
        shared = self.norm(F.relu(shared))

        return shared, correlation


class MultiScaleFusion(nn.Module):
    def __init__(
        self,
        graph_dim: int,
        shared_dim: int,
        fusion_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.local_projection = nn.Linear(
            graph_dim,
            fusion_dim,
        )
        self.regional_projection = nn.Linear(
            graph_dim,
            fusion_dim,
        )
        self.shared_projection = nn.Linear(
            shared_dim,
            fusion_dim,
        )

        self.gate_network = nn.Sequential(
            nn.Linear(3 * fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 3),
        )
        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        local_feature: torch.Tensor,
        regional_feature: torch.Tensor,
        shared_feature: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        local = self.local_projection(local_feature)
        regional = self.regional_projection(regional_feature)
        shared = self.shared_projection(shared_feature)

        gate_logits = self.gate_network(
            torch.cat([local, regional, shared], dim=-1)
        )
        fusion_weights = torch.softmax(
            gate_logits,
            dim=-1,
        )

        stacked = torch.stack(
            [local, regional, shared],
            dim=1,
        )
        fused = torch.sum(
            stacked * fusion_weights.unsqueeze(-1),
            dim=1,
        )
        fused = self.norm(F.relu(fused))
        fused = self.dropout(fused)

        return fused, fusion_weights


# ---------------------------------------------------------------------
# Full MSGNN
# ---------------------------------------------------------------------
class MSGNN(nn.Module):
    def __init__(
        self,
        num_micro_nodes: int,
        num_macro_nodes: int,
        dynamic_dim: int,
        static_dim: int,
        input_len: int = 14,
        temporal_hidden: int = 64,
        temporal_blocks: int = 3,
        temporal_mlp_layers: int = 3,
        graph_hidden: int = 64,
        graph_layers: int = 2,
        node_embedding_dim: int = 4,
        edge_hidden_dim: int = 64,
        macro_top_k: int = 16,
        fusion_hidden: int = 64,
        dropout: float = 0.1,
        temporal_skip_weight: float = 1.0,
    ) -> None:
        super().__init__()

        self.num_micro_nodes = int(num_micro_nodes)
        self.num_macro_nodes = int(num_macro_nodes)
        self.dynamic_dim = int(dynamic_dim)
        self.static_dim = int(static_dim)
        self.input_len = int(input_len)
        self.temporal_skip_weight = float(
            temporal_skip_weight
        )

        node_input_dim = dynamic_dim + static_dim

        self.micro_temporal_encoder = NBeatsStyleEncoder(
            input_len=input_len,
            input_dim=node_input_dim,
            hidden_dim=temporal_hidden,
            num_blocks=temporal_blocks,
            num_hidden_layers=temporal_mlp_layers,
            dropout=dropout,
        )
        self.macro_temporal_encoder = NBeatsStyleEncoder(
            input_len=input_len,
            input_dim=node_input_dim,
            hidden_dim=temporal_hidden,
            num_blocks=temporal_blocks,
            num_hidden_layers=temporal_mlp_layers,
            dropout=dropout,
        )

        self.micro_edge_learner = MicroEdgeLearner(
            num_nodes=num_micro_nodes,
            temporal_dim=temporal_hidden,
            node_embedding_dim=node_embedding_dim,
            edge_hidden_dim=edge_hidden_dim,
            dropout=dropout,
        )
        self.macro_edge_learner = MacroLongRangeLearner(
            num_macro_nodes=num_macro_nodes,
            temporal_dim=temporal_hidden,
            node_embedding_dim=node_embedding_dim,
            pair_hidden_dim=edge_hidden_dim,
            top_k=macro_top_k,
        )

        self.micro_gnn = ScaleSpecificGNN(
            input_dim=temporal_hidden,
            hidden_dim=graph_hidden,
            num_layers=graph_layers,
            dropout=dropout,
        )
        self.macro_gnn = ScaleSpecificGNN(
            input_dim=temporal_hidden,
            hidden_dim=graph_hidden,
            num_layers=graph_layers,
            dropout=dropout,
        )

        self.shared_pattern_learner = (
            ScaleSharedPatternLearner(
                temporal_dim=temporal_hidden,
                hidden_dim=graph_hidden,
            )
        )
        self.fusion = MultiScaleFusion(
            graph_dim=graph_hidden,
            shared_dim=graph_hidden,
            fusion_dim=fusion_hidden,
            dropout=dropout,
        )

        self.output_head = nn.Sequential(
            nn.Linear(fusion_hidden, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, 1),
        )

        # Diagnostic attributes populated during forward().
        self.latest_micro_edge_weight: Optional[
            torch.Tensor
        ] = None
        self.latest_macro_edge_index: Optional[
            torch.Tensor
        ] = None
        self.latest_macro_edge_weight: Optional[
            torch.Tensor
        ] = None
        self.latest_scale_correlation: Optional[
            torch.Tensor
        ] = None
        self.latest_fusion_weights: Optional[
            torch.Tensor
        ] = None

    def forward(
        self,
        x_seq: torch.Tensor,
        x_static: torch.Tensor,
        micro_edge_index: torch.Tensor,
        micro_to_macro: torch.Tensor,
        within_macro_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq:
            [L, N_micro, F_dynamic]
        x_static:
            [N_micro, F_static]
        micro_edge_index:
            [2, E_micro]
        micro_to_macro:
            [N_micro]
        within_macro_weight:
            [N_micro], sums to one within every municipality.

        Returns
        -------
        Node-level normalized incidence predictions [N_micro].
        """
        if x_seq.ndim != 3:
            raise ValueError(
                f"x_seq must be [L,N,F], got {tuple(x_seq.shape)}."
            )
        if x_static.ndim != 2:
            raise ValueError(
                "x_static must have shape [N,F_static]."
            )

        input_len, num_micro_nodes, _ = x_seq.shape

        if input_len != self.input_len:
            raise ValueError(
                f"Expected input length {self.input_len}, "
                f"got {input_len}."
            )
        if num_micro_nodes != self.num_micro_nodes:
            raise ValueError(
                f"Expected {self.num_micro_nodes} micro nodes, "
                f"got {num_micro_nodes}."
            )

        # [L,N,F] -> [N,L,F]
        dynamic_micro = x_seq.permute(
            1, 0, 2
        ).contiguous()
        static_micro = x_static.unsqueeze(1).expand(
            -1,
            input_len,
            -1,
        )
        micro_input = torch.cat(
            [dynamic_micro, static_micro],
            dim=-1,
        )

        # Population-weighted aggregation of normalized DeSO features.
        macro_dynamic = group_weighted_mean(
            values=dynamic_micro,
            group_index=micro_to_macro,
            within_group_weight=within_macro_weight,
            num_groups=self.num_macro_nodes,
        )
        macro_static_once = group_weighted_mean(
            values=x_static,
            group_index=micro_to_macro,
            within_group_weight=within_macro_weight,
            num_groups=self.num_macro_nodes,
        )
        macro_static = macro_static_once.unsqueeze(1).expand(
            -1,
            input_len,
            -1,
        )
        macro_input = torch.cat(
            [macro_dynamic, macro_static],
            dim=-1,
        )

        micro_temporal, micro_temporal_forecast = (
            self.micro_temporal_encoder(micro_input)
        )
        macro_temporal, _ = self.macro_temporal_encoder(
            macro_input
        )

        # Dynamic graph learning.
        micro_edge_weight = self.micro_edge_learner(
            node_representation=micro_temporal,
            edge_index=micro_edge_index,
            micro_to_macro=micro_to_macro,
        )
        (
            macro_edge_index,
            macro_edge_weight,
        ) = self.macro_edge_learner(
            node_representation=macro_temporal,
        )

        # Scale-specific message passing.
        local_feature = self.micro_gnn(
            x=micro_temporal,
            edge_index=micro_edge_index,
            edge_weight=micro_edge_weight,
        )
        regional_feature_macro = self.macro_gnn(
            x=macro_temporal,
            edge_index=macro_edge_index,
            edge_weight=macro_edge_weight,
        )

        # Scale-shared patterns.
        aggregated_micro_temporal = group_weighted_mean(
            values=micro_temporal,
            group_index=micro_to_macro,
            within_group_weight=within_macro_weight,
            num_groups=self.num_macro_nodes,
        )
        (
            shared_feature_macro,
            scale_correlation,
        ) = self.shared_pattern_learner(
            macro_temporal=macro_temporal,
            aggregated_micro_temporal=aggregated_micro_temporal,
        )

        regional_feature_micro = (
            regional_feature_macro[micro_to_macro]
        )
        shared_feature_micro = (
            shared_feature_macro[micro_to_macro]
        )

        fused, fusion_weights = self.fusion(
            local_feature=local_feature,
            regional_feature=regional_feature_micro,
            shared_feature=shared_feature_micro,
        )

        graph_forecast = self.output_head(
            fused
        ).squeeze(-1)

        # The official implementation includes a learned temporal linear
        # residual. Here the N-BEATS temporal forecast is used as the analogous
        # node-level skip component.
        prediction = (
            graph_forecast
            + self.temporal_skip_weight
            * micro_temporal_forecast
        )

        self.latest_micro_edge_weight = (
            micro_edge_weight.detach()
        )
        self.latest_macro_edge_index = (
            macro_edge_index.detach()
        )
        self.latest_macro_edge_weight = (
            macro_edge_weight.detach()
        )
        self.latest_scale_correlation = (
            scale_correlation.detach()
        )
        self.latest_fusion_weights = (
            fusion_weights.detach()
        )

        return prediction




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
        "num_micro_nodes",
        "num_macro_nodes",
        "micro_to_macro",
        "within_macro_weight",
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
) -> None:
    if int(checkpoint["pred_horizon"]) != int(expected_horizon):
        raise ValueError(
            "Checkpoint horizon does not match the requested horizon: "
            f"{checkpoint['pred_horizon']} != {expected_horizon}."
        )

    model_name = checkpoint.get("model_name")
    if (
        model_name is not None
        and model_name != "MSGNN-DeSO-Municipality"
    ):
        raise ValueError(
            "Expected an MSGNN-DeSO-Municipality checkpoint, "
            f"found {model_name!r}."
        )

    num_nodes = int(X_dyn.shape[1])
    if int(checkpoint["num_micro_nodes"]) != num_nodes:
        raise ValueError(
            "Micro-node count does not match checkpoint: "
            f"{num_nodes} != {checkpoint['num_micro_nodes']}."
        )

    if (
        "num_dynamic_features" in checkpoint
        and int(checkpoint["num_dynamic_features"])
        != int(X_dyn.shape[2])
    ):
        raise ValueError(
            "Dynamic feature count does not match checkpoint."
        )

    if (
        "num_static_features" in checkpoint
        and int(checkpoint["num_static_features"])
        != int(X_static.shape[1])
    ):
        raise ValueError(
            "Static feature count does not match checkpoint."
        )

    saved_dyn_cols = checkpoint.get("dynamic_feature_names")
    if (
        saved_dyn_cols is not None
        and list(saved_dyn_cols) != list(dyn_cols)
    ):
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

    micro_to_macro = np.asarray(
        checkpoint["micro_to_macro"],
        dtype=np.int64,
    )
    within_macro_weight = np.asarray(
        checkpoint["within_macro_weight"],
        dtype=np.float32,
    )

    if micro_to_macro.shape != (num_nodes,):
        raise ValueError(
            "Saved micro_to_macro mapping has an invalid shape: "
            f"{micro_to_macro.shape}; expected {(num_nodes,)}."
        )
    if within_macro_weight.shape != (num_nodes,):
        raise ValueError(
            "Saved within_macro_weight has an invalid shape: "
            f"{within_macro_weight.shape}; expected {(num_nodes,)}."
        )

    num_macro_nodes = int(checkpoint["num_macro_nodes"])
    if micro_to_macro.min() < 0:
        raise ValueError(
            "Saved micro_to_macro mapping contains negative indices."
        )
    if micro_to_macro.max() >= num_macro_nodes:
        raise ValueError(
            "Saved micro_to_macro mapping contains a macro index "
            "outside the checkpoint range."
        )
    if not np.all(np.isfinite(within_macro_weight)):
        raise ValueError(
            "Saved within_macro_weight contains non-finite values."
        )
    if np.any(within_macro_weight < 0):
        raise ValueError(
            "Saved within_macro_weight contains negative values."
        )

    macro_sums = np.bincount(
        micro_to_macro,
        weights=within_macro_weight.astype(np.float64),
        minlength=num_macro_nodes,
    )
    if not np.allclose(macro_sums, 1.0, atol=1e-5):
        raise ValueError(
            "Saved within_macro_weight does not sum to one within "
            "every municipality."
        )

    macro_codes = checkpoint.get("macro_codes")
    if macro_codes is not None and len(macro_codes) != num_macro_nodes:
        raise ValueError(
            "The number of saved macro codes does not match "
            "num_macro_nodes."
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


def safe_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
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

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else float("nan")
    )
    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else float("nan")
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and (precision + recall) > 0
        else float("nan")
    )
    accuracy = (
        (tp + tn) / max(1, tp + fp + fn + tn)
    )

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
# MSGNN reconstruction
# ---------------------------------------------------------------------
def build_model_from_checkpoint(
    checkpoint: Dict,
    device: torch.device,
) -> MSGNN:
    model = MSGNN(
        num_micro_nodes=int(checkpoint["num_micro_nodes"]),
        num_macro_nodes=int(checkpoint["num_macro_nodes"]),
        dynamic_dim=int(checkpoint["num_dynamic_features"]),
        static_dim=int(checkpoint["num_static_features"]),
        input_len=int(checkpoint["input_len"]),
        temporal_hidden=int(
            checkpoint.get("temporal_hidden", 64)
        ),
        temporal_blocks=int(
            checkpoint.get("temporal_blocks", 3)
        ),
        temporal_mlp_layers=int(
            checkpoint.get("temporal_mlp_layers", 3)
        ),
        graph_hidden=int(
            checkpoint.get("graph_hidden", 64)
        ),
        graph_layers=int(
            checkpoint.get("graph_layers", 2)
        ),
        node_embedding_dim=int(
            checkpoint.get("node_embedding_dim", 4)
        ),
        edge_hidden_dim=int(
            checkpoint.get("edge_hidden_dim", 64)
        ),
        macro_top_k=int(
            checkpoint.get("macro_top_k", 16)
        ),
        fusion_hidden=int(
            checkpoint.get("fusion_hidden", 64)
        ),
        dropout=float(checkpoint.get("dropout", 0.1)),
        temporal_skip_weight=float(
            checkpoint.get("temporal_skip_weight", 1.0)
        ),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()
    return model


# ---------------------------------------------------------------------
# Prediction generation and MSGNN diagnostic summaries
# ---------------------------------------------------------------------
def summarize_latest_msgnn_diagnostics(
    model: MSGNN,
    target_time: pd.Timestamp,
    target_index: int,
    phase: str,
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "time": target_time,
        "target_index": int(target_index),
        "phase": phase,
    }

    micro_weight = model.latest_micro_edge_weight
    if micro_weight is not None and micro_weight.numel() > 0:
        micro = micro_weight.detach().float().cpu().numpy()
        row.update(
            {
                "micro_edge_weight_mean": float(np.mean(micro)),
                "micro_edge_weight_std": float(np.std(micro)),
                "micro_edge_weight_min": float(np.min(micro)),
                "micro_edge_weight_max": float(np.max(micro)),
            }
        )

    macro_weight = model.latest_macro_edge_weight
    if macro_weight is not None and macro_weight.numel() > 0:
        macro = macro_weight.detach().float().cpu().numpy()
        row.update(
            {
                "macro_edge_weight_mean": float(np.mean(macro)),
                "macro_edge_weight_std": float(np.std(macro)),
                "macro_edge_weight_min": float(np.min(macro)),
                "macro_edge_weight_max": float(np.max(macro)),
            }
        )

    correlation = model.latest_scale_correlation
    if correlation is not None and correlation.numel() > 0:
        corr = correlation.detach().float().cpu().numpy()
        row.update(
            {
                "scale_correlation_mean": float(np.mean(corr)),
                "scale_correlation_std": float(np.std(corr)),
                "scale_correlation_min": float(np.min(corr)),
                "scale_correlation_max": float(np.max(corr)),
            }
        )

    fusion = model.latest_fusion_weights
    if (
        fusion is not None
        and fusion.ndim == 2
        and fusion.shape[1] == 3
    ):
        fusion_np = fusion.detach().float().cpu().numpy()
        row.update(
            {
                "fusion_local_mean": float(
                    np.mean(fusion_np[:, 0])
                ),
                "fusion_regional_mean": float(
                    np.mean(fusion_np[:, 1])
                ),
                "fusion_shared_mean": float(
                    np.mean(fusion_np[:, 2])
                ),
                "fusion_local_std": float(
                    np.std(fusion_np[:, 0])
                ),
                "fusion_regional_std": float(
                    np.std(fusion_np[:, 1])
                ),
                "fusion_shared_std": float(
                    np.std(fusion_np[:, 2])
                ),
            }
        )

    return row


def generate_daily_predictions(
    model: MSGNN,
    X_dyn: np.ndarray,
    X_dyn_norm: np.ndarray,
    X_static_norm: np.ndarray,
    micro_edge_index: torch.Tensor,
    micro_to_macro: torch.Tensor,
    within_macro_weight: torch.Tensor,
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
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

    times_array = pd.to_datetime(np.asarray(times))
    total_time = int(X_dyn.shape[0])
    max_start = (
        total_time - input_len - pred_horizon + 1
    )

    prediction_chunks: List[pd.DataFrame] = []
    diagnostic_rows: List[Dict[str, object]] = []

    # no_grad is used instead of inference_mode because some scatter-reduce
    # kernels can be sensitive to inference tensors in older PyTorch builds.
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

            x_seq = X_dyn_norm_t[
                start_index : start_index + input_len
            ]

            y_pred_norm = model(
                x_seq=x_seq,
                x_static=X_static_norm_t,
                micro_edge_index=micro_edge_index,
                micro_to_macro=micro_to_macro,
                within_macro_weight=within_macro_weight,
            )
            y_pred = (
                y_pred_norm.detach().cpu().numpy()
                * target_std
                + target_mean
            )
            y_true = X_dyn[
                target_index,
                :,
                target_idx,
            ]

            target_time = pd.Timestamp(
                times_array[target_index]
            )

            chunk = pd.DataFrame(
                {
                    "time": np.repeat(
                        target_time,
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
                    chunk["y_true"]
                    >= float(hotspot_abs_threshold)
                )
                chunk["hotspot_pred_abs"] = (
                    chunk["y_pred"]
                    >= float(hotspot_abs_threshold)
                )

            if (
                hotspot_topk_value is not None
                and np.isfinite(hotspot_topk_value)
            ):
                chunk["hotspot_true_topk"] = (
                    chunk["y_true"]
                    >= float(hotspot_topk_value)
                )
                chunk["hotspot_pred_topk"] = (
                    chunk["y_pred"]
                    >= float(hotspot_topk_value)
                )

            prediction_chunks.append(chunk)
            diagnostic_rows.append(
                summarize_latest_msgnn_diagnostics(
                    model=model,
                    target_time=target_time,
                    target_index=target_index,
                    phase=phase,
                )
            )

    if not prediction_chunks:
        raise RuntimeError(
            "No valid MSGNN prediction windows were generated."
        )

    prediction_df = pd.concat(
        prediction_chunks,
        ignore_index=True,
    )
    prediction_df["time"] = pd.to_datetime(
        prediction_df["time"]
    )

    diagnostics_df = pd.DataFrame(diagnostic_rows)
    if not diagnostics_df.empty:
        diagnostics_df["time"] = pd.to_datetime(
            diagnostics_df["time"]
        )

    return prediction_df, diagnostics_df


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
            "WEEKLY_AGGREGATION must be 'sum' or 'mean'."
        )

    df = daily_predictions.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["week_start"] = (
        df["time"]
        .dt.to_period(weekly_rule)
        .dt.start_time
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
        grouped = grouped[
            grouped["n_days"] == 7
        ].copy()

    if grouped.empty:
        raise RuntimeError(
            "Weekly aggregation produced no rows. Check the "
            "weekly rule and complete-week requirement."
        )

    grouped["week_end"] = (
        grouped["week_start"]
        + pd.Timedelta(days=6)
    )
    return grouped.reset_index(drop=True)


def compute_micro_metrics(
    prediction_df: pd.DataFrame,
    seed: int,
    pred_horizon: int,
    resolution: str,
) -> pd.DataFrame:
    rows: List[Dict] = []

    for phase in ("train", "validation", "test"):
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
                "model": MODEL_LABEL,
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

    for phase in ("train", "validation", "test"):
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
                "model": MODEL_LABEL,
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
                    "model": MODEL_LABEL,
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

    return (
        pd.DataFrame(per_deso_rows),
        pd.DataFrame(macro_rows),
    )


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

        for phase in ("train", "validation", "test"):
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
                    "model": MODEL_LABEL,
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "phase": phase,
                    "hotspot_definition": definition,
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Plotting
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
    for phase in ("train", "validation", "test"):
        phase_df = plot_df[
            plot_df["phase"] == phase
        ]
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
    for phase in ("train", "validation", "test"):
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
        test_df.groupby(
            "time",
            as_index=False,
        )["squared_error"]
        .mean()
        .rename(
            columns={"squared_error": "MSE"}
        )
    )
    daily_rmse["RMSE"] = np.sqrt(
        daily_rmse["MSE"]
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        daily_rmse["time"],
        daily_rmse["RMSE"],
        linewidth=1.5,
    )
    plt.xlabel("Date")
    plt.ylabel("Daily RMSE across DeSOs")
    plt.title("MSGNN held-out test-period RMSE")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_msgnn_diagnostics_plot(
    diagnostics: pd.DataFrame,
    out_file: Path,
) -> None:
    if diagnostics.empty:
        return

    required = {
        "fusion_local_mean",
        "fusion_regional_mean",
        "fusion_shared_mean",
    }
    if not required.issubset(diagnostics.columns):
        return

    plot_df = diagnostics.sort_values("time")

    plt.figure(figsize=(11, 5))
    plt.plot(
        plot_df["time"],
        plot_df["fusion_local_mean"],
        label="Local DeSO scale",
        linewidth=1.3,
    )
    plt.plot(
        plot_df["time"],
        plot_df["fusion_regional_mean"],
        label="Municipality scale",
        linewidth=1.3,
    )
    plt.plot(
        plot_df["time"],
        plot_df["fusion_shared_mean"],
        label="Shared scale",
        linewidth=1.3,
    )
    plt.xlabel("Target date")
    plt.ylabel("Mean fusion weight")
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.xticks(rotation=45)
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
        print(
            "Skipping map: geopandas is not installed."
        )
        return

    geojson = Path(geojson_path)
    if not geojson.exists():
        print(
            f"Skipping map: GeoJSON not found at {geojson}."
        )
        return

    test_df = daily_predictions[
        daily_predictions["phase"] == "test"
    ]
    if test_df.empty:
        return

    example_time = pd.to_datetime(
        test_df["time"].min()
    )
    slice_df = test_df[
        test_df["time"] == example_time
    ][[DESO_COL, "y_pred"]].copy()

    gdf = gpd.read_file(geojson)
    if DESO_COL not in gdf.columns:
        print(
            f"Skipping map: {DESO_COL!r} is not in the GeoJSON."
        )
        return

    gdf[DESO_COL] = gdf[DESO_COL].astype(str)
    slice_df[DESO_COL] = (
        slice_df[DESO_COL].astype(str)
    )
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
        f"MSGNN prediction on {example_time.date()}"
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


# ---------------------------------------------------------------------
# Evaluate one horizon and seed
# ---------------------------------------------------------------------
def run_evaluation(
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    set_seed(seed)

    print(
        f"\n===== Offline MSGNN evaluation | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    checkpoint_path = Path(
        f"./1_msgnn_best_model_h{pred_horizon}_seed_{seed}.pt"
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
    raw_edge_index = np.load(EDGE_INDEX_NPY)

    validate_checkpoint_against_data(
        checkpoint=checkpoint,
        X_dyn=X_dyn,
        dyn_cols=dyn_cols,
        X_static=X_static,
        static_cols=static_cols,
        expected_horizon=pred_horizon,
    )

    target_feature_name = checkpoint[
        "target_feature_name"
    ]
    if target_feature_name not in dyn_cols:
        raise ValueError(
            f"Target feature {target_feature_name!r} "
            "was not found in dyn_cols."
        )
    target_idx = dyn_cols.index(
        target_feature_name
    )

    input_len = int(checkpoint["input_len"])
    t_train_end = int(
        checkpoint["t_train_end"]
    )
    t_val_end = int(checkpoint["t_val_end"])
    total_time = int(X_dyn.shape[0])

    if not (
        0 < t_train_end < t_val_end < total_time
    ):
        raise ValueError(
            "Invalid split boundaries stored in checkpoint."
        )

    print(
        "Target-index phases | "
        f"train: < {t_train_end}, "
        f"validation: {t_train_end}-{t_val_end - 1}, "
        f"test: {t_val_end}-{total_time - 1}"
    )

    dyn_mean = np.asarray(
        checkpoint["dyn_mean"]
    )
    dyn_std = np.asarray(
        checkpoint["dyn_std"]
    )
    static_mean = np.asarray(
        checkpoint["static_mean"]
    )
    static_std = np.asarray(
        checkpoint["static_std"]
    )

    X_dyn_norm = (
        (X_dyn - dyn_mean) / dyn_std
    ).astype(np.float32)
    X_static_norm = (
        (X_static - static_mean) / static_std
    ).astype(np.float32)

    num_micro_nodes = int(
        checkpoint["num_micro_nodes"]
    )
    micro_edge_index = prepare_undirected_edge_index(
        edge_index=raw_edge_index,
        num_nodes=num_micro_nodes,
    ).to(device)

    micro_to_macro = torch.as_tensor(
        np.asarray(
            checkpoint["micro_to_macro"],
            dtype=np.int64,
        ),
        dtype=torch.long,
        device=device,
    )
    within_macro_weight = torch.as_tensor(
        np.asarray(
            checkpoint["within_macro_weight"],
            dtype=np.float32,
        ),
        dtype=torch.float32,
        device=device,
    )

    model = build_model_from_checkpoint(
        checkpoint=checkpoint,
        device=device,
    )

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )

    saved_deso_col = str(
        checkpoint.get("deso_column", DESO_COL)
    )
    if saved_deso_col in nodes_df.columns:
        source_deso_col = saved_deso_col
    elif DESO_COL in nodes_df.columns:
        source_deso_col = DESO_COL
    else:
        source_deso_col = infer_deso_column(
            nodes_df,
            preferred=DESO_COL,
        )

    deso_list = (
        nodes_df[source_deso_col]
        .astype(str)
        .to_numpy()
    )

    if len(deso_list) != num_micro_nodes:
        raise ValueError(
            "The number of DeSO identifiers does not match "
            "the checkpoint node count."
        )

    print(
        "Hierarchy | "
        f"micro nodes={num_micro_nodes}, "
        f"macro nodes={checkpoint['num_macro_nodes']}, "
        f"mapping source="
        f"{checkpoint.get('macro_mapping_source', 'unknown')}, "
        f"weight source="
        f"{checkpoint.get('macro_weight_population_feature')}"
    )
    print(
        "Micro graph | directed non-self edges="
        f"{micro_edge_index.shape[1]}"
    )

    daily_predictions, diagnostics = (
        generate_daily_predictions(
            model=model,
            X_dyn=X_dyn,
            X_dyn_norm=X_dyn_norm,
            X_static_norm=X_static_norm,
            micro_edge_index=micro_edge_index,
            micro_to_macro=micro_to_macro,
            within_macro_weight=within_macro_weight,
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
    )

    daily_path = Path(
        f"{output_stem}_daily_predictions.csv"
    )
    daily_predictions.to_csv(
        daily_path,
        index=False,
    )
    print(
        f"Saved daily predictions: {daily_path}"
    )

    diagnostics_path = Path(
        f"{output_stem}_model_diagnostics.csv"
    )
    diagnostics.to_csv(
        diagnostics_path,
        index=False,
    )
    print(
        f"Saved MSGNN diagnostics: {diagnostics_path}"
    )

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
    print(
        f"Saved weekly predictions: {weekly_path}"
    )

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

    weekly_deso, weekly_macro = (
        compute_deso_and_macro_metrics(
            prediction_df=weekly_predictions,
            seed=seed,
            pred_horizon=pred_horizon,
            resolution=(
                f"weekly_{WEEKLY_AGGREGATION}"
            ),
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
    save_msgnn_diagnostics_plot(
        diagnostics=diagnostics,
        out_file=Path(
            f"{output_stem}_fusion_weights.png"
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
            all_metric_frames.append(
                metric_frame
            )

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
                    [
                        "model",
                        "pred_horizon",
                        "resolution",
                    ],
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
        f"\nAll MSGNN evaluations finished in "
        f"{time.time() - start_time:.2f} seconds"
    )