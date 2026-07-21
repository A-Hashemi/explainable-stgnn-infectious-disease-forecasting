# -*- coding: utf-8 -*-
"""
Offline MSGNN adaptation for DeSO-level infectious-disease forecasting.

Reference
---------
Qiu, M., Tan, Z., & Bao, B.-K. (2024).
MSGNN: Multi-scale Spatio-temporal Graph Neural Network for Epidemic Forecasting.
Data Mining and Knowledge Discovery, 38, 2348-2376.
Official repository: https://github.com/JashinKorone/MSGNN

Why this is an adaptation
-------------------------
The published MSGNN is intrinsically hierarchical: US counties form the micro
scale and US states form the macro scale. This implementation constructs the
corresponding Swedish hierarchy as:

    micro scale: DeSO areas
    macro scale: municipalities

The municipality identifier is read from an explicit column when available;
otherwise it is derived from the first four characters of the DeSO code. This
derivation reflects the standard Swedish coding hierarchy, but the mapping is
validated and saved in every checkpoint.

Core MSGNN mechanisms retained
------------------------------
1. Separate temporal encoders for the micro and macro scales.
2. Dynamic short-range edge learning over the predefined DeSO adjacency graph.
3. Dynamic long-range graph learning among municipality nodes.
4. Two-layer scale-specific graph message passing with max aggregation.
5. A micro-to-macro transfer matrix implemented through group aggregation.
6. A scale-shared pattern learner comparing municipality representations with
   aggregated DeSO representations.
7. A multi-scale fusion block combining local, regional, and shared patterns.
8. Direct node-level forecasting optimized with mean squared error.

Study protocol
--------------
- Same dynamic and static features as the other forecasting models.
- 14-day historical input window.
- Separate direct models for 3-, 7-, 14-, and 21-day horizons.
- Chronological 70%/10%/20% train/validation/test split by TARGET date.
- Dynamic normalization estimated from the training period only.
- Static normalization across DeSO nodes.
- Validation used only for checkpoint selection.
- Final 20% test period is never evaluated by this training script.
- Three random seeds.
- Daily continuous DeSO-level incidence predictions.
- A separate common evaluator must perform inverse transformation, complete
  W-SUN weekly aggregation, and final RMSE/MAE/R2 calculation.

Scalability adaptation
----------------------
The original study used approximately 3,142 counties and 50 states and trained
with random-walk subgraph sampling. This implementation keeps all DeSO nodes in
each temporal sample but avoids a dense DeSO-by-DeSO learned graph:

- Micro-scale learned weights are evaluated only on the sparse geographic
  adjacency edges.
- Macro-scale municipality relations are learned densely, then top-k
  sparsified. With approximately 290 municipalities, this remains practical.

This preserves the model's short-range/micro and long-range/macro distinction
without constructing an infeasible dense graph over all DeSO areas.

Implementation notes
--------------------
- The official temporal block is based on a customized N-BEATS encoder. Here a
  self-contained N-BEATS-style residual encoder is used so the script does not
  depend on the repository's old CUDA/PyTorch environment.
- The official implementation uses hidden temporal dimension 32, graph hidden
  dimension 64, two graph layers, max aggregation, node/edge embedding
  dimension 4, batch size 4, and learning rate 1e-3. The main architectural
  widths below follow those values where they are applicable.
- Batch size remains 1 to match the current study scripts and to limit memory
  use on the nationwide DeSO graph.
"""

from __future__ import annotations
from repository_paths import DATA_DIR

import copy
import random
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
# Training and validation
# ---------------------------------------------------------------------
def train_one_epoch(
    model: MSGNN,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    micro_edge_index: torch.Tensor,
    micro_to_macro: torch.Tensor,
    within_macro_weight: torch.Tensor,
    max_grad_norm: float,
) -> float:
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        x_seq = batch["x_seq"].squeeze(0).to(device)
        x_static = batch["x_static"].squeeze(0).to(device)
        y_true = batch["y"].squeeze(0).to(device)

        optimizer.zero_grad(set_to_none=True)

        y_pred = model(
            x_seq=x_seq,
            x_static=x_static,
            micro_edge_index=micro_edge_index,
            micro_to_macro=micro_to_macro,
            within_macro_weight=within_macro_weight,
        )

        loss = loss_fn(y_pred, y_true)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
        )
        optimizer.step()

        total_loss += float(loss.item())

    return total_loss / max(1, len(dataloader))


def eval_one_epoch(
    model: MSGNN,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    micro_edge_index: torch.Tensor,
    micro_to_macro: torch.Tensor,
    within_macro_weight: torch.Tensor,
) -> float:
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            x_seq = batch["x_seq"].squeeze(0).to(device)
            x_static = (
                batch["x_static"].squeeze(0).to(device)
            )
            y_true = batch["y"].squeeze(0).to(device)

            y_pred = model(
                x_seq=x_seq,
                x_static=x_static,
                micro_edge_index=micro_edge_index,
                micro_to_macro=micro_to_macro,
                within_macro_weight=within_macro_weight,
            )

            total_loss += float(
                loss_fn(y_pred, y_true).item()
            )

    return total_loss / max(1, len(dataloader))


# ---------------------------------------------------------------------
# Main offline training function
# ---------------------------------------------------------------------
def main(
    seed: int,
    pred_horizon: int = 3,
) -> None:
    set_seed(seed)

    print(
        f"\n===== Offline MSGNN | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    # ------------------ Files ------------------
    static_csv = (
        str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
    )
    dynamic_csv = (
        str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
    )
    nodes_csv = str(DATA_DIR / "deso_nodes.csv")
    edge_index_npy = str(DATA_DIR / "edge_index.npy")

    save_path = (
        f"./1_msgnn_best_model_h{pred_horizon}_seed_{seed}.pt"
    )

    # ------------------ Study protocol ------------------
    input_len = 14
    train_ratio = 0.70
    val_ratio = 0.10
    test_ratio = 0.20

    num_epochs = 40
    batch_size = 1
    learning_rate = 1e-3
    weight_decay = 1e-5
    max_grad_norm = 3.0

    # ------------------ MSGNN architecture ------------------
    temporal_hidden = 64
    temporal_blocks = 3
    temporal_mlp_layers = 3

    graph_hidden = 64
    graph_layers = 2
    node_embedding_dim = 4
    edge_hidden_dim = 64
    macro_top_k = 16
    fusion_hidden = 64
    dropout = 0.1
    temporal_skip_weight = 1.0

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
    raw_edge_index = np.load(edge_index_npy)

    target_feature_name = "incidence_per_100k"
    if target_feature_name not in dyn_cols:
        raise ValueError(
            f"Target feature {target_feature_name!r} "
            "was not found."
        )
    target_idx = dyn_cols.index(target_feature_name)

    total_time, num_micro_nodes, num_dynamic_features = (
        X_dyn.shape
    )
    num_static_features = int(X_static.shape[1])

    if X_static.shape[0] != num_micro_nodes:
        raise ValueError(
            "Static and dynamic arrays have different node counts."
        )
    if len(nodes_df) != num_micro_nodes:
        raise ValueError(
            "nodes_df row count does not match the data node count."
        )

    # ------------------ DeSO-municipality hierarchy ------------------
    deso_col = infer_deso_column(nodes_df)
    hierarchy = build_deso_municipality_hierarchy(
        nodes_df=nodes_df,
        deso_col=deso_col,
    )
    num_macro_nodes = int(len(hierarchy.macro_codes))

    within_macro_weight_np, population_feature_name = (
        build_within_macro_weights(
            X_static_raw=X_static,
            static_cols=static_cols,
            micro_to_macro=hierarchy.micro_to_macro,
            num_macro_nodes=num_macro_nodes,
        )
    )

    print(
        f"Hierarchy | micro DeSO nodes={num_micro_nodes}, "
        f"macro municipality nodes={num_macro_nodes}, "
        f"source={hierarchy.mapping_source}"
    )
    if population_feature_name is None:
        print(
            "Macro aggregation uses equal DeSO weights because no "
            "population feature was identified."
        )
    else:
        print(
            "Macro aggregation uses within-municipality population "
            f"weights from static feature {population_feature_name!r}."
        )

    # ------------------ Temporal boundaries ------------------
    first_valid_target = input_len + pred_horizon - 1
    t_train_end = int(total_time * train_ratio)
    t_val_end = int(
        total_time * (train_ratio + val_ratio)
    )

    if t_train_end <= first_valid_target:
        raise ValueError(
            "The training period is too short for the selected "
            "history length and horizon."
        )
    if not (t_train_end < t_val_end < total_time):
        raise ValueError(
            "Invalid chronological split boundaries."
        )

    print(
        f"Data shape | T={total_time}, N={num_micro_nodes}, "
        f"F_dyn={num_dynamic_features}, "
        f"F_static={num_static_features}"
    )
    print(
        "Target-index ranges | "
        f"train: {first_valid_target}-{t_train_end - 1}, "
        f"validation: {t_train_end}-{t_val_end - 1}, "
        f"test: {t_val_end}-{total_time - 1}"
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
    X_dyn_norm = (
        (X_dyn - dyn_mean) / dyn_std
    ).astype(np.float32)

    static_mean = X_static.mean(
        axis=0,
        keepdims=True,
    )
    static_std = X_static.std(
        axis=0,
        keepdims=True,
    ) + 1e-6
    X_static_norm = (
        (X_static - static_mean) / static_std
    ).astype(np.float32)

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
        t_max_target=total_time - 1,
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

    # ------------------ Sparse micro graph ------------------
    micro_edge_index = prepare_undirected_edge_index(
        edge_index=raw_edge_index,
        num_nodes=num_micro_nodes,
    ).to(device)

    micro_to_macro_t = torch.as_tensor(
        hierarchy.micro_to_macro,
        dtype=torch.long,
        device=device,
    )
    within_macro_weight_t = torch.as_tensor(
        within_macro_weight_np,
        dtype=torch.float32,
        device=device,
    )

    print(
        "Micro geographic graph | directed non-self edges="
        f"{micro_edge_index.shape[1]}"
    )

    # ------------------ Model ------------------
    model = MSGNN(
        num_micro_nodes=num_micro_nodes,
        num_macro_nodes=num_macro_nodes,
        dynamic_dim=num_dynamic_features,
        static_dim=num_static_features,
        input_len=input_len,
        temporal_hidden=temporal_hidden,
        temporal_blocks=temporal_blocks,
        temporal_mlp_layers=temporal_mlp_layers,
        graph_hidden=graph_hidden,
        graph_layers=graph_layers,
        node_embedding_dim=node_embedding_dim,
        edge_hidden_dim=edge_hidden_dim,
        macro_top_k=macro_top_k,
        fusion_hidden=fusion_hidden,
        dropout=dropout,
        temporal_skip_weight=temporal_skip_weight,
    ).to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(
        f"Trainable MSGNN parameters: "
        f"{trainable_parameters:,}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_fn = nn.MSELoss()

    best_val_mse = float("inf")
    best_epoch = -1
    best_state_dict: Optional[
        Dict[str, torch.Tensor]
    ] = None

    # ------------------ Training ------------------
    for epoch in range(1, num_epochs + 1):
        train_mse = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            micro_edge_index=micro_edge_index,
            micro_to_macro=micro_to_macro_t,
            within_macro_weight=within_macro_weight_t,
            max_grad_norm=max_grad_norm,
        )

        val_mse = eval_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            micro_edge_index=micro_edge_index,
            micro_to_macro=micro_to_macro_t,
            within_macro_weight=within_macro_weight_t,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Train normalized MSE: {train_mse:.6f} | "
            f"Validation normalized MSE: {val_mse:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state_dict = copy.deepcopy(
                model.state_dict()
            )

    if best_state_dict is None:
        raise RuntimeError(
            "No valid MSGNN checkpoint was selected."
        )

    model.load_state_dict(
        best_state_dict,
        strict=True,
    )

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
            "model_name": "MSGNN-DeSO-Municipality",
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
            "num_nodes": int(num_micro_nodes),
            "num_micro_nodes": int(num_micro_nodes),
            "num_macro_nodes": int(num_macro_nodes),
            "num_dynamic_features": int(
                num_dynamic_features
            ),
            "num_static_features": int(
                num_static_features
            ),
            # Hierarchy
            "deso_column": deso_col,
            "macro_level_name": "municipality",
            "macro_mapping_source": (
                hierarchy.mapping_source
            ),
            "macro_codes": hierarchy.macro_codes.tolist(),
            "micro_to_macro": hierarchy.micro_to_macro,
            "within_macro_weight": within_macro_weight_np,
            "macro_weight_population_feature": (
                population_feature_name
            ),
            # Graph preparation
            "micro_graph_type": (
                "undirected_queen_contiguity_dynamic_edge_weights"
            ),
            "macro_graph_type": (
                "dynamic_directed_topk_long_range"
            ),
            # Architecture
            "temporal_hidden": temporal_hidden,
            "temporal_blocks": temporal_blocks,
            "temporal_mlp_layers": temporal_mlp_layers,
            "graph_hidden": graph_hidden,
            "graph_layers": graph_layers,
            "node_embedding_dim": node_embedding_dim,
            "edge_hidden_dim": edge_hidden_dim,
            "macro_top_k": macro_top_k,
            "fusion_hidden": fusion_hidden,
            "dropout": dropout,
            "temporal_skip_weight": temporal_skip_weight,
            # Optimization
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "loss_function": "normalized_mse",
            "trainable_parameters": int(
                trainable_parameters
            ),
        },
        save_path,
    )

    print(
        f"Saved: {save_path}\n"
        f"Best epoch: {best_epoch}\n"
        f"Best validation MSE (normalized): "
        f"{best_val_mse:.6f}\n"
        "Held-out test period was not evaluated during training."
    )


# ---------------------------------------------------------------------
# Multi-seed / multi-horizon runner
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
        f"All MSGNN runs finished in "
        f"{time.time() - total_start:.2f} seconds"
    )