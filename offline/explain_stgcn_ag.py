from __future__ import annotations
from repository_paths import DATA_DIR

import os
from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from shapely.geometry import box
from torch_geometric.nn import GCNConv

from data_loading import load_dynamic_features, load_static_features


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 0
PRED_HORIZON = 3

MODEL_CHECKPOINT = (
    f"1_stgcn_ag_best_model_h{PRED_HORIZON}_seed_{SEED}.pt"
)

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
DESO_NODES_CSV = str(DATA_DIR / "deso_nodes.csv")
EDGE_INDEX_NPY = str(DATA_DIR / "edge_index.npy")
GEOJSON_PATH = str(DATA_DIR / "DeSO_2025_fixed.geojson")

TIME_COL = "date"
DESO_COL = "DeSO"

OUTPUT_DIR = (
    f"xai_results_stgcn_ag_h{PRED_HORIZON}_seed_{SEED}"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# FEATURE GROUPING
# ============================================================

GROUPS = {
    "Income (adj.)": [
        "DispInkKE",
        "DispInkKE04",
        "DispInk04",
        "DispInkFam04",
    ],
}

SHORT_NAMES = {
    "avg_age": "Age",
    "foreign_born_share": "Foreign-born",
    "avg_household_size": "HH size",
    "avg_area_per_person": "Area/person",
    "pop_total": "Population",
    "avg_rooms": "Rooms",
    "Income (adj.)": "Income adj.",
}


# ============================================================
# GLOBAL FIGURE STYLE
# ============================================================

mpl.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ============================================================
# CORRECTED STGCN-AG MODEL
# Must match offline_stgcn_ag_corrected.py exactly.
# ============================================================

class STGCN_AG(nn.Module):
    def __init__(
        self,
        dyn_in_dim: int,
        static_in_dim: int,
        gcn_hidden: int = 64,
        temporal_hidden: int = 64,
        out_hidden: int = 64,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        if gcn_hidden != temporal_hidden:
            raise ValueError(
                "The shared-GRU STGCN-AG architecture requires "
                "gcn_hidden == temporal_hidden."
            )

        self.in_dim = dyn_in_dim + static_in_dim
        self.gcn_hidden = gcn_hidden
        self.temporal_hidden = temporal_hidden

        self.gcn1 = GCNConv(self.in_dim, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, gcn_hidden)
        self.norm = nn.LayerNorm(gcn_hidden)
        self.dropout = nn.Dropout(dropout)

        # The same GRU module is used in both temporal passes.
        self.gru = nn.GRU(
            input_size=gcn_hidden,
            hidden_size=temporal_hidden,
            batch_first=True,
        )

        self.st_gate = nn.Sequential(
            nn.Linear(
                gcn_hidden + temporal_hidden,
                gcn_hidden,
            ),
            nn.ReLU(),
            nn.Linear(
                gcn_hidden,
                gcn_hidden,
            ),
            nn.Sigmoid(),
        )

        self.fc_out = nn.Sequential(
            nn.Linear(temporal_hidden, out_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_hidden, 1),
        )

        # Shape after forward(): [N, L, gcn_hidden].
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

        x_static_rep = x_static.unsqueeze(0).expand(
            input_len,
            -1,
            -1,
        )
        x = torch.cat(
            [x_seq, x_static_rep],
            dim=-1,
        )

        gcn_outputs: List[torch.Tensor] = []

        for t in range(input_len):
            x_t = torch.relu(
                self.gcn1(
                    x[t],
                    edge_index,
                )
            )
            x_t = torch.relu(
                self.gcn2(
                    x_t,
                    edge_index,
                )
            )
            x_t = self.norm(x_t)
            x_t = self.dropout(x_t)
            gcn_outputs.append(x_t)

        # [L, N, H] -> [N, L, H]
        gcn_seq = torch.stack(
            gcn_outputs,
            dim=0,
        ).permute(1, 0, 2)

        # First temporal pass provides the temporal context used by the gate.
        temporal_context, _ = self.gru(gcn_seq)

        gate_values: List[torch.Tensor] = []
        gated_values: List[torch.Tensor] = []

        for t in range(input_len):
            spatial_t = gcn_seq[:, t, :]
            temporal_t = temporal_context[:, t, :]

            gate_t = self.st_gate(
                torch.cat(
                    [spatial_t, temporal_t],
                    dim=-1,
                )
            )

            gated_t = spatial_t + gate_t * spatial_t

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

        gru_out2, _ = self.gru(gated_seq)
        h_last = gru_out2[:, -1, :]

        return self.fc_out(h_last).squeeze(-1)


# ============================================================
# CHECKPOINT AND DATA LOADING
# ============================================================

def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Dict:
    path = Path(checkpoint_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=device,
        )

    required_keys = {
        "model_state_dict",
        "dyn_mean",
        "dyn_std",
        "static_mean",
        "static_std",
        "input_len",
        "pred_horizon",
        "target_feature_name",
        "t_train_end",
        "t_val_end",
    }

    missing = sorted(
        required_keys.difference(checkpoint.keys())
    )
    if missing:
        raise KeyError(
            "Checkpoint is missing required fields: "
            + ", ".join(missing)
        )

    if (
        "model_name" in checkpoint
        and checkpoint["model_name"] != "STGCN-AG"
    ):
        raise ValueError(
            "Expected an STGCN-AG checkpoint, found "
            f"{checkpoint['model_name']!r}."
        )

    if int(checkpoint["pred_horizon"]) != PRED_HORIZON:
        raise ValueError(
            "Checkpoint horizon does not match PRED_HORIZON: "
            f"{checkpoint['pred_horizon']} != {PRED_HORIZON}."
        )

    return checkpoint


def load_all() -> Dict:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = load_checkpoint(
        MODEL_CHECKPOINT,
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

    # Check that current data use the same feature order as training.
    saved_dyn_cols = checkpoint.get(
        "dynamic_feature_names"
    )
    if (
        saved_dyn_cols is not None
        and list(saved_dyn_cols) != list(dyn_cols)
    ):
        raise ValueError(
            "Dynamic feature names/order do not match the checkpoint."
        )

    saved_static_cols = checkpoint.get(
        "static_feature_names"
    )
    if (
        saved_static_cols is not None
        and list(saved_static_cols) != list(static_cols)
    ):
        raise ValueError(
            "Static feature names/order do not match the checkpoint."
        )

    if (
        "num_nodes" in checkpoint
        and int(checkpoint["num_nodes"]) != X_dyn.shape[1]
    ):
        raise ValueError(
            "Node count does not match the checkpoint."
        )

    if (
        "num_dynamic_features" in checkpoint
        and int(checkpoint["num_dynamic_features"])
        != X_dyn.shape[2]
    ):
        raise ValueError(
            "Dynamic feature count does not match the checkpoint."
        )

    if (
        "num_static_features" in checkpoint
        and int(checkpoint["num_static_features"])
        != X_static.shape[1]
    ):
        raise ValueError(
            "Static feature count does not match the checkpoint."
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
        X_dyn - dyn_mean
    ) / dyn_std

    X_static_norm = (
        X_static - static_mean
    ) / static_std

    model = STGCN_AG(
        dyn_in_dim=X_dyn.shape[2],
        static_in_dim=X_static.shape[1],
        gcn_hidden=int(
            checkpoint.get(
                "gcn_hidden",
                64,
            )
        ),
        temporal_hidden=int(
            checkpoint.get(
                "temporal_hidden",
                64,
            )
        ),
        out_hidden=int(
            checkpoint.get(
                "out_hidden",
                64,
            )
        ),
        dropout=float(
            checkpoint.get(
                "dropout",
                0.4,
            )
        ),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    nodes_df = nodes_df.reset_index(drop=True).copy()
    nodes_df[DESO_COL] = (
        nodes_df[DESO_COL]
        .astype(str)
    )

    return {
        "model": model,
        "device": device,
        "X_dyn": torch.as_tensor(
            X_dyn_norm,
            dtype=torch.float32,
            device=device,
        ),
        "X_static": torch.as_tensor(
            X_static_norm,
            dtype=torch.float32,
            device=device,
        ),
        "dyn_cols": list(dyn_cols),
        "static_cols": list(static_cols),
        "nodes_df": nodes_df,
        "times": pd.DatetimeIndex(
            pd.to_datetime(times)
        ),
        "edge_index": torch.as_tensor(
            edge_index,
            dtype=torch.long,
            device=device,
        ),
        "input_len": int(
            checkpoint["input_len"]
        ),
        "pred_horizon": int(
            checkpoint["pred_horizon"]
        ),
        "t_train_end": int(
            checkpoint["t_train_end"]
        ),
        "t_val_end": int(
            checkpoint["t_val_end"]
        ),
        "target_feature_name": checkpoint[
            "target_feature_name"
        ],
    }


# ============================================================
# LOCAL GRADIENT-BASED EXPLANATION
# ============================================================

def get_phase(
    target_index: int,
    t_train_end: int,
    t_val_end: int,
) -> str:
    if target_index < t_train_end:
        return "train"
    if target_index < t_val_end:
        return "validation"
    return "test"


def prepare_model_for_gradient_explanation(
    model: nn.Module,
) -> None:
    """
    cuDNN RNN/GRU backward requires the recurrent module to have executed
    its forward pass in training mode. We therefore enable training mode
    for the model, but immediately return every Dropout layer to evaluation
    mode so the explained prediction remains deterministic.

    This model contains no BatchNorm layers, and its one-layer GRU has no
    internal recurrent dropout, so this preserves the intended inference
    computation while allowing input-gradient backpropagation on CUDA.
    """
    model.train()

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()


def compute_xai(
    data: Dict,
    target_time: str,
    target_deso: str,
) -> Dict:
    model = data["model"]

    # Required for cuDNN GRU backward on CUDA. Dropout remains disabled.
    prepare_model_for_gradient_explanation(model)

    target_timestamp = pd.to_datetime(
        target_time
    )

    time_matches = np.flatnonzero(
        data["times"] == target_timestamp
    )

    if len(time_matches) == 0:
        raise ValueError(
            f"Target time {target_timestamp.date()} "
            "was not found in the dynamic data."
        )

    if len(time_matches) > 1:
        raise ValueError(
            f"Target time {target_timestamp.date()} "
            "occurs more than once in the dynamic data."
        )

    target_index = int(time_matches[0])

    start_index = (
        target_index
        - data["input_len"]
        - data["pred_horizon"]
        + 1
    )

    if start_index < 0:
        first_valid_index = (
            data["input_len"]
            + data["pred_horizon"]
            - 1
        )
        first_valid_time = data["times"][
            first_valid_index
        ]

        raise ValueError(
            "The requested target date is too early for the configured "
            f"input window and horizon. First valid target date: "
            f"{first_valid_time.date()}."
        )

    target_deso = str(target_deso)

    node_matches = np.flatnonzero(
        data["nodes_df"][DESO_COL].to_numpy()
        == target_deso
    )

    if len(node_matches) == 0:
        raise ValueError(
            f"DeSO {target_deso!r} was not found."
        )

    if len(node_matches) > 1:
        raise ValueError(
            f"DeSO {target_deso!r} occurs more than once."
        )

    node_idx = int(node_matches[0])

    x_seq = (
        data["X_dyn"][
            start_index : start_index + data["input_len"]
        ]
        .clone()
        .detach()
        .requires_grad_(True)
    )

    x_static = (
        data["X_static"]
        .clone()
        .detach()
        .requires_grad_(True)
    )

    model.zero_grad(set_to_none=True)

    # Gradient tracking is enabled, while Dropout remains disabled by
    # prepare_model_for_gradient_explanation().
    with torch.enable_grad():
        y_pred = model(
            x_seq,
            x_static,
            data["edge_index"],
        )

        target_prediction = y_pred[node_idx]
        target_prediction.backward()

    if x_seq.grad is None or x_static.grad is None:
        raise RuntimeError(
            "Input gradients were not produced."
        )

    if model.latest_gates is None:
        raise RuntimeError(
            "Gate values were not produced during the forward pass."
        )

    phase = get_phase(
        target_index,
        data["t_train_end"],
        data["t_val_end"],
    )

    # Restore standard inference mode after the explanation is complete.
    model.eval()

    return {
        "grad_seq": (
            x_seq.grad
            .detach()
            .cpu()
            .numpy()
        ),
        "grad_static": (
            x_static.grad
            .detach()
            .cpu()
            .numpy()
        ),
        # Shape: [N, L, hidden_dim].
        "gates": (
            model.latest_gates
            .detach()
            .cpu()
            .numpy()
        ),
        "node_idx": node_idx,
        "target_index": target_index,
        "start_index": start_index,
        "target_time": target_timestamp,
        "target_deso": target_deso,
        "phase": phase,
        "prediction_normalized": float(
            target_prediction.detach().cpu()
        ),
    }


# ============================================================
# GROUP STATIC SENSITIVITY
# ============================================================

def group_static(
    static_sensitivity: np.ndarray,
    static_cols: List[str],
) -> Dict[str, float]:
    used_features = set()
    output: Dict[str, float] = {}

    # Group selected features.
    for group_name, features in GROUPS.items():
        indices = [
            i
            for i, column in enumerate(static_cols)
            if column in features
        ]

        if indices:
            output[group_name] = float(
                np.mean(
                    static_sensitivity[indices]
                )
            )
            used_features.update(features)

    # Keep all remaining features individually.
    for i, column in enumerate(static_cols):
        if column not in used_features:
            output[column] = float(
                static_sensitivity[i]
            )

    return output


# ============================================================
# STATIC DIRECTIONAL-SENSITIVITY PLOT
# ============================================================

def plot_static_shap_style(
    static_sensitivity: np.ndarray,
    static_cols: List[str],
) -> None:
    """
    Produces a SHAP-style visual layout, but the values are local input
    gradients, not SHAP values.
    """
    grouped = group_static(
        static_sensitivity,
        static_cols,
    )

    names = list(grouped.keys())
    values = np.asarray(
        list(grouped.values()),
        dtype=float,
    )

    values = values / (
        np.max(np.abs(values)) + 1e-8
    )

    order = np.argsort(
        np.abs(values)
    )
    names = np.asarray(names)[order]
    values = values[order]

    colors = [
        "#d73027" if value > 0 else "#4575b4"
        for value in values
    ]

    plt.figure(figsize=(7, 4))
    plt.barh(
        names,
        values,
        color=colors,
    )

    plt.axvline(
        0,
        color="black",
        linewidth=1,
    )

    plt.xlabel(
        "Local gradient sensitivity of prediction"
    )
    plt.title(
        "Static feature sensitivity (directional)"
    )

    positive_patch = mpatches.Patch(
        color="#d73027",
        label="Positive local sensitivity",
    )
    negative_patch = mpatches.Patch(
        color="#4575b4",
        label="Negative local sensitivity",
    )

    plt.legend(
        handles=[
            positive_patch,
            negative_patch,
        ],
        loc="lower right",
        frameon=True,
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}/static_shap_style.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# TEMPORAL HEATMAP
# ============================================================

def plot_temporal(
    gradient: np.ndarray,
    dyn_cols: List[str],
) -> None:
    excluded_columns = {
        "incidence_per_100k",
        "pop_total",
    }

    keep_indices = [
        i
        for i, column in enumerate(dyn_cols)
        if column not in excluded_columns
    ]

    gradient = gradient[:, keep_indices]
    filtered_columns = [
        dyn_cols[i]
        for i in keep_indices
    ]

    importance = np.abs(gradient)
    importance /= importance.max() + 1e-8

    plt.figure(figsize=(8, 5))
    sns.heatmap(
        importance,
        cmap="viridis",
    )

    plt.xticks(
        np.arange(len(filtered_columns)) + 0.5,
        filtered_columns,
        rotation=45,
        ha="right",
    )
    plt.ylabel("Lag")
    plt.title("Temporal feature sensitivity")
    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}/temporal.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# LOCAL NEIGHBOR MAP
# ============================================================

def get_one_hop_nodes(
    edge_index: np.ndarray,
    node_idx: int,
) -> List[int]:
    src, dst = edge_index
    neighbors = set()

    for u, v in zip(src, dst):
        u = int(u)
        v = int(v)

        if u == node_idx:
            neighbors.add(v)
        if v == node_idx:
            neighbors.add(u)

    neighbors.add(node_idx)
    return sorted(neighbors)


def build_neighbor_importance_frame(
    grad_seq: np.ndarray,
    edge_index: np.ndarray,
    node_idx: int,
    nodes_df: pd.DataFrame,
) -> pd.DataFrame:
    # Sum absolute sensitivity across all input lags and dynamic features.
    node_importance = np.abs(
        grad_seq
    ).sum(axis=(0, 2))

    neighbors = get_one_hop_nodes(
        edge_index,
        node_idx,
    )

    rows = []

    for node in neighbors:
        rows.append(
            {
                DESO_COL: str(
                    nodes_df.loc[
                        node,
                        DESO_COL,
                    ]
                ),
                "importance": float(
                    node_importance[node]
                ),
                "is_self": bool(
                    node == node_idx
                ),
            }
        )

    return pd.DataFrame(rows)


def plot_neighbor_map_zoom(
    grad_seq: np.ndarray,
    edge_index: np.ndarray,
    node_idx: int,
    nodes_df: pd.DataFrame,
    zoom_size: int = 15000,
) -> None:
    importance_df = build_neighbor_importance_frame(
        grad_seq=grad_seq,
        edge_index=edge_index,
        node_idx=node_idx,
        nodes_df=nodes_df,
    )

    gdf = gpd.read_file(
        GEOJSON_PATH
    )
    gdf[DESO_COL] = (
        gdf[DESO_COL]
        .astype(str)
    )

    gdf = gdf.merge(
        importance_df,
        on=DESO_COL,
        how="left",
    )
    gdf = gdf.to_crs(
        epsg=3006
    )

    target_geometry = gdf[
        gdf["is_self"] == True
    ]

    if target_geometry.empty:
        raise ValueError(
            "Target DeSO geometry was not found in the GeoJSON."
        )

    center_x = float(
        target_geometry.geometry.centroid.x.iloc[0]
    )
    center_y = float(
        target_geometry.geometry.centroid.y.iloc[0]
    )

    bounding_box = box(
        center_x - zoom_size,
        center_y - zoom_size,
        center_x + zoom_size,
        center_y + zoom_size,
    )

    gdf_zoom = (
        gdf[gdf.intersects(bounding_box)]
        .to_crs(epsg=4326)
    )

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    gdf_zoom.plot(
        column="importance",
        cmap="Reds",
        linewidth=0.3,
        edgecolor="black",
        legend=True,
        ax=ax,
        missing_kwds={
            "color": "lightgray"
        },
    )

    target_plot = gdf_zoom[
        gdf_zoom["is_self"] == True
    ]

    if not target_plot.empty:
        target_plot.boundary.plot(
            ax=ax,
            color="blue",
            linewidth=1.5,
        )

    ax.set_title(
        "Local one-hop spatial sensitivity",
        loc="left",
        fontsize=12,
        fontweight="semibold",
        pad=6,
    )
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}/neighbor_map_zoom.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# COMBINED XAI PANEL
# ============================================================

def plot_xai_panel(
    data: Dict,
    result: Dict,
) -> None:
    node_idx = result["node_idx"]

    # --------------------------------------------------------
    # (a) Temporal sensitivity
    # --------------------------------------------------------
    dyn_cols = data["dyn_cols"]

    keep_indices = [
        i
        for i, column in enumerate(dyn_cols)
        if column not in {
            "incidence_per_100k",
            "pop_total",
        }
    ]

    temporal = np.abs(
        result["grad_seq"][
            :,
            node_idx,
            :,
        ]
    )[:, keep_indices]

    temporal /= (
        temporal.max() + 1e-8
    )

    filtered_dyn_cols = [
        dyn_cols[i]
        for i in keep_indices
    ]

    # --------------------------------------------------------
    # (b) Static directional sensitivity
    # --------------------------------------------------------
    static_sensitivity = result[
        "grad_static"
    ][node_idx]

    grouped = group_static(
        static_sensitivity,
        data["static_cols"],
    )

    names = np.asarray(
        [
            SHORT_NAMES.get(
                name,
                name,
            )
            for name in grouped.keys()
        ]
    )
    values = np.asarray(
        list(grouped.values()),
        dtype=float,
    )

    values /= (
        np.max(np.abs(values)) + 1e-8
    )

    order = np.argsort(
        np.abs(values)
    )
    names = names[order]
    values = values[order]

    colors = [
        "#d73027" if value > 0 else "#4575b4"
        for value in values
    ]

    # --------------------------------------------------------
    # (c) One-hop spatial sensitivity map
    # --------------------------------------------------------
    edge_index = (
        data["edge_index"]
        .detach()
        .cpu()
        .numpy()
    )

    importance_df = build_neighbor_importance_frame(
        grad_seq=result["grad_seq"],
        edge_index=edge_index,
        node_idx=node_idx,
        nodes_df=data["nodes_df"],
    )

    gdf = gpd.read_file(
        GEOJSON_PATH
    )
    gdf[DESO_COL] = (
        gdf[DESO_COL]
        .astype(str)
    )

    gdf = gdf.merge(
        importance_df,
        on=DESO_COL,
        how="left",
    )
    gdf = gdf.to_crs(
        epsg=3006
    )

    target_geometry = gdf[
        gdf["is_self"] == True
    ]

    if target_geometry.empty:
        raise ValueError(
            "Target DeSO geometry was not found in the GeoJSON."
        )

    center_x = float(
        target_geometry.geometry.centroid.x.iloc[0]
    )
    center_y = float(
        target_geometry.geometry.centroid.y.iloc[0]
    )

    bounding_box = box(
        center_x - 15000,
        center_y - 15000,
        center_x + 15000,
        center_y + 15000,
    )

    gdf_zoom = (
        gdf[gdf.intersects(bounding_box)]
        .to_crs(epsg=4326)
    )

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------
    fig = plt.figure(
        figsize=(11.5, 3.6)
    )
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[
            1.3,
            1.2,
            1.2,
        ],
        wspace=0.25,
    )

    # Temporal panel
    ax1 = fig.add_subplot(
        grid[0, 0]
    )

    sns.heatmap(
        temporal,
        cmap="viridis",
        ax=ax1,
        cbar=True,
        cbar_kws={
            "shrink": 0.7,
            "pad": 0.02,
        },
    )

    ax1.set_title(
        "(a) Temporal sensitivity",
        loc="left",
        fontsize=12,
        fontweight="semibold",
        pad=6,
    )

    ax1.set_xticks(
        np.arange(
            len(filtered_dyn_cols)
        )
        + 0.5
    )
    ax1.set_xticklabels(
        filtered_dyn_cols,
        rotation=40,
        ha="right",
    )
    ax1.set_ylabel("Lag")
    ax1.set_xlabel("")

    # Static panel
    ax2 = fig.add_subplot(
        grid[0, 1]
    )

    ax2.barh(
        names,
        values,
        color=colors,
    )
    ax2.axvline(
        0,
        color="black",
        linewidth=1,
    )
    ax2.set_title(
        "(b) Static feature sensitivity",
        loc="left",
        fontsize=12,
        fontweight="semibold",
        pad=6,
    )
    ax2.set_xlabel(
        "Local gradient sensitivity"
    )
    ax2.set_xlim(
        -1,
        1,
    )
    ax2.set_xticks(
        np.arange(
            -1.0,
            1.01,
            0.2,
        )
    )
    ax2.grid(
        axis="x",
        linestyle="--",
        alpha=0.3,
    )

    positive_patch = mpatches.Patch(
        color="#d73027",
        label="Positive sensitivity",
    )
    negative_patch = mpatches.Patch(
        color="#4575b4",
        label="Negative sensitivity",
    )

    ax2.legend(
        handles=[
            positive_patch,
            negative_patch,
        ],
        frameon=False,
        fontsize=7,
        loc="lower right",
    )

    # Spatial panel
    ax3 = fig.add_subplot(
        grid[0, 2]
    )

    gdf_zoom.plot(
        column="importance",
        cmap="Reds",
        linewidth=0.2,
        edgecolor="black",
        ax=ax3,
        legend=True,
        legend_kwds={
            "shrink": 0.7
        },
        missing_kwds={
            "color": "#eeeeee"
        },
    )

    target_plot = gdf_zoom[
        gdf_zoom["is_self"] == True
    ]

    if not target_plot.empty:
        target_plot.boundary.plot(
            ax=ax3,
            color="blue",
            linewidth=1.2,
        )

    ax3.set_title(
        "(c) One-hop spatial sensitivity",
        loc="left",
        fontsize=12,
        fontweight="semibold",
        pad=6,
    )
    ax3.axis("off")

    fig.subplots_adjust(
        left=0.06,
        right=0.98,
        top=0.92,
        bottom=0.2,
    )

    plt.savefig(
        f"{OUTPUT_DIR}/figure_xai_panel.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    data = load_all()

    # Retained from the original manuscript-oriented example.
    # The script prints whether this date belongs to train, validation,
    # or held-out test under the corrected 70%/10%/20% split.
    example_time = "2020-06-30"
    example_deso = str(
        data["nodes_df"][
            DESO_COL
        ].iloc[0]
    )

    result = compute_xai(
        data=data,
        target_time=example_time,
        target_deso=example_deso,
    )

    print(
        "Explaining STGCN-AG prediction | "
        f"date={result['target_time'].date()} | "
        f"DeSO={result['target_deso']} | "
        f"phase={result['phase']} | "
        f"horizon={data['pred_horizon']} | "
        f"seed={SEED}"
    )

    plot_temporal(
        gradient=result["grad_seq"][
            :,
            result["node_idx"],
            :,
        ],
        dyn_cols=data["dyn_cols"],
    )

    plot_static_shap_style(
        static_sensitivity=result[
            "grad_static"
        ][result["node_idx"]],
        static_cols=data["static_cols"],
    )

    plot_neighbor_map_zoom(
        grad_seq=result["grad_seq"],
        edge_index=(
            data["edge_index"]
            .detach()
            .cpu()
            .numpy()
        ),
        node_idx=result["node_idx"],
        nodes_df=data["nodes_df"],
    )

    plot_xai_panel(
        data=data,
        result=result,
    )

    # Save the gate tensor for optional gate-specific analyses.
    # Shape: [number of nodes, input length, hidden dimension].
    np.save(
        f"{OUTPUT_DIR}/gate_values.npy",
        result["gates"],
    )

    print("XAI completed.")