from repository_paths import DATA_DIR
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch_geometric.nn import GCNConv
from data_loading import load_static_features, load_dynamic_features
import time

# Optional spatial visualization
try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except Exception:
    HAS_GEOPANDAS = False


# ============================================================
# CONFIGURATION (MUST MATCH TRAINING)
# ============================================================

SEED = 1

MODEL_NAME = "STGCNImproved"
XAI_BASE_DIR = "xai_results"

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
DESO_NODES_CSV = str(DATA_DIR / "deso_nodes.csv")
EDGE_INDEX_NPY = str(DATA_DIR / "edge_index.npy")
TIME_COL = "date"
DESO_COL = "DeSO"

MODEL_CHECKPOINT = f"1_stgcn_improved_best_model_seed_{SEED}.pt"
GEOJSON_PATH = str(DATA_DIR / "DeSO_2025_fixed.geojson")


# ============================================================
# OUTPUT DIR HELPER
# ============================================================

def build_xai_output_dir(deso: str, date_str: str):
    out_dir = os.path.join(
        XAI_BASE_DIR,
        MODEL_NAME,
        f"seed_{SEED}",
        f"DeSO_{deso}",
        date_str,
    )
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# ============================================================
# MODEL DEFINITION (EXACT MATCH)
# ============================================================

class STGCNImproved(torch.nn.Module):
    def __init__(
        self,
        dyn_in_dim: int,
        static_in_dim: int,
        gcn_hidden: int = 64,
        temporal_hidden: int = 64,
        out_hidden: int = 64,
        dropout: float = 0.4,
    ):
        super().__init__()

        self.in_dim = dyn_in_dim + static_in_dim
        self.gcn1 = GCNConv(self.in_dim, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, gcn_hidden)

        self.gru = nn.GRU(
            input_size=gcn_hidden,
            hidden_size=temporal_hidden,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        self.fc_out = nn.Sequential(
            nn.Linear(temporal_hidden, out_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_hidden, 1),
        )

    def forward(self, x_seq, x_static, edge_index):
        L, N, _ = x_seq.shape

        x_static_rep = x_static.unsqueeze(0).repeat(L, 1, 1)
        x = torch.cat([x_seq, x_static_rep], dim=-1)

        gcn_outputs = []
        for t in range(L):
            x_t = torch.relu(self.gcn1(x[t], edge_index))
            x_t = torch.relu(self.gcn2(x_t, edge_index))
            x_t = self.dropout(x_t)
            gcn_outputs.append(x_t.unsqueeze(0))

        gcn_seq = torch.cat(gcn_outputs, dim=0).permute(1, 0, 2)
        gru_out, _ = self.gru(gcn_seq)

        return self.fc_out(gru_out[:, -1]).squeeze(-1)


# ============================================================
# LOAD MODEL + DATA
# ============================================================

def load_model_and_data():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_CHECKPOINT, map_location=device, weights_only=False)

    X_static, static_cols, nodes_df = load_static_features(
        STATIC_CSV, DESO_NODES_CSV, deso_col=DESO_COL
    )

    X_dyn, dyn_cols, times = load_dynamic_features(
        dynamic_csv=DYNAMIC_CSV,
        nodes_csv=DESO_NODES_CSV,
        deso_col=DESO_COL,
        time_col=TIME_COL,
    )

    X_dyn_norm = (X_dyn - checkpoint["dyn_mean"]) / checkpoint["dyn_std"]
    X_static_norm = (X_static - checkpoint["static_mean"]) / checkpoint["static_std"]

    model = STGCNImproved(
        dyn_in_dim=X_dyn.shape[2],
        static_in_dim=X_static.shape[1],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "device": device,
        "model": model,
        "X_dyn_norm": torch.tensor(X_dyn_norm, dtype=torch.float32, device=device),
        "X_static_norm": torch.tensor(X_static_norm, dtype=torch.float32, device=device),
        "dyn_cols": dyn_cols,
        "static_cols": static_cols,
        "nodes_df": nodes_df,
        "times": pd.to_datetime(times),
        "edge_index": torch.tensor(np.load(EDGE_INDEX_NPY), dtype=torch.long, device=device),
        "input_len": checkpoint["input_len"],
        "pred_horizon": checkpoint["pred_horizon"],
        "target_name": checkpoint["target_feature_name"],
    }


def enable_gru_backward_for_xai(model):
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.eval()

# ============================================================
# GRADIENT COMPUTATION
# ============================================================

def compute_gradients(data, target_time, target_deso):
    times = data["times"]
    t_y = times.get_loc(pd.to_datetime(target_time))
    s = t_y - data["input_len"] - data["pred_horizon"] + 1
    if s < 0:
        raise ValueError("Not enough history")

    node_idx = data["nodes_df"].index[
        data["nodes_df"][DESO_COL].astype(str) == str(target_deso)
    ][0]

    x_seq = data["X_dyn_norm"][s : s + data["input_len"]].clone().detach().requires_grad_(True)
    x_static = data["X_static_norm"].clone().detach().requires_grad_(True)

    enable_gru_backward_for_xai(data["model"])
    y_pred = data["model"](x_seq, x_static, data["edge_index"])
    y_pred[node_idx].backward()

    return {
        "grad_x_seq": x_seq.grad.cpu().numpy(),
        "grad_x_static": x_static.grad.cpu().numpy(),
        "node_idx": node_idx,
    }

def compute_neighbor_importance(grad_x_seq, edge_index_np, node_idx, nodes_df):
    """
    Aggregate gradient magnitudes for neighbors of a target node.
    """
    abs_grad = np.abs(grad_x_seq)  # [L, N, F_dyn]
    src, dst = edge_index_np

    neighbors = set()
    for u, v in zip(src, dst):
        if u == node_idx:
            neighbors.add(v)
        if v == node_idx:
            neighbors.add(u)
    neighbors.add(node_idx)  # include self

    rows = []
    for j in neighbors:
        importance = abs_grad[:, j, :].sum()
        rows.append({
            DESO_COL: str(nodes_df.loc[j, DESO_COL]),
            "importance": importance,
            "is_self": j == node_idx,
        })

    df = pd.DataFrame(rows)
    df["importance_norm"] = df["importance"] / df["importance"].max()
    return df.sort_values("importance_norm", ascending=False)

def plot_temporal_importance(temporal_imp, dyn_cols, target_date, out_file):
    plt.figure(figsize=(max(6, len(dyn_cols) * 0.45), 6))
    plt.imshow(temporal_imp, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(label="Relative importance (|grad|)")

    L = temporal_imp.shape[0]
    plt.yticks(
        ticks=np.arange(L),
        labels=[f"-{L - 1 - i}d" for i in range(L)]
    )
    plt.xticks(range(len(dyn_cols)), dyn_cols, rotation=45, ha="right")

    plt.title(f"Temporal dynamic feature importance\nTarget date: {target_date}")
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()

def plot_static_importance(static_imp, static_cols, target_date, out_file):
    idx = np.argsort(-static_imp)
    plt.figure(figsize=(max(6, len(static_cols) * 0.45), 4))
    plt.bar(range(len(static_imp)), static_imp[idx])
    plt.xticks(range(len(static_imp)),
               np.array(static_cols)[idx],
               rotation=45, ha="right")

    plt.ylabel("Relative importance (|grad|)")
    plt.title(f"Static feature importance\nTarget date: {target_date}")
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()


def plot_neighbor_importance_bar(neighbor_df, target_deso, target_date, out_file):
    colors = ["red" if is_self else "tab:blue"
              for is_self in neighbor_df["is_self"]]

    plt.figure(figsize=(max(6, len(neighbor_df) * 0.5), 4))
    plt.bar(neighbor_df[DESO_COL], neighbor_df["importance_norm"], color=colors)
    plt.xticks(rotation=45, ha="right")

    plt.ylabel("Relative importance (normalized |grad|)")
    plt.title(
        f"Neighbor importance for DeSO={target_deso}\n"
        f"Target date: {target_date} (self in red)"
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()


def plot_neighbor_importance_map(neighbor_df, target_deso, target_date, out_file):
    if not HAS_GEOPANDAS:
        return

    gdf = gpd.read_file(GEOJSON_PATH)

    gdf_plot = gdf.merge(
        neighbor_df[[DESO_COL, "importance_norm"]],
        on=DESO_COL,
        how="left",
    )

    fig, ax = plt.subplots(figsize=(8, 10))
    gdf_plot.plot(
        column="importance_norm",
        ax=ax,
        cmap="Reds",
        legend=True,
        missing_kwds={"color": "lightgray"},
    )

    gdf_self = gdf_plot[gdf_plot[DESO_COL].astype(str) == str(target_deso)]
    if not gdf_self.empty:
        gdf_self.boundary.plot(ax=ax, color="black", linewidth=1.2)

    ax.set_title(
        f"Neighbor importance map for DeSO={target_deso}\n"
        f"Target date: {target_date}"
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()



def get_valid_dates(times, start_date, end_date, input_len, pred_horizon):
    times = pd.to_datetime(times)
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    valid = []
    for t in times:
        if start_date <= t <= end_date:
            idx = times.get_loc(t)
            if idx - input_len - pred_horizon + 1 >= 0:
                valid.append(str(t.date()))
    return valid


def temporal_average_static_importance(
    example_deso,
    start_date,
    end_date,
):
    """
    Computes average static feature importance for one DeSO
    over a date range.
    """
    data = load_model_and_data()
    times = data["times"]

    dates = get_valid_dates(
        times,
        start_date,
        end_date,
        data["input_len"],
        data["pred_horizon"],
    )

    if len(dates) == 0:
        raise ValueError("No valid dates for temporal averaging")

    static_grads = []

    print(f"Computing static importance for {len(dates)} dates...")

    for d in dates:
        grad = compute_gradients(data, d, example_deso)
        node_idx = grad["node_idx"]
        static_grad = np.abs(grad["grad_x_static"][node_idx])
        static_grads.append(static_grad)

    # ---- IMPORTANT: average BEFORE normalization ----
    static_avg = np.mean(static_grads, axis=0)

    # Normalize once
    static_avg_norm = static_avg / static_avg.max() if static_avg.max() > 0 else static_avg

    return static_avg_norm, data["static_cols"]



def plot_static_importance_temporal_avg(
    static_imp,
    static_cols,
    example_deso,
    start_date,
    end_date,
    out_file,
):
    idx = np.argsort(-static_imp)

    plt.figure(figsize=(max(6, len(static_cols) * 0.45), 4))
    plt.bar(range(len(static_imp)), static_imp[idx])
    plt.xticks(
        range(len(static_imp)),
        np.array(static_cols)[idx],
        rotation=45,
        ha="right",
    )
    plt.ylabel("Relative importance (avg |grad|)")
    plt.title(
        f"Static feature importance (temporal average)\n"
        f"DeSO={example_deso} | {start_date} → {end_date}"
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    
# ============================================================
# RUN XAI
# ============================================================

def run_xai(example_time, example_deso):
    data = load_model_and_data()
    grad = compute_gradients(data, example_time, example_deso)

    node_idx = grad["node_idx"]
    target_date = example_time

    temporal_imp = np.abs(grad["grad_x_seq"][:, node_idx, :])
    temporal_imp /= temporal_imp.max() if temporal_imp.max() > 0 else 1

    static_imp = np.abs(grad["grad_x_static"][node_idx])
    static_imp /= static_imp.max() if static_imp.max() > 0 else 1

    edge_index_np = data["edge_index"].detach().cpu().numpy()
    neighbor_df = compute_neighbor_importance(
        grad["grad_x_seq"],
        edge_index_np,
        node_idx,
        data["nodes_df"],
    )

    out_dir = build_xai_output_dir(example_deso, example_time)

    # ---------- SAVE FIGURES ----------
    plot_temporal_importance(
        temporal_imp,
        data["dyn_cols"],
        target_date,
        os.path.join(out_dir, "temporal_importance.png"),
    )

    plot_static_importance(
        static_imp,
        data["static_cols"],
        target_date,
        os.path.join(out_dir, "static_importance.png"),
    )

    plot_neighbor_importance_bar(
        neighbor_df,
        example_deso,
        target_date,
        os.path.join(out_dir, "neighbor_importance_bar.png"),
    )

    plot_neighbor_importance_map(
        neighbor_df,
        example_deso,
        target_date,
        os.path.join(out_dir, "neighbor_importance_map.png"),
    )

    # ---------- SAVE RAW ----------
    neighbor_df.to_csv(
        os.path.join(out_dir, "neighbor_importance.csv"),
        index=False,
    )

    print(f"Saved ALL 4 explainability figures to:\n{out_dir}")

#--------------------------------------------------------------------
#--------------------------------------------------------------------

def run_temporal_avg_xai(
    example_deso,
    start_date,
    end_date,
):
    static_avg, static_cols = temporal_average_static_importance(
        example_deso,
        start_date,
        end_date,
    )

    out_dir = build_xai_output_dir(
        example_deso,
        f"{start_date}_to_{end_date}",
    )

    # Save raw
    pd.DataFrame({
        "feature": static_cols,
        "importance": static_avg,
    }).to_csv(
        os.path.join(out_dir, "static_importance_temporal_avg.csv"),
        index=False,
    )

    # Save plot
    plot_static_importance_temporal_avg(
        static_avg,
        static_cols,
        example_deso,
        start_date,
        end_date,
        os.path.join(out_dir, "static_importance_temporal_avg.png"),
    )

    print(f"Temporal-averaged static XAI saved to:\n{out_dir}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    start = time.time()

    tmp = load_model_and_data()
    example_deso = str(tmp["nodes_df"][DESO_COL].iloc[0])

    # Single-date XAI (already in your code)
    run_xai("2020-04-15", example_deso)

    # NEW: temporal average XAI
    run_temporal_avg_xai(
        example_deso=example_deso,
        start_date="2020-04-01",
        end_date="2020-04-30",
    )

    print(f"XAI finished in {time.time() - start:.2f}s")

