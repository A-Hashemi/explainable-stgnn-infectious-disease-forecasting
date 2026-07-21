from repository_paths import DATA_DIR
###################   2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import time

# -------------------------------------------------------------
# 1. Load static features aligned to graph nodes
# -------------------------------------------------------------

def load_static_features(
    static_csv: str = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv"),
    nodes_csv: str = str(DATA_DIR / "deso_nodes.csv"),
    deso_col: str = "DeSO",
):
    """
    Load static DeSO-level features and align them to node_idx from deso_nodes.csv.

    Returns
    -------
    X_static : np.ndarray of shape [N, F_static]
        Static feature matrix ordered by node_idx.
    static_feature_cols : list of str
        Names of the static feature columns in the same order as X_static.
    nodes_df : pd.DataFrame
        Node table with columns [node_idx, DeSO].
    """
    nodes_df = pd.read_csv(nodes_csv)
    static_df = pd.read_csv(static_csv)

    # Ensure DeSO column names match
    if deso_col not in static_df.columns:
        raise ValueError(f"Column '{deso_col}' not found in static CSV. Available: {list(static_df.columns)}")

    # Strip whitespace and align types
    nodes_df[deso_col] = nodes_df[deso_col].astype(str).str.strip()
    static_df[deso_col] = static_df[deso_col].astype(str).str.strip()

    # Merge to attach node_idx to static features
    merged = nodes_df.merge(static_df, on=deso_col, how="left")

    # Sort by node_idx so rows align with graph nodes
    merged = merged.sort_values("node_idx").reset_index(drop=True)
    nodes_df = merged[['node_idx',deso_col]].drop_duplicates().sort_values('node_idx')

    # Pick static feature columns (everything except DeSO + node_idx)
    drop_cols = {deso_col, "node_idx"}
    static_feature_cols = [c for c in merged.columns if c not in drop_cols]

    if not static_feature_cols:
        raise ValueError("No static feature columns found after excluding DeSO and node_idx.")

    X_static = merged[static_feature_cols].fillna(0.0).to_numpy(dtype=np.float32)

    return X_static, static_feature_cols, nodes_df


# -------------------------------------------------------------
# 2. Load dynamic features (e.g. weekly) into [T, N, F_dyn]
# -------------------------------------------------------------

def load_dynamic_features(
    dynamic_csv: str = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv"),
    nodes_csv: str = str(DATA_DIR / "deso_nodes.csv"),
    deso_col: str = "DeSO",
    time_col: str = "date",
    feature_cols: list | None = None,
):
    """
    Load dynamic DeSO-level features and build a tensor [T, N, F_dyn].

    Parameters
    ----------
    dynamic_csv : str
        Path to dynamic (e.g. weekly) features CSV.
    nodes_csv : str
        Path to deso_nodes.csv (node_idx, DeSO).
    deso_col : str
        Column name for DeSO in both CSVs.
    time_col : str
        Column representing time (e.g. 'week_start' or 'date').
    feature_cols : list[str] or None
        Dynamic feature columns to include. If None, uses a default heuristic:
        all numeric columns except node_idx, DeSO, and time_col.

    Returns
    -------
    X_dyn : np.ndarray of shape [T, N, F_dyn]
        Dynamic features ordered by time, then node_idx.
    dyn_feature_cols : list[str]
        Names of dynamic feature columns in order.
    times_sorted : list
        Sorted list of unique time points.
    """
    nodes_df = pd.read_csv(nodes_csv)
    dyn_df = pd.read_csv(dynamic_csv)

    if deso_col not in dyn_df.columns:
        raise ValueError(f"Column '{deso_col}' not found in dynamic CSV. Available: {list(dyn_df.columns)}")
    if time_col not in dyn_df.columns:
        raise ValueError(f"Column '{time_col}' not found in dynamic CSV. Available: {list(dyn_df.columns)}")

    # Normalize types / whitespace
    nodes_df[deso_col] = nodes_df[deso_col].astype(str).str.strip()
    dyn_df[deso_col] = dyn_df[deso_col].astype(str).str.strip()

    # Parse time column
    dyn_df[time_col] = pd.to_datetime(dyn_df[time_col])

    # Attach node_idx
    dyn_df = dyn_df.merge(nodes_df, on=deso_col, how="inner")

    # Create sorted time index
    times_sorted = sorted(dyn_df[time_col].unique())
    t_index = {t: i for i, t in enumerate(times_sorted)}

    # Number of nodes
    N = nodes_df["node_idx"].nunique()

    # Determine dynamic feature columns
    if feature_cols is None:
        exclude = {deso_col, time_col, "node_idx"}
        # Choose numeric columns only, excluding meta columns
        numeric_cols = dyn_df.select_dtypes(include=["number"]).columns
        feature_cols = [c for c in numeric_cols if c not in exclude]

    if not feature_cols:
        raise ValueError("No dynamic feature columns selected. Check 'feature_cols' or CSV content.")

    F_dyn = len(feature_cols)
    T = len(times_sorted)

    # Initialize tensor [T, N, F_dyn]
    X_dyn = np.zeros((T, N, F_dyn), dtype=np.float32)

    # Fill tensor
    for _, row in dyn_df.iterrows():
        t = t_index[row[time_col]]
        n = int(row["node_idx"])
        for k, col in enumerate(feature_cols):
            X_dyn[t, n, k] = row[col]

    return X_dyn, feature_cols, times_sorted


# -------------------------------------------------------------
# 3. SpatioTemporalDataset for PyTorch
# -------------------------------------------------------------

class SpatioTemporalDataset(Dataset):
    def __init__(
        self,
        X_dyn: np.ndarray,
        X_static: np.ndarray,
        edge_index: np.ndarray,
        input_len: int = 4,
        pred_horizon: int = 1,
        target_feature_idx: int = 0,
    ):
        """
        Generic spatiotemporal dataset for node-level forecasting.

        Parameters
        ----------
        X_dyn : np.ndarray [T, N, F_dyn]
            Dynamic features over time.
        X_static : np.ndarray [N, F_static]
            Static node features.
        edge_index : np.ndarray [2, E]
            Edge list for graph (as in PyTorch Geometric).
        input_len : int
            Number of past time steps used as input (L).
        pred_horizon : int
            How many steps ahead to predict (1 = next step).
        target_feature_idx : int
            Index of the dynamic feature to use as the prediction target.
        """
        self.X_dyn = torch.tensor(X_dyn, dtype=torch.float32)
        self.X_static = torch.tensor(X_static, dtype=torch.float32)
        self.edge_index = torch.tensor(edge_index, dtype=torch.long)

        self.input_len = input_len
        self.pred_horizon = pred_horizon
        self.target_feature_idx = target_feature_idx

        self.T = X_dyn.shape[0]
        # Last usable start index for a window of length L plus horizon
        self.max_start = self.T - self.input_len - self.pred_horizon + 1

    def __len__(self):
        return max(0, self.max_start)

    def __getitem__(self, idx):
        # Input sequence: [idx, idx+L)
        x_seq = self.X_dyn[idx : idx + self.input_len]  # [L, N, F_dyn]

        # Target is at time idx + L + pred_horizon - 1
        t_y = idx + self.input_len + self.pred_horizon - 1
        y = self.X_dyn[t_y, :, self.target_feature_idx]  # [N]

        return {
            "x_seq": x_seq,                  # [L, N, F_dyn]
            "x_static": self.X_static,      # [N, F_static]
            "edge_index": self.edge_index,  # [2, E]
            "y": y,                         # [N]
            "t_y": t_y                      # index of target time step
        }


# -------------------------------------------------------------
# 4. Example usage (to adapt in your own script)
# -------------------------------------------------------------

if __name__ == "__main__":
    # Example paths — adjust if your filenames differ
    start_time = time.time()
    static_csv = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
    dynamic_csv = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
    nodes_csv = str(DATA_DIR / "deso_nodes.csv")
    edge_index_npy = str(DATA_DIR / "edge_index.npy")

    print("Loading static features ...")
    X_static, static_cols, nodes_df = load_static_features(static_csv, nodes_csv)

    print("Loading dynamic features ...")
    X_dyn, dyn_cols, times = load_dynamic_features(dynamic_csv, nodes_csv)

    print("Static shape:", X_static.shape)
    print("Dynamic shape:", X_dyn.shape)
    print("Static cols:", static_cols)
    print("Dynamic cols:", dyn_cols)

    edge_index = np.load(edge_index_npy)

    print("Building dataset ...")
    dataset = SpatioTemporalDataset(
        X_dyn=X_dyn,
        X_static=X_static,
        edge_index=edge_index,
        input_len=4,
        pred_horizon=1,
        target_feature_idx=0,  # e.g., 0 = 'cases', 1 = 'calls_total', 2 = 'incidence_per_100k'
    )

    print("Dataset length:", len(dataset))
    if len(dataset) > 0:
        sample = dataset[0]
        print("x_seq shape:", sample["x_seq"].shape)
        print("x_static shape:", sample["x_static"].shape)
        print("edge_index shape:", sample["edge_index"].shape)
        print("y shape:", sample["y"].shape)
    end_time = time.time()
    print(f'Total runtime: {end_time - start_time:.2f} seconds')
