from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import xgboost as xgb

from data_loading import load_dynamic_features, load_static_features


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEEDS = [0, 1, 2]
PRED_HORIZONS = [3, 7, 14, 21]

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
DESO_NODES_CSV = str(DATA_DIR / "deso_nodes.csv")
GEOJSON_PATH = str(DATA_DIR / "DeSO_2025_fixed.geojson")

TIME_COL = "date"
DESO_COL = "DeSO"
TARGET_FEATURE = "incidence_per_100k"

INPUT_LEN = 14

TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

# Primary manuscript evaluation settings.
WEEKLY_AGGREGATION = "sum"  # Allowed: "sum" or "mean".
WEEKLY_RULE = "W-SUN"       # Calendar weeks ending on Sunday.
REQUIRE_COMPLETE_WEEKS = True

# Predict in chunks to avoid unnecessary peak memory usage.
PREDICTION_CHUNK_SIZE = 200_000

# Avoid plotting millions of points.
MAX_SCATTER_POINTS = 100_000


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------
# General metric helpers
# ---------------------------------------------------------------------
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
# Feature construction
# ---------------------------------------------------------------------
def build_supervised_dataset(
    X_dyn_norm: np.ndarray,
    X_static_norm: np.ndarray,
    target_idx: int,
    input_len: int,
    pred_horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct one sample for every valid target date and DeSO.

    Dynamic input layout
    --------------------
    The 14-day multivariate dynamic window is flattened in lag-major order:
        lag 1 feature 1, ..., lag 1 feature F,
        lag 2 feature 1, ..., lag L feature F.

    One copy of the static feature vector is then appended. Repeating the
    same static values at every lag would add duplicate columns without
    adding information.

    Target definition
    -----------------
    For a start index s:
        input window = [s, ..., s + input_len - 1]
        target index = s + input_len + pred_horizon - 1

    Returns
    -------
    X:
        Feature matrix with shape [samples, input_len * F_dyn + F_static].
    y_normalized:
        Normalized target values with shape [samples].
    target_indices:
        Target-time index for each sample.
    node_indices:
        DeSO node index for each sample.
    """
    T, N, F_dyn = X_dyn_norm.shape
    F_static = X_static_norm.shape[1]

    num_windows = T - input_len - pred_horizon + 1
    if num_windows <= 0:
        raise ValueError(
            "No valid forecasting samples exist for the selected "
            "input length and forecasting horizon."
        )

    num_samples = num_windows * N
    dynamic_feature_count = input_len * F_dyn
    total_feature_count = dynamic_feature_count + F_static

    # Float32 substantially reduces memory while remaining sufficient
    # for tree-based learning and prediction.
    X = np.empty(
        (num_samples, total_feature_count),
        dtype=np.float32,
    )
    y_normalized = np.empty(num_samples, dtype=np.float32)

    first_target = input_len + pred_horizon - 1
    target_indices = np.repeat(
        np.arange(first_target, T, dtype=np.int32),
        N,
    )
    node_indices = np.tile(
        np.arange(N, dtype=np.int32),
        num_windows,
    )

    static_block = np.asarray(X_static_norm, dtype=np.float32)

    for window_index, start_index in enumerate(range(num_windows)):
        row_start = window_index * N
        row_end = row_start + N
        target_index = (
            start_index + input_len + pred_horizon - 1
        )

        # [L, N, F] -> [N, L, F] -> [N, L*F]
        dynamic_block = (
            X_dyn_norm[
                start_index : start_index + input_len
            ]
            .transpose(1, 0, 2)
            .reshape(N, dynamic_feature_count)
            .astype(np.float32, copy=False)
        )

        X[row_start:row_end, :dynamic_feature_count] = dynamic_block
        X[row_start:row_end, dynamic_feature_count:] = static_block

        y_normalized[row_start:row_end] = X_dyn_norm[
            target_index,
            :,
            target_idx,
        ].astype(np.float32, copy=False)

    if len(target_indices) != num_samples:
        raise RuntimeError("Target-index construction produced an invalid length.")

    return X, y_normalized, target_indices, node_indices


def chronological_row_boundaries(
    target_indices: np.ndarray,
    t_train_end: int,
    t_val_end: int,
) -> Tuple[int, int]:
    """
    Because samples are ordered chronologically by target time, split
    boundaries are contiguous row positions rather than boolean-mask copies.
    """
    if np.any(np.diff(target_indices) < 0):
        raise ValueError("target_indices must be sorted chronologically.")

    train_stop = int(
        np.searchsorted(
            target_indices,
            t_train_end,
            side="left",
        )
    )
    val_stop = int(
        np.searchsorted(
            target_indices,
            t_val_end,
            side="left",
        )
    )

    if not (0 < train_stop < val_stop < len(target_indices)):
        raise ValueError("Invalid chronological row boundaries.")

    return train_stop, val_stop


# ---------------------------------------------------------------------
# Models and prediction
# ---------------------------------------------------------------------
def make_models(seed: int) -> Dict[str, object]:
    """
    Fixed configurations based on the original baseline script.

    Random Forest and XGBoost use the same training rows and feature matrix.
    """
    return {
        "RANDOM_FOREST": RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBOOST": xgb.XGBRegressor(
            n_estimators=150,
            max_depth=10,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            verbosity=1,
        ),
    }


def predict_in_chunks(
    model: object,
    X: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    predictions = np.empty(len(X), dtype=np.float32)

    for start in range(0, len(X), chunk_size):
        end = min(start + chunk_size, len(X))
        predictions[start:end] = np.asarray(
            model.predict(X[start:end]),
            dtype=np.float32,
        )

    return predictions


# ---------------------------------------------------------------------
# Prediction-frame and aggregation helpers
# ---------------------------------------------------------------------
def phase_labels(
    target_indices: np.ndarray,
    t_train_end: int,
    t_val_end: int,
) -> np.ndarray:
    return np.where(
        target_indices < t_train_end,
        "train",
        np.where(
            target_indices < t_val_end,
            "validation",
            "test",
        ),
    )


def build_daily_prediction_frame(
    model_name: str,
    seed: int,
    pred_horizon: int,
    target_indices: np.ndarray,
    node_indices: np.ndarray,
    phase: np.ndarray,
    times: Iterable,
    deso_list: np.ndarray,
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    hotspot_abs_threshold: Optional[float],
    hotspot_topk_value: Optional[float],
) -> pd.DataFrame:
    times = pd.to_datetime(np.asarray(times))

    df = pd.DataFrame(
        {
            "model": model_name,
            "seed": seed,
            "pred_horizon": pred_horizon,
            "time": times[target_indices],
            "target_index": target_indices.astype(np.int32),
            "phase": phase,
            DESO_COL: deso_list[node_indices],
            "y_true": y_true_raw.astype(float),
            "y_pred": y_pred_raw.astype(float),
        }
    )

    if (
        hotspot_abs_threshold is not None
        and np.isfinite(hotspot_abs_threshold)
    ):
        df["hotspot_true_abs"] = (
            df["y_true"] >= hotspot_abs_threshold
        )
        df["hotspot_pred_abs"] = (
            df["y_pred"] >= hotspot_abs_threshold
        )

    if (
        hotspot_topk_value is not None
        and np.isfinite(hotspot_topk_value)
    ):
        df["hotspot_true_topk"] = (
            df["y_true"] >= hotspot_topk_value
        )
        df["hotspot_pred_topk"] = (
            df["y_pred"] >= hotspot_topk_value
        )

    return df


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
            [
                "model",
                "seed",
                "pred_horizon",
                "phase",
                DESO_COL,
                "week_start",
            ],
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


# ---------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------
def compute_micro_metrics(
    prediction_df: pd.DataFrame,
    model_name: str,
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

        rows.append(
            {
                "model": model_name,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": phase,
                **regression_metrics(
                    phase_df["y_true"].to_numpy(),
                    phase_df["y_pred"].to_numpy(),
                ),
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
            row = {
                "model": model_name,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": phase,
                DESO_COL: deso,
                **regression_metrics(
                    group["y_true"].to_numpy(),
                    group["y_pred"].to_numpy(),
                ),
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
                            [row["RMSE"] for row in phase_deso_metrics]
                        )
                    ),
                    "MAE_macro": float(
                        np.nanmean(
                            [row["MAE"] for row in phase_deso_metrics]
                        )
                    ),
                    "R2_macro": float(
                        np.nanmean(
                            [row["R2"] for row in phase_deso_metrics]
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

            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "phase": phase,
                    "hotspot_definition": definition,
                    **binary_metrics(
                        phase_df[true_col].to_numpy(),
                        phase_df[pred_col].to_numpy(),
                    ),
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
    model_name: str,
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
    model_name: str,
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
    ][[DESO_COL, "y_pred"]].copy()

    gdf = gpd.read_file(geojson)
    gdf[DESO_COL] = gdf[DESO_COL].astype(str)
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
# Train and evaluate one model / horizon / seed
# ---------------------------------------------------------------------
def run_one_model(
    model_name: str,
    model: object,
    seed: int,
    pred_horizon: int,
    X: np.ndarray,
    y_normalized: np.ndarray,
    target_indices: np.ndarray,
    node_indices: np.ndarray,
    train_stop: int,
    val_stop: int,
    times: Iterable,
    deso_list: np.ndarray,
    target_mean: float,
    target_std: float,
    t_train_end: int,
    t_val_end: int,
    hotspot_abs_threshold: float,
    hotspot_topk_value: float,
    metadata: Dict,
) -> pd.DataFrame:
    output_prefix = {
        "RANDOM_FOREST": "1_random_forest",
        "XGBOOST": "1_xgboost",
    }[model_name]

    output_stem = (
        f"{output_prefix}_h{pred_horizon}_seed_{seed}"
    )

    print(
        f"\n===== {model_name} | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )
    print(
        f"Rows | train={train_stop}, "
        f"validation={val_stop - train_stop}, "
        f"test={len(X) - val_stop}"
    )

    fit_start = time.time()

    # The model is fitted only on the first 70% target period.
    model.fit(
        X[:train_stop],
        y_normalized[:train_stop],
    )

    print(
        f"Training finished in "
        f"{time.time() - fit_start:.2f} seconds"
    )

    # Save the trained model and the preprocessing/split metadata.
    model_path = Path(f"{output_stem}_model.joblib")
    joblib.dump(
        {
            "model_name": model_name,
            "model": model,
            **metadata,
        },
        model_path,
        compress=3,
    )
    print(f"Saved model: {model_path}")

    y_pred_normalized = predict_in_chunks(
        model=model,
        X=X,
        chunk_size=PREDICTION_CHUNK_SIZE,
    )

    y_pred_raw = (
        y_pred_normalized.astype(np.float64)
        * target_std
        + target_mean
    )
    y_true_raw = (
        y_normalized.astype(np.float64)
        * target_std
        + target_mean
    )

    phases = phase_labels(
        target_indices=target_indices,
        t_train_end=t_train_end,
        t_val_end=t_val_end,
    )

    daily_predictions = build_daily_prediction_frame(
        model_name=model_name,
        seed=seed,
        pred_horizon=pred_horizon,
        target_indices=target_indices,
        node_indices=node_indices,
        phase=phases,
        times=times,
        deso_list=deso_list,
        y_true_raw=y_true_raw,
        y_pred_raw=y_pred_raw,
        hotspot_abs_threshold=hotspot_abs_threshold,
        hotspot_topk_value=hotspot_topk_value,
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
    weekly_micro.to_csv(
        f"{output_stem}_weekly_micro_metrics.csv",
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
        model_name=model_name,
        out_file=Path(
            f"{output_stem}_test_daily_rmse.png"
        ),
    )

    save_example_test_map(
        daily_predictions=daily_predictions,
        model_name=model_name,
        geojson_path=GEOJSON_PATH,
        out_file=Path(
            f"{output_stem}_example_test_map.png"
        ),
    )

    return weekly_micro


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def run_ml_models() -> None:
    if not np.isclose(
        TRAIN_RATIO + VAL_RATIO + TEST_RATIO,
        1.0,
    ):
        raise ValueError(
            "TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1."
        )

    print("Loading data...")

    X_dyn, dyn_cols, times = load_dynamic_features(
        dynamic_csv=DYNAMIC_CSV,
        nodes_csv=DESO_NODES_CSV,
        deso_col=DESO_COL,
        time_col=TIME_COL,
    )

    X_static, static_cols, nodes_df = load_static_features(
        STATIC_CSV,
        DESO_NODES_CSV,
        deso_col=DESO_COL,
    )

    if TARGET_FEATURE not in dyn_cols:
        raise ValueError(
            f"Target feature {TARGET_FEATURE!r} was not found."
        )

    target_idx = dyn_cols.index(TARGET_FEATURE)

    T, N, F_dyn = X_dyn.shape
    F_static = X_static.shape[1]

    t_train_end = int(T * TRAIN_RATIO)
    t_val_end = int(T * (TRAIN_RATIO + VAL_RATIO))

    if not (0 < t_train_end < t_val_end < T):
        raise ValueError("Invalid chronological split boundaries.")

    # Same normalization protocol as the neural and graph models.
    dyn_mean = X_dyn[:t_train_end].mean(
        axis=(0, 1),
        keepdims=True,
    )
    dyn_std = X_dyn[:t_train_end].std(
        axis=(0, 1),
        keepdims=True,
    ) + 1e-6
    X_dyn_norm = (X_dyn - dyn_mean) / dyn_std

    static_mean = X_static.mean(
        axis=0,
        keepdims=True,
    )
    static_std = X_static.std(
        axis=0,
        keepdims=True,
    ) + 1e-6
    X_static_norm = (
        X_static - static_mean
    ) / static_std

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )

    deso_list = (
        nodes_df[DESO_COL]
        .astype(str)
        .to_numpy()
    )

    all_metric_frames: List[pd.DataFrame] = []

    for pred_horizon in PRED_HORIZONS:
        first_valid_target = INPUT_LEN + pred_horizon - 1

        if t_train_end <= first_valid_target:
            raise ValueError(
                "Training period is too short for horizon "
                f"{pred_horizon}."
            )

        print(
            f"\nBuilding supervised dataset for horizon "
            f"{pred_horizon}..."
        )

        X, y_normalized, target_indices, node_indices = (
            build_supervised_dataset(
                X_dyn_norm=X_dyn_norm,
                X_static_norm=X_static_norm,
                target_idx=target_idx,
                input_len=INPUT_LEN,
                pred_horizon=pred_horizon,
            )
        )

        train_stop, val_stop = chronological_row_boundaries(
            target_indices=target_indices,
            t_train_end=t_train_end,
            t_val_end=t_val_end,
        )

        # Training-only hotspot threshold, matching the graph models.
        train_target_values = X_dyn[
            first_valid_target:t_train_end,
            :,
            target_idx,
        ].reshape(-1)

        hotspot_abs_threshold = 100.0
        hotspot_topk_p = 0.90
        hotspot_topk_value = float(
            np.percentile(
                train_target_values,
                hotspot_topk_p * 100.0,
            )
        )

        base_metadata = {
            "dyn_mean": dyn_mean,
            "dyn_std": dyn_std,
            "static_mean": static_mean,
            "static_std": static_std,
            "dynamic_feature_names": list(dyn_cols),
            "static_feature_names": list(static_cols),
            "target_feature_name": TARGET_FEATURE,
            "input_len": INPUT_LEN,
            "pred_horizon": pred_horizon,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "test_ratio": TEST_RATIO,
            "t_train_end": t_train_end,
            "t_val_end": t_val_end,
            "hotspot_abs_threshold": hotspot_abs_threshold,
            "hotspot_topk_p": hotspot_topk_p,
            "hotspot_topk_value": hotspot_topk_value,
            "num_nodes": int(N),
            "num_dynamic_features": int(F_dyn),
            "num_static_features": int(F_static),
            "feature_layout": (
                "Flattened lag-major dynamic window followed by one "
                "static feature vector."
            ),
        }

        for seed in SEEDS:
            set_seed(seed)
            models = make_models(seed)

            for model_name, model in models.items():
                weekly_metrics = run_one_model(
                    model_name=model_name,
                    model=model,
                    seed=seed,
                    pred_horizon=pred_horizon,
                    X=X,
                    y_normalized=y_normalized,
                    target_indices=target_indices,
                    node_indices=node_indices,
                    train_stop=train_stop,
                    val_stop=val_stop,
                    times=times,
                    deso_list=deso_list,
                    target_mean=target_mean,
                    target_std=target_std,
                    t_train_end=t_train_end,
                    t_val_end=t_val_end,
                    hotspot_abs_threshold=hotspot_abs_threshold,
                    hotspot_topk_value=hotspot_topk_value,
                    metadata={
                        **base_metadata,
                        "seed": seed,
                    },
                )
                all_metric_frames.append(weekly_metrics)

        # Release the largest arrays before building the next horizon.
        del X
        del y_normalized
        del target_indices
        del node_indices

    if all_metric_frames:
        combined_metrics = pd.concat(
            all_metric_frames,
            ignore_index=True,
        )

        combined_metrics.to_csv(
            "1_ml_all_runs_weekly_micro_metrics.csv",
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
                "1_ml_test_summary_across_seeds.csv",
                index=False,
            )


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    start_time = time.time()

    run_ml_models()

    print(
        f"\nAll Random Forest and XGBoost runs finished in "
        f"{time.time() - start_time:.2f} seconds"
    )