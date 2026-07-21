from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEEDS = [0, 1, 2]
PRED_HORIZONS = [3, 7, 14, 21]

MODEL_NAME = "STGAT-AG"
SETTING_NAME = "online_prequential_random_start"
EXPECTED_PHASE = "online"

MODEL_PREFIX = "1_stgat_ag_online"
DESO_COL = "DeSO"
TIME_COL = "time"

GEOJSON_PATH = str(DATA_DIR / "DeSO_2025_fixed.geojson")

# Weekly evaluation settings used for the manuscript metrics.
WEEKLY_AGGREGATION = "sum"
WEEKLY_RULE = "W-SUN"
REQUIRE_COMPLETE_WEEKS = True

# Optional daily hotspot evaluation.
HOTSPOT_ABS_THRESHOLD = 100.0

MAX_SCATTER_POINTS = 100_000


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------
def safe_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.size < 2:
        return float("nan")

    if np.allclose(y_true, y_true[0]):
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
        raise ValueError("Cannot compute metrics on empty arrays.")

    if (
        not np.all(np.isfinite(y_true))
        or not np.all(np.isfinite(y_pred))
    ):
        raise ValueError("Metric inputs contain non-finite values.")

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

    if (
        np.isfinite(precision)
        and np.isfinite(recall)
        and (precision + recall) > 0
    ):
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")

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
# Load and validate online predictions
# ---------------------------------------------------------------------
def load_online_predictions(
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    prediction_path = Path(
        f"{MODEL_PREFIX}_h{pred_horizon}_seed_{seed}"
        "_daily_predictions.csv"
    )

    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Online prediction file not found: {prediction_path}"
        )

    df = pd.read_csv(
        prediction_path,
        parse_dates=[
            TIME_COL,
            "forecast_origin_time",
        ],
    )

    required_columns = {
        "model",
        "setting",
        "seed",
        "pred_horizon",
        "input_len",
        "forecast_origin_time",
        "forecast_origin_index",
        TIME_COL,
        "target_index",
        "phase",
        DESO_COL,
        "y_true",
        "y_pred",
        "updates_before_prediction",
        "prediction_gate_mean",
        "prediction_gate_min",
        "prediction_gate_max",
    }

    missing = sorted(required_columns.difference(df.columns))
    if missing:
        raise ValueError(
            f"{prediction_path} is missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError(f"{prediction_path} contains no rows.")

    if not (df["model"].astype(str) == MODEL_NAME).all():
        raise ValueError(
            f"{prediction_path} contains a model other than {MODEL_NAME}."
        )

    if not (df["setting"].astype(str) == SETTING_NAME).all():
        raise ValueError(
            f"{prediction_path} contains an unexpected online setting."
        )

    if not (df["seed"].astype(int) == int(seed)).all():
        raise ValueError(
            f"{prediction_path} contains a seed other than {seed}."
        )

    if not (
        df["pred_horizon"].astype(int) == int(pred_horizon)
    ).all():
        raise ValueError(
            f"{prediction_path} contains a horizon other than "
            f"{pred_horizon}."
        )

    phase_values = set(
        df["phase"].dropna().astype(str).unique()
    )
    if phase_values != {EXPECTED_PHASE}:
        raise ValueError(
            f"Unexpected phase values in {prediction_path}: "
            f"{sorted(phase_values)}"
        )

    df[DESO_COL] = df[DESO_COL].astype(str)

    # Direct-horizon timing:
    # target_index = forecast_origin_index + pred_horizon
    expected_target_index = (
        df["forecast_origin_index"].astype(int)
        + int(pred_horizon)
    )

    if not np.array_equal(
        expected_target_index.to_numpy(),
        df["target_index"].astype(int).to_numpy(),
    ):
        raise ValueError(
            "At least one row has inconsistent forecast-origin and "
            "target indices."
        )

    # Prediction must begin with the first eligible input window.
    input_len_values = df["input_len"].astype(int).unique()
    if len(input_len_values) != 1:
        raise ValueError(
            "The prediction file contains multiple input lengths."
        )

    input_len = int(input_len_values[0])
    expected_first_target_index = input_len + pred_horizon - 1
    actual_first_target_index = int(df["target_index"].min())

    if actual_first_target_index != expected_first_target_index:
        raise ValueError(
            "The first target index does not match prediction from the "
            "first eligible input window: "
            f"{actual_first_target_index} != "
            f"{expected_first_target_index}."
        )

    duplicate_rows = df.duplicated(
        subset=[TIME_COL, DESO_COL],
        keep=False,
    )
    if duplicate_rows.any():
        raise ValueError(
            "Duplicate DeSO-target-date prediction rows were found."
        )

    numeric_columns = [
        "y_true",
        "y_pred",
        "prediction_gate_mean",
        "prediction_gate_min",
        "prediction_gate_max",
    ]
    for column in numeric_columns:
        if not np.all(np.isfinite(df[column].to_numpy(dtype=float))):
            raise ValueError(
                f"Column {column!r} contains non-finite values."
            )

    # Sigmoid gate values must lie within [0, 1].
    gate_columns = [
        "prediction_gate_mean",
        "prediction_gate_min",
        "prediction_gate_max",
    ]
    for column in gate_columns:
        values = df[column].to_numpy(dtype=float)

        if np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError(
                f"Column {column!r} contains values outside [0, 1]."
            )

    if np.any(
        df["prediction_gate_min"].to_numpy(dtype=float)
        > df["prediction_gate_mean"].to_numpy(dtype=float)
    ):
        raise ValueError(
            "prediction_gate_min exceeds prediction_gate_mean."
        )

    if np.any(
        df["prediction_gate_mean"].to_numpy(dtype=float)
        > df["prediction_gate_max"].to_numpy(dtype=float)
    ):
        raise ValueError(
            "prediction_gate_mean exceeds prediction_gate_max."
        )

    # Every target date must contain the same number of DeSO nodes.
    node_counts = df.groupby(TIME_COL)[DESO_COL].nunique()

    if node_counts.nunique() != 1:
        raise ValueError(
            "The number of DeSO nodes is inconsistent across target dates."
        )

    # Each target date should correspond to exactly one forecast origin.
    origins_per_target = (
        df.groupby(TIME_COL)["forecast_origin_index"].nunique()
    )

    if not (origins_per_target == 1).all():
        raise ValueError(
            "At least one target date has multiple forecast origins."
        )

    # Gate summaries are repeated across DeSO rows and must be identical
    # within each forecast origin.
    for column in gate_columns:
        unique_counts = (
            df.groupby("forecast_origin_index")[column].nunique()
        )

        if not (unique_counts == 1).all():
            raise ValueError(
                f"{column} is not constant within a forecast origin."
            )

    # The update count should never decrease over time.
    update_sequence = (
        df.groupby("forecast_origin_index")["updates_before_prediction"]
        .first()
        .sort_index()
        .to_numpy(dtype=int)
    )

    if np.any(np.diff(update_sequence) < 0):
        raise ValueError(
            "updates_before_prediction decreases over time."
        )

    return (
        df.sort_values([TIME_COL, DESO_COL])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Optional update-log loading and validation
# ---------------------------------------------------------------------
def load_update_log(
    seed: int,
    pred_horizon: int,
) -> Optional[pd.DataFrame]:
    update_path = Path(
        f"{MODEL_PREFIX}_h{pred_horizon}_seed_{seed}"
        "_update_log.csv"
    )

    if not update_path.exists():
        print(
            f"Update log not found; skipping update diagnostics: "
            f"{update_path}"
        )
        return None

    updates = pd.read_csv(
        update_path,
        parse_dates=[
            "available_target_time",
            "original_forecast_origin_time",
        ],
    )

    required_columns = {
        "model",
        "setting",
        "seed",
        "pred_horizon",
        "available_target_time",
        "available_target_index",
        "original_forecast_origin_time",
        "original_forecast_origin_index",
        "update_objective",
        "update_predictive_mse",
        "update_gate_penalty",
        "update_gate_mean",
        "update_count",
    }

    missing = sorted(required_columns.difference(updates.columns))
    if missing:
        raise ValueError(
            f"{update_path} is missing required columns: {missing}"
        )

    if updates.empty:
        return updates

    if not (updates["model"].astype(str) == MODEL_NAME).all():
        raise ValueError(
            f"{update_path} contains an unexpected model name."
        )

    if not (updates["setting"].astype(str) == SETTING_NAME).all():
        raise ValueError(
            f"{update_path} contains an unexpected setting."
        )

    if not (updates["seed"].astype(int) == int(seed)).all():
        raise ValueError(
            f"{update_path} contains a seed other than {seed}."
        )

    if not (
        updates["pred_horizon"].astype(int) == int(pred_horizon)
    ).all():
        raise ValueError(
            f"{update_path} contains a horizon other than "
            f"{pred_horizon}."
        )

    # Delayed-label relation:
    # original forecast origin = available target index - horizon.
    expected_origin = (
        updates["available_target_index"].astype(int)
        - int(pred_horizon)
    )

    if not np.array_equal(
        expected_origin.to_numpy(),
        updates["original_forecast_origin_index"].astype(int).to_numpy(),
    ):
        raise ValueError(
            "Update-log delayed-target indices are inconsistent."
        )

    update_numeric_columns = [
        "update_objective",
        "update_predictive_mse",
        "update_gate_penalty",
        "update_gate_mean",
    ]

    for column in update_numeric_columns:
        if not np.all(
            np.isfinite(updates[column].to_numpy(dtype=float))
        ):
            raise ValueError(
                f"Update-log column {column!r} contains non-finite values."
            )

    gate_means = updates["update_gate_mean"].to_numpy(dtype=float)

    if np.any(gate_means < 0.0) or np.any(gate_means > 1.0):
        raise ValueError(
            "Update gate means contain values outside [0, 1]."
        )

    penalties = updates["update_gate_penalty"].to_numpy(dtype=float)

    if np.any(penalties < 0.0) or np.any(penalties > 0.25 + 1e-8):
        raise ValueError(
            "Gate penalties lie outside the valid [0, 0.25] range."
        )

    update_counts = updates["update_count"].to_numpy(dtype=int)

    if not np.array_equal(
        update_counts,
        np.arange(1, len(updates) + 1),
    ):
        raise ValueError(
            "update_count is not a consecutive sequence beginning at 1."
        )

    return (
        updates.sort_values("update_count")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Weekly aggregation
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
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])

    weekly_period = df[TIME_COL].dt.to_period(weekly_rule)
    df["week_start"] = weekly_period.dt.start_time
    df["week_end"] = weekly_period.dt.end_time.dt.normalize()

    grouped = (
        df.groupby(
            [
                "model",
                "setting",
                "seed",
                "pred_horizon",
                "phase",
                DESO_COL,
                "week_start",
                "week_end",
            ],
            as_index=False,
        )
        .agg(
            y_true=("y_true", aggregation),
            y_pred=("y_pred", aggregation),
            n_days=(TIME_COL, "nunique"),
            first_target_index=("target_index", "min"),
            last_target_index=("target_index", "max"),
        )
    )

    if require_complete_weeks:
        grouped = grouped[grouped["n_days"] == 7].copy()

    if grouped.empty:
        raise RuntimeError(
            "Weekly aggregation produced no complete weeks."
        )

    return (
        grouped.sort_values(["week_start", DESO_COL])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Metric tables
# ---------------------------------------------------------------------
def compute_micro_metrics(
    prediction_df: pd.DataFrame,
    seed: int,
    pred_horizon: int,
    resolution: str,
) -> pd.DataFrame:
    metrics = regression_metrics(
        prediction_df["y_true"].to_numpy(),
        prediction_df["y_pred"].to_numpy(),
    )

    return pd.DataFrame(
        [
            {
                "model": MODEL_NAME,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": EXPECTED_PHASE,
                **metrics,
            }
        ]
    )


def compute_deso_and_macro_metrics(
    prediction_df: pd.DataFrame,
    seed: int,
    pred_horizon: int,
    resolution: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    per_deso_rows: List[Dict] = []

    for deso, group in prediction_df.groupby(
        DESO_COL,
        sort=False,
    ):
        metrics = regression_metrics(
            group["y_true"].to_numpy(),
            group["y_pred"].to_numpy(),
        )

        per_deso_rows.append(
            {
                "model": MODEL_NAME,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": EXPECTED_PHASE,
                DESO_COL: deso,
                **metrics,
            }
        )

    deso_df = pd.DataFrame(per_deso_rows)

    if deso_df.empty:
        raise RuntimeError(
            "No DeSO-level metric rows were produced."
        )

    macro_df = pd.DataFrame(
        [
            {
                "model": MODEL_NAME,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "resolution": resolution,
                "phase": EXPECTED_PHASE,
                "RMSE_macro": float(np.nanmean(deso_df["RMSE"])),
                "MAE_macro": float(np.nanmean(deso_df["MAE"])),
                "R2_macro": float(np.nanmean(deso_df["R2"])),
                "N_desos": int(len(deso_df)),
            }
        ]
    )

    return deso_df, macro_df


def compute_absolute_hotspot_metrics(
    daily_predictions: pd.DataFrame,
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    y_true_hotspot = (
        daily_predictions["y_true"].to_numpy()
        >= HOTSPOT_ABS_THRESHOLD
    )
    y_pred_hotspot = (
        daily_predictions["y_pred"].to_numpy()
        >= HOTSPOT_ABS_THRESHOLD
    )

    metrics = binary_metrics(
        y_true_hotspot,
        y_pred_hotspot,
    )

    return pd.DataFrame(
        [
            {
                "model": MODEL_NAME,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "phase": EXPECTED_PHASE,
                "hotspot_definition": "absolute",
                "hotspot_threshold": HOTSPOT_ABS_THRESHOLD,
                **metrics,
            }
        ]
    )


# ---------------------------------------------------------------------
# Gate diagnostics
# ---------------------------------------------------------------------
def build_prediction_gate_timeseries(
    daily_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return one gate-summary row per forecast origin.

    The online training script repeats each forecast-origin gate summary
    across all DeSO rows. This function removes those repetitions.
    """
    gate_df = (
        daily_predictions[
            [
                "forecast_origin_time",
                "forecast_origin_index",
                TIME_COL,
                "target_index",
                "updates_before_prediction",
                "prediction_gate_mean",
                "prediction_gate_min",
                "prediction_gate_max",
            ]
        ]
        .drop_duplicates(
            subset=["forecast_origin_index"]
        )
        .sort_values("forecast_origin_index")
        .reset_index(drop=True)
    )

    return gate_df


def summarize_prediction_gates(
    gate_timeseries: pd.DataFrame,
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": MODEL_NAME,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "N_forecast_origins": int(len(gate_timeseries)),
                "gate_mean_over_origins": float(
                    gate_timeseries["prediction_gate_mean"].mean()
                ),
                "gate_mean_std_over_origins": float(
                    gate_timeseries["prediction_gate_mean"].std(ddof=0)
                ),
                "minimum_gate_observed": float(
                    gate_timeseries["prediction_gate_min"].min()
                ),
                "maximum_gate_observed": float(
                    gate_timeseries["prediction_gate_max"].max()
                ),
            }
        ]
    )


def summarize_update_log(
    updates: pd.DataFrame,
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    if updates.empty:
        return pd.DataFrame(
            [
                {
                    "model": MODEL_NAME,
                    "setting": SETTING_NAME,
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "N_updates": 0,
                    "objective_mean": float("nan"),
                    "predictive_mse_mean": float("nan"),
                    "gate_penalty_mean": float("nan"),
                    "gate_mean_during_updates": float("nan"),
                }
            ]
        )

    return pd.DataFrame(
        [
            {
                "model": MODEL_NAME,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "N_updates": int(len(updates)),
                "objective_mean": float(
                    updates["update_objective"].mean()
                ),
                "predictive_mse_mean": float(
                    updates["update_predictive_mse"].mean()
                ),
                "gate_penalty_mean": float(
                    updates["update_gate_penalty"].mean()
                ),
                "gate_mean_during_updates": float(
                    updates["update_gate_mean"].mean()
                ),
            }
        ]
    )


# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------
def save_weekly_scatter(
    weekly_predictions: pd.DataFrame,
    out_file: Path,
    seed: int,
    pred_horizon: int,
) -> None:
    plot_df = weekly_predictions.copy()

    if len(plot_df) > MAX_SCATTER_POINTS:
        plot_df = plot_df.sample(
            n=MAX_SCATTER_POINTS,
            random_state=seed,
        )

    min_value = float(
        min(plot_df["y_true"].min(), plot_df["y_pred"].min())
    )
    max_value = float(
        max(plot_df["y_true"].max(), plot_df["y_pred"].max())
    )

    if np.isclose(min_value, max_value):
        max_value = min_value + 1.0

    plt.figure(figsize=(7, 7))
    plt.scatter(
        plot_df["y_true"],
        plot_df["y_pred"],
        s=4,
        alpha=0.25,
    )
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        "--",
        linewidth=1,
    )
    plt.xlabel("Observed weekly incidence")
    plt.ylabel("Predicted weekly incidence")
    plt.title(
        f"Online STGAT-AG weekly predictions "
        f"({pred_horizon}-day horizon)"
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_daily_mean_timeseries(
    daily_predictions: pd.DataFrame,
    out_file: Path,
    pred_horizon: int,
) -> None:
    daily = (
        daily_predictions.groupby(TIME_COL, as_index=False)
        .agg(
            y_true=("y_true", "mean"),
            y_pred=("y_pred", "mean"),
        )
        .sort_values(TIME_COL)
    )

    plt.figure(figsize=(11, 5))
    plt.plot(
        daily[TIME_COL],
        daily["y_true"],
        label="Observed",
        linewidth=1.4,
    )
    plt.plot(
        daily[TIME_COL],
        daily["y_pred"],
        label="Predicted",
        linewidth=1.2,
        alpha=0.8,
    )

    plt.xlabel("Target date")
    plt.ylabel("Mean incidence per 100k across DeSOs")
    plt.title(
        f"Random-start online STGAT-AG "
        f"({pred_horizon}-day horizon)"
    )
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_daily_rmse(
    daily_predictions: pd.DataFrame,
    out_file: Path,
    pred_horizon: int,
) -> None:
    rmse_df = daily_predictions.copy()
    rmse_df["squared_error"] = (
        rmse_df["y_true"] - rmse_df["y_pred"]
    ) ** 2

    daily_rmse = (
        rmse_df.groupby(TIME_COL, as_index=False)["squared_error"]
        .mean()
        .rename(columns={"squared_error": "MSE"})
    )
    daily_rmse["RMSE"] = np.sqrt(daily_rmse["MSE"])

    plt.figure(figsize=(10, 5))
    plt.plot(
        daily_rmse[TIME_COL],
        daily_rmse["RMSE"],
        linewidth=1.5,
    )
    plt.xlabel("Target date")
    plt.ylabel("Daily RMSE across DeSOs")
    plt.title(
        f"Online STGAT-AG daily RMSE "
        f"({pred_horizon}-day horizon)"
    )
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_gate_timeseries(
    gate_timeseries: pd.DataFrame,
    out_file: Path,
    pred_horizon: int,
) -> None:
    plt.figure(figsize=(11, 5))

    plt.plot(
        gate_timeseries["forecast_origin_time"],
        gate_timeseries["prediction_gate_mean"],
        label="Mean gate",
        linewidth=1.4,
    )

    plt.fill_between(
        gate_timeseries["forecast_origin_time"],
        gate_timeseries["prediction_gate_min"],
        gate_timeseries["prediction_gate_max"],
        alpha=0.2,
        label="Min-max gate range",
    )

    plt.xlabel("Forecast-origin date")
    plt.ylabel("Gate value")
    plt.ylim(0.0, 1.0)
    plt.title(
        f"Online STGAT-AG gate evolution "
        f"({pred_horizon}-day horizon)"
    )
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_update_diagnostics(
    updates: pd.DataFrame,
    out_file: Path,
    pred_horizon: int,
) -> None:
    if updates.empty:
        return

    plt.figure(figsize=(11, 5))
    plt.plot(
        updates["available_target_time"],
        updates["update_predictive_mse"],
        label="Predictive MSE",
        linewidth=1.2,
    )
    plt.xlabel("Available target date")
    plt.ylabel("Normalized update MSE")
    plt.title(
        f"Online STGAT-AG update loss "
        f"({pred_horizon}-day horizon)"
    )
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def save_example_map(
    daily_predictions: pd.DataFrame,
    geojson_path: str,
    out_file: Path,
    pred_horizon: int,
) -> None:
    try:
        import geopandas as gpd
    except ImportError:
        print("Skipping map: geopandas is not installed.")
        return

    geojson = Path(geojson_path)

    if not geojson.exists():
        print(
            f"Skipping map: GeoJSON not found at {geojson}."
        )
        return

    example_time = pd.to_datetime(
        daily_predictions[TIME_COL].min()
    )

    slice_df = daily_predictions[
        daily_predictions[TIME_COL] == example_time
    ][
        [
            DESO_COL,
            "y_pred",
        ]
    ].copy()

    gdf = gpd.read_file(geojson)

    if DESO_COL not in gdf.columns:
        raise ValueError(
            f"{geojson} does not contain column {DESO_COL!r}."
        )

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
        f"Online STGAT-AG prediction on "
        f"{example_time.date()} "
        f"({pred_horizon}-day horizon)"
    )
    ax.set_axis_off()

    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


# ---------------------------------------------------------------------
# Evaluation for one seed and horizon
# ---------------------------------------------------------------------
def run_evaluation(
    seed: int,
    pred_horizon: int,
) -> pd.DataFrame:
    set_seed(seed)

    print(
        f"\n===== Online STGAT-AG evaluation | "
        f"horizon={pred_horizon} | seed={seed} ====="
    )

    output_stem = (
        f"{MODEL_PREFIX}_h{pred_horizon}_seed_{seed}"
    )

    daily_predictions = load_online_predictions(
        seed=seed,
        pred_horizon=pred_horizon,
    )

    update_log = load_update_log(
        seed=seed,
        pred_horizon=pred_horizon,
    )

    first_target_date = pd.to_datetime(
        daily_predictions[TIME_COL].min()
    )
    last_target_date = pd.to_datetime(
        daily_predictions[TIME_COL].max()
    )

    print(
        "Causally eligible target range | "
        f"{first_target_date.date()} to "
        f"{last_target_date.date()} | "
        f"days={daily_predictions[TIME_COL].nunique()} | "
        f"DeSOs={daily_predictions[DESO_COL].nunique()}"
    )

    # Save a validated, consistently ordered copy.
    validated_daily_path = Path(
        f"{output_stem}_validated_daily_predictions.csv"
    )
    daily_predictions.to_csv(
        validated_daily_path,
        index=False,
    )

    # Daily diagnostic metrics.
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

    daily_deso, daily_macro = compute_deso_and_macro_metrics(
        prediction_df=daily_predictions,
        seed=seed,
        pred_horizon=pred_horizon,
        resolution="daily",
    )
    daily_deso.to_csv(
        f"{output_stem}_daily_deso_metrics.csv",
        index=False,
    )
    daily_macro.to_csv(
        f"{output_stem}_daily_macro_metrics.csv",
        index=False,
    )

    # Primary weekly manuscript evaluation.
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

    # Optional absolute hotspot evaluation.
    hotspot_metrics = compute_absolute_hotspot_metrics(
        daily_predictions=daily_predictions,
        seed=seed,
        pred_horizon=pred_horizon,
    )
    hotspot_metrics.to_csv(
        f"{output_stem}_daily_hotspot_metrics.csv",
        index=False,
    )

    # Gate diagnostics.
    gate_timeseries = build_prediction_gate_timeseries(
        daily_predictions
    )
    gate_timeseries.to_csv(
        f"{output_stem}_prediction_gate_timeseries.csv",
        index=False,
    )

    gate_summary = summarize_prediction_gates(
        gate_timeseries=gate_timeseries,
        seed=seed,
        pred_horizon=pred_horizon,
    )
    gate_summary.to_csv(
        f"{output_stem}_prediction_gate_summary.csv",
        index=False,
    )

    if update_log is not None:
        update_summary = summarize_update_log(
            updates=update_log,
            seed=seed,
            pred_horizon=pred_horizon,
        )
        update_summary.to_csv(
            f"{output_stem}_update_summary.csv",
            index=False,
        )

    primary = weekly_micro.iloc[0]

    print(
        "Primary online weekly metrics | "
        f"RMSE={primary['RMSE']:.6f} | "
        f"MAE={primary['MAE']:.6f} | "
        f"R2={primary['R2']:.6f} | "
        f"N={int(primary['N_samples'])}"
    )

    gate_row = gate_summary.iloc[0]

    print(
        "Prediction-gate summary | "
        f"mean={gate_row['gate_mean_over_origins']:.6f} | "
        f"min={gate_row['minimum_gate_observed']:.6f} | "
        f"max={gate_row['maximum_gate_observed']:.6f}"
    )

    save_weekly_scatter(
        weekly_predictions=weekly_predictions,
        out_file=Path(
            f"{output_stem}_weekly_scatter.png"
        ),
        seed=seed,
        pred_horizon=pred_horizon,
    )

    save_daily_mean_timeseries(
        daily_predictions=daily_predictions,
        out_file=Path(
            f"{output_stem}_daily_mean_timeseries.png"
        ),
        pred_horizon=pred_horizon,
    )

    save_daily_rmse(
        daily_predictions=daily_predictions,
        out_file=Path(
            f"{output_stem}_daily_rmse.png"
        ),
        pred_horizon=pred_horizon,
    )

    save_gate_timeseries(
        gate_timeseries=gate_timeseries,
        out_file=Path(
            f"{output_stem}_gate_timeseries.png"
        ),
        pred_horizon=pred_horizon,
    )

    if update_log is not None:
        save_update_diagnostics(
            updates=update_log,
            out_file=Path(
                f"{output_stem}_update_mse_timeseries.png"
            ),
            pred_horizon=pred_horizon,
        )

    save_example_map(
        daily_predictions=daily_predictions,
        geojson_path=GEOJSON_PATH,
        out_file=Path(
            f"{output_stem}_example_map.png"
        ),
        pred_horizon=pred_horizon,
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

        summary = (
            combined_metrics.groupby(
                [
                    "model",
                    "setting",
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
            f"{MODEL_PREFIX}_summary_across_seeds.csv",
            index=False,
        )

    print(
        f"\nAll online STGAT-AG evaluations finished in "
        f"{time.time() - start_time:.2f} seconds"
    )