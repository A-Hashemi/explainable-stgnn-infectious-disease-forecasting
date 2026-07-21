from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


# ============================================================
# GLOBAL STYLE
# ============================================================

mpl.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = [0, 1, 2]
SINGLE_SEED_MODELS = {"RF", "XGBOOST"}

HORIZONS = [3, 7, 14, 21]


def seeds_for_model(model_name: str) -> List[int]:
    """Use only seed 0 for Random Forest and XGBoost."""
    if model_name in SINGLE_SEED_MODELS:
        return [0]
    return SEEDS

DESO_COL = "DeSO"
TIME_COL = "time"
PHASE_COL = "phase"
EXPECTED_PHASE = "online"
INPUT_LEN = 14

STRICT_FILE_CHECK = True
SMOOTHING_WINDOW = 7

# Load the black ground-truth line from exactly the same offline file used
# by the offline comparison figure. This affects visualization only.
GROUND_TRUTH_DAILY_PATTERN = (
    "1_stgcn_ag_h3_seed_0_daily_predictions.csv"
)

WEEKLY_AGGREGATION = "sum"
WEEKLY_RULE = "W-SUN"
REQUIRE_COMPLETE_WEEKS = True

METRIC_AXIS_LIMITS: Dict[str, Optional[Tuple[float, float]]] = {
    "RMSE": None,
    "MAE": None,
    "R2": None,
}

OUTPUT_ROOT = Path(
    "comparison_results_figures_weekly_online_common_overlap"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Every figure is also saved directly in this folder, without
# horizon_3, horizon_7, horizon_14, or horizon_21 subfolders.
SECONDARY_FIGURE_DIR = Path(
    "/XAI_Offline_Online/"
    "Final_Online_Figures"
)
SECONDARY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def save_figure_in_both_locations(
    figure: plt.Figure,
    primary_path: Path,
) -> None:
    """
    Save a figure in its original horizon-specific output directory and
    also in one flat secondary directory.
    """
    primary_path = Path(primary_path)
    primary_path.parent.mkdir(parents=True, exist_ok=True)

    secondary_path = (
        SECONDARY_FIGURE_DIR
        / primary_path.name
    )

    figure.savefig(
        primary_path,
        dpi=300,
        bbox_inches="tight",
    )
    figure.savefig(
        secondary_path,
        dpi=300,
        bbox_inches="tight",
    )


# ============================================================
# FIXED MODEL ORDER AND COLORS
# ============================================================

MODEL_ORDER = [
    "STGCN-AG",
    "STGAT-AG",
    "STGCN",
    "STGAT",
    "XGBOOST",
    "RF",
    "LSTM",
]

MODEL_COLORS = {
    "STGCN-AG": "#08519c",
    "STGCN": "#6baed6",
    "STGAT-AG": "#a50f15",
    "STGAT": "#fb6a4a",
    "XGBOOST": "#31a354",
    "RF": "#756bb1",
    "LSTM": "#636363",
}


# ============================================================
# ONLINE FILES AND EXPECTED METADATA
# ============================================================

MODELS: Dict[str, Dict[str, str]] = {
    "STGCN": {
        "daily_pattern": (
            "1_stgcn_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "STGCN",
        "setting": "online_prequential_random_start",
        "group": "Graph-based",
    },
    "STGAT": {
        "daily_pattern": (
            "1_stgat_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "STGAT",
        "setting": "online_prequential_random_start",
        "group": "Graph-based",
    },
    "STGCN-AG": {
        "daily_pattern": (
            "1_stgcn_ag_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "STGCN-AG",
        "setting": "online_prequential_random_start",
        "group": "Graph-based",
    },
    "STGAT-AG": {
        "daily_pattern": (
            "1_stgat_ag_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "STGAT-AG",
        "setting": "online_prequential_random_start",
        "group": "Graph-based",
    },
    "RF": {
        "daily_pattern": (
            "1_random_forest_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "RANDOM_FOREST",
        "setting": "online_prequential_cold_start_expanding_refit",
        "group": "Tree-based",
    },
    "XGBOOST": {
        "daily_pattern": (
            "1_xgboost_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "XGBOOST",
        "setting": "online_prequential_cold_start_expanding_refit",
        "group": "Tree-based",
    },
    "LSTM": {
        "daily_pattern": (
            "1_lstm_online_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "stored_model_name": "LSTM",
        "setting": "online_prequential_random_start",
        "group": "Temporal",
    },
}


# ============================================================
# FILE HELPERS
# ============================================================

def resolve_file(pattern: str, horizon: int, seed: int) -> Path:
    return Path(pattern.format(horizon=horizon, seed=seed))


def check_required_columns(
    dataframe: pd.DataFrame,
    columns: Iterable[str],
    path: Path,
) -> None:
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def expected_run_paths(horizon: int) -> Dict[Tuple[str, int], Path]:
    return {
        (model_name, seed): resolve_file(
            MODELS[model_name]["daily_pattern"],
            horizon,
            seed,
        )
        for model_name in MODEL_ORDER
        for seed in seeds_for_model(model_name)
    }


def validate_expected_files(horizon: int) -> Dict[Tuple[str, int], Path]:
    run_paths = expected_run_paths(horizon)
    missing = [str(path) for path in run_paths.values() if not path.exists()]

    if missing:
        message = (
            "The following expected online prediction files were not found:\n- "
            + "\n- ".join(missing)
        )
        if STRICT_FILE_CHECK:
            raise FileNotFoundError(message)
        print("WARNING:", message)
        run_paths = {
            key: path for key, path in run_paths.items() if path.exists()
        }

    if not run_paths:
        raise RuntimeError(
            f"No online prediction files were found for horizon {horizon}."
        )

    return run_paths


def read_unique_dates(path: Path) -> Set[pd.Timestamp]:
    date_df = pd.read_csv(
        path,
        usecols=[TIME_COL],
        parse_dates=[TIME_COL],
    )
    if date_df.empty:
        raise ValueError(f"{path} contains no prediction rows.")
    if date_df[TIME_COL].isna().any():
        raise ValueError(f"{path} contains missing target dates.")

    return set(
        pd.DatetimeIndex(date_df[TIME_COL].unique()).normalize()
    )


def determine_common_complete_dates(
    run_paths: Dict[Tuple[str, int], Path],
) -> Tuple[pd.DatetimeIndex, pd.DataFrame]:
    date_sets: List[Set[pd.Timestamp]] = []
    coverage_rows: List[Dict] = []

    for (model_name, seed), path in run_paths.items():
        date_set = read_unique_dates(path)
        date_sets.append(date_set)
        ordered_dates = pd.DatetimeIndex(sorted(date_set))

        coverage_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "first_available_target_date": ordered_dates.min(),
                "last_available_target_date": ordered_dates.max(),
                "N_available_target_dates": len(ordered_dates),
            }
        )

    common_dates = set.intersection(*date_sets)
    if not common_dates:
        raise RuntimeError(
            "The online model runs have no common target dates."
        )

    common_index = pd.DatetimeIndex(sorted(common_dates))
    calendar_df = pd.DataFrame({TIME_COL: common_index})
    period = calendar_df[TIME_COL].dt.to_period(WEEKLY_RULE)
    calendar_df["week_start"] = period.dt.start_time
    calendar_df["week_end"] = period.dt.end_time.dt.normalize()

    week_counts = (
        calendar_df.groupby(
            ["week_start", "week_end"],
            as_index=False,
        )[TIME_COL]
        .nunique()
        .rename(columns={TIME_COL: "n_days"})
    )

    if REQUIRE_COMPLETE_WEEKS:
        complete_weeks = week_counts.loc[
            week_counts["n_days"] == 7,
            ["week_start", "week_end"],
        ]
        calendar_df = calendar_df.merge(
            complete_weeks,
            on=["week_start", "week_end"],
            how="inner",
        )

    if calendar_df.empty:
        raise RuntimeError(
            "No complete common calendar weeks remained after alignment."
        )

    evaluation_dates = pd.DatetimeIndex(
        calendar_df[TIME_COL].sort_values().unique()
    )

    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df["common_first_evaluation_date"] = evaluation_dates.min()
    coverage_df["common_last_evaluation_date"] = evaluation_dates.max()
    coverage_df["N_common_evaluation_dates"] = len(evaluation_dates)
    coverage_df["N_common_complete_weeks"] = len(evaluation_dates) // 7

    return evaluation_dates, coverage_df


def load_and_validate_online_run(
    path: Path,
    display_model_name: str,
    seed: int,
    horizon: int,
    evaluation_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    config = MODELS[display_model_name]
    required_columns = [
        "model",
        "setting",
        "seed",
        "pred_horizon",
        "input_len",
        "forecast_origin_time",
        "forecast_origin_index",
        TIME_COL,
        "target_index",
        PHASE_COL,
        DESO_COL,
        "y_true",
        "y_pred",
        "updates_before_prediction",
    ]

    dataframe = pd.read_csv(
        path,
        usecols=required_columns,
        parse_dates=["forecast_origin_time", TIME_COL],
    )
    check_required_columns(dataframe, required_columns, path)

    if dataframe.empty:
        raise ValueError(f"{path} contains no prediction rows.")

    if not (
        dataframe["model"].astype(str) == config["stored_model_name"]
    ).all():
        found = sorted(dataframe["model"].dropna().astype(str).unique())
        raise ValueError(f"{path} contains unexpected model values: {found}")

    if not (
        dataframe["setting"].astype(str) == config["setting"]
    ).all():
        found = sorted(dataframe["setting"].dropna().astype(str).unique())
        raise ValueError(f"{path} contains unexpected setting values: {found}")

    if not (dataframe["seed"].astype(int) == int(seed)).all():
        raise ValueError(f"{path} contains a seed other than {seed}.")

    if not (
        dataframe["pred_horizon"].astype(int) == int(horizon)
    ).all():
        raise ValueError(f"{path} contains a horizon other than {horizon}.")

    if not (dataframe["input_len"].astype(int) == INPUT_LEN).all():
        raise ValueError(
            f"{path} contains an input length other than {INPUT_LEN}."
        )

    phases = set(dataframe[PHASE_COL].dropna().astype(str).unique())
    if phases != {EXPECTED_PHASE}:
        raise ValueError(
            f"{path} contains unexpected phase values: {sorted(phases)}"
        )

    dataframe[DESO_COL] = dataframe[DESO_COL].astype(str)
    dataframe[TIME_COL] = pd.to_datetime(dataframe[TIME_COL]).dt.normalize()

    expected_target_index = (
        dataframe["forecast_origin_index"].astype(int) + int(horizon)
    )
    if not np.array_equal(
        expected_target_index.to_numpy(),
        dataframe["target_index"].astype(int).to_numpy(),
    ):
        raise ValueError(
            f"{path} contains inconsistent forecast-origin and target indices."
        )

    if dataframe.duplicated(subset=[TIME_COL, DESO_COL]).any():
        raise ValueError(f"{path} contains duplicate DeSO-target-date rows.")

    for column in ["y_true", "y_pred"]:
        values = dataframe[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{path} contains non-finite {column} values.")

    node_counts = dataframe.groupby(TIME_COL)[DESO_COL].nunique()
    if node_counts.nunique() != 1:
        raise ValueError(
            f"{path} has an inconsistent DeSO count across dates."
        )

    dataframe = dataframe.loc[
        dataframe[TIME_COL].isin(evaluation_dates)
    ].copy()

    expected_dates = set(evaluation_dates)
    actual_dates = set(pd.DatetimeIndex(dataframe[TIME_COL].unique()))
    if actual_dates != expected_dates:
        missing_dates = sorted(expected_dates.difference(actual_dates))
        raise ValueError(
            f"{path} is missing {len(missing_dates)} common evaluation dates."
        )

    dataframe["comparison_model"] = display_model_name
    return dataframe.sort_values([TIME_COL, DESO_COL]).reset_index(drop=True)


# ============================================================
# METRIC HELPERS
# ============================================================

def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size < 2 or np.allclose(y_true, y_true[0]):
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
        raise ValueError("Cannot calculate metrics on empty arrays.")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Metric inputs contain non-finite values.")

    error = y_pred - y_true
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "R2": safe_r2(y_true, y_pred),
        "N_samples": int(y_true.size),
    }


# ============================================================
# WEEKLY AGGREGATION
# ============================================================

def aggregate_weekly_predictions(
    daily_predictions: pd.DataFrame,
) -> pd.DataFrame:
    if WEEKLY_AGGREGATION not in {"sum", "mean"}:
        raise ValueError("WEEKLY_AGGREGATION must be 'sum' or 'mean'.")

    dataframe = daily_predictions[
        [TIME_COL, DESO_COL, "y_true", "y_pred"]
    ].copy()

    period = dataframe[TIME_COL].dt.to_period(WEEKLY_RULE)
    dataframe["week_start"] = period.dt.start_time
    dataframe["week_end"] = period.dt.end_time.dt.normalize()

    weekly = (
        dataframe.groupby(
            [DESO_COL, "week_start", "week_end"],
            as_index=False,
        )
        .agg(
            y_true=("y_true", WEEKLY_AGGREGATION),
            y_pred=("y_pred", WEEKLY_AGGREGATION),
            n_days=(TIME_COL, "nunique"),
        )
    )

    if REQUIRE_COMPLETE_WEEKS:
        weekly = weekly.loc[weekly["n_days"] == 7].copy()

    if weekly.empty:
        raise RuntimeError("Weekly aggregation produced no complete rows.")

    return weekly.sort_values(["week_start", DESO_COL]).reset_index(drop=True)


# ============================================================
# EVALUATE ONE HORIZON
# ============================================================

def evaluate_online_horizon(
    horizon: int,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame]:
    run_paths = validate_expected_files(horizon)
    evaluation_dates, coverage = determine_common_complete_dates(run_paths)

    print(
        f"\nOnline common evaluation window, horizon={horizon} | "
        f"{evaluation_dates.min().date()} to "
        f"{evaluation_dates.max().date()} | "
        f"days={len(evaluation_dates)} | "
        f"complete weeks={len(evaluation_dates) // 7}"
    )

    metric_rows: List[Dict] = []
    model_seed_daily_means: Dict[str, List[pd.DataFrame]] = {
        model_name: [] for model_name in MODEL_ORDER
    }

    reference_ground_truth: Optional[pd.DataFrame] = None
    reference_node_set: Optional[Set[str]] = None

    for model_name in MODEL_ORDER:
        for seed in seeds_for_model(model_name):
            run_key = (model_name, seed)
            if run_key not in run_paths:
                continue

            path = run_paths[run_key]
            daily = load_and_validate_online_run(
                path=path,
                display_model_name=model_name,
                seed=seed,
                horizon=horizon,
                evaluation_dates=evaluation_dates,
            )

            node_set = set(daily[DESO_COL].unique())
            if reference_node_set is None:
                reference_node_set = node_set
            elif node_set != reference_node_set:
                raise ValueError(
                    f"{path} does not contain the same DeSO set as other runs."
                )

            daily_mean = (
                daily.groupby(TIME_COL, as_index=False)
                .agg(
                    y_true=("y_true", "mean"),
                    y_pred=("y_pred", "mean"),
                )
                .sort_values(TIME_COL)
            )
            daily_mean["seed"] = seed
            model_seed_daily_means[model_name].append(
                daily_mean[[TIME_COL, "seed", "y_pred"]]
            )

            current_ground_truth = daily_mean[
                [TIME_COL, "y_true"]
            ].reset_index(drop=True)

            if reference_ground_truth is None:
                reference_ground_truth = current_ground_truth
            else:
                merged_truth = reference_ground_truth.merge(
                    current_ground_truth,
                    on=TIME_COL,
                    suffixes=("_reference", "_current"),
                    validate="one_to_one",
                )
                if not np.allclose(
                    merged_truth["y_true_reference"].to_numpy(),
                    merged_truth["y_true_current"].to_numpy(),
                    rtol=1e-8,
                    atol=1e-10,
                ):
                    raise ValueError(
                        f"Ground-truth daily means in {path} do not match."
                    )

            weekly = aggregate_weekly_predictions(daily)
            metrics = regression_metrics(
                weekly["y_true"].to_numpy(),
                weekly["y_pred"].to_numpy(),
            )

            metric_rows.append(
                {
                    "model": model_name,
                    "seed": int(seed),
                    "pred_horizon": int(horizon),
                    "phase": EXPECTED_PHASE,
                    "evaluation_window": "common_complete_week_overlap",
                    "first_evaluation_date": evaluation_dates.min(),
                    "last_evaluation_date": evaluation_dates.max(),
                    "N_evaluation_days": int(len(evaluation_dates)),
                    "N_complete_weeks": int(len(evaluation_dates) // 7),
                    "N_desos": int(daily[DESO_COL].nunique()),
                    "resolution": f"weekly_{WEEKLY_AGGREGATION}",
                    **metrics,
                }
            )

            del daily
            del weekly

    metrics_df = pd.DataFrame(metric_rows)
    if metrics_df.empty:
        raise RuntimeError(
            f"No online comparison metrics were generated for horizon {horizon}."
        )

    expected_runs = sum(
        len(seeds_for_model(model_name))
        for model_name in MODEL_ORDER
    )
    if STRICT_FILE_CHECK and len(metrics_df) != expected_runs:
        raise RuntimeError(
            f"Generated {len(metrics_df)} metrics, but {expected_runs} were expected."
        )

    if reference_ground_truth is None:
        raise RuntimeError("No ground-truth time series was constructed.")

    compact_timeseries: Dict[str, pd.DataFrame] = {
        "GROUND_TRUTH": reference_ground_truth
    }

    for model_name in MODEL_ORDER:
        seed_frames = model_seed_daily_means[model_name]
        if not seed_frames:
            continue

        combined = pd.concat(seed_frames, ignore_index=True)
        compact_timeseries[model_name] = (
            combined.groupby(TIME_COL, as_index=False)["y_pred"]
            .mean()
            .sort_values(TIME_COL)
        )

    return metrics_df, compact_timeseries, coverage


# ============================================================
# SUMMARY AND IMPROVEMENTS
# ============================================================

def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    summary = (
        metrics.groupby("model", as_index=False)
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
            N_samples=("N_samples", "first"),
            N_evaluation_days=("N_evaluation_days", "first"),
            N_complete_weeks=("N_complete_weeks", "first"),
            N_desos=("N_desos", "first"),
        )
    )

    order_map = {model: index for index, model in enumerate(MODEL_ORDER)}
    summary["_order"] = summary["model"].map(order_map)
    return (
        summary.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def compute_group_improvements(
    metrics: pd.DataFrame,
    reference_model: str = "STGCN-AG",
) -> pd.DataFrame:
    model_means = metrics.groupby("model")[["RMSE", "MAE", "R2"]].mean()

    required_models = {
        reference_model,
        "STGCN",
        "STGAT",
        "RF",
        "XGBOOST",
        "LSTM",
    }
    missing_models = sorted(required_models.difference(model_means.index))
    if missing_models:
        raise ValueError(
            "Cannot calculate group improvements because these models are "
            f"missing: {missing_models}"
        )

    groups = {
        "Non-gated graph baselines": ["STGCN", "STGAT"],
        "Traditional ML baselines": ["RF", "XGBOOST"],
        "LSTM baseline": ["LSTM"],
    }

    reference_rmse = float(model_means.loc[reference_model, "RMSE"])
    reference_mae = float(model_means.loc[reference_model, "MAE"])

    rows: List[Dict] = []
    for group_name, group_models in groups.items():
        group_rmse = float(model_means.loc[group_models, "RMSE"].mean())
        group_mae = float(model_means.loc[group_models, "MAE"].mean())

        rows.append(
            {
                "reference_model": reference_model,
                "comparison_group": group_name,
                "comparison_models": ", ".join(group_models),
                "reference_RMSE": reference_rmse,
                "group_RMSE": group_rmse,
                "RMSE_improvement_percent": (
                    (group_rmse - reference_rmse) / group_rmse * 100.0
                ),
                "reference_MAE": reference_mae,
                "group_MAE": group_mae,
                "MAE_improvement_percent": (
                    (group_mae - reference_mae) / group_mae * 100.0
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PLOT HELPERS
# ============================================================

def ordered_present_models(dataframe: pd.DataFrame) -> List[str]:
    available = set(dataframe["model"].unique())
    return [model for model in MODEL_ORDER if model in available]


def add_group_annotations(
    axis: plt.Axes,
    ordered_models: List[str],
    show_group_names: bool,
) -> None:
    groups: List[Tuple[str, List[int]]] = []

    for group_name in ["Graph-based", "Tree-based", "Temporal"]:
        positions = [
            index
            for index, model in enumerate(ordered_models)
            if MODELS[model]["group"] == group_name
        ]
        if positions:
            groups.append((group_name, positions))

    for group_index, (group_name, positions) in enumerate(groups):
        center = (min(positions) + max(positions)) / 2.0
        if group_name == "Temporal":
            center += 0.30

        if show_group_names:
            axis.text(
                center,
                1.02,
                group_name,
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        if group_index < len(groups) - 1:
            next_positions = groups[group_index + 1][1]
            separator = (max(positions) + min(next_positions)) / 2.0
            axis.axvline(
                x=separator,
                color="#BBBBBB",
                linestyle="--",
                linewidth=1,
            )


def compute_shared_metric_limits(
    metrics_by_horizon: Dict[int, pd.DataFrame],
) -> Dict[str, Tuple[float, float]]:
    shared_limits: Dict[str, Tuple[float, float]] = {}

    for metric in ["RMSE", "MAE", "R2"]:
        configured_limit = METRIC_AXIS_LIMITS.get(metric)
        if configured_limit is not None:
            lower, upper = configured_limit
            if (
                not np.isfinite(lower)
                or not np.isfinite(upper)
                or lower >= upper
            ):
                raise ValueError(
                    f"Invalid fixed axis range for {metric}: {configured_limit}"
                )
            shared_limits[metric] = (float(lower), float(upper))
            continue

        arrays = [
            dataframe[metric].to_numpy(dtype=float)
            for dataframe in metrics_by_horizon.values()
            if metric in dataframe.columns
        ]
        if not arrays:
            raise ValueError(f"No values were available for {metric}.")

        values = np.concatenate(arrays)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError(
                f"No finite values were available for the shared {metric} range."
            )

        value_min = float(values.min())
        value_max = float(values.max())
        if np.isclose(value_min, value_max):
            margin = max(abs(value_min) * 0.10, 1.0)
        else:
            margin = (value_max - value_min) * 0.12

        lower = value_min - margin
        upper = value_max + margin
        if metric in {"RMSE", "MAE"}:
            lower = max(0.0, lower)

        shared_limits[metric] = (float(lower), float(upper))

    return shared_limits


# ============================================================
# BAR PLOTS
# ============================================================

def plot_metric_summary(
    metrics: pd.DataFrame,
    metric: str,
    filename: Path,
    show_group_names: bool,
    show_model_names: bool,
    y_limits: Tuple[float, float],
) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    ordered_models = ordered_present_models(metrics)
    x_positions = np.arange(len(ordered_models))

    means = np.asarray(
        [
            metrics.loc[metrics["model"] == model, metric].mean()
            for model in ordered_models
        ],
        dtype=float,
    )
    minima = np.asarray(
        [
            metrics.loc[metrics["model"] == model, metric].min()
            for model in ordered_models
        ],
        dtype=float,
    )
    maxima = np.asarray(
        [
            metrics.loc[metrics["model"] == model, metric].max()
            for model in ordered_models
        ],
        dtype=float,
    )

    lower_errors = np.maximum(0.0, means - minima)
    upper_errors = np.maximum(0.0, maxima - means)
    colors = [MODEL_COLORS[model] for model in ordered_models]

    axis.bar(
        x_positions,
        means,
        yerr=[lower_errors, upper_errors],
        capsize=4,
        color=colors,
        edgecolor="#444444",
        linewidth=0.8,
        alpha=0.9,
        error_kw={
            "elinewidth": 1,
            "ecolor": "#333333",
            "capsize": 4,
        },
    )

    axis.set_xticks(x_positions)

    if show_model_names:
        axis.set_xticklabels(
            ordered_models,
            rotation=45,
            ha="right",
            fontsize=10,
        )
    else:
        axis.set_xticklabels(
            [""] * len(ordered_models)
        )

    add_group_annotations(
        axis=axis,
        ordered_models=ordered_models,
        show_group_names=show_group_names,
    )

    axis.set_ylabel(metric.replace("R2", "R²"), fontsize=14)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    axis.set_ylim(y_limits)

    figure.tight_layout(rect=[0, 0.08, 1, 1])
    save_figure_in_both_locations(
        figure=figure,
        primary_path=filename,
    )
    plt.close(figure)


# ============================================================
# THREE-METRIC BOXPLOT ROW
# ============================================================

def plot_all_metrics_row(
    metrics_df: pd.DataFrame,
    filename: Path,
    metric_limits: Dict[str, Tuple[float, float]],
) -> None:
    metric_names = ["RMSE", "MAE", "R2"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    ordered_models = ordered_present_models(metrics_df)
    positions = np.arange(1, len(ordered_models) + 1)

    for index, metric in enumerate(metric_names):
        axis = axes[index]
        data = [
            metrics_df.loc[metrics_df["model"] == model, metric].dropna()
            for model in ordered_models
        ]
        colors = [MODEL_COLORS[model] for model in ordered_models]

        box = axis.boxplot(
            data,
            vert=False,
            patch_artist=True,
            widths=0.6,
            showfliers=True,
            positions=positions,
        )

        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
            patch.set_edgecolor("black")
            patch.set_linewidth(1)

        for median in box["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)

        for whisker in box["whiskers"]:
            whisker.set_linewidth(1)

        axis.set_yticks(positions)
        if index == 0:
            axis.set_yticklabels(ordered_models, fontsize=14)
        else:
            axis.set_yticklabels([])

        axis.set_title(metric.replace("R2", "R²"), fontsize=16)
        axis.grid(axis="x", linestyle="--", alpha=0.3)
        axis.set_xlim(metric_limits[metric])

    figure.tight_layout()
    save_figure_in_both_locations(
        figure=figure,
        primary_path=filename,
    )
    plt.close(figure)


# ============================================================
# RADAR PLOT
# ============================================================

def radar_performance_plot(
    metrics: pd.DataFrame,
    filename: Path,
) -> None:
    summary = metrics.groupby("model")[["RMSE", "MAE", "R2"]].mean()
    normalized = summary.copy()

    for column in ["RMSE", "MAE", "R2"]:
        minimum = float(summary[column].min())
        maximum = float(summary[column].max())
        normalized[column] = (
            (summary[column] - minimum) / (maximum - minimum + 1e-8)
        )

    normalized["RMSE"] = 1.0 - normalized["RMSE"]
    normalized["MAE"] = 1.0 - normalized["MAE"]

    labels = ["RMSE (↑)", "MAE (↑)", "R² (↑)"]
    angles = np.linspace(
        0,
        2 * np.pi,
        len(labels),
        endpoint=False,
    ).tolist()
    angles += angles[:1]

    figure = plt.figure(figsize=(6, 6))
    axis = figure.add_subplot(111, polar=True)

    for model in ordered_present_models(metrics):
        values = normalized.loc[model].tolist()
        values += values[:1]
        color = MODEL_COLORS[model]

        axis.plot(angles, values, linewidth=2, color=color)
        axis.fill(angles, values, alpha=0.12, color=color)

    axis.set_xticks(angles[:-1])
    axis.set_xticklabels(labels, fontsize=14)
    axis.set_ylim(0, 1)
    axis.set_yticklabels([])

    figure.tight_layout()
    save_figure_in_both_locations(
        figure=figure,
        primary_path=filename,
    )
    plt.close(figure)


# ============================================================
# DAILY SMOOTHED ONLINE TIME SERIES
# ============================================================

def smooth_timeseries(
    dataframe: pd.DataFrame,
    value_column: str,
    output_column: str,
) -> pd.DataFrame:
    output = dataframe.sort_values(TIME_COL).copy()
    output[output_column] = (
        output[value_column]
        .rolling(
            SMOOTHING_WINDOW,
            center=True,
            min_periods=1,
        )
        .mean()
    )
    return output


def load_shared_ground_truth(
    horizon: int,
) -> pd.DataFrame:
    """
    Load and smooth exactly the same ground-truth series used by the
    offline comparison plot. Smoothing is performed separately within
    train, validation, and test, matching the offline script.
    """
    path = Path(
        GROUND_TRUTH_DAILY_PATTERN.format(horizon=horizon)
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Shared ground-truth file was not found: {path}"
        )

    dataframe = pd.read_csv(
        path,
        usecols=[TIME_COL, PHASE_COL, DESO_COL, "y_true"],
        parse_dates=[TIME_COL],
    )
    check_required_columns(
        dataframe=dataframe,
        columns=[TIME_COL, PHASE_COL, DESO_COL, "y_true"],
        path=path,
    )

    valid_phases = {"train", "validation", "test"}
    unexpected_phases = set(
        dataframe[PHASE_COL].dropna().astype(str).unique()
    ).difference(valid_phases)
    if unexpected_phases:
        raise ValueError(
            f"{path} contains unexpected phase values: "
            f"{sorted(unexpected_phases)}"
        )

    daily = (
        dataframe.groupby(
            [PHASE_COL, TIME_COL],
            as_index=False,
        )["y_true"]
        .mean()
        .sort_values(TIME_COL)
    )

    frames: List[pd.DataFrame] = []
    for phase in ["train", "validation", "test"]:
        phase_df = daily.loc[
            daily[PHASE_COL] == phase
        ].sort_values(TIME_COL).copy()

        if phase_df.empty:
            continue

        phase_df["y_true_smooth"] = (
            phase_df["y_true"]
            .rolling(
                SMOOTHING_WINDOW,
                center=True,
                min_periods=1,
            )
            .mean()
        )
        frames.append(phase_df)

    if not frames:
        raise RuntimeError(
            f"No ground-truth rows were available in {path}."
        )

    return pd.concat(frames, ignore_index=True)


def daily_mean_timeseries(
    horizon: int,
    compact_timeseries: Dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5))

    ground_truth = load_shared_ground_truth(horizon)

    phase_styles = {
        "train": "--",
        "validation": "-.",
        "test": "-",
    }

    for phase in ["train", "validation", "test"]:
        phase_df = ground_truth.loc[
            ground_truth[PHASE_COL] == phase
        ]

        if phase_df.empty:
            continue

        axis.plot(
            phase_df[TIME_COL],
            phase_df["y_true_smooth"],
            color="black",
            linewidth=1.2,
            linestyle=phase_styles[phase],
            label=(
                "Ground truth"
                if phase == "test"
                else None
            ),
        )

    validation_dates = ground_truth.loc[
        ground_truth[PHASE_COL] == "validation",
        TIME_COL,
    ]
    test_dates = ground_truth.loc[
        ground_truth[PHASE_COL] == "test",
        TIME_COL,
    ]

    if not validation_dates.empty:
        axis.axvline(
            validation_dates.min(),
            color="gray",
            linestyle="--",
            linewidth=1,
        )

    if not test_dates.empty:
        axis.axvline(
            test_dates.min(),
            color="gray",
            linestyle=":",
            linewidth=1,
        )

    for model_name in MODEL_ORDER:
        if model_name not in compact_timeseries:
            continue

        model_daily = smooth_timeseries(
            dataframe=compact_timeseries[model_name],
            value_column="y_pred",
            output_column="y_pred_smooth",
        )

        axis.plot(
            model_daily[TIME_COL],
            model_daily["y_pred_smooth"],
            linestyle="-",
            linewidth=1.3,
            color=MODEL_COLORS[model_name],
            alpha=0.90,
            label=model_name,
        )

    axis.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axis.tick_params(axis="x", rotation=45)
    axis.set_ylabel("Incidence per 100k")
    axis.grid(alpha=0.2)

    # Uncomment when an internal legend is needed.
    # axis.legend(frameon=False, ncol=3, fontsize=8)

    figure.tight_layout()

    # Move the complete time-series plotting area slightly to the right.
    figure.subplots_adjust(left=0.14, right=0.98)

    save_figure_in_both_locations(
        figure=figure,
        primary_path=(
            output_dir
            / f"online_timeseries_{horizon}.png"
        ),
    )
    plt.close(figure)


# ============================================================
# HORIZON-SPECIFIC OUTPUT
# ============================================================

def run_horizon_comparison(
    horizon: int,
    online_metrics: pd.DataFrame,
    compact_timeseries: Dict[str, pd.DataFrame],
    coverage: pd.DataFrame,
    shared_metric_limits: Dict[str, Tuple[float, float]],
) -> None:
    output_dir = OUTPUT_ROOT / f"horizon_{horizon}"
    output_dir.mkdir(parents=True, exist_ok=True)

    online_metrics.to_csv(
        output_dir / f"online_common_overlap_metrics_h{horizon}.csv",
        index=False,
    )
    coverage.to_csv(
        output_dir / f"online_native_and_common_coverage_h{horizon}.csv",
        index=False,
    )

    summary = summarize_metrics(online_metrics)
    summary.to_csv(
        output_dir / f"online_common_overlap_summary_h{horizon}.csv",
        index=False,
    )

    print(f"\nOnline weekly common-overlap summary, horizon={horizon}")
    print(summary.to_string(index=False))

    improvements = compute_group_improvements(
        metrics=online_metrics,
        reference_model="STGCN-AG",
    )
    improvements.to_csv(
        output_dir / f"online_stgcn_ag_group_improvements_h{horizon}.csv",
        index=False,
    )

    print("\nOnline STGCN-AG improvement relative to comparison groups")
    print(
        improvements[
            [
                "comparison_group",
                "RMSE_improvement_percent",
                "MAE_improvement_percent",
            ]
        ].to_string(index=False)
    )

    plot_metric_summary(
        metrics=online_metrics,
        metric="RMSE",
        filename=output_dir / f"online_rmse_{horizon}.png",
        show_group_names=(horizon == 3),
        show_model_names=(horizon == 21),
        y_limits=shared_metric_limits["RMSE"],
    )
    plot_metric_summary(
        metrics=online_metrics,
        metric="MAE",
        filename=output_dir / f"online_mae_{horizon}.png",
        show_group_names=(horizon == 3),
        show_model_names=(horizon == 21),
        y_limits=shared_metric_limits["MAE"],
    )
    plot_metric_summary(
        metrics=online_metrics,
        metric="R2",
        filename=output_dir / f"online_r2_{horizon}.png",
        show_group_names=(horizon == 3),
        show_model_names=(horizon == 21),
        y_limits=shared_metric_limits["R2"],
    )

    plot_all_metrics_row(
        metrics_df=online_metrics,
        filename=output_dir / f"online_all_metrics_row_{horizon}.png",
        metric_limits=shared_metric_limits,
    )

    radar_performance_plot(
        metrics=online_metrics,
        filename=output_dir / f"online_radar_{horizon}.png",
    )

    daily_mean_timeseries(
        horizon=horizon,
        compact_timeseries=compact_timeseries,
        output_dir=output_dir,
    )

    print(f"\nOnline comparison outputs saved in {output_dir}/")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    start_time = pd.Timestamp.now()

    metrics_by_horizon: Dict[int, pd.DataFrame] = {}
    timeseries_by_horizon: Dict[int, Dict[str, pd.DataFrame]] = {}
    coverage_by_horizon: Dict[int, pd.DataFrame] = {}

    for horizon_value in HORIZONS:
        (
            horizon_metrics,
            horizon_timeseries,
            horizon_coverage,
        ) = evaluate_online_horizon(horizon_value)

        metrics_by_horizon[horizon_value] = horizon_metrics
        timeseries_by_horizon[horizon_value] = horizon_timeseries
        coverage_by_horizon[horizon_value] = horizon_coverage

    shared_metric_limits = compute_shared_metric_limits(metrics_by_horizon)

    print("\nShared online metric-axis limits used for all horizons:")
    for metric_name, limits in shared_metric_limits.items():
        print(f"  {metric_name}: ({limits[0]:.6f}, {limits[1]:.6f})")

    for horizon_value in HORIZONS:
        run_horizon_comparison(
            horizon=horizon_value,
            online_metrics=metrics_by_horizon[horizon_value],
            compact_timeseries=timeseries_by_horizon[horizon_value],
            coverage=coverage_by_horizon[horizon_value],
            shared_metric_limits=shared_metric_limits,
        )

    combined_metrics = pd.concat(
        [metrics_by_horizon[horizon] for horizon in HORIZONS],
        ignore_index=True,
    )
    combined_metrics.to_csv(
        OUTPUT_ROOT / "online_all_horizons_common_overlap_metrics.csv",
        index=False,
    )

    combined_summary = (
        combined_metrics.groupby(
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
            N_samples=("N_samples", "first"),
            N_evaluation_days=("N_evaluation_days", "first"),
            N_complete_weeks=("N_complete_weeks", "first"),
        )
    )
    combined_summary.to_csv(
        OUTPUT_ROOT / "online_all_horizons_common_overlap_summary.csv",
        index=False,
    )

    elapsed = (pd.Timestamp.now() - start_time).total_seconds()
    print(f"\nAll online comparisons finished in {elapsed:.2f} seconds.")