from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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

# Evaluate one or several horizons.
HORIZONS = [3, 7, 14, 21]  # Later use [3, 7, 14, 21].

DESO_COL = "DeSO"
TIME_COL = "time"
PHASE_COL = "phase"

# Raise an error when any expected model/seed file is missing.
STRICT_FILE_CHECK = True

# Seven-day moving average is used only for visualization.
SMOOTHING_WINDOW = 7

# Use exactly the same file as the online comparison for the black
# ground-truth time series.
GROUND_TRUTH_DAILY_PATTERN = (
    "1_stgcn_ag_h{horizon}_seed_0_daily_predictions.csv"
)

# Shared metric-axis ranges across all forecasting horizons.
#
# Set a metric to a tuple to use an explicit fixed range, for example:
#     "RMSE": (0.0, 250.0)
#     "MAE": (0.0, 150.0)
#     "R2": (-0.5, 1.0)
#
# Leave a metric as None to calculate one shared range automatically from
# all horizons. The calculated range is then reused for every horizon.
METRIC_AXIS_LIMITS: Dict[
    str,
    Optional[Tuple[float, float]],
] = {
    "RMSE": None,
    "MAE": None,
    "R2": None,
}

OUTPUT_ROOT = Path("comparison_results_figures_weekly_all")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Every figure is also saved directly in this folder, without
# horizon_3, horizon_7, horizon_14, or horizon_21 subfolders.
SECONDARY_FIGURE_DIR = Path(
    "/Offline_Next_X_days/"
    "Final_Offline_Figures"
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
# FIXED MODEL ORDER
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


# ============================================================
# CONSISTENT COLORS
# ============================================================

MODEL_COLORS = {
    # STGCN family
    "STGCN-AG": "#08519c",
    "STGCN": "#6baed6",

    # STGAT family
    "STGAT-AG": "#a50f15",
    "STGAT": "#fb6a4a",

    # Traditional ML
    "XGBOOST": "#31a354",
    "RF": "#756bb1",

    # Temporal baseline
    "LSTM": "#636363",
}

# ============================================================
# CORRECTED OUTPUT FILES
# ============================================================

MODELS: Dict[str, Dict[str, str]] = {
    "STGCN": {
        "metric_pattern": (
            "1_stgcn_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_stgcn_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Graph-based",
    },
    "STGAT": {
        "metric_pattern": (
            "1_stgat_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_stgat_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Graph-based",
    },
    "STGCN-AG": {
        "metric_pattern": (
            "1_stgcn_ag_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_stgcn_ag_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Graph-based",
    },
    "STGAT-AG": {
        "metric_pattern": (
            "1_stgat_ag_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_stgat_ag_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Graph-based",
    },
    "RF": {
        "metric_pattern": (
            "1_random_forest_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_random_forest_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Tree-based",
    },
    "XGBOOST": {
        "metric_pattern": (
            "1_xgboost_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_xgboost_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Tree-based",
    },
    "LSTM": {
        "metric_pattern": (
            "1_lstm_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_lstm_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Temporal",
    },
}


# ============================================================
# FILE AND DATA VALIDATION
# ============================================================

def resolve_file(
    pattern: str,
    horizon: int,
    seed: int,
) -> Path:
    return Path(
        pattern.format(
            horizon=horizon,
            seed=seed,
        )
    )


def check_required_columns(
    dataframe: pd.DataFrame,
    columns: List[str],
    path: Path,
) -> None:
    missing = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"{path} is missing required columns: {missing}"
        )


# ============================================================
# LOAD HELD-OUT WEEKLY TEST METRICS
# ============================================================

def load_test_metrics(
    horizon: int,
) -> pd.DataFrame:
    rows: List[Dict] = []
    missing_files: List[str] = []

    for model_name in MODEL_ORDER:
        config = MODELS[model_name]

        for seed in SEEDS:
            metric_path = resolve_file(
                config["metric_pattern"],
                horizon,
                seed,
            )

            if not metric_path.exists():
                missing_files.append(str(metric_path))
                continue

            metric_df = pd.read_csv(metric_path)

            check_required_columns(
                dataframe=metric_df,
                columns=[
                    "phase",
                    "RMSE",
                    "MAE",
                    "R2",
                ],
                path=metric_path,
            )

            # The primary manuscript comparison uses the held-out test row.
            test_df = metric_df[
                metric_df[PHASE_COL] == "test"
            ].copy()

            if test_df.empty:
                raise ValueError(
                    f"{metric_path} contains no phase='test' row."
                )

            if len(test_df) != 1:
                raise ValueError(
                    f"{metric_path} contains {len(test_df)} test rows; "
                    "exactly one was expected."
                )

            row = test_df.iloc[0]

            stored_horizon = row.get(
                "pred_horizon",
                horizon,
            )
            if int(stored_horizon) != int(horizon):
                raise ValueError(
                    f"Horizon mismatch in {metric_path}: "
                    f"{stored_horizon} != {horizon}."
                )

            rows.append(
                {
                    "model": model_name,
                    "seed": int(seed),
                    "pred_horizon": int(horizon),
                    "phase": "test",
                    "RMSE": float(row["RMSE"]),
                    "MAE": float(row["MAE"]),
                    "R2": float(row["R2"]),
                    "N_samples": (
                        int(row["N_samples"])
                        if "N_samples" in row
                        and pd.notna(row["N_samples"])
                        else np.nan
                    ),
                }
            )

    if missing_files:
        message = (
            "The following expected metric files were not found:\n- "
            + "\n- ".join(missing_files)
        )

        if STRICT_FILE_CHECK:
            raise FileNotFoundError(message)

        print("WARNING:", message)

    metrics = pd.DataFrame(rows)

    if metrics.empty:
        raise RuntimeError(
            f"No comparison metrics were loaded for horizon {horizon}."
        )

    expected_runs = len(MODEL_ORDER) * len(SEEDS)

    if STRICT_FILE_CHECK and len(metrics) != expected_runs:
        raise RuntimeError(
            f"Loaded {len(metrics)} runs, but {expected_runs} were expected."
        )

    return metrics


# ============================================================
# SUMMARY AND IMPROVEMENT CALCULATIONS
# ============================================================

def summarize_metrics(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        metrics.groupby(
            "model",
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

    order_map = {
        model: index
        for index, model in enumerate(MODEL_ORDER)
    }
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
    """
    Reproduces the original manuscript-oriented comparison:
    STGCN-AG is compared with the mean of the non-gated graph baselines,
    the mean of the traditional ML baselines, and the LSTM baseline.
    """
    model_means = (
        metrics.groupby("model")[["RMSE", "MAE", "R2"]]
        .mean()
    )

    required_models = {
        reference_model,
        "STGCN",
        "STGAT",
        "RF",
        "XGBOOST",
        "LSTM",
    }
    missing_models = sorted(
        required_models.difference(model_means.index)
    )

    if missing_models:
        raise ValueError(
            "Cannot calculate group improvements because these models "
            f"are missing: {missing_models}"
        )

    groups = {
        "Non-gated graph baselines": [
            "STGCN",
            "STGAT",
        ],
        "Traditional ML baselines": [
            "RF",
            "XGBOOST",
        ],
        "LSTM baseline": [
            "LSTM",
        ],
    }

    reference_rmse = float(
        model_means.loc[reference_model, "RMSE"]
    )
    reference_mae = float(
        model_means.loc[reference_model, "MAE"]
    )

    rows: List[Dict] = []

    for group_name, group_models in groups.items():
        group_rmse = float(
            model_means.loc[group_models, "RMSE"].mean()
        )
        group_mae = float(
            model_means.loc[group_models, "MAE"].mean()
        )

        rows.append(
            {
                "reference_model": reference_model,
                "comparison_group": group_name,
                "comparison_models": ", ".join(group_models),
                "reference_RMSE": reference_rmse,
                "group_RMSE": group_rmse,
                "RMSE_improvement_percent": (
                    (group_rmse - reference_rmse)
                    / group_rmse
                    * 100.0
                ),
                "reference_MAE": reference_mae,
                "group_MAE": group_mae,
                "MAE_improvement_percent": (
                    (group_mae - reference_mae)
                    / group_mae
                    * 100.0
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PLOT HELPERS
# ============================================================

def ordered_present_models(
    dataframe: pd.DataFrame,
) -> List[str]:
    available = set(
        dataframe["model"].unique()
    )
    return [
        model
        for model in MODEL_ORDER
        if model in available
    ]


def add_group_annotations(
    axis: plt.Axes,
    ordered_models: List[str],
    show_group_names: bool,
) -> None:
    """
    Add group separators and optionally show group names.
    """
    groups: List[Tuple[str, List[int]]] = []

    for group_name in [
        "Graph-based",
        "Tree-based",
        "Temporal",
    ]:
        positions = [
            index
            for index, model in enumerate(ordered_models)
            if MODELS[model]["group"] == group_name
        ]

        if positions:
            groups.append(
                (
                    group_name,
                    positions,
                )
            )

    for group_index, (group_name, positions) in enumerate(groups):
        center = (
            min(positions) + max(positions)
        ) / 2.0

        # Move only the Time-series group label slightly to the right.
        if group_name == "Temporal":
            center += 0.30

        # Show group names only when requested.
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

        # Keep separators for every horizon.
        if group_index < len(groups) - 1:
            next_positions = groups[group_index + 1][1]
            separator = (
                max(positions) + min(next_positions)
            ) / 2.0

            axis.axvline(
                x=separator,
                color="#BBBBBB",
                linestyle="--",
                linewidth=1,
            )

            
def compute_shared_metric_limits(
    metrics_by_horizon: Dict[int, pd.DataFrame],
) -> Dict[str, Tuple[float, float]]:
    """
    Return one common plotting range per metric.

    Explicit ranges in METRIC_AXIS_LIMITS take priority. When a value is
    None, a single data-driven range is calculated from all configured
    horizons and reused for every horizon.
    """
    shared_limits: Dict[str, Tuple[float, float]] = {}

    for metric in [
        "RMSE",
        "MAE",
        "R2",
    ]:
        configured_limit = METRIC_AXIS_LIMITS.get(metric)

        if configured_limit is not None:
            lower, upper = configured_limit

            if (
                not np.isfinite(lower)
                or not np.isfinite(upper)
                or lower >= upper
            ):
                raise ValueError(
                    f"Invalid fixed axis range for {metric}: "
                    f"{configured_limit}"
                )

            shared_limits[metric] = (
                float(lower),
                float(upper),
            )
            continue

        values = np.concatenate(
            [
                dataframe[metric]
                .to_numpy(dtype=float)
                for dataframe in metrics_by_horizon.values()
                if metric in dataframe.columns
            ]
        )
        values = values[np.isfinite(values)]

        if values.size == 0:
            raise ValueError(
                f"No finite values were available to determine the "
                f"shared {metric} axis range."
            )

        value_min = float(values.min())
        value_max = float(values.max())

        if np.isclose(value_min, value_max):
            margin = max(
                abs(value_min) * 0.10,
                1.0,
            )
        else:
            margin = (
                value_max - value_min
            ) * 0.12

        lower = value_min - margin
        upper = value_max + margin

        if metric in {
            "RMSE",
            "MAE",
        }:
            lower = max(
                0.0,
                lower,
            )

        shared_limits[metric] = (
            float(lower),
            float(upper),
        )

    return shared_limits

# ============================================================
# MEAN WITH MIN/MAX ERROR BARS
# ============================================================

def plot_metric_summary(
    metrics: pd.DataFrame,
    metric: str,
    filename: Path,
    show_group_names: bool,
    show_model_names: bool,
    y_limits: Tuple[float, float],
) -> None:
    fig, axis = plt.subplots(
        figsize=(5, 4)
    )

    ordered_models = ordered_present_models(
        metrics
    )
    x = np.arange(
        len(ordered_models)
    )

    means = np.asarray(
        [
            metrics.loc[
                metrics["model"] == model,
                metric,
            ].mean()
            for model in ordered_models
        ],
        dtype=float,
    )

    minima = np.asarray(
        [
            metrics.loc[
                metrics["model"] == model,
                metric,
            ].min()
            for model in ordered_models
        ],
        dtype=float,
    )

    maxima = np.asarray(
        [
            metrics.loc[
                metrics["model"] == model,
                metric,
            ].max()
            for model in ordered_models
        ],
        dtype=float,
    )

    lower_errors = np.maximum(
        0.0,
        means - minima,
    )
    upper_errors = np.maximum(
        0.0,
        maxima - means,
    )

    colors = [
        MODEL_COLORS[model]
        for model in ordered_models
    ]

    axis.bar(
        x,
        means,
        yerr=[
            lower_errors,
            upper_errors,
        ],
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

    axis.set_xticks(x)
    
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

    axis.set_ylabel(
        metric.replace(
            "R2",
            "R²",
        ),
        fontsize=14,
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    axis.set_ylim(
        y_limits
    )

    fig.tight_layout(
        rect=[
            0,
            0.08,
            1,
            1,
        ]
    )
    save_figure_in_both_locations(
        figure=fig,
        primary_path=filename,
    )
    plt.close(fig)


# ============================================================
# THREE-METRIC BOXPLOT ROW
# ============================================================

def plot_all_metrics_row(
    metrics_df: pd.DataFrame,
    filename: Path,
    metric_limits: Dict[str, Tuple[float, float]],
) -> None:
    metrics = [
        "RMSE",
        "MAE",
        "R2",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    ordered_models = ordered_present_models(
        metrics_df
    )
    positions = np.arange(
        1,
        len(ordered_models) + 1,
    )

    for index, metric in enumerate(metrics):
        axis = axes[index]

        data = [
            metrics_df.loc[
                metrics_df["model"] == model,
                metric,
            ].dropna()
            for model in ordered_models
        ]

        colors = [
            MODEL_COLORS[model]
            for model in ordered_models
        ]

        box = axis.boxplot(
            data,
            vert=False,
            patch_artist=True,
            widths=0.6,
            showfliers=True,
            positions=positions,
        )

        for patch, color in zip(
            box["boxes"],
            colors,
        ):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
            patch.set_edgecolor("black")
            patch.set_linewidth(1)

        for median in box["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)

        for whisker in box["whiskers"]:
            whisker.set_linewidth(1)

        axis.set_yticks(
            positions
        )

        if index == 0:
            axis.set_yticklabels(
                ordered_models,
                fontsize=14,
            )
        else:
            axis.set_yticklabels([])

        axis.set_title(
            metric.replace(
                "R2",
                "R²",
            ),
            fontsize=16,
        )
        axis.grid(
            axis="x",
            linestyle="--",
            alpha=0.3,
        )

        # The boxplots are horizontal, so the metric scale is the x-axis.
        axis.set_xlim(
            metric_limits[metric]
        )

    fig.tight_layout()
    save_figure_in_both_locations(
        figure=fig,
        primary_path=filename,
    )
    plt.close(fig)


# ============================================================
# RADAR PLOT
# ============================================================

def radar_performance_plot(
    metrics: pd.DataFrame,
    filename: Path,
) -> None:
    summary = (
        metrics.groupby("model")[
            [
                "RMSE",
                "MAE",
                "R2",
            ]
        ]
        .mean()
    )

    normalized = summary.copy()

    for column in [
        "RMSE",
        "MAE",
        "R2",
    ]:
        minimum = float(
            summary[column].min()
        )
        maximum = float(
            summary[column].max()
        )

        normalized[column] = (
            summary[column] - minimum
        ) / (
            maximum - minimum + 1e-8
        )

    # Convert all axes so that larger is better.
    normalized["RMSE"] = (
        1.0 - normalized["RMSE"]
    )
    normalized["MAE"] = (
        1.0 - normalized["MAE"]
    )

    labels = [
        "RMSE (↑)",
        "MAE (↑)",
        "R² (↑)",
    ]

    angles = np.linspace(
        0,
        2 * np.pi,
        len(labels),
        endpoint=False,
    ).tolist()
    angles += angles[:1]

    figure = plt.figure(
        figsize=(6, 6)
    )
    axis = figure.add_subplot(
        111,
        polar=True,
    )

    for model in ordered_present_models(
        metrics
    ):
        values = (
            normalized.loc[model]
            .tolist()
        )
        values += values[:1]

        color = MODEL_COLORS[model]

        axis.plot(
            angles,
            values,
            linewidth=2,
            color=color,
        )
        axis.fill(
            angles,
            values,
            alpha=0.12,
            color=color,
        )

    axis.set_xticks(
        angles[:-1]
    )
    axis.set_xticklabels(
        labels,
        fontsize=14,
    )
    axis.set_ylim(
        0,
        1,
    )
    axis.set_yticklabels([])

    figure.tight_layout()
    save_figure_in_both_locations(
        figure=figure,
        primary_path=filename,
    )
    plt.close(figure)


# ============================================================
# DAILY SMOOTHED TIME-SERIES COMPARISON
# ============================================================

def load_daily_prediction_file(
    path: Path,
) -> pd.DataFrame:
    dataframe = pd.read_csv(
        path,
        parse_dates=[TIME_COL],
    )

    check_required_columns(
        dataframe=dataframe,
        columns=[
            TIME_COL,
            PHASE_COL,
            DESO_COL,
            "y_true",
            "y_pred",
        ],
        path=path,
    )

    valid_phases = {
        "train",
        "validation",
        "test",
    }
    unexpected = set(
        dataframe[PHASE_COL].dropna().unique()
    ).difference(valid_phases)

    if unexpected:
        raise ValueError(
            f"{path} contains unexpected phases: {sorted(unexpected)}"
        )

    return dataframe


def spatial_daily_mean(
    dataframe: pd.DataFrame,
    value_column: str,
) -> pd.DataFrame:
    return (
        dataframe.groupby(
            [
                PHASE_COL,
                TIME_COL,
            ],
            as_index=False,
        )[value_column]
        .mean()
        .sort_values(TIME_COL)
    )


def smooth_by_phase(
    dataframe: pd.DataFrame,
    value_column: str,
    output_column: str,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []

    for phase in [
        "train",
        "validation",
        "test",
    ]:
        phase_df = (
            dataframe[
                dataframe[PHASE_COL] == phase
            ]
            .sort_values(TIME_COL)
            .copy()
        )

        if phase_df.empty:
            continue

        phase_df[output_column] = (
            phase_df[value_column]
            .rolling(
                SMOOTHING_WINDOW,
                center=True,
                min_periods=1,
            )
            .mean()
        )
        frames.append(phase_df)

    if not frames:
        return pd.DataFrame(
            columns=list(dataframe.columns)
            + [output_column]
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


def daily_mean_timeseries(
    horizon: int,
    output_dir: Path,
) -> None:
    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    missing_files: List[str] = []

    # --------------------------------------------------------
    # Ground truth from one corrected prediction file
    # --------------------------------------------------------
    ground_truth_source = Path(
        GROUND_TRUTH_DAILY_PATTERN.format(horizon=horizon)
    )

    if not ground_truth_source.exists():
        raise FileNotFoundError(
            f"Shared ground-truth file was not found: {ground_truth_source}"
        )

    ground_truth_df = load_daily_prediction_file(
        ground_truth_source
    )
    ground_truth_daily = spatial_daily_mean(
        ground_truth_df,
        "y_true",
    )
    ground_truth_daily = smooth_by_phase(
        dataframe=ground_truth_daily,
        value_column="y_true",
        output_column="y_true_smooth",
    )

    phase_styles = {
        "train": "--",
        "validation": "-.",
        "test": "-",
    }

    for phase in [
        "train",
        "validation",
        "test",
    ]:
        phase_df = ground_truth_daily[
            ground_truth_daily[PHASE_COL] == phase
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

    validation_dates = ground_truth_daily.loc[
        ground_truth_daily[PHASE_COL] == "validation",
        TIME_COL,
    ]
    test_dates = ground_truth_daily.loc[
        ground_truth_daily[PHASE_COL] == "test",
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

    # --------------------------------------------------------
    # Model predictions averaged across DeSOs and seeds
    # --------------------------------------------------------
    for model_name in MODEL_ORDER:
        seed_frames: List[pd.DataFrame] = []

        for seed in SEEDS:
            daily_path = resolve_file(
                MODELS[model_name]["daily_pattern"],
                horizon,
                seed,
            )

            if not daily_path.exists():
                missing_files.append(
                    str(daily_path)
                )
                continue

            daily_df = load_daily_prediction_file(
                daily_path
            )
            daily_mean = spatial_daily_mean(
                daily_df,
                "y_pred",
            )
            daily_mean["seed"] = seed
            seed_frames.append(daily_mean)

        if not seed_frames:
            continue

        model_daily = pd.concat(
            seed_frames,
            ignore_index=True,
        )

        # Average predictions across seeds after averaging across DeSOs.
        model_daily = (
            model_daily.groupby(
                [
                    PHASE_COL,
                    TIME_COL,
                ],
                as_index=False,
            )["y_pred"]
            .mean()
            .sort_values(TIME_COL)
        )

        model_daily = smooth_by_phase(
            dataframe=model_daily,
            value_column="y_pred",
            output_column="y_pred_smooth",
        )

        for phase in [
            "train",
            "validation",
            "test",
        ]:
            phase_df = model_daily[
                model_daily[PHASE_COL] == phase
            ]

            if phase_df.empty:
                continue

            axis.plot(
                phase_df[TIME_COL],
                phase_df["y_pred_smooth"],
                linestyle=phase_styles[phase],
                linewidth=(
                    1.5
                    if phase == "test"
                    else 1.0
                ),
                color=MODEL_COLORS[model_name],
                alpha=(
                    1.0
                    if phase == "test"
                    else 0.65
                ),
                label=(
                    model_name
                    if phase == "test"
                    else None
                ),
            )

    if missing_files:
        message = (
            "The following daily prediction files were missing:\n- "
            + "\n- ".join(sorted(set(missing_files)))
        )

        if STRICT_FILE_CHECK:
            plt.close(figure)
            raise FileNotFoundError(message)

        print("WARNING:", message)

    axis.xaxis.set_major_locator(
        mdates.MonthLocator(
            bymonthday=1
        )
    )
    axis.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%b %d"
        )
    )

    axis.tick_params(
        axis="x",
        rotation=45,
    )
    axis.set_ylabel(
        "Incidence per 100k"
    )
    axis.grid(
        alpha=0.2
    )

    # Keep the original manuscript-oriented clean plot without legend.
    # Uncomment the following lines when a standalone legend is needed.
    #
    # axis.legend(
    #     frameon=False,
    #     ncol=3,
    #     fontsize=8,
    # )

    figure.tight_layout()
    save_figure_in_both_locations(
        figure=figure,
        primary_path=(
            output_dir
            / f"timeseries_{horizon}.png"
        ),
    )
    plt.close(figure)


# ============================================================
# MAIN
# ============================================================

def run_horizon_comparison(
    horizon: int,
    test_metrics: pd.DataFrame,
    shared_metric_limits: Dict[str, Tuple[float, float]],
) -> None:
    output_dir = (
        OUTPUT_ROOT
        / f"horizon_{horizon}"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the exact held-out results used by all plots and calculations.
    test_metrics.to_csv(
        output_dir
        / f"heldout_test_metrics_h{horizon}.csv",
        index=False,
    )

    summary = summarize_metrics(
        test_metrics
    )
    summary.to_csv(
        output_dir
        / f"heldout_test_summary_h{horizon}.csv",
        index=False,
    )

    print(
        f"\nHeld-out weekly test summary, horizon={horizon}"
    )
    print(
        summary.to_string(
            index=False
        )
    )

    improvements = compute_group_improvements(
        metrics=test_metrics,
        reference_model="STGCN-AG",
    )
    improvements.to_csv(
        output_dir
        / f"stgcn_ag_group_improvements_h{horizon}.csv",
        index=False,
    )

    print(
        "\nSTGCN-AG improvement relative to comparison groups"
    )
    print(
        improvements[
            [
                "comparison_group",
                "RMSE_improvement_percent",
                "MAE_improvement_percent",
            ]
        ].to_string(
            index=False
        )
    )

    plot_metric_summary(
        metrics=test_metrics,
        metric="RMSE",
        filename=output_dir
        / f"rmse_{horizon}.png",
        show_group_names=(horizon == 3),
        show_model_names=(horizon == 21),
        y_limits=shared_metric_limits["RMSE"],
    )
    plot_metric_summary(
        metrics=test_metrics,
        metric="MAE",
        filename=output_dir
        / f"mae_{horizon}.png",
        show_group_names=(horizon == 3),
        show_model_names=(horizon == 21),
        y_limits=shared_metric_limits["MAE"],
    )
    plot_metric_summary(
        metrics=test_metrics,
        metric="R2",
        filename=output_dir
        / f"r2_{horizon}.png",
        show_group_names=(horizon == 3),
        show_model_names=(horizon == 21),
        y_limits=shared_metric_limits["R2"],
    )

    plot_all_metrics_row(
        metrics_df=test_metrics,
        filename=output_dir
        / f"all_metrics_row_{horizon}.png",
        metric_limits=shared_metric_limits,
    )

    radar_performance_plot(
        metrics=test_metrics,
        filename=output_dir
        / f"radar_{horizon}.png",
    )

    daily_mean_timeseries(
        horizon=horizon,
        output_dir=output_dir,
    )

    print(
        f"\nComparison outputs saved in {output_dir}/"
    )


if __name__ == "__main__":
    start_time = pd.Timestamp.now()

    # Load all horizons first so one shared axis range can be determined
    # for each metric and reused in every horizon-specific figure.
    metrics_by_horizon = {
        horizon_value: load_test_metrics(
            horizon_value
        )
        for horizon_value in HORIZONS
    }

    shared_metric_limits = compute_shared_metric_limits(
        metrics_by_horizon
    )

    print(
        "\nShared metric-axis limits used for all horizons:"
    )
    for metric_name, limits in shared_metric_limits.items():
        print(
            f"  {metric_name}: "
            f"({limits[0]:.6f}, {limits[1]:.6f})"
        )

    for horizon_value in HORIZONS:
        run_horizon_comparison(
            horizon=horizon_value,
            test_metrics=metrics_by_horizon[horizon_value],
            shared_metric_limits=shared_metric_limits,
        )

    elapsed = (
        pd.Timestamp.now() - start_time
    ).total_seconds()

    print(
        f"\nAll comparisons finished in {elapsed:.2f} seconds."
    )