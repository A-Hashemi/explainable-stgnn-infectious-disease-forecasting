from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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
        "font.size": 13,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 11,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ============================================================
# CONFIGURATION
# ============================================================

HORIZONS = [3,7,14,21]
SEEDS = [0,1,2]

DESO_COL = "DeSO"
TIME_COL = "time"
PHASE_COL = "phase"

STRICT_FILE_CHECK = True

# The dedicated evaluation scripts use weekly sums within complete calendar
# weeks ending on Sunday. This script does not recompute these metrics.
EXPECTED_WEEKLY_RESOLUTION = "weekly_sum"

SMOOTHING_WINDOW = 7
MAX_SCATTER_POINTS = 100_000

# Ground truth is shared by all models. Use one corrected prediction file.
GROUND_TRUTH_DAILY_PATTERN = (
    "1_stgcn_ag_h{horizon}_seed_0_daily_predictions.csv"
)

# Plot all phases to reproduce the previous figure design. Set this to
# ["test"] for a cleaner held-out-only trajectory figure.
TIMESERIES_PHASES = ["train", "validation", "test"]

# Set False to omit the temporal-trajectory legend from the figure.
SHOW_TIMESERIES_LEGEND = False

# Shared metric-axis ranges across all horizons. Use a fixed tuple when desired.
METRIC_AXIS_LIMITS: Dict[str, Optional[Tuple[float, float]]] = {
    "RMSE": None,
    "MAE": None,
    "R2": None,
}

OUTPUT_ROOT = Path("comparison_results_advanced_models_weekly")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Set this to None to save figures only under OUTPUT_ROOT.
SECONDARY_FIGURE_DIR: Optional[Path] = Path(
    "/Offline_Next_X_days/"
    "Final_Offline_Advanced_Figures"
)


# ============================================================
# MODEL DEFINITIONS
# ============================================================    
GROUP_ORDER = [
    "Proposed",
    "Advanced graph",
]

MODEL_ORDER = [
    "STGCN-AG",
    "STGAT-AG",
    "Graph WaveNet-Fixed",
    "SGP",
    "MSGNN",
]

MODEL_COLORS = {
    "STGCN-AG": "#08519c",
    "STGAT-AG": "#a50f15",
    "Graph WaveNet-Fixed": "#f16913",
    "SGP": "#756bb1",
    "MSGNN": "#238b45",
}

MODELS: Dict[str, Dict[str, str]] = {
    "STGCN-AG": {
        "metric_pattern": (
            "1_stgcn_ag_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_stgcn_ag_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Proposed",
    },
    "STGAT-AG": {
        "metric_pattern": (
            "1_stgat_ag_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_stgat_ag_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Proposed",
    },
    "Graph WaveNet-Fixed": {
        "metric_pattern": (
            "1_graph_wavenet_fixed_h{horizon}_seed_{seed}_"
            "weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_graph_wavenet_fixed_h{horizon}_seed_{seed}_"
            "daily_predictions.csv"
        ),
        "group": "Advanced graph",
    },
    "SGP": {
        "metric_pattern": (
            "1_sgp_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_sgp_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Advanced graph",
    },
    "MSGNN": {
        "metric_pattern": (
            "1_msgnn_h{horizon}_seed_{seed}_weekly_micro_metrics.csv"
        ),
        "daily_pattern": (
            "1_msgnn_h{horizon}_seed_{seed}_daily_predictions.csv"
        ),
        "group": "Advanced graph",
    },
}


# ============================================================
# FILE HELPERS
# ============================================================

def save_figure_in_both_locations(
    figure: plt.Figure,
    primary_path: Path,
) -> None:
    primary_path = Path(primary_path)
    primary_path.parent.mkdir(parents=True, exist_ok=True)

    figure.savefig(
        primary_path,
        dpi=300,
        bbox_inches="tight",
    )

    if SECONDARY_FIGURE_DIR is None:
        return

    try:
        SECONDARY_FIGURE_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )
        secondary_path = (
            SECONDARY_FIGURE_DIR / primary_path.name
        )
        figure.savefig(
            secondary_path,
            dpi=300,
            bbox_inches="tight",
        )
    except OSError as error:
        print(
            "WARNING: Could not save the secondary figure copy at "
            f"{SECONDARY_FIGURE_DIR}: {error}"
        )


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
    columns: Sequence[str],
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


def ordered_present_models(
    dataframe: pd.DataFrame,
) -> List[str]:
    available = set(
        dataframe["model"].dropna().astype(str).unique()
    )
    return [
        model
        for model in MODEL_ORDER
        if model in available
    ]


# ============================================================
# LOAD AND VALIDATE HELD-OUT WEEKLY TEST METRICS
# ============================================================

def load_test_metrics(
    horizon: int,
) -> pd.DataFrame:
    rows: List[Dict] = []
    missing_files: List[str] = []

    for model_name in MODEL_ORDER:
        if model_name not in MODELS:
            raise KeyError(
                f"MODEL_ORDER contains an unconfigured model: {model_name}"
            )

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
                    PHASE_COL,
                    "RMSE",
                    "MAE",
                    "R2",
                ],
                path=metric_path,
            )

            test_df = metric_df[
                metric_df[PHASE_COL].astype(str) == "test"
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

            if "pred_horizon" in test_df.columns:
                stored_horizon = int(row["pred_horizon"])
                if stored_horizon != int(horizon):
                    raise ValueError(
                        f"Horizon mismatch in {metric_path}: "
                        f"{stored_horizon} != {horizon}."
                    )

            if "seed" in test_df.columns:
                stored_seed = int(row["seed"])
                if stored_seed != int(seed):
                    raise ValueError(
                        f"Seed mismatch in {metric_path}: "
                        f"{stored_seed} != {seed}."
                    )

            if "resolution" in test_df.columns:
                resolution = str(row["resolution"])
                if resolution != EXPECTED_WEEKLY_RESOLUTION:
                    raise ValueError(
                        f"Unexpected resolution in {metric_path}: "
                        f"{resolution!r}. Expected "
                        f"{EXPECTED_WEEKLY_RESOLUTION!r}."
                    )
            else:
                resolution = EXPECTED_WEEKLY_RESOLUTION

            for metric in ["RMSE", "MAE", "R2"]:
                if not np.isfinite(float(row[metric])):
                    raise ValueError(
                        f"{metric} is not finite in {metric_path}."
                    )

            n_samples = np.nan
            if "N_samples" in test_df.columns:
                value = row["N_samples"]
                if pd.notna(value):
                    n_samples = int(value)

            rows.append(
                {
                    "model": model_name,
                    "group": config["group"],
                    "seed": int(seed),
                    "pred_horizon": int(horizon),
                    "phase": "test",
                    "resolution": resolution,
                    "RMSE": float(row["RMSE"]),
                    "MAE": float(row["MAE"]),
                    "R2": float(row["R2"]),
                    "N_samples": n_samples,
                    "metric_file": str(metric_path),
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
            f"Loaded {len(metrics)} runs, but {expected_runs} were expected "
            f"for horizon {horizon}."
        )

    validate_loaded_runs(
        metrics=metrics,
        horizon=horizon,
    )
    return metrics


def validate_loaded_runs(
    metrics: pd.DataFrame,
    horizon: int,
) -> None:
    """
    Validate complete model/seed coverage and identical evaluation sizes.
    """
    duplicate_mask = metrics.duplicated(
        subset=["model", "seed", "pred_horizon"],
        keep=False,
    )
    if duplicate_mask.any():
        duplicate_rows = metrics.loc[
            duplicate_mask,
            ["model", "seed", "pred_horizon"],
        ]
        raise ValueError(
            "Duplicate model/seed/horizon rows were loaded:\n"
            + duplicate_rows.to_string(index=False)
        )

    for model_name in ordered_present_models(metrics):
        model_df = metrics[
            metrics["model"] == model_name
        ]
        observed_seeds = sorted(
            model_df["seed"].astype(int).unique().tolist()
        )
        if STRICT_FILE_CHECK and observed_seeds != sorted(SEEDS):
            raise ValueError(
                f"{model_name}, horizon {horizon}: observed seeds "
                f"{observed_seeds}, expected {sorted(SEEDS)}."
            )

    finite_sample_counts = (
        metrics["N_samples"]
        .dropna()
        .astype(int)
        .unique()
    )
    if len(finite_sample_counts) > 1:
        mismatched = (
            metrics[
                metrics["N_samples"].notna()
            ][
                [
                    "model",
                    "seed",
                    "pred_horizon",
                    "N_samples",
                ]
            ]
            .sort_values(["model", "seed"])
        )
        raise ValueError(
            "Models were not evaluated on the same number of held-out "
            "DeSO-week pairs:\n"
            + mismatched.to_string(index=False)
        )


# ============================================================
# SUMMARY, RANKING, AND IMPROVEMENT CALCULATIONS
# ============================================================

def summarize_metrics(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        metrics.groupby(
            ["model", "group"],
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
            N_samples=("N_samples", "max"),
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
    Compare STGCN-AG with the mean of the three advanced graph baselines.

    Positive RMSE/MAE percentages indicate lower error for STGCN-AG.
    Positive R2 differences indicate higher R2 for STGCN-AG.
    """
    model_means = (
        metrics.groupby("model")[["RMSE", "MAE", "R2"]]
        .mean()
    )

    if reference_model not in model_means.index:
        raise ValueError(
            f"Reference model {reference_model!r} is missing."
        )

    requested_models = [
        "Graph WaveNet-Fixed",
        "SGP",
        "MSGNN",
    ]
    comparison_models = [
        model
        for model in requested_models
        if model in model_means.index
    ]

    if STRICT_FILE_CHECK and len(comparison_models) != len(requested_models):
        missing = sorted(
            set(requested_models).difference(comparison_models)
        )
        raise ValueError(
            "Cannot calculate the advanced-baseline comparison; "
            f"missing models: {missing}"
        )

    if not comparison_models:
        return pd.DataFrame()

    reference = model_means.loc[reference_model]
    comparison = model_means.loc[comparison_models].mean(axis=0)

    return pd.DataFrame(
        [
            {
                "reference_model": reference_model,
                "comparison_group": (
                    "Advanced graph forecasting baselines"
                ),
                "comparison_models": ", ".join(comparison_models),
                "reference_RMSE": float(reference["RMSE"]),
                "group_RMSE": float(comparison["RMSE"]),
                "RMSE_improvement_percent": float(
                    (
                        comparison["RMSE"]
                        - reference["RMSE"]
                    )
                    / comparison["RMSE"]
                    * 100.0
                ),
                "reference_MAE": float(reference["MAE"]),
                "group_MAE": float(comparison["MAE"]),
                "MAE_improvement_percent": float(
                    (
                        comparison["MAE"]
                        - reference["MAE"]
                    )
                    / comparison["MAE"]
                    * 100.0
                ),
                "reference_R2": float(reference["R2"]),
                "group_R2": float(comparison["R2"]),
                "R2_difference": float(
                    reference["R2"] - comparison["R2"]
                ),
            }
        ]
    )


def compute_pairwise_improvements(
    metrics: pd.DataFrame,
    reference_models: Sequence[str] = (
        "STGCN-AG",
        "STGAT-AG",
    ),
) -> pd.DataFrame:
    """
    Pairwise mean performance differences against every non-reference model.
    """
    model_means = (
        metrics.groupby("model")[["RMSE", "MAE", "R2"]]
        .mean()
    )

    rows: List[Dict] = []

    for reference_model in reference_models:
        if reference_model not in model_means.index:
            continue

        reference = model_means.loc[reference_model]

        for comparison_model in MODEL_ORDER:
            if (
                comparison_model == reference_model
                or comparison_model not in model_means.index
            ):
                continue

            comparison = model_means.loc[comparison_model]

            rows.append(
                {
                    "reference_model": reference_model,
                    "comparison_model": comparison_model,
                    "comparison_group": MODELS[comparison_model]["group"],
                    "RMSE_reference": float(reference["RMSE"]),
                    "RMSE_comparison": float(comparison["RMSE"]),
                    "RMSE_improvement_percent": float(
                        (
                            comparison["RMSE"]
                            - reference["RMSE"]
                        )
                        / comparison["RMSE"]
                        * 100.0
                    ),
                    "MAE_reference": float(reference["MAE"]),
                    "MAE_comparison": float(comparison["MAE"]),
                    "MAE_improvement_percent": float(
                        (
                            comparison["MAE"]
                            - reference["MAE"]
                        )
                        / comparison["MAE"]
                        * 100.0
                    ),
                    "R2_reference": float(reference["R2"]),
                    "R2_comparison": float(comparison["R2"]),
                    "R2_difference": float(
                        reference["R2"] - comparison["R2"]
                    ),
                }
            )

    return pd.DataFrame(rows)


def compute_model_ranks(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Rank model means within one forecasting horizon.

    Lower ranks are better. Ties receive average ranks.
    """
    model_means = (
        metrics.groupby(["model", "group"], as_index=False)
        .agg(
            RMSE=("RMSE", "mean"),
            MAE=("MAE", "mean"),
            R2=("R2", "mean"),
        )
    )

    model_means["RMSE_rank"] = (
        model_means["RMSE"]
        .rank(method="average", ascending=True)
    )
    model_means["MAE_rank"] = (
        model_means["MAE"]
        .rank(method="average", ascending=True)
    )
    model_means["R2_rank"] = (
        model_means["R2"]
        .rank(method="average", ascending=False)
    )
    model_means["average_rank"] = model_means[
        ["RMSE_rank", "MAE_rank", "R2_rank"]
    ].mean(axis=1)

    return model_means.sort_values(
        ["average_rank", "RMSE_rank", "MAE_rank"]
    ).reset_index(drop=True)


# ============================================================
# PLOT HELPERS
# ============================================================

def add_group_annotations(
    axis: plt.Axes,
    ordered_models: Sequence[str],
    show_group_names: bool,
) -> None:
    groups: List[Tuple[str, List[int]]] = []

    for group_name in GROUP_ORDER:
        positions = [
            index
            for index, model in enumerate(ordered_models)
            if MODELS[model]["group"] == group_name
        ]
        if positions:
            groups.append((group_name, positions))

    for group_index, (group_name, positions) in enumerate(groups):
        center = (
            min(positions) + max(positions)
        ) / 2.0

        if show_group_names:
            axis.text(
                center,
                1.025,
                group_name,
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        if group_index < len(groups) - 1:
            next_positions = groups[group_index + 1][1]
            separator = (
                max(positions) + min(next_positions)
            ) / 2.0
            axis.axvline(
                x=separator,
                color="#B8B8B8",
                linestyle="--",
                linewidth=0.9,
                zorder=0,
            )


def compute_shared_metric_limits(
    metrics_by_horizon: Dict[int, pd.DataFrame],
) -> Dict[str, Tuple[float, float]]:
    shared_limits: Dict[str, Tuple[float, float]] = {}

    for metric in ["RMSE", "MAE", "R2"]:
        configured = METRIC_AXIS_LIMITS.get(metric)

        if configured is not None:
            lower, upper = configured
            if (
                not np.isfinite(lower)
                or not np.isfinite(upper)
                or lower >= upper
            ):
                raise ValueError(
                    f"Invalid fixed axis range for {metric}: {configured}"
                )
            shared_limits[metric] = (
                float(lower),
                float(upper),
            )
            continue

        values = np.concatenate(
            [
                frame[metric].to_numpy(dtype=float)
                for frame in metrics_by_horizon.values()
            ]
        )
        values = values[np.isfinite(values)]

        if values.size == 0:
            raise ValueError(
                f"No finite values were available for {metric}."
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

        shared_limits[metric] = (
            float(lower),
            float(upper),
        )

    return shared_limits


def plot_metric_summary(
    metrics: pd.DataFrame,
    metric: str,
    filename: Path,
    show_group_names: bool,
    show_model_names: bool,
    y_limits: Tuple[float, float],
) -> None:
    fig, axis = plt.subplots(figsize=(5, 4))

    ordered_models = ordered_present_models(metrics)
    x = np.arange(len(ordered_models))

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

    lower_errors = np.maximum(0.0, means - minima)
    upper_errors = np.maximum(0.0, maxima - means)

    axis.bar(
        x,
        means,
        yerr=[lower_errors, upper_errors],
        capsize=4,
        color=[MODEL_COLORS[model] for model in ordered_models],
        edgecolor="#3F3F3F",
        linewidth=0.7,
        alpha=0.92,
        error_kw={
            "elinewidth": 1.0,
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
            fontsize=9,
        )
    else:
        axis.set_xticklabels([""] * len(ordered_models))

    add_group_annotations(
        axis=axis,
        ordered_models=ordered_models,
        show_group_names=show_group_names,
    )

    axis.set_ylabel(
        metric.replace("R2", "R²"),
        fontsize=14,
    )
    axis.set_ylim(y_limits)
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
        zorder=0,
    )

    fig.tight_layout(rect=[0, 0.09, 1, 1])
    save_figure_in_both_locations(fig, filename)
    plt.close(fig)


def plot_all_metrics_row(
    metrics_df: pd.DataFrame,
    filename: Path,
    metric_limits: Dict[str, Tuple[float, float]],
) -> None:
    metric_names = ["RMSE", "MAE", "R2"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    ordered_models = ordered_present_models(metrics_df)
    positions = np.arange(1, len(ordered_models) + 1)

    for index, metric in enumerate(metric_names):
        axis = axes[index]

        data = [
            metrics_df.loc[
                metrics_df["model"] == model,
                metric,
            ].dropna()
            for model in ordered_models
        ]

        box = axis.boxplot(
            data,
            vert=False,
            patch_artist=True,
            widths=0.58,
            showfliers=True,
            positions=positions,
        )

        for patch, model in zip(
            box["boxes"],
            ordered_models,
        ):
            patch.set_facecolor(MODEL_COLORS[model])
            patch.set_alpha(0.85)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.9)

        for median in box["medians"]:
            median.set_color("black")
            median.set_linewidth(1.4)

        axis.set_yticks(positions)
        if index == 0:
            axis.set_yticklabels(
                ordered_models,
                fontsize=10,
            )
        else:
            axis.set_yticklabels([])

        axis.set_title(
            metric.replace("R2", "R²"),
            fontsize=15,
        )
        axis.grid(
            axis="x",
            linestyle="--",
            alpha=0.3,
        )
        axis.set_xlim(metric_limits[metric])

    fig.tight_layout()
    save_figure_in_both_locations(fig, filename)
    plt.close(fig)


def radar_performance_plot(
    metrics: pd.DataFrame,
    filename: Path,
) -> None:
    summary = (
        metrics.groupby("model")[["RMSE", "MAE", "R2"]]
        .mean()
    )

    normalized = summary.copy()

    for metric in ["RMSE", "MAE", "R2"]:
        minimum = float(summary[metric].min())
        maximum = float(summary[metric].max())
        normalized[metric] = (
            summary[metric] - minimum
        ) / (maximum - minimum + 1e-8)

    # Convert all axes so that higher is better.
    normalized["RMSE"] = 1.0 - normalized["RMSE"]
    normalized["MAE"] = 1.0 - normalized["MAE"]

    labels = [
        "RMSE score",
        "MAE score",
        "R² score",
    ]

    angles = np.linspace(
        0,
        2 * np.pi,
        len(labels),
        endpoint=False,
    ).tolist()
    angles += angles[:1]

    figure = plt.figure(figsize=(6.0, 6.0))
    axis = figure.add_subplot(111, polar=True)

    for model in ordered_present_models(metrics):
        values = normalized.loc[model].tolist()
        values += values[:1]

        axis.plot(
            angles,
            values,
            linewidth=1.6,
            marker="o",
            markersize=3,
            color=MODEL_COLORS[model],
            label=model,
        )
        axis.fill(
            angles,
            values,
            alpha=0.035,
            color=MODEL_COLORS[model],
        )

    axis.set_xticks(angles[:-1])
    axis.set_xticklabels(labels, fontsize=12)
    axis.set_ylim(0, 1)
    axis.set_yticklabels([])

    axis.legend(
        loc="center left",
        bbox_to_anchor=(1.10, 0.5),
        frameon=False,
        fontsize=9,
    )

    figure.tight_layout()
    save_figure_in_both_locations(figure, filename)
    plt.close(figure)


def plot_metric_across_horizons(
    all_metrics: pd.DataFrame,
    metric: str,
    filename: Path,
) -> None:
    """
    Plot mean held-out performance across forecasting horizons.
    """
    mean_metrics = (
        all_metrics.groupby(
            ["model", "pred_horizon"],
            as_index=False,
        )[metric]
        .mean()
    )

    fig, axis = plt.subplots(figsize=(7.5, 4.8))

    for model in MODEL_ORDER:
        model_df = (
            mean_metrics[
                mean_metrics["model"] == model
            ]
            .sort_values("pred_horizon")
        )
        if model_df.empty:
            continue

        axis.plot(
            model_df["pred_horizon"],
            model_df[metric],
            marker="o",
            linewidth=1.8,
            markersize=4,
            color=MODEL_COLORS[model],
            label=model,
        )

    axis.set_xticks(HORIZONS)
    axis.set_xlabel("Forecasting horizon (days)")
    axis.set_ylabel(metric.replace("R2", "R²"))
    axis.grid(alpha=0.25)

    axis.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=8.5,
    )

    fig.tight_layout()
    save_figure_in_both_locations(fig, filename)
    plt.close(fig)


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
        dataframe[PHASE_COL]
        .dropna()
        .astype(str)
        .unique()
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
            [PHASE_COL, TIME_COL],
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

    for phase in TIMESERIES_PHASES:
        phase_df = (
            dataframe[
                dataframe[PHASE_COL].astype(str) == phase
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
            columns=list(dataframe.columns) + [output_column]
        )

    return pd.concat(frames, ignore_index=True)


def daily_mean_timeseries(
    horizon: int,
    output_dir: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10.0, 5.0))

    missing_files: List[str] = []

    ground_truth_source = Path(
        GROUND_TRUTH_DAILY_PATTERN.format(
            horizon=horizon
        )
    )

    if not ground_truth_source.exists():
        raise FileNotFoundError(
            "Shared ground-truth file was not found: "
            f"{ground_truth_source}"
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

    for phase in TIMESERIES_PHASES:
        phase_df = ground_truth_daily[
            ground_truth_daily[PHASE_COL].astype(str) == phase
        ]
        if phase_df.empty:
            continue

        axis.plot(
            phase_df[TIME_COL],
            phase_df["y_true_smooth"],
            color="black",
            linewidth=1.5 if phase == "test" else 1.1,
            linestyle=phase_styles[phase],
            label=(
                "Ground truth"
                if phase == "test"
                else None
            ),
            zorder=10,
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

    for model_name in MODEL_ORDER:
        seed_frames: List[pd.DataFrame] = []

        for seed in SEEDS:
            daily_path = resolve_file(
                MODELS[model_name]["daily_pattern"],
                horizon,
                seed,
            )

            if not daily_path.exists():
                missing_files.append(str(daily_path))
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

        model_daily = (
            model_daily.groupby(
                [PHASE_COL, TIME_COL],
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

        for phase in TIMESERIES_PHASES:
            phase_df = model_daily[
                model_daily[PHASE_COL].astype(str) == phase
            ]
            if phase_df.empty:
                continue

            axis.plot(
                phase_df[TIME_COL],
                phase_df["y_pred_smooth"],
                linestyle=phase_styles[phase],
                linewidth=1.55 if phase == "test" else 0.9,
                color=MODEL_COLORS[model_name],
                alpha=1.0 if phase == "test" else 0.55,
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
        mdates.MonthLocator(bymonthday=1)
    )
    axis.xaxis.set_major_formatter(
        mdates.DateFormatter("%b %d")
    )
    axis.tick_params(axis="x", rotation=45)

    axis.set_ylabel("Incidence per 100k")
    axis.grid(alpha=0.2)

    if SHOW_TIMESERIES_LEGEND:
        axis.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            fontsize=8,
        )

    figure.tight_layout()
    save_figure_in_both_locations(
        figure,
        output_dir / f"timeseries_{horizon}.png",
    )
    plt.close(figure)


# ============================================================
# PER-HORIZON COMPARISON
# ============================================================

def run_horizon_comparison(
    horizon: int,
    test_metrics: pd.DataFrame,
    shared_metric_limits: Dict[str, Tuple[float, float]],
) -> Dict[str, pd.DataFrame]:
    output_dir = OUTPUT_ROOT / f"horizon_{horizon}"
    output_dir.mkdir(parents=True, exist_ok=True)

    test_metrics.to_csv(
        output_dir / f"heldout_test_metrics_h{horizon}.csv",
        index=False,
    )

    summary = summarize_metrics(test_metrics)
    summary.to_csv(
        output_dir / f"heldout_test_summary_h{horizon}.csv",
        index=False,
    )

    ranks = compute_model_ranks(test_metrics)
    ranks["pred_horizon"] = int(horizon)
    ranks.to_csv(
        output_dir / f"heldout_test_ranks_h{horizon}.csv",
        index=False,
    )

    group_improvements = compute_group_improvements(
        metrics=test_metrics,
        reference_model="STGCN-AG",
    )
    group_improvements["pred_horizon"] = int(horizon)
    group_improvements.to_csv(
        output_dir
        / f"stgcn_ag_group_improvements_h{horizon}.csv",
        index=False,
    )

    pairwise_improvements = compute_pairwise_improvements(
        metrics=test_metrics,
    )
    pairwise_improvements["pred_horizon"] = int(horizon)
    pairwise_improvements.to_csv(
        output_dir
        / f"proposed_pairwise_improvements_h{horizon}.csv",
        index=False,
    )

    print(
        f"\nHeld-out weekly test summary, horizon={horizon}"
    )
    print(summary.to_string(index=False))

    print(
        f"\nMean model ranks, horizon={horizon}"
    )
    print(
        ranks[
            [
                "model",
                "RMSE_rank",
                "MAE_rank",
                "R2_rank",
                "average_rank",
            ]
        ].to_string(index=False)
    )

    print(
        "\nSTGCN-AG improvement relative to comparison groups"
    )
    print(
        group_improvements[
            [
                "comparison_group",
                "RMSE_improvement_percent",
                "MAE_improvement_percent",
                "R2_difference",
            ]
        ].to_string(index=False)
    )

    plot_metric_summary(
        metrics=test_metrics,
        metric="RMSE",
        filename=output_dir / f"rmse_{horizon}.png",
        show_group_names=(horizon == HORIZONS[0]),
        show_model_names=(horizon == HORIZONS[-1]),
        y_limits=shared_metric_limits["RMSE"],
    )
    plot_metric_summary(
        metrics=test_metrics,
        metric="MAE",
        filename=output_dir / f"mae_{horizon}.png",
        show_group_names=(horizon == HORIZONS[0]),
        show_model_names=(horizon == HORIZONS[-1]),
        y_limits=shared_metric_limits["MAE"],
    )
    plot_metric_summary(
        metrics=test_metrics,
        metric="R2",
        filename=output_dir / f"r2_{horizon}.png",
        show_group_names=(horizon == HORIZONS[0]),
        show_model_names=(horizon == HORIZONS[-1]),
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
        filename=output_dir / f"radar_{horizon}.png",
    )

    daily_mean_timeseries(
        horizon=horizon,
        output_dir=output_dir,
    )

    print(
        f"\nComparison outputs saved in {output_dir}/"
    )

    return {
        "summary": summary,
        "ranks": ranks,
        "group_improvements": group_improvements,
        "pairwise_improvements": pairwise_improvements,
    }


# ============================================================
# CROSS-HORIZON SUMMARIES
# ============================================================

def save_cross_horizon_outputs(
    all_metrics: pd.DataFrame,
    all_ranks: pd.DataFrame,
    all_group_improvements: pd.DataFrame,
    all_pairwise_improvements: pd.DataFrame,
) -> None:
    all_metrics.to_csv(
        OUTPUT_ROOT / "advanced_models_all_horizons_heldout_test_metrics.csv",
        index=False,
    )

    model_horizon_summary = (
        all_metrics.groupby(
            [
                "model",
                "group",
                "pred_horizon",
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
    model_horizon_summary.to_csv(
        OUTPUT_ROOT
        / "advanced_models_performance_by_horizon.csv",
        index=False,
    )

    overall_summary = (
        model_horizon_summary.groupby(
            ["model", "group"],
            as_index=False,
        )
        .agg(
            RMSE_mean_across_horizons=("RMSE_mean", "mean"),
            MAE_mean_across_horizons=("MAE_mean", "mean"),
            R2_mean_across_horizons=("R2_mean", "mean"),
        )
    )

    order_map = {
        model: index
        for index, model in enumerate(MODEL_ORDER)
    }
    overall_summary["_order"] = (
        overall_summary["model"].map(order_map)
    )
    overall_summary = (
        overall_summary.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    overall_summary.to_csv(
        OUTPUT_ROOT
        / "advanced_models_overall_summary_across_horizons.csv",
        index=False,
    )

    all_ranks.to_csv(
        OUTPUT_ROOT / "advanced_models_all_horizons_ranks.csv",
        index=False,
    )

    average_ranks = (
        all_ranks.groupby(
            ["model", "group"],
            as_index=False,
        )
        .agg(
            mean_RMSE_rank=("RMSE_rank", "mean"),
            mean_MAE_rank=("MAE_rank", "mean"),
            mean_R2_rank=("R2_rank", "mean"),
            mean_average_rank=("average_rank", "mean"),
            N_horizons=("pred_horizon", "nunique"),
        )
        .sort_values("mean_average_rank")
        .reset_index(drop=True)
    )
    average_ranks.to_csv(
        OUTPUT_ROOT / "advanced_models_average_ranks_across_horizons.csv",
        index=False,
    )

    all_group_improvements.to_csv(
        OUTPUT_ROOT
        / "stgcn_ag_group_improvements_all_horizons.csv",
        index=False,
    )

    improvement_ranges = (
        all_group_improvements.groupby(
            [
                "reference_model",
                "comparison_group",
                "comparison_models",
            ],
            as_index=False,
        )
        .agg(
            RMSE_improvement_min=(
                "RMSE_improvement_percent",
                "min",
            ),
            RMSE_improvement_max=(
                "RMSE_improvement_percent",
                "max",
            ),
            MAE_improvement_min=(
                "MAE_improvement_percent",
                "min",
            ),
            MAE_improvement_max=(
                "MAE_improvement_percent",
                "max",
            ),
            R2_difference_min=("R2_difference", "min"),
            R2_difference_max=("R2_difference", "max"),
        )
    )
    improvement_ranges.to_csv(
        OUTPUT_ROOT
        / "stgcn_ag_group_improvement_ranges_across_horizons.csv",
        index=False,
    )

    all_pairwise_improvements.to_csv(
        OUTPUT_ROOT
        / "proposed_pairwise_improvements_all_horizons.csv",
        index=False,
    )

    plot_metric_across_horizons(
        all_metrics=all_metrics,
        metric="RMSE",
        filename=OUTPUT_ROOT
        / "rmse_across_forecasting_horizons.png",
    )
    plot_metric_across_horizons(
        all_metrics=all_metrics,
        metric="MAE",
        filename=OUTPUT_ROOT
        / "mae_across_forecasting_horizons.png",
    )
    plot_metric_across_horizons(
        all_metrics=all_metrics,
        metric="R2",
        filename=OUTPUT_ROOT
        / "r2_across_forecasting_horizons.png",
    )

    print("\nAverage model ranks across horizons")
    print(average_ranks.to_string(index=False))

    print(
        "\nSTGCN-AG improvement ranges across horizons"
    )
    print(improvement_ranges.to_string(index=False))



# ============================================================
# PAPER TABLE: MEAN ± STANDARD DEVIATION ACROSS SEEDS
# ============================================================

def save_paper_performance_table(
    all_metrics: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """
    Create a publication-ready wide table.

    Rows
    ----
    Models in MODEL_ORDER.

    Columns
    -------
    For each forecasting horizon:
        RMSE, MAE, and R² as mean ± sample standard deviation
        across the configured random seeds.

    Notes
    -----
    - Only held-out test metrics are used because all_metrics is
      generated by load_test_metrics().
    - pandas std(ddof=1) gives the sample standard deviation.
    - RMSE and MAE are displayed with two decimal places.
    - R² is displayed with three decimal places.
    """

    required_columns = {
        "model",
        "seed",
        "pred_horizon",
        "RMSE",
        "MAE",
        "R2",
    }

    missing_columns = required_columns.difference(
        all_metrics.columns
    )
    if missing_columns:
        raise ValueError(
            "Cannot create the paper performance table. "
            f"Missing columns: {sorted(missing_columns)}"
        )

    paper_horizons = [3, 7, 14, 21]
    metric_order = ["RMSE", "MAE", "R2"]

    # Exact output-column order requested for the manuscript table.
    output_columns = ["Model"]
    for horizon in paper_horizons:
        for metric in metric_order:
            output_columns.append(
                f"{horizon} ({metric})"
            )

    rows: List[Dict[str, str]] = []

    for model_name in MODEL_ORDER:
        model_metrics = all_metrics[
            all_metrics["model"] == model_name
        ].copy()

        if model_metrics.empty:
            if STRICT_FILE_CHECK:
                raise ValueError(
                    f"No metrics were found for model {model_name!r}."
                )
            continue

        row: Dict[str, str] = {
            "Model": model_name,
        }

        for horizon in paper_horizons:
            horizon_metrics = model_metrics[
                model_metrics["pred_horizon"].astype(int)
                == int(horizon)
            ].copy()

            if horizon_metrics.empty:
                if STRICT_FILE_CHECK:
                    raise ValueError(
                        f"No metrics were found for model "
                        f"{model_name!r}, horizon={horizon}."
                    )

                for metric in metric_order:
                    row[f"{horizon} ({metric})"] = ""
                continue

            observed_seeds = sorted(
                horizon_metrics["seed"]
                .astype(int)
                .unique()
                .tolist()
            )

            if STRICT_FILE_CHECK and observed_seeds != sorted(SEEDS):
                raise ValueError(
                    f"Incomplete seeds for {model_name}, "
                    f"horizon={horizon}. Observed "
                    f"{observed_seeds}; expected {sorted(SEEDS)}."
                )

            for metric in metric_order:
                values = pd.to_numeric(
                    horizon_metrics[metric],
                    errors="coerce",
                ).dropna()

                if values.empty:
                    raise ValueError(
                        f"No finite {metric} values for "
                        f"{model_name}, horizon={horizon}."
                    )

                metric_mean = float(values.mean())

                # Sample standard deviation across seeds.
                if len(values) > 1:
                    metric_sd = float(values.std(ddof=1))
                else:
                    metric_sd = 0.0

                if metric in {"RMSE", "MAE"}:
                    formatted_value = (
                        f"{metric_mean:.2f} ± {metric_sd:.2f}"
                    )
                else:
                    formatted_value = (
                        f"{metric_mean:.3f} ± {metric_sd:.3f}"
                    )

                row[f"{horizon} ({metric})"] = formatted_value

        rows.append(row)

    paper_table = pd.DataFrame(
        rows,
        columns=output_columns,
    )

    # Preserve the requested model order.
    model_order_map = {
        model: index
        for index, model in enumerate(MODEL_ORDER)
    }

    paper_table["_model_order"] = (
        paper_table["Model"].map(model_order_map)
    )

    paper_table = (
        paper_table.sort_values("_model_order")
        .drop(columns="_model_order")
        .reset_index(drop=True)
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # utf-8-sig helps Excel display the ± symbol correctly.
    paper_table.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\nPublication-ready performance table "
        "(mean ± standard deviation across seeds)"
    )
    print(paper_table.to_string(index=False))
    print(f"\nSaved: {output_path}")

    return paper_table
    
# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    start_time = pd.Timestamp.now()

    metrics_by_horizon = {
        horizon: load_test_metrics(horizon)
        for horizon in HORIZONS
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

    all_metrics_frames: List[pd.DataFrame] = []
    all_rank_frames: List[pd.DataFrame] = []
    all_group_improvement_frames: List[pd.DataFrame] = []
    all_pairwise_improvement_frames: List[pd.DataFrame] = []

    for horizon in HORIZONS:
        outputs = run_horizon_comparison(
            horizon=horizon,
            test_metrics=metrics_by_horizon[horizon],
            shared_metric_limits=shared_metric_limits,
        )

        all_metrics_frames.append(
            metrics_by_horizon[horizon]
        )
        all_rank_frames.append(outputs["ranks"])
        all_group_improvement_frames.append(
            outputs["group_improvements"]
        )
        all_pairwise_improvement_frames.append(
            outputs["pairwise_improvements"]
        )

    all_metrics = pd.concat(
        all_metrics_frames,
        ignore_index=True,
    )
    
    paper_performance_table = save_paper_performance_table(
        all_metrics=all_metrics,
        output_path=(
            OUTPUT_ROOT
            / "advanced_models_paper_table_mean_sd.csv"
        ),
    )
    all_ranks = pd.concat(
        all_rank_frames,
        ignore_index=True,
    )
    all_group_improvements = pd.concat(
        all_group_improvement_frames,
        ignore_index=True,
    )
    all_pairwise_improvements = pd.concat(
        all_pairwise_improvement_frames,
        ignore_index=True,
    )

    save_cross_horizon_outputs(
        all_metrics=all_metrics,
        all_ranks=all_ranks,
        all_group_improvements=all_group_improvements,
        all_pairwise_improvements=all_pairwise_improvements,
    )

    elapsed = (
        pd.Timestamp.now() - start_time
    ).total_seconds()

    print(
        f"\nAll comparisons finished in {elapsed:.2f} seconds."
    )