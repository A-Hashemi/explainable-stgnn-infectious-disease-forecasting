from __future__ import annotations
from repository_paths import DATA_DIR

import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from data_loading import load_dynamic_features, load_static_features


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEEDS = [0]
PRED_HORIZONS = [3, 7, 14, 21]

MODEL_NAMES = [
    "RANDOM_FOREST",
    "XGBOOST",
]

STATIC_CSV = str(DATA_DIR / "Table_1_static_deso_level_features_2020_.csv")
DYNAMIC_CSV = str(DATA_DIR / "Table_2_dynamic_daily_deso_level_features_2020_.csv")
DESO_NODES_CSV = str(DATA_DIR / "deso_nodes.csv")

TIME_COL = "date"
DESO_COL = "DeSO"
TARGET_FEATURE = "incidence_per_100k"

INPUT_LEN = 14

SETTING_NAME = "online_prequential_cold_start_expanding_refit"

# ---------------------------------------------------------------------
# Most important runtime setting
# ---------------------------------------------------------------------
# Use 1 for the original exact daily-refit protocol.
# Use 7 for a much faster weekly batched-refit protocol.
REFIT_INTERVAL_TARGET_DAYS = 28

if REFIT_INTERVAL_TARGET_DAYS < 1:
    raise ValueError(
        "REFIT_INTERVAL_TARGET_DAYS must be at least 1."
    )

# Fit immediately when the first causally labeled target block arrives.
# Thereafter, refit every REFIT_INTERVAL_TARGET_DAYS newly labeled days.
FIT_ON_FIRST_AVAILABLE_TARGET = True

# XGBoost hardware:
# - None or "cpu": CPU training.
# - "cuda": GPU training with tree_method="hist" in supported XGBoost builds.
XGBOOST_DEVICE: Optional[str] = None

# Compression 0 is much faster to save but creates a larger joblib file.
# The earlier code used compress=3.
MODEL_SAVE_COMPRESSION = 0

OUTPUT_PREFIX = {
    "RANDOM_FOREST": "1_random_forest_online",
    "XGBOOST": "1_xgboost_online",
}


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------
# Exact offline estimator configurations
# ---------------------------------------------------------------------
def make_model(
    model_name: str,
    seed: int,
) -> object:
    """
    Return a fresh estimator with the exact offline hyperparameters.
    """
    if model_name == "RANDOM_FOREST":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            random_state=seed,
            n_jobs=-1,
        )

    if model_name == "XGBOOST":
        parameters: Dict = {
            "n_estimators": 150,
            "max_depth": 10,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
            "verbosity": 0,
        }

        if XGBOOST_DEVICE is not None:
            parameters["device"] = XGBOOST_DEVICE

        return xgb.XGBRegressor(
            **parameters
        )

    raise ValueError(
        f"Unsupported model name: {model_name!r}."
    )


# ---------------------------------------------------------------------
# Fast causal expanding-window statistics
# ---------------------------------------------------------------------
class CausalDynamicStatistics:
    """
    Precompute feature-wise cumulative sums and squared sums.

    For an origin q, statistics are calculated over:
        X_dyn[0 : q + 1, :, :]

    This replaces repeated prefix scans with O(F_dyn) lookups.
    """

    def __init__(
        self,
        X_dyn: np.ndarray,
    ) -> None:
        if X_dyn.ndim != 3:
            raise ValueError(
                "X_dyn must have shape [T, N, F_dyn]."
            )

        self.total_time = int(X_dyn.shape[0])
        self.num_nodes = int(X_dyn.shape[1])
        self.num_features = int(X_dyn.shape[2])

        # [T, F_dyn]
        daily_sum = np.sum(
            X_dyn,
            axis=1,
            dtype=np.float64,
        )

        # Compute sum of squares without constructing a full extra
        # [T, N, F] squared array.
        daily_squared_sum = np.einsum(
            "tnf,tnf->tf",
            X_dyn,
            X_dyn,
            dtype=np.float64,
            optimize=True,
        )

        self.cumulative_sum = np.cumsum(
            daily_sum,
            axis=0,
            dtype=np.float64,
        )
        self.cumulative_squared_sum = np.cumsum(
            daily_squared_sum,
            axis=0,
            dtype=np.float64,
        )

    def at(
        self,
        last_observed_index: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return mean and population standard deviation through the supplied
        index, each with shape [1, 1, F_dyn].
        """
        if not 0 <= last_observed_index < self.total_time:
            raise ValueError(
                f"last_observed_index={last_observed_index} is outside "
                f"[0, {self.total_time - 1}]."
            )

        observation_count = (
            (last_observed_index + 1)
            * self.num_nodes
        )

        feature_sum = self.cumulative_sum[
            last_observed_index
        ]
        feature_squared_sum = (
            self.cumulative_squared_sum[
                last_observed_index
            ]
        )

        mean = (
            feature_sum / observation_count
        )
        variance = (
            feature_squared_sum
            / observation_count
            - mean ** 2
        )

        # Small negative values can arise from floating-point cancellation.
        variance = np.maximum(
            variance,
            0.0,
        )

        std = np.sqrt(
            variance
        ) + 1e-6

        return (
            mean.reshape(1, 1, -1),
            std.reshape(1, 1, -1),
        )


# ---------------------------------------------------------------------
# Exact offline feature layout
# ---------------------------------------------------------------------
def build_feature_block_at_origin(
    X_dyn: np.ndarray,
    X_static_norm: np.ndarray,
    input_len: int,
    forecast_origin: int,
    dyn_mean: np.ndarray,
    dyn_std: np.ndarray,
) -> np.ndarray:
    """
    Build one feature row per DeSO for a single forecast origin.

    Dynamic feature layout is exactly the same as the offline code:
        lag 1 feature 1, ..., lag 1 feature F,
        ...,
        lag L feature 1, ..., lag L feature F,
    followed by one copy of the static feature vector.

    Returns
    -------
    np.ndarray
        Shape [N, input_len * F_dyn + F_static].
    """
    input_start = (
        forecast_origin
        - input_len
        + 1
    )

    if input_start < 0:
        raise ValueError(
            "Forecast origin has no complete input window."
        )

    if forecast_origin >= X_dyn.shape[0]:
        raise ValueError(
            "Forecast origin lies outside the dynamic data."
        )

    X_window_norm = (
        X_dyn[
            input_start : forecast_origin + 1
        ]
        - dyn_mean
    ) / dyn_std

    _, num_nodes, num_dynamic_features = (
        X_window_norm.shape
    )

    dynamic_feature_count = (
        input_len
        * num_dynamic_features
    )
    total_feature_count = (
        dynamic_feature_count
        + X_static_norm.shape[1]
    )

    X_block = np.empty(
        (
            num_nodes,
            total_feature_count,
        ),
        dtype=np.float32,
    )

    dynamic_block = (
        X_window_norm
        .transpose(1, 0, 2)
        .reshape(
            num_nodes,
            dynamic_feature_count,
        )
        .astype(
            np.float32,
            copy=False,
        )
    )

    X_block[
        :,
        :dynamic_feature_count,
    ] = dynamic_block
    X_block[
        :,
        dynamic_feature_count:,
    ] = np.asarray(
        X_static_norm,
        dtype=np.float32,
    )

    return X_block


# ---------------------------------------------------------------------
# Cached forecast-origin feature block
# ---------------------------------------------------------------------
def build_origin_cache_entry(
    X_dyn: np.ndarray,
    X_static_norm: np.ndarray,
    causal_statistics: CausalDynamicStatistics,
    target_idx: int,
    input_len: int,
    forecast_origin: int,
) -> Tuple[np.ndarray, float, float]:
    """
    Build and return the exact features and target normalization parameters
    associated with one forecast origin.
    """
    dyn_mean, dyn_std = causal_statistics.at(
        forecast_origin
    )

    X_block = build_feature_block_at_origin(
        X_dyn=X_dyn,
        X_static_norm=X_static_norm,
        input_len=input_len,
        forecast_origin=forecast_origin,
        dyn_mean=dyn_mean,
        dyn_std=dyn_std,
    )

    target_mean = float(
        dyn_mean[0, 0, target_idx]
    )
    target_std = float(
        dyn_std[0, 0, target_idx]
    )

    return (
        X_block,
        target_mean,
        target_std,
    )


# ---------------------------------------------------------------------
# Vectorized prediction-output construction
# ---------------------------------------------------------------------
def build_prediction_chunk(
    model_name: str,
    seed: int,
    pred_horizon: int,
    forecast_origin: int,
    target_index: int,
    times: pd.DatetimeIndex,
    deso_list: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    update_count: int,
    labeled_target_days: int,
    training_rows: int,
    target_mean: float,
    target_std: float,
) -> pd.DataFrame:
    """
    Construct all DeSO rows for one target date without a Python node loop.
    """
    num_nodes = len(deso_list)

    return pd.DataFrame(
        {
            "model": np.repeat(
                model_name,
                num_nodes,
            ),
            "setting": np.repeat(
                SETTING_NAME,
                num_nodes,
            ),
            "seed": np.repeat(
                seed,
                num_nodes,
            ),
            "pred_horizon": np.repeat(
                pred_horizon,
                num_nodes,
            ),
            "input_len": np.repeat(
                INPUT_LEN,
                num_nodes,
            ),
            "forecast_origin_time": np.repeat(
                times[forecast_origin],
                num_nodes,
            ),
            "forecast_origin_index": np.repeat(
                forecast_origin,
                num_nodes,
            ),
            "time": np.repeat(
                times[target_index],
                num_nodes,
            ),
            "target_index": np.repeat(
                target_index,
                num_nodes,
            ),
            "phase": np.repeat(
                "online",
                num_nodes,
            ),
            DESO_COL: deso_list,
            "y_true": np.asarray(
                y_true,
                dtype=float,
            ),
            "y_pred": np.asarray(
                y_pred,
                dtype=float,
            ),
            "updates_before_prediction": np.repeat(
                update_count,
                num_nodes,
            ),
            "labeled_target_days_before_prediction": np.repeat(
                labeled_target_days,
                num_nodes,
            ),
            "training_rows_before_prediction": np.repeat(
                training_rows,
                num_nodes,
            ),
            "target_normalization_mean": np.repeat(
                target_mean,
                num_nodes,
            ),
            "target_normalization_std": np.repeat(
                target_std,
                num_nodes,
            ),
            "refit_interval_target_days": np.repeat(
                REFIT_INTERVAL_TARGET_DAYS,
                num_nodes,
            ),
        }
    )


# ---------------------------------------------------------------------
# One fresh expanding-window fit
# ---------------------------------------------------------------------
def fit_fresh_expanding_model(
    model_name: str,
    seed: int,
    X_train_buffer: np.ndarray,
    y_train_buffer: np.ndarray,
    training_rows: int,
) -> Tuple[object, float]:
    """
    Fit a fresh exact offline estimator on all currently labeled rows.
    """
    if training_rows <= 0:
        raise ValueError(
            "Cannot fit on an empty training buffer."
        )

    fit_start = time.perf_counter()

    model = make_model(
        model_name=model_name,
        seed=seed,
    )

    model.fit(
        X_train_buffer[:training_rows],
        y_train_buffer[:training_rows],
    )

    fit_seconds = (
        time.perf_counter()
        - fit_start
    )

    return (
        model,
        fit_seconds,
    )


# ---------------------------------------------------------------------
# Run one online model
# ---------------------------------------------------------------------
def run_one_online_model(
    model_name: str,
    seed: int,
    pred_horizon: int,
    X_dyn: np.ndarray,
    X_static_norm: np.ndarray,
    static_mean: np.ndarray,
    static_std: np.ndarray,
    static_cols: Iterable[str],
    dyn_cols: Iterable[str],
    times: Iterable,
    deso_list: np.ndarray,
    target_idx: int,
    causal_statistics: CausalDynamicStatistics,
) -> None:
    set_seed(seed)

    print(
        f"\n===== Optimized online {model_name} | "
        f"horizon={pred_horizon} | seed={seed} | "
        f"refit_interval={REFIT_INTERVAL_TARGET_DAYS} target days ====="
    )

    total_time, num_nodes, num_dynamic_features = (
        X_dyn.shape
    )
    num_static_features = (
        X_static_norm.shape[1]
    )

    first_forecast_origin = (
        INPUT_LEN - 1
    )
    last_forecast_origin = (
        total_time
        - pred_horizon
        - 1
    )
    first_valid_target = (
        INPUT_LEN
        + pred_horizon
        - 1
    )

    if (
        last_forecast_origin
        < first_forecast_origin
    ):
        raise ValueError(
            "The time series is too short for the selected input length "
            "and forecasting horizon."
        )

    feature_count = (
        INPUT_LEN
        * num_dynamic_features
        + num_static_features
    )

    max_update_days = max(
        0,
        last_forecast_origin
        - first_valid_target
        + 1,
    )
    max_training_rows = (
        max_update_days
        * num_nodes
    )

    if max_training_rows <= 0:
        raise ValueError(
            "No causally available training blocks can be formed."
        )

    # Expanding labeled dataset.
    X_train_buffer = np.empty(
        (
            max_training_rows,
            feature_count,
        ),
        dtype=np.float32,
    )
    y_train_buffer = np.empty(
        max_training_rows,
        dtype=np.float32,
    )

    model: Optional[object] = None
    is_fitted = False

    training_rows = 0
    update_count = 0
    labeled_target_days = 0
    target_days_since_refit = 0
    cold_start_skips = 0

    prediction_chunks: List[pd.DataFrame] = []
    update_rows: List[Dict] = []
    cold_start_rows: List[Dict] = []

    times = pd.DatetimeIndex(
        pd.to_datetime(
            np.asarray(times)
        )
    )

    # Holds at most approximately pred_horizon feature blocks during the
    # main stream, plus unused tail blocks at the end.
    origin_feature_cache: Dict[
        int,
        Tuple[np.ndarray, float, float],
    ] = {}

    # -----------------------------------------------------------------
    # Online prequential loop
    # -----------------------------------------------------------------
    for forecast_origin in range(
        first_forecast_origin,
        last_forecast_origin + 1,
    ):
        target_index = (
            forecast_origin
            + pred_horizon
        )

        # Construct the current-origin block once. The same block is used
        # now for prediction and later for delayed training.
        (
            X_current,
            target_mean,
            target_std,
        ) = build_origin_cache_entry(
            X_dyn=X_dyn,
            X_static_norm=X_static_norm,
            causal_statistics=causal_statistics,
            target_idx=target_idx,
            input_len=INPUT_LEN,
            forecast_origin=forecast_origin,
        )

        origin_feature_cache[
            forecast_origin
        ] = (
            X_current,
            target_mean,
            target_std,
        )

        # -------------------------------------------------------------
        # 1. Predict first with the latest fitted estimator.
        # -------------------------------------------------------------
        if is_fitted and model is not None:
            y_pred_normalized = np.asarray(
                model.predict(
                    X_current
                ),
                dtype=np.float64,
            )

            y_pred = (
                y_pred_normalized
                * target_std
                + target_mean
            )

            y_true = X_dyn[
                target_index,
                :,
                target_idx,
            ].astype(
                np.float64,
                copy=False,
            )

            if (
                not np.all(
                    np.isfinite(y_pred)
                )
                or not np.all(
                    np.isfinite(y_true)
                )
            ):
                raise FloatingPointError(
                    "Non-finite prediction or target values were encountered."
                )

            prediction_chunks.append(
                build_prediction_chunk(
                    model_name=model_name,
                    seed=seed,
                    pred_horizon=pred_horizon,
                    forecast_origin=forecast_origin,
                    target_index=target_index,
                    times=times,
                    deso_list=deso_list,
                    y_true=y_true,
                    y_pred=y_pred,
                    update_count=update_count,
                    labeled_target_days=labeled_target_days,
                    training_rows=training_rows,
                    target_mean=target_mean,
                    target_std=target_std,
                )
            )
        else:
            cold_start_skips += 1

            cold_start_rows.append(
                {
                    "model": model_name,
                    "setting": SETTING_NAME,
                    "seed": seed,
                    "pred_horizon": pred_horizon,
                    "forecast_origin_time": times[
                        forecast_origin
                    ],
                    "forecast_origin_index": forecast_origin,
                    "target_time": times[
                        target_index
                    ],
                    "target_index": target_index,
                    "refit_interval_target_days": (
                        REFIT_INTERVAL_TARGET_DAYS
                    ),
                    "reason": (
                        "Estimator has not yet received a causally "
                        "available labeled forecasting block."
                    ),
                }
            )

        # -------------------------------------------------------------
        # 2. After prediction, add the target available at the current
        #    forecast-origin date.
        # -------------------------------------------------------------
        original_forecast_origin = (
            forecast_origin
            - pred_horizon
        )

        cached_training_entry = (
            origin_feature_cache.pop(
                original_forecast_origin,
                None,
            )
        )

        if cached_training_entry is None:
            # This occurs before the first complete delayed training sample
            # is available.
            continue

        (
            X_new,
            update_target_mean,
            update_target_std,
        ) = cached_training_entry

        y_new = (
            X_dyn[
                forecast_origin,
                :,
                target_idx,
            ]
            - update_target_mean
        ) / update_target_std

        y_new = y_new.astype(
            np.float32,
            copy=False,
        )

        row_start = training_rows
        row_end = (
            row_start
            + num_nodes
        )

        if row_end > max_training_rows:
            raise RuntimeError(
                "Training buffer capacity was exceeded."
            )

        X_train_buffer[
            row_start:row_end
        ] = X_new
        y_train_buffer[
            row_start:row_end
        ] = y_new

        training_rows = row_end
        labeled_target_days += 1
        target_days_since_refit += 1

        should_refit = (
            (
                FIT_ON_FIRST_AVAILABLE_TARGET
                and not is_fitted
            )
            or (
                target_days_since_refit
                >= REFIT_INTERVAL_TARGET_DAYS
            )
        )

        if not should_refit:
            continue

        (
            model,
            fit_seconds,
        ) = fit_fresh_expanding_model(
            model_name=model_name,
            seed=seed,
            X_train_buffer=X_train_buffer,
            y_train_buffer=y_train_buffer,
            training_rows=training_rows,
        )

        is_fitted = True
        update_count += 1

        target_days_in_this_refit = (
            target_days_since_refit
        )
        target_days_since_refit = 0

        update_rows.append(
            {
                "model": model_name,
                "setting": SETTING_NAME,
                "seed": seed,
                "pred_horizon": pred_horizon,
                "available_target_time": times[
                    forecast_origin
                ],
                "available_target_index": forecast_origin,
                "original_forecast_origin_time": times[
                    original_forecast_origin
                ],
                "original_forecast_origin_index": (
                    original_forecast_origin
                ),
                "update_count": update_count,
                "new_target_days_in_refit": (
                    target_days_in_this_refit
                ),
                "labeled_target_days": labeled_target_days,
                "training_rows": training_rows,
                "fit_seconds": fit_seconds,
                "target_normalization_mean": (
                    update_target_mean
                ),
                "target_normalization_std": (
                    update_target_std
                ),
                "refit_interval_target_days": (
                    REFIT_INTERVAL_TARGET_DAYS
                ),
            }
        )

        print(
            f"{model_name} | h={pred_horizon} | seed={seed} | "
            f"refit={update_count} | labeled_days={labeled_target_days} | "
            f"rows={training_rows} | fit={fit_seconds:.2f}s"
        )

    if model is None or not is_fitted:
        raise RuntimeError(
            f"{model_name} was never fitted."
        )

    if not prediction_chunks:
        raise RuntimeError(
            f"{model_name} produced no post-fit online predictions."
        )

    # ------------------ Save outputs ------------------
    output_stem = (
        f"{OUTPUT_PREFIX[model_name]}"
        f"_h{pred_horizon}_seed_{seed}"
    )

    predictions_df = pd.concat(
        prediction_chunks,
        ignore_index=True,
    )

    predictions_path = Path(
        f"{output_stem}_daily_predictions.csv"
    )
    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    updates_df = pd.DataFrame(
        update_rows
    )
    updates_path = Path(
        f"{output_stem}_update_log.csv"
    )
    updates_df.to_csv(
        updates_path,
        index=False,
    )

    cold_start_df = pd.DataFrame(
        cold_start_rows
    )
    cold_start_path = Path(
        f"{output_stem}_cold_start_skips.csv"
    )
    cold_start_df.to_csv(
        cold_start_path,
        index=False,
    )

    final_model_path = Path(
        f"{output_stem}_final_model.joblib"
    )

    joblib.dump(
        {
            "model_name": model_name,
            "setting": SETTING_NAME,
            "model": model,
            "seed": seed,
            "input_len": INPUT_LEN,
            "pred_horizon": pred_horizon,
            "refit_interval_target_days": (
                REFIT_INTERVAL_TARGET_DAYS
            ),
            "fit_on_first_available_target": (
                FIT_ON_FIRST_AVAILABLE_TARGET
            ),
            "xgboost_device": XGBOOST_DEVICE,
            "num_online_refits": update_count,
            "num_labeled_target_days": labeled_target_days,
            "pending_target_days_not_yet_refitted": (
                target_days_since_refit
            ),
            "final_training_rows": training_rows,
            "cold_start_skipped_forecasts": cold_start_skips,
            "first_forecast_origin": first_forecast_origin,
            "last_forecast_origin": last_forecast_origin,
            "first_reported_forecast_origin": int(
                predictions_df[
                    "forecast_origin_index"
                ].min()
            ),
            "last_reported_forecast_origin": int(
                predictions_df[
                    "forecast_origin_index"
                ].max()
            ),
            "first_reported_target_index": int(
                predictions_df[
                    "target_index"
                ].min()
            ),
            "last_reported_target_index": int(
                predictions_df[
                    "target_index"
                ].max()
            ),
            "static_mean": static_mean,
            "static_std": static_std,
            "dynamic_feature_names": list(dyn_cols),
            "static_feature_names": list(static_cols),
            "target_feature_name": TARGET_FEATURE,
            "num_nodes": int(num_nodes),
            "num_dynamic_features": int(
                num_dynamic_features
            ),
            "num_static_features": int(
                num_static_features
            ),
            "feature_layout": (
                "Flattened lag-major dynamic window followed by one "
                "static feature vector."
            ),
            "runtime_optimizations": [
                "cumulative causal dynamic statistics",
                "delayed feature-block cache",
                "vectorized prediction-frame construction",
                "shared static normalization",
                "configurable batched expanding-window refit",
            ],
        },
        final_model_path,
        compress=MODEL_SAVE_COMPRESSION,
    )

    total_fit_seconds = float(
        updates_df["fit_seconds"].sum()
    ) if not updates_df.empty else 0.0

    print(
        f"Saved predictions: {predictions_path}\n"
        f"Saved update log: {updates_path}\n"
        f"Saved cold-start log: {cold_start_path}\n"
        f"Saved final model: {final_model_path}\n"
        f"Reported target days: "
        f"{predictions_df['time'].nunique()}\n"
        f"Cold-start skipped forecasts: {cold_start_skips}\n"
        f"Applied expanding-window refits: {update_count}\n"
        f"Total estimator-fit time: {total_fit_seconds:.2f}s\n"
        f"Final training rows: {training_rows}\n"
        f"Pending labeled days after final scheduled refit: "
        f"{target_days_since_refit}"
    )


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def run_online_ml_models() -> None:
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

    target_idx = dyn_cols.index(
        TARGET_FEATURE
    )

    deso_list = (
        nodes_df[DESO_COL]
        .astype(str)
        .to_numpy()
    )

    if len(deso_list) != X_dyn.shape[1]:
        raise ValueError(
            "The node list length does not match the dynamic data."
        )

    # Compute once and reuse for every model, seed, and horizon.
    print("Precomputing causal dynamic statistics...")
    statistics_start = time.perf_counter()

    causal_statistics = CausalDynamicStatistics(
        X_dyn
    )

    print(
        "Causal statistics ready in "
        f"{time.perf_counter() - statistics_start:.2f}s"
    )

    # Static normalization is independent of model, seed, and horizon.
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

    for pred_horizon in PRED_HORIZONS:
        for seed in SEEDS:
            for model_name in MODEL_NAMES:
                run_start = time.perf_counter()

                run_one_online_model(
                    model_name=model_name,
                    seed=seed,
                    pred_horizon=pred_horizon,
                    X_dyn=X_dyn,
                    X_static_norm=X_static_norm,
                    static_mean=static_mean,
                    static_std=static_std,
                    static_cols=static_cols,
                    dyn_cols=dyn_cols,
                    times=times,
                    deso_list=deso_list,
                    target_idx=target_idx,
                    causal_statistics=causal_statistics,
                )

                print(
                    f"{model_name}, horizon {pred_horizon}, "
                    f"seed {seed} finished in "
                    f"{time.perf_counter() - run_start:.2f} seconds"
                )


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    total_start = time.perf_counter()

    run_online_ml_models()

    print(
        f"\nAll optimized online Random Forest and XGBoost runs "
        f"finished in {time.perf_counter() - total_start:.2f} seconds"
    )