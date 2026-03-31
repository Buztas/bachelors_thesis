from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_COLUMN = "carbon_intensity_target_gco2eq_kwh"
DEFAULT_HOURLY_DATASET_RELATIVE_PATH = Path("LT") / "data_processed" / "master_lt_hourly_2015_2025.csv"
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_dataset_path() -> Path:
    return repo_root() / DEFAULT_HOURLY_DATASET_RELATIVE_PATH


def load_hourly_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column {TARGET_COLUMN!r} not found in {path}")
    return df


def chronological_split_points(
    length: int,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> tuple[int, int]:
    if length < 24 * 60:
        raise ValueError(f"Dataset is too small for hourly training: {length} rows")
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must be positive and sum to less than 1.")

    train_end = int(length * train_fraction)
    valid_end = int(length * (train_fraction + validation_fraction))
    train_end = max(train_end, 24 * 7)
    valid_end = max(valid_end, train_end + 24)
    valid_end = min(valid_end, length - 24)
    return train_end, valid_end


def regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(truth - pred)))
    rmse = float(np.sqrt(np.mean((truth - pred) ** 2)))
    denom = np.where(truth == 0, np.nan, np.abs(truth))
    mape = float(np.nanmean(np.abs((truth - pred) / denom)) * 100)
    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": float(np.nan_to_num(mape, nan=0.0)),
    }


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    ts = enriched["timestamp_utc"]
    enriched["hour"] = ts.dt.hour
    enriched["day_of_week"] = ts.dt.dayofweek
    enriched["day_of_month"] = ts.dt.day
    enriched["month"] = ts.dt.month
    enriched["day_of_year"] = ts.dt.dayofyear
    enriched["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    enriched["is_weekend"] = (enriched["day_of_week"] >= 5).astype(int)
    enriched["hour_sin"] = np.sin(2 * np.pi * enriched["hour"] / 24)
    enriched["hour_cos"] = np.cos(2 * np.pi * enriched["hour"] / 24)
    enriched["dow_sin"] = np.sin(2 * np.pi * enriched["day_of_week"] / 7)
    enriched["dow_cos"] = np.cos(2 * np.pi * enriched["day_of_week"] / 7)
    enriched["month_sin"] = np.sin(2 * np.pi * enriched["month"] / 12)
    enriched["month_cos"] = np.cos(2 * np.pi * enriched["month"] / 12)

    for column in [
        "is_electricitymaps_target",
        "is_sandbox_target",
        "target_is_estimated",
        "em_snapshot_data_estimated",
        "em_api_is_estimated",
        "em_data_estimated",
        "is_gb_carbon_api_target",
    ]:
        if column in enriched.columns:
            enriched[column] = (
                enriched[column].astype(str).str.strip().str.lower().map({"true": 1, "false": 0}).fillna(0).astype(int)
            )
    return enriched


def numeric_feature_candidates(df: pd.DataFrame) -> list[str]:
    excluded = {
        TARGET_COLUMN,
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "week_of_year",
        "year",
    }
    banned_substrings = ["_obs", "flag"]
    preferred_keywords = [
        "price",
        "load",
        "consumption",
        "generation",
        "wind",
        "solar",
        "hydro",
        "nuclear",
        "gas",
        "coal",
        "carbon_free",
        "renewable",
        "forecast",
        "lifecycle",
        "import",
        "storage",
        "bio",
    ]

    candidates: list[str] = []
    for column in df.columns:
        if column in excluded:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        if any(token in column for token in banned_substrings):
            continue
        candidates.append(column)

    return sorted(
        candidates,
        key=lambda column: (
            0 if any(keyword in column for keyword in preferred_keywords) else 1,
            column,
        ),
    )


def build_hourly_xgboost_frame(df: pd.DataFrame, max_exogenous_features: int = 18) -> tuple[pd.DataFrame, list[str]]:
    feature_df = add_calendar_features(df)
    exogenous_columns = numeric_feature_candidates(feature_df)
    exogenous_columns = [column for column in exogenous_columns if column != TARGET_COLUMN][:max_exogenous_features]
    lag_columns = [TARGET_COLUMN, *exogenous_columns]

    for column in lag_columns:
        for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
            feature_df[f"{column}_lag_{lag}"] = feature_df[column].shift(lag)

    shifted = feature_df[TARGET_COLUMN].shift(1)
    for window in [3, 6, 12, 24, 48, 168]:
        feature_df[f"{TARGET_COLUMN}_rollmean_{window}"] = shifted.rolling(window=window).mean()
        feature_df[f"{TARGET_COLUMN}_rollstd_{window}"] = shifted.rolling(window=window).std()

    feature_df["baseline_prev_hour"] = feature_df[TARGET_COLUMN].shift(1)
    feature_df["baseline_prev_day"] = feature_df[TARGET_COLUMN].shift(24)
    feature_df["baseline_prev_week"] = feature_df[TARGET_COLUMN].shift(168)

    keep_columns = [
        "timestamp_utc",
        TARGET_COLUMN,
        "baseline_prev_hour",
        "baseline_prev_day",
        "baseline_prev_week",
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]
    keep_columns.extend(
        [
            column
            for column in feature_df.columns
            if "_lag_" in column or "_rollmean_" in column or "_rollstd_" in column
        ]
    )

    feature_df = feature_df[keep_columns]
    feature_df = feature_df.dropna(
        subset=[
            TARGET_COLUMN,
            "baseline_prev_hour",
            "baseline_prev_day",
            "baseline_prev_week",
            f"{TARGET_COLUMN}_lag_168",
        ]
    ).reset_index(drop=True)
    return feature_df, exogenous_columns


def build_hourly_lstm_frame(df: pd.DataFrame, max_exogenous_features: int = 12) -> tuple[pd.DataFrame, list[str]]:
    sequence_df = add_calendar_features(df)
    exogenous_columns = numeric_feature_candidates(sequence_df)
    exogenous_columns = [column for column in exogenous_columns if column != TARGET_COLUMN][:max_exogenous_features]

    keep_columns = [
        "timestamp_utc",
        TARGET_COLUMN,
        *exogenous_columns,
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]
    keep_columns = [column for column in keep_columns if column in sequence_df.columns]
    sequence_df = sequence_df[keep_columns].copy()

    fill_columns = [column for column in sequence_df.columns if column not in {"timestamp_utc", TARGET_COLUMN}]
    sequence_df[fill_columns] = sequence_df[fill_columns].ffill()
    sequence_df["baseline_prev_hour"] = sequence_df[TARGET_COLUMN].shift(1)
    sequence_df["baseline_prev_day"] = sequence_df[TARGET_COLUMN].shift(24)
    sequence_df["baseline_prev_week"] = sequence_df[TARGET_COLUMN].shift(168)
    sequence_df = sequence_df.dropna(
        subset=[TARGET_COLUMN, "baseline_prev_hour", "baseline_prev_day", "baseline_prev_week"]
    ).reset_index(drop=True)
    return sequence_df, exogenous_columns


def choose_var_endogenous_columns(df: pd.DataFrame) -> list[str]:
    candidates = [
        TARGET_COLUMN,
        "price_hourly_eur_mwhe",
        "load_actual_mw",
        "fr_consumption_mw",
        "gov_consumption_mw",
        "uk_generation_mw",
        "gov_generation_total_mw",
        "fr_nuclear_mw",
        "uk_gas_mw",
    ]
    selected: list[str] = []
    for column in candidates:
        if column in df.columns and column not in selected:
            selected.append(column)
        if len(selected) == 3:
            break
    if len(selected) < 2:
        raise ValueError("Hourly dataset does not contain enough numeric endogenous columns for VAR.")
    return selected


def build_hourly_var_frame(df: pd.DataFrame, endogenous_columns: list[str]) -> pd.DataFrame:
    var_df = df[["timestamp_utc", *endogenous_columns]].copy()
    fill_columns = [column for column in endogenous_columns if column != TARGET_COLUMN]
    var_df[fill_columns] = var_df[fill_columns].ffill()
    var_df["baseline_prev_hour"] = var_df[TARGET_COLUMN].shift(1)
    var_df["baseline_prev_day"] = var_df[TARGET_COLUMN].shift(24)
    var_df["baseline_prev_week"] = var_df[TARGET_COLUMN].shift(168)
    var_df = var_df.dropna(
        subset=[TARGET_COLUMN, "baseline_prev_hour", "baseline_prev_day", "baseline_prev_week"]
    ).reset_index(drop=True)
    return var_df


def split_dataframe(
    df: pd.DataFrame,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end, valid_end = chronological_split_points(
        len(df),
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    train_df = df.iloc[:train_end].copy()
    valid_df = df.iloc[train_end:valid_end].copy()
    test_df = df.iloc[valid_end:].copy()
    return train_df, valid_df, test_df


def prediction_frame(
    timestamps: pd.Series | np.ndarray,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(timestamps),
            "actual": np.asarray(y_true, dtype=float),
            "prediction": np.asarray(y_pred, dtype=float),
        }
    )
    frame["split"] = split_name
    frame["abs_error"] = (frame["actual"] - frame["prediction"]).abs()
    return frame


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
