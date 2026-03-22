from __future__ import annotations

import json
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    from xgboost import XGBRegressor
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading training script. "
        "Install with: python -m pip install numpy pandas scikit-learn xgboost\n"
        f"Original error: {exc}"
    ) from exc


TARGET_COLUMN = "em_carbon_intensity_direct_gco2eq_kwh"
OUTPUT_DIRNAME = "xgboost_carbon_daily"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column {TARGET_COLUMN!r} not found in {path}")
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["day_of_week"] = enriched["date"].dt.dayofweek
    enriched["day_of_month"] = enriched["date"].dt.day
    enriched["month"] = enriched["date"].dt.month
    enriched["day_of_year"] = enriched["date"].dt.dayofyear
    enriched["week_of_year"] = enriched["date"].dt.isocalendar().week.astype(int)
    enriched["is_weekend"] = (enriched["day_of_week"] >= 5).astype(int)
    return enriched


def add_lag_features(df: pd.DataFrame, columns: list[str], lags: list[int]) -> pd.DataFrame:
    enriched = df.copy()
    for column in columns:
        for lag in lags:
            enriched[f"{column}_lag_{lag}"] = enriched[column].shift(lag)
    return enriched


def add_rolling_features(df: pd.DataFrame, columns: list[str], windows: list[int]) -> pd.DataFrame:
    enriched = df.copy()
    for column in columns:
        shifted = enriched[column].shift(1)
        for window in windows:
            enriched[f"{column}_rollmean_{window}"] = shifted.rolling(window=window).mean()
    return enriched


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = add_calendar_features(df)
    feature_df["em_data_estimated"] = (
        feature_df["em_data_estimated"].astype(str).str.lower().map({"true": 1, "false": 0}).fillna(0).astype(int)
    )
    calendar_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "week_of_year",
        "is_weekend",
    ]

    lag_columns = [
        TARGET_COLUMN,
        "em_carbon_intensity_lifecycle_gco2eq_kwh",
        "nordpool_price_eur_mwh_daily_avg",
        "gov_generation_solar_mean",
        "gov_generation_hydro_mean",
        "gov_generation_wind_mean",
        "gov_generation_total_mean",
        "gov_consumption_mean",
        "gov_grid_consumption_mean",
        "em_carbon_free_energy_pct",
        "em_renewable_energy_pct",
        "em_data_estimated",
    ]
    lag_columns = [column for column in lag_columns if column in feature_df.columns]
    feature_df = add_lag_features(feature_df, lag_columns, lags=[1, 2, 3, 7, 14, 28])
    feature_df = add_rolling_features(
        feature_df,
        columns=[column for column in [TARGET_COLUMN, "nordpool_price_eur_mwh_daily_avg", "gov_consumption_mean"] if column in feature_df.columns],
        windows=[3, 7, 14, 28],
    )

    feature_df["baseline_prev_day"] = feature_df[TARGET_COLUMN].shift(1)
    feature_df["baseline_prev_week"] = feature_df[TARGET_COLUMN].shift(7)
    keep_columns = ["date", TARGET_COLUMN, "baseline_prev_day", "baseline_prev_week", *calendar_columns]
    keep_columns.extend(
        [
            column
            for column in feature_df.columns
            if "_lag_" in column or "_rollmean_" in column
        ]
    )
    feature_df = feature_df[keep_columns]
    feature_df = feature_df.dropna().reset_index(drop=True)
    return feature_df


def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_rows = len(df)
    if n_rows < 120:
        raise ValueError(f"Dataset is too small after feature engineering: {n_rows} rows")

    train_end = int(n_rows * 0.70)
    valid_end = int(n_rows * 0.85)

    train_df = df.iloc[:train_end].copy()
    valid_df = df.iloc[train_end:valid_end].copy()
    test_df = df.iloc[valid_end:].copy()
    return train_df, valid_df, test_df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"date", TARGET_COLUMN, "baseline_prev_day", "baseline_prev_week"}
    return [column for column in df.columns if column not in excluded]


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100)
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape_pct": float(np.nan_to_num(mape, nan=0.0)),
    }


def fit_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_columns: list[str],
) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=42,
        objective="reg:squarederror",
        eval_metric="rmse",
    )
    model.fit(
        train_df[feature_columns],
        train_df[TARGET_COLUMN],
        eval_set=[(valid_df[feature_columns], valid_df[TARGET_COLUMN])],
        verbose=False,
    )
    return model


def build_prediction_frame(df: pd.DataFrame, predictions: np.ndarray, split_name: str) -> pd.DataFrame:
    output = df[["date", TARGET_COLUMN]].copy()
    output["split"] = split_name
    output["prediction"] = predictions
    output["abs_error"] = (output[TARGET_COLUMN] - output["prediction"]).abs()
    return output


def save_outputs(
    output_dir: Path,
    model: XGBRegressor,
    metrics: dict[str, dict[str, float]],
    predictions: pd.DataFrame,
    feature_importances: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(output_dir / "model.json")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    feature_importances.to_csv(output_dir / "feature_importances.csv", index=False)


def main() -> int:
    root = repo_root()
    dataset_path = root / "data_processed" / "model_daily_lt.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Modeling dataset not found: {dataset_path}")

    raw_df = load_dataset(dataset_path)
    feature_df = build_features(raw_df)
    train_df, valid_df, test_df = split_dataset(feature_df)
    feature_columns = get_feature_columns(feature_df)

    model = fit_model(train_df, valid_df, feature_columns)

    valid_pred = model.predict(valid_df[feature_columns])
    test_pred = model.predict(test_df[feature_columns])

    valid_prev_day = valid_df["baseline_prev_day"].to_numpy()
    valid_prev_week = valid_df["baseline_prev_week"].to_numpy()
    test_prev_day = test_df["baseline_prev_day"].to_numpy()
    test_prev_week = test_df["baseline_prev_week"].to_numpy()

    valid_baseline_frame = valid_df[[TARGET_COLUMN]].copy()
    test_baseline_frame = test_df[[TARGET_COLUMN]].copy()

    valid_prev_day_mask = ~np.isnan(valid_prev_day)
    valid_prev_week_mask = ~np.isnan(valid_prev_week)
    test_prev_day_mask = ~np.isnan(test_prev_day)
    test_prev_week_mask = ~np.isnan(test_prev_week)

    metrics = {
        "dataset": {
            "rows_raw": int(len(raw_df)),
            "rows_after_feature_engineering": int(len(feature_df)),
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(valid_df)),
            "test_rows": int(len(test_df)),
            "target_column": TARGET_COLUMN,
        },
        "validation": {
            "xgboost": regression_metrics(valid_df[TARGET_COLUMN], valid_pred),
            "baseline_prev_day": regression_metrics(
                valid_baseline_frame.loc[valid_prev_day_mask, TARGET_COLUMN],
                valid_prev_day[valid_prev_day_mask],
            ),
            "baseline_prev_week": regression_metrics(
                valid_baseline_frame.loc[valid_prev_week_mask, TARGET_COLUMN],
                valid_prev_week[valid_prev_week_mask],
            ),
        },
        "test": {
            "xgboost": regression_metrics(test_df[TARGET_COLUMN], test_pred),
            "baseline_prev_day": regression_metrics(
                test_baseline_frame.loc[test_prev_day_mask, TARGET_COLUMN],
                test_prev_day[test_prev_day_mask],
            ),
            "baseline_prev_week": regression_metrics(
                test_baseline_frame.loc[test_prev_week_mask, TARGET_COLUMN],
                test_prev_week[test_prev_week_mask],
            ),
        },
    }

    predictions = pd.concat(
        [
            build_prediction_frame(valid_df, valid_pred, "validation"),
            build_prediction_frame(test_df, test_pred, "test"),
        ],
        ignore_index=True,
    )

    feature_importances = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    output_dir = root / "data_processed" / OUTPUT_DIRNAME
    save_outputs(output_dir, model, metrics, predictions, feature_importances)

    print(f"Saved outputs to {output_dir}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
