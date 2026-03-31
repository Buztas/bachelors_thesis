from __future__ import annotations

import argparse
import pickle
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from statsmodels.tsa.api import VAR
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading hourly VAR trainer. "
        "Install with: python -m pip install numpy pandas statsmodels\n"
        f"Original error: {exc}"
    ) from exc

from _hourly_training_common import (
    TARGET_COLUMN,
    build_hourly_var_frame,
    choose_var_endogenous_columns,
    default_dataset_path,
    ensure_output_dir,
    load_hourly_dataset,
    prediction_frame,
    regression_metrics,
    split_dataframe,
    write_json,
)


OUTPUT_DIRNAME = "var_hourly_carbon"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a VAR model on an hourly carbon master dataset.")
    parser.add_argument("--dataset", type=Path, default=default_dataset_path(), help="Path to the hourly master CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for model outputs.")
    parser.add_argument("--maxlags", type=int, default=168, help="Maximum lag order to consider during selection.")
    return parser.parse_args()


def choose_lag_order(train_df: pd.DataFrame, endogenous_columns: list[str], maxlags: int) -> int:
    selector = VAR(train_df[endogenous_columns]).select_order(maxlags=maxlags)
    candidates = [selector.aic, selector.hqic, selector.bic, selector.fpe]
    for candidate in candidates:
        if candidate is not None and not np.isnan(candidate):
            return max(int(candidate), 1)
    return 24


def walk_forward_forecast(fitted_model, endogenous_columns: list[str], history_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
    history = history_df[endogenous_columns].to_numpy(dtype=float)
    predictions: list[float] = []
    for _, row in future_df.iterrows():
        lagged = history[-fitted_model.k_ar :]
        forecast = fitted_model.forecast(y=lagged, steps=1)[0]
        predictions.append(float(forecast[0]))
        history = np.vstack([history, row[endogenous_columns].to_numpy(dtype=float)])
    return np.asarray(predictions, dtype=float)


def main() -> int:
    args = parse_args()
    dataset = load_hourly_dataset(args.dataset)
    endogenous_columns = choose_var_endogenous_columns(dataset)
    var_df = build_hourly_var_frame(dataset, endogenous_columns)
    train_df, valid_df, test_df = split_dataframe(var_df)

    selected_lag_order = choose_lag_order(train_df, endogenous_columns, maxlags=args.maxlags)
    train_model = VAR(train_df[endogenous_columns]).fit(selected_lag_order)
    valid_pred = walk_forward_forecast(train_model, endogenous_columns, train_df, valid_df)

    combined_train_valid = pd.concat([train_df, valid_df], ignore_index=True)
    final_model = VAR(combined_train_valid[endogenous_columns]).fit(selected_lag_order)
    test_pred = walk_forward_forecast(final_model, endogenous_columns, combined_train_valid, test_df)

    metrics = {
        "dataset": {
            "dataset_path": str(args.dataset),
            "rows_raw": int(len(dataset)),
            "rows_after_preprocessing": int(len(var_df)),
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(valid_df)),
            "test_rows": int(len(test_df)),
            "target_column": TARGET_COLUMN,
            "endogenous_columns": endogenous_columns,
            "selected_lag_order": int(selected_lag_order),
        },
        "validation": {
            "var": regression_metrics(valid_df[TARGET_COLUMN], valid_pred),
            "baseline_prev_hour": regression_metrics(valid_df[TARGET_COLUMN], valid_df["baseline_prev_hour"]),
            "baseline_prev_day": regression_metrics(valid_df[TARGET_COLUMN], valid_df["baseline_prev_day"]),
            "baseline_prev_week": regression_metrics(valid_df[TARGET_COLUMN], valid_df["baseline_prev_week"]),
        },
        "test": {
            "var": regression_metrics(test_df[TARGET_COLUMN], test_pred),
            "baseline_prev_hour": regression_metrics(test_df[TARGET_COLUMN], test_df["baseline_prev_hour"]),
            "baseline_prev_day": regression_metrics(test_df[TARGET_COLUMN], test_df["baseline_prev_day"]),
            "baseline_prev_week": regression_metrics(test_df[TARGET_COLUMN], test_df["baseline_prev_week"]),
        },
    }

    predictions = pd.concat(
        [
            prediction_frame(valid_df["timestamp_utc"], valid_df[TARGET_COLUMN], valid_pred, "validation"),
            prediction_frame(test_df["timestamp_utc"], test_df[TARGET_COLUMN], test_pred, "test"),
        ],
        ignore_index=True,
    )
    coefficients = final_model.params.reset_index().rename(columns={"index": "term"})

    output_dir = ensure_output_dir(args.output_dir or args.dataset.parent / OUTPUT_DIRNAME)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    coefficients.to_csv(output_dir / "coefficients.csv", index=False)
    (output_dir / "model_summary.txt").write_text(final_model.summary().as_text(), encoding="utf-8")
    with (output_dir / "model.pkl").open("wb") as handle:
        pickle.dump(final_model, handle)
    write_json(
        output_dir / "training_state.json",
        {
            "note": "VAR is a closed-form fit, so it cannot be resumed epoch-by-epoch like LSTM or continued with boosters like XGBoost. This file stores the fitted model artifact for reuse.",
            "selected_lag_order": int(selected_lag_order),
            "dataset_path": str(args.dataset),
            "endogenous_columns": endogenous_columns,
        },
    )
    write_json(output_dir / "metrics.json", metrics)

    print(f"Saved outputs to {output_dir}")
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
