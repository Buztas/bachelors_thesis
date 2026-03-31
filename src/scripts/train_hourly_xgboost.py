from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pandas as pd
    from xgboost import XGBRegressor
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading hourly XGBoost trainer. "
        "Install with: python -m pip install pandas xgboost\n"
        f"Original error: {exc}"
    ) from exc

from _hourly_training_common import (
    TARGET_COLUMN,
    build_hourly_xgboost_frame,
    default_dataset_path,
    ensure_output_dir,
    load_hourly_dataset,
    prediction_frame,
    regression_metrics,
    split_dataframe,
    write_json,
)


OUTPUT_DIRNAME = "xgboost_hourly_carbon"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an XGBoost model on an hourly carbon master dataset.")
    parser.add_argument("--dataset", type=Path, default=default_dataset_path(), help="Path to the hourly master CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for model outputs.")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a previously saved XGBoost model.json to continue training from.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = load_hourly_dataset(args.dataset)
    feature_df, exogenous_columns = build_hourly_xgboost_frame(dataset)
    train_df, valid_df, test_df = split_dataframe(feature_df)

    feature_columns = [
        column
        for column in feature_df.columns
        if column not in {"timestamp_utc", TARGET_COLUMN, "baseline_prev_hour", "baseline_prev_day", "baseline_prev_week"}
    ]

    model = XGBRegressor(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2.0,
        reg_lambda=1.0,
        random_state=42,
        objective="reg:squarederror",
        eval_metric="rmse",
    )
    fit_kwargs = {}
    if args.resume_from is not None:
        resumed_model = XGBRegressor()
        resumed_model.load_model(args.resume_from)
        fit_kwargs["xgb_model"] = resumed_model.get_booster()

    model.fit(
        train_df[feature_columns],
        train_df[TARGET_COLUMN],
        eval_set=[(valid_df[feature_columns], valid_df[TARGET_COLUMN])],
        verbose=False,
        **fit_kwargs,
    )

    valid_pred = model.predict(valid_df[feature_columns])
    test_pred = model.predict(test_df[feature_columns])

    metrics = {
        "dataset": {
            "dataset_path": str(args.dataset),
            "rows_raw": int(len(dataset)),
            "rows_after_feature_engineering": int(len(feature_df)),
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(valid_df)),
            "test_rows": int(len(test_df)),
            "target_column": TARGET_COLUMN,
            "selected_exogenous_columns": exogenous_columns,
        },
        "validation": {
            "xgboost": regression_metrics(valid_df[TARGET_COLUMN], valid_pred),
            "baseline_prev_hour": regression_metrics(valid_df[TARGET_COLUMN], valid_df["baseline_prev_hour"]),
            "baseline_prev_day": regression_metrics(valid_df[TARGET_COLUMN], valid_df["baseline_prev_day"]),
            "baseline_prev_week": regression_metrics(valid_df[TARGET_COLUMN], valid_df["baseline_prev_week"]),
        },
        "test": {
            "xgboost": regression_metrics(test_df[TARGET_COLUMN], test_pred),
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
    feature_importances = (
        pd.DataFrame({"feature": feature_columns, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    output_dir = ensure_output_dir(args.output_dir or args.dataset.parent / OUTPUT_DIRNAME)
    model.save_model(output_dir / "model.json")
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    feature_importances.to_csv(output_dir / "feature_importances.csv", index=False)
    write_json(
        output_dir / "training_state.json",
        {
            "resume_from": str(args.resume_from) if args.resume_from is not None else None,
            "feature_columns": feature_columns,
            "dataset_path": str(args.dataset),
            "selected_exogenous_columns": exogenous_columns,
            "n_estimators_added_this_run": 600,
        },
    )
    write_json(output_dir / "metrics.json", metrics)

    print(f"Saved outputs to {output_dir}")
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
