from __future__ import annotations

import argparse
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading hourly LSTM trainer. "
        "Install with: python -m pip install numpy pandas torch\n"
        f"Original error: {exc}"
    ) from exc

from _hourly_training_common import (
    TARGET_COLUMN,
    build_hourly_lstm_frame,
    chronological_split_points,
    default_dataset_path,
    ensure_output_dir,
    load_hourly_dataset,
    prediction_frame,
    regression_metrics,
    write_json,
)


OUTPUT_DIRNAME = "lstm_hourly_carbon"


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM model on an hourly carbon master dataset.")
    parser.add_argument("--dataset", type=Path, default=default_dataset_path(), help="Path to the hourly master CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for model outputs.")
    parser.add_argument("--lookback", type=int, default=168, help="Number of past hours used for each prediction.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--hidden-size", type=int, default=64, help="LSTM hidden size.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of LSTM layers.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout between LSTM layers.")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience on validation loss.")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a previous latest_checkpoint.pt file to resume training from.",
    )
    return parser.parse_args()


def build_sequences(
    df: pd.DataFrame,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feature_columns = [
        column
        for column in df.columns
        if column not in {"timestamp_utc", TARGET_COLUMN, "baseline_prev_hour", "baseline_prev_day", "baseline_prev_week"}
    ]
    values = df[feature_columns].to_numpy(dtype=np.float32)
    targets = df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    timestamps = df["timestamp_utc"].to_numpy()
    baseline_prev_hour = df["baseline_prev_hour"].to_numpy(dtype=np.float32)
    baseline_prev_day = df["baseline_prev_day"].to_numpy(dtype=np.float32)
    baseline_prev_week = df["baseline_prev_week"].to_numpy(dtype=np.float32)

    sequences: list[np.ndarray] = []
    y_values: list[float] = []
    target_timestamps: list[object] = []
    prev_hour_values: list[float] = []
    prev_day_values: list[float] = []
    prev_week_values: list[float] = []

    for idx in range(lookback, len(df)):
        sequences.append(values[idx - lookback : idx])
        y_values.append(float(targets[idx]))
        target_timestamps.append(timestamps[idx])
        prev_hour_values.append(float(baseline_prev_hour[idx]))
        prev_day_values.append(float(baseline_prev_day[idx]))
        prev_week_values.append(float(baseline_prev_week[idx]))

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(y_values, dtype=np.float32),
        np.asarray(target_timestamps),
        np.asarray(prev_hour_values, dtype=np.float32),
        np.asarray(prev_day_values, dtype=np.float32),
        np.asarray(prev_week_values, dtype=np.float32),
    )


def standardize_sequences(
    train_x: np.ndarray,
    valid_x: np.ndarray,
    test_x: np.ndarray,
    train_y: np.ndarray,
    valid_y: np.ndarray,
    test_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    feature_mean = train_x.mean(axis=(0, 1), keepdims=True)
    feature_std = train_x.std(axis=(0, 1), keepdims=True)
    feature_std[feature_std == 0] = 1.0

    target_mean = float(train_y.mean())
    target_std = float(train_y.std())
    if target_std == 0:
        target_std = 1.0

    train_x_scaled = (train_x - feature_mean) / feature_std
    valid_x_scaled = (valid_x - feature_mean) / feature_std
    test_x_scaled = (test_x - feature_mean) / feature_std
    train_y_scaled = (train_y - target_mean) / target_std
    valid_y_scaled = (valid_y - target_mean) / target_std
    test_y_scaled = (test_y - target_mean) / target_std

    scaler = {
        "feature_mean": feature_mean.squeeze(0).squeeze(0),
        "feature_std": feature_std.squeeze(0).squeeze(0),
        "target_mean": target_mean,
        "target_std": target_std,
    }
    return (
        train_x_scaled,
        valid_x_scaled,
        test_x_scaled,
        train_y_scaled,
        valid_y_scaled,
        test_y_scaled,
        scaler,
    )


def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            loss = torch.mean((pred - batch_y) ** 2)
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("inf")


def predict(model: nn.Module, data: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.tensor(data, dtype=torch.float32)), batch_size=batch_size, shuffle=False)
    outputs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (batch_x,) in loader:
            pred = model(batch_x.to(device)).cpu().numpy()
            outputs.append(pred)
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)


def main() -> int:
    args = parse_args()
    dataset = load_hourly_dataset(args.dataset)
    lstm_df, exogenous_columns = build_hourly_lstm_frame(dataset)

    if len(lstm_df) <= args.lookback + 24 * 14:
        raise ValueError("Dataset is too small for the requested hourly lookback.")

    sequences, targets, timestamps, prev_hour, prev_day, prev_week = build_sequences(lstm_df, lookback=args.lookback)
    train_end, valid_end = chronological_split_points(len(lstm_df))
    train_seq_end = train_end - args.lookback
    valid_seq_end = valid_end - args.lookback

    train_x = sequences[:train_seq_end]
    valid_x = sequences[train_seq_end:valid_seq_end]
    test_x = sequences[valid_seq_end:]
    train_y = targets[:train_seq_end]
    valid_y = targets[train_seq_end:valid_seq_end]
    test_y = targets[valid_seq_end:]
    valid_timestamps = timestamps[train_seq_end:valid_seq_end]
    test_timestamps = timestamps[valid_seq_end:]
    valid_prev_hour = prev_hour[train_seq_end:valid_seq_end]
    valid_prev_day = prev_day[train_seq_end:valid_seq_end]
    valid_prev_week = prev_week[train_seq_end:valid_seq_end]
    test_prev_hour = prev_hour[valid_seq_end:]
    test_prev_day = prev_day[valid_seq_end:]
    test_prev_week = prev_week[valid_seq_end:]

    (
        train_x_scaled,
        valid_x_scaled,
        test_x_scaled,
        train_y_scaled,
        valid_y_scaled,
        test_y_scaled,
        scaler,
    ) = standardize_sequences(train_x, valid_x, test_x, train_y, valid_y, test_y)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(train_x_scaled, dtype=torch.float32),
            torch.tensor(train_y_scaled, dtype=torch.float32),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    valid_loader = DataLoader(
        TensorDataset(
            torch.tensor(valid_x_scaled, dtype=torch.float32),
            torch.tensor(valid_y_scaled, dtype=torch.float32),
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMRegressor(
        input_size=train_x_scaled.shape[2],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    history: list[dict[str, float | int]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_valid_loss = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1

    output_dir = ensure_output_dir(args.output_dir or args.dataset.parent / OUTPUT_DIRNAME)
    latest_checkpoint_path = output_dir / "latest_checkpoint.pt"
    best_checkpoint_path = output_dir / "best_checkpoint.pt"

    if args.resume_from is not None:
        checkpoint = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_valid_loss = float(checkpoint.get("best_valid_loss", best_valid_loss))
        best_state = checkpoint.get("best_state_dict")
        if best_state is not None:
            best_state = {key: value.detach().cpu().clone() for key, value in best_state.items()}
        history = list(checkpoint.get("history", []))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = torch.mean((pred - batch_y) ** 2)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        valid_loss = evaluate_loss(model, valid_loader, device)
        history.append({"epoch": epoch, "train_mse": train_loss, "validation_mse": valid_loss})

        if valid_loss + 1e-8 < best_valid_loss:
            best_valid_loss = valid_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_state_dict": best_state,
                    "best_valid_loss": best_valid_loss,
                    "history": history,
                    "epochs_without_improvement": epochs_without_improvement,
                    "config": vars(args),
                },
                best_checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_state_dict": best_state,
                "best_valid_loss": best_valid_loss,
                "history": history,
                "epochs_without_improvement": epochs_without_improvement,
                "config": vars(args),
            },
            latest_checkpoint_path,
        )
        if epochs_without_improvement >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("Hourly LSTM training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)

    valid_pred_scaled = predict(model, valid_x_scaled, batch_size=args.batch_size, device=device)
    test_pred_scaled = predict(model, test_x_scaled, batch_size=args.batch_size, device=device)
    valid_pred = valid_pred_scaled * scaler["target_std"] + scaler["target_mean"]
    test_pred = test_pred_scaled * scaler["target_std"] + scaler["target_mean"]

    metrics = {
        "dataset": {
            "dataset_path": str(args.dataset),
            "rows_raw": int(len(dataset)),
            "rows_after_preprocessing": int(len(lstm_df)),
            "lookback_hours": int(args.lookback),
            "train_sequences": int(len(train_x)),
            "validation_sequences": int(len(valid_x)),
            "test_sequences": int(len(test_x)),
            "target_column": TARGET_COLUMN,
            "selected_exogenous_columns": exogenous_columns,
        },
        "validation": {
            "lstm": regression_metrics(valid_y, valid_pred),
            "baseline_prev_hour": regression_metrics(valid_y, valid_prev_hour),
            "baseline_prev_day": regression_metrics(valid_y, valid_prev_day),
            "baseline_prev_week": regression_metrics(valid_y, valid_prev_week),
        },
        "test": {
            "lstm": regression_metrics(test_y, test_pred),
            "baseline_prev_hour": regression_metrics(test_y, test_prev_hour),
            "baseline_prev_day": regression_metrics(test_y, test_prev_day),
            "baseline_prev_week": regression_metrics(test_y, test_prev_week),
        },
    }

    predictions = pd.concat(
        [
            prediction_frame(valid_timestamps, valid_y, valid_pred, "validation"),
            prediction_frame(test_timestamps, test_y, test_pred, "test"),
        ],
        ignore_index=True,
    )
    history_df = pd.DataFrame(history)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "lookback": args.lookback,
            "scaler": scaler,
            "config": {
                "hidden_size": args.hidden_size,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "selected_exogenous_columns": exogenous_columns,
            },
        },
        output_dir / "model.pt",
    )
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    history_df.to_csv(output_dir / "training_history.csv", index=False)
    write_json(output_dir / "metrics.json", metrics)

    print(f"Saved outputs to {output_dir}")
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
