from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path


ELECTRICITYMAPS_PATTERN = "snapshots_*_LT-*-daily.csv"
NORDPOOL_PATTERN = "nordpool_daily_LT_*.csv"

GOV_FEATURES = {
    "gamyba/gamyba-102-saules.csv": "gov_generation_solar_mean",
    "gamyba/gamyba-105-hidroelektriniu.csv": "gov_generation_hydro_mean",
    "gamyba/gamyba-106-vejo.csv": "gov_generation_wind_mean",
    "gamyba/gamyba-107-elektros.csv": "gov_generation_total_mean",
    "vartojimas/vartojimas-203.csv": "gov_consumption_mean",
    "vartojimas/suvartojimas-is-perdavimo-tinklo-1103.csv": "gov_grid_consumption_mean",
}

ELECTRICITYMAPS_COLUMNS = {
    "em_carbon_intensity_direct_gco2eq_kwh": [
        "Carbon intensity gCO\u2082eq/kWh (direct)",
        "Carbon intensity gCOâ‚‚eq/kWh (direct)",
    ],
    "em_carbon_intensity_lifecycle_gco2eq_kwh": [
        "Carbon intensity gCO\u2082eq/kWh (Life cycle)",
        "Carbon intensity gCOâ‚‚eq/kWh (Life cycle)",
    ],
    "em_carbon_free_energy_pct": [
        "Carbon-free energy percentage (CFE%)",
    ],
    "em_renewable_energy_pct": [
        "Renewable energy percentage (RE%)",
    ],
    "em_data_estimated": [
        "Data estimated",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a daily Lithuania modeling dataset by joining Nord Pool, Electricity Maps, and gov-lt data."
    )
    parser.add_argument(
        "--join",
        choices=["inner", "outer"],
        default="inner",
        help="Join strategy across sources. Default: inner",
    )
    parser.add_argument(
        "--start-date",
        type=parse_date,
        default=None,
        help="Optional lower date bound in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end-date",
        type=parse_date,
        default=None,
        help="Optional upper date bound in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path. Defaults to data_processed/model_daily_lt.csv",
    )
    return parser.parse_args()


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def parse_float(value: str) -> float:
    return float(str(value).replace(",", "."))


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def discover_single_file(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched {pattern} in {directory}")
    return matches[-1]


def discover_many_files(directory: Path, pattern: str) -> list[Path]:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched {pattern} in {directory}")
    return matches


def resolve_column(row: dict[str, str], candidates: list[str], path: Path) -> str:
    for candidate in candidates:
        if candidate in row:
            return candidate
    raise KeyError(f"Missing expected column candidates {candidates!r} in {path}")


def read_electricitymaps_daily(path: Path) -> dict[str, dict[str, object]]:
    rows_by_date: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            day = datetime.fromisoformat(row["Datetime (UTC)"]).date().isoformat()
            if day in rows_by_date:
                raise ValueError(f"Duplicate Electricity Maps date {day} in {path}")

            mapped = {}
            for target_name, candidates in ELECTRICITYMAPS_COLUMNS.items():
                source_name = resolve_column(row, candidates, path)
                if target_name == "em_data_estimated":
                    mapped[target_name] = row[source_name].strip().lower() == "true"
                else:
                    mapped[target_name] = parse_float(row[source_name])
            rows_by_date[day] = mapped
    return rows_by_date


def read_nordpool_daily(paths: list[Path]) -> dict[str, dict[str, object]]:
    rows_by_date: dict[str, dict[str, object]] = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                day = row["delivery_date"]
                if day in rows_by_date:
                    raise ValueError(f"Duplicate Nord Pool date {day} across files")
                rows_by_date[day] = {
                    "nordpool_price_eur_mwh_daily_avg": parse_float(row["price"]),
                    "nordpool_currency": row["currency"],
                }
    return rows_by_date


def aggregate_gov_hourly(path: Path, feature_name: str) -> dict[str, dict[str, float]]:
    daily_values: dict[str, list[float]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            day = datetime.strptime(row["utc"], "%Y-%m-%d %H:%M:%S").date().isoformat()
            daily_values[day].append(parse_float(row["value"]))

    aggregated: dict[str, dict[str, float]] = {}
    for day, values in daily_values.items():
        aggregated[day] = {
            feature_name: sum(values) / len(values),
        }
    return aggregated


def merge_feature_maps(feature_maps: list[dict[str, dict[str, object]]], join_strategy: str) -> list[str]:
    date_sets = [set(feature_map) for feature_map in feature_maps]
    if join_strategy == "inner":
        merged_dates = set.intersection(*date_sets)
    else:
        merged_dates = set.union(*date_sets)
    return sorted(merged_dates)


def within_bounds(day: str, start_date: date | None, end_date: date | None) -> bool:
    current = date.fromisoformat(day)
    if start_date and current < start_date:
        return False
    if end_date and current > end_date:
        return False
    return True


def build_rows(
    dates: list[str],
    feature_maps: list[dict[str, dict[str, object]]],
    start_date: date | None,
    end_date: date | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for day in dates:
        if not within_bounds(day, start_date, end_date):
            continue

        row: dict[str, object] = {"date": day}
        for feature_map in feature_maps:
            row.update(feature_map.get(day, {}))
        rows.append(row)
    return rows


def write_csv(output_path: Path, rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "date",
        "nordpool_price_eur_mwh_daily_avg",
        "nordpool_currency",
        "em_carbon_intensity_direct_gco2eq_kwh",
        "em_carbon_intensity_lifecycle_gco2eq_kwh",
        "em_carbon_free_energy_pct",
        "em_renewable_energy_pct",
        "em_data_estimated",
        "gov_generation_solar_mean",
        "gov_generation_hydro_mean",
        "gov_generation_wind_mean",
        "gov_generation_total_mean",
        "gov_consumption_mean",
        "gov_grid_consumption_mean",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    root = repo_root()

    electricitymaps_file = discover_single_file(root / "data_raw" / "electricitymaps", ELECTRICITYMAPS_PATTERN)
    nordpool_files = discover_many_files(root / "data_raw" / "nordpool", NORDPOOL_PATTERN)

    feature_maps: list[dict[str, dict[str, object]]] = [
        read_nordpool_daily(nordpool_files),
        read_electricitymaps_daily(electricitymaps_file),
    ]

    gov_root = root / "data_raw" / "gov-lt"
    for relative_path, feature_name in GOV_FEATURES.items():
        feature_maps.append(aggregate_gov_hourly(gov_root / relative_path, feature_name))

    dates = merge_feature_maps(feature_maps, args.join)
    rows = build_rows(
        dates=dates,
        feature_maps=feature_maps,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    if not rows:
        raise RuntimeError("No rows produced for the selected join strategy and date range")

    output_path = args.output or (root / "data_processed" / "model_daily_lt.csv")
    write_csv(output_path, rows)

    print(f"Wrote {len(rows)} rows to {output_path}")
    print(f"First date: {rows[0]['date']}")
    print(f"Last date: {rows[-1]['date']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
