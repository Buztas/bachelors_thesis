from __future__ import annotations

import json
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading master dataset builder. "
        "Install with: python -m pip install pandas openpyxl\n"
        f"Original error: {exc}"
    ) from exc


ECON_LT_ISO = "LTU"
LOAD_LT_CODE = "LT"
EMBER_LT_ISO = "LTU"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_existing_column(columns: list[str], candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise KeyError(f"Could not find any of the expected columns: {candidates}")


def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        header = handle.readline()

    delimiter_scores = {
        "\t": header.count("\t"),
        ";": header.count(";"),
        ",": header.count(","),
    }
    return max(delimiter_scores, key=delimiter_scores.get)


def load_econ_carbon_target(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO"] == ECON_LT_ISO].copy()
    df["date"] = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d")
    df["carbon_intensity_target_gco2eq_kwh"] = pd.to_numeric(df["Value"], errors="coerce")
    df["carbon_target_source"] = "econ_powerci"
    df["carbon_target_flag_raw"] = df["FLAG"].astype(str)
    return df[
        [
            "date",
            "carbon_intensity_target_gco2eq_kwh",
            "carbon_target_source",
            "carbon_target_flag_raw",
        ]
    ].sort_values("date")


def load_electricitymaps_daily_target(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    direct_col = find_existing_column(
        list(df.columns),
        [
            "Carbon intensity gCO\u2082eq/kWh (direct)",
            "Carbon intensity gCOâ‚‚eq/kWh (direct)",
            "Carbon intensity gCOÃ¢â€šâ€šeq/kWh (direct)",
        ],
    )
    lifecycle_col = find_existing_column(
        list(df.columns),
        [
            "Carbon intensity gCO\u2082eq/kWh (Life cycle)",
            "Carbon intensity gCOâ‚‚eq/kWh (Life cycle)",
            "Carbon intensity gCOÃ¢â€šâ€šeq/kWh (Life cycle)",
        ],
    )
    cfe_col = "Carbon-free energy percentage (CFE%)"
    re_col = "Renewable energy percentage (RE%)"
    estimated_col = "Data estimated"

    df["date"] = pd.to_datetime(df["Datetime (UTC)"]).dt.normalize()
    df["carbon_intensity_target_gco2eq_kwh"] = pd.to_numeric(df[direct_col], errors="coerce")
    df["em_lifecycle_carbon_intensity_gco2eq_kwh"] = pd.to_numeric(df[lifecycle_col], errors="coerce")
    df["em_carbon_free_energy_pct"] = pd.to_numeric(df[cfe_col], errors="coerce")
    df["em_renewable_energy_pct"] = pd.to_numeric(df[re_col], errors="coerce")
    df["em_data_estimated"] = (
        df[estimated_col].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    )
    df["carbon_target_source"] = "electricitymaps"
    df["carbon_target_flag_raw"] = df[estimated_col].astype(str)

    return df[
        [
            "date",
            "carbon_intensity_target_gco2eq_kwh",
            "carbon_target_source",
            "carbon_target_flag_raw",
            "em_lifecycle_carbon_intensity_gco2eq_kwh",
            "em_carbon_free_energy_pct",
            "em_renewable_energy_pct",
            "em_data_estimated",
        ]
    ].sort_values("date")


def build_carbon_target(root: Path) -> pd.DataFrame:
    econ = load_econ_carbon_target(root / "data_raw" / "Econ" / "ECON-PowerCI_2015_2024.csv")
    em = load_electricitymaps_daily_target(
        root / "data_raw" / "electricitymaps" / "snapshots_2026-02-10_LT-2025-daily.csv"
    )

    combined = pd.concat([econ, em], ignore_index=True, sort=False)
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    combined["is_electricitymaps_target"] = combined["carbon_target_source"].eq("electricitymaps")
    return combined


def load_ember_price_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO3 Code"] == EMBER_LT_ISO].copy()
    df["date"] = pd.to_datetime(df["Datetime (UTC)"]).dt.normalize()
    df["Price (EUR/MWhe)"] = pd.to_numeric(df["Price (EUR/MWhe)"], errors="coerce")

    grouped = df.groupby("date")["Price (EUR/MWhe)"].agg(["mean", "min", "max", "std", "count"]).reset_index()
    grouped = grouped.rename(
        columns={
            "mean": "price_daily_mean_eur_mwhe",
            "min": "price_daily_min_eur_mwhe",
            "max": "price_daily_max_eur_mwhe",
            "std": "price_daily_std_eur_mwhe",
            "count": "price_daily_hourly_obs",
        }
    )
    return grouped.sort_values("date")


def load_legacy_lt_timeseries_daily(path: Path) -> pd.DataFrame:
    usecols = [
        "utc_timestamp",
        "LT_load_actual_entsoe_transparency",
        "LT_load_forecast_entsoe_transparency",
        "LT_solar_generation_actual",
        "LT_wind_onshore_generation_actual",
    ]
    df = pd.read_csv(path, usecols=usecols)
    df["date"] = pd.to_datetime(df["utc_timestamp"], utc=True).dt.tz_localize(None).dt.normalize()
    numeric_cols = [column for column in usecols if column != "utc_timestamp"]
    for column in numeric_cols:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    grouped = (
        df.groupby("date")
        .agg(
            legacy_load_actual_daily_mean=("LT_load_actual_entsoe_transparency", "mean"),
            legacy_load_actual_daily_min=("LT_load_actual_entsoe_transparency", "min"),
            legacy_load_actual_daily_max=("LT_load_actual_entsoe_transparency", "max"),
            legacy_load_forecast_daily_mean=("LT_load_forecast_entsoe_transparency", "mean"),
            legacy_load_forecast_daily_min=("LT_load_forecast_entsoe_transparency", "min"),
            legacy_load_forecast_daily_max=("LT_load_forecast_entsoe_transparency", "max"),
            legacy_lt_solar_generation_daily_mean=("LT_solar_generation_actual", "mean"),
            legacy_lt_solar_generation_daily_min=("LT_solar_generation_actual", "min"),
            legacy_lt_solar_generation_daily_max=("LT_solar_generation_actual", "max"),
            legacy_lt_wind_generation_daily_mean=("LT_wind_onshore_generation_actual", "mean"),
            legacy_lt_wind_generation_daily_min=("LT_wind_onshore_generation_actual", "min"),
            legacy_lt_wind_generation_daily_max=("LT_wind_onshore_generation_actual", "max"),
            legacy_hourly_obs=("LT_load_actual_entsoe_transparency", "count"),
        )
        .reset_index()
    )
    return grouped.sort_values("date")


def load_entsoe_lt_load_daily(directory: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(directory.glob("monthly_hourly_load_values_*.csv")):
        delimiter = detect_delimiter(path)
        df = pd.read_csv(path, sep=delimiter, usecols=["DateUTC", "CountryCode", "Value"])
        df = df[df["CountryCode"] == LOAD_LT_CODE].copy()
        if df.empty:
            continue

        df["date"] = pd.to_datetime(df["DateUTC"], format="%d-%m-%Y %H:%M", errors="coerce").dt.normalize()
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        frames.append(df[["date", "Value"]])

    if not frames:
        return pd.DataFrame(columns=["date", "entsoe_load_actual_daily_mean"])

    combined = pd.concat(frames, ignore_index=True)
    grouped = (
        combined.groupby("date")
        .agg(
            entsoe_load_actual_daily_mean=("Value", "mean"),
            entsoe_load_actual_daily_min=("Value", "min"),
            entsoe_load_actual_daily_max=("Value", "max"),
            entsoe_load_actual_hourly_obs=("Value", "count"),
        )
        .reset_index()
    )
    return grouped.sort_values("date")


def combine_load_features(legacy_df: pd.DataFrame, entsoe_df: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(legacy_df, entsoe_df, on="date", how="outer")

    merged["load_actual_daily_mean"] = merged["entsoe_load_actual_daily_mean"].combine_first(
        merged["legacy_load_actual_daily_mean"]
    )
    merged["load_actual_daily_min"] = merged["entsoe_load_actual_daily_min"].combine_first(
        merged["legacy_load_actual_daily_min"]
    )
    merged["load_actual_daily_max"] = merged["entsoe_load_actual_daily_max"].combine_first(
        merged["legacy_load_actual_daily_max"]
    )
    merged["load_actual_hourly_obs"] = merged["entsoe_load_actual_hourly_obs"].combine_first(
        merged["legacy_hourly_obs"]
    )
    merged["load_actual_source"] = merged["entsoe_load_actual_daily_mean"].notna().map(
        {True: "entsoe_load_values", False: "legacy_timeseries"}
    )
    merged.loc[merged["load_actual_daily_mean"].isna(), "load_actual_source"] = pd.NA
    return merged.sort_values("date")


def aggregate_gov_daily(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["utc"]).dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    grouped = (
        df.groupby("date")
        .agg(
            **{
                f"{prefix}_daily_mean": ("value", "mean"),
                f"{prefix}_daily_min": ("value", "min"),
                f"{prefix}_daily_max": ("value", "max"),
                f"{prefix}_hourly_obs": ("value", "count"),
            }
        )
        .reset_index()
    )
    return grouped.sort_values("date")


def add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["year"] = enriched["date"].dt.year
    enriched["month"] = enriched["date"].dt.month
    enriched["day"] = enriched["date"].dt.day
    enriched["day_of_week"] = enriched["date"].dt.dayofweek
    enriched["day_of_year"] = enriched["date"].dt.dayofyear
    enriched["is_weekend"] = enriched["day_of_week"].isin([5, 6])
    return enriched


def build_master_dataset(root: Path) -> pd.DataFrame:
    target = build_carbon_target(root)
    target = add_calendar_columns(target)

    ember_price = load_ember_price_daily(root / "data_raw" / "ember-prices" / "Lithuania.csv")
    legacy = load_legacy_lt_timeseries_daily(root / "data_raw" / "2020-data" / "time_series_60min_singleindex.csv")
    entsoe_load = load_entsoe_lt_load_daily(root / "data_raw" / "entsoe-load-values")
    load_features = combine_load_features(legacy, entsoe_load)

    gov_root = root / "data_raw" / "gov-lt"
    feature_frames = [
        ember_price,
        load_features,
        aggregate_gov_daily(gov_root / "gamyba" / "gamyba-102-saules.csv", "gov_generation_solar"),
        aggregate_gov_daily(gov_root / "gamyba" / "gamyba-105-hidroelektriniu.csv", "gov_generation_hydro"),
        aggregate_gov_daily(gov_root / "gamyba" / "gamyba-106-vejo.csv", "gov_generation_wind"),
        aggregate_gov_daily(gov_root / "gamyba" / "gamyba-107-elektros.csv", "gov_generation_total"),
        aggregate_gov_daily(gov_root / "vartojimas" / "vartojimas-203.csv", "gov_consumption"),
        aggregate_gov_daily(
            gov_root / "vartojimas" / "suvartojimas-is-perdavimo-tinklo-1103.csv",
            "gov_grid_consumption",
        ),
    ]

    master = target.copy()
    for frame in feature_frames:
        master = master.merge(frame, on="date", how="left")

    master = master.sort_values("date").reset_index(drop=True)
    return master


def build_report(df: pd.DataFrame) -> dict[str, object]:
    important_columns = [
        "carbon_intensity_target_gco2eq_kwh",
        "price_daily_mean_eur_mwhe",
        "load_actual_daily_mean",
        "gov_generation_total_daily_mean",
        "gov_consumption_daily_mean",
    ]
    missingness = {
        column: float(df[column].isna().mean())
        for column in important_columns
        if column in df.columns
    }
    return {
        "rows": int(len(df)),
        "first_date": df["date"].min().strftime("%Y-%m-%d"),
        "last_date": df["date"].max().strftime("%Y-%m-%d"),
        "carbon_source_counts": {
            str(key): int(value) for key, value in df["carbon_target_source"].value_counts(dropna=False).items()
        },
        "missingness_share": missingness,
    }


def main() -> int:
    root = repo_root()
    output_dir = root / "data_processed"
    output_path = output_dir / "master_lt_daily_2015_2025.csv"
    report_path = output_dir / "master_lt_daily_2015_2025_report.json"

    master = build_master_dataset(root)
    report = build_report(master)

    output_dir.mkdir(parents=True, exist_ok=True)
    master_to_save = master.copy()
    master_to_save["date"] = master_to_save["date"].dt.strftime("%Y-%m-%d")
    master_to_save.to_csv(output_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {len(master)} rows to {output_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
