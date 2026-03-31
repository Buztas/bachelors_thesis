from __future__ import annotations

import json
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading Lithuania hourly master builder. "
        "Install with: python -m pip install pandas\n"
        f"Original error: {exc}"
    ) from exc


START_TS = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
END_TS = pd.Timestamp("2025-12-31 23:00:00", tz="UTC")
LT_ISO3 = "LTU"
LT_CODE = "LT"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def hourly_skeleton() -> pd.DataFrame:
    return pd.DataFrame({"timestamp_utc": pd.date_range(START_TS, END_TS, freq="h", tz="UTC")})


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


def restrict_to_window(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    return df[(df[timestamp_col] >= START_TS) & (df[timestamp_col] <= END_TS)].copy()


def first_non_null(series: pd.Series) -> object:
    non_null = series.dropna()
    if non_null.empty:
        return pd.NA
    return non_null.iloc[0]


def load_lt_electricitymaps_snapshot_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    direct_col = find_existing_column(
        list(df.columns),
        [
            "Carbon intensity gCO\u2082eq/kWh (direct)",
            "Carbon intensity gCOâ‚‚eq/kWh (direct)",
            "Carbon intensity gCOÃ¢â€šâ€šeq/kWh (direct)",
            "Carbon intensity gCOÃƒÂ¢Ã¢â‚¬Å¡Ã¢â‚¬Å¡eq/kWh (direct)",
        ],
    )
    lifecycle_col = find_existing_column(
        list(df.columns),
        [
            "Carbon intensity gCO\u2082eq/kWh (Life cycle)",
            "Carbon intensity gCOâ‚‚eq/kWh (Life cycle)",
            "Carbon intensity gCOÃ¢â€šâ€šeq/kWh (Life cycle)",
            "Carbon intensity gCOÃƒÂ¢Ã¢â‚¬Å¡Ã¢â‚¬Å¡eq/kWh (Life cycle)",
        ],
    )

    df["timestamp_utc"] = pd.to_datetime(df["Datetime (UTC)"], utc=True, errors="coerce").dt.floor("h")
    df["em_snapshot_carbon_direct_gco2eq_kwh"] = pd.to_numeric(df[direct_col], errors="coerce")
    df["em_snapshot_lifecycle_gco2eq_kwh"] = pd.to_numeric(df[lifecycle_col], errors="coerce")
    df["em_snapshot_carbon_free_energy_pct"] = pd.to_numeric(
        df["Carbon-free energy percentage (CFE%)"], errors="coerce"
    )
    df["em_snapshot_renewable_energy_pct"] = pd.to_numeric(
        df["Renewable energy percentage (RE%)"], errors="coerce"
    )
    df["em_snapshot_data_estimated"] = (
        df["Data estimated"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    )
    df["em_snapshot_data_source"] = df.get("Data source", pd.Series(index=df.index, dtype="object"))
    df["em_snapshot_estimation_method"] = df.get(
        "Data estimation method",
        pd.Series(index=df.index, dtype="object"),
    )

    grouped = (
        df.groupby("timestamp_utc", dropna=True)
        .agg(
            em_snapshot_carbon_direct_gco2eq_kwh=("em_snapshot_carbon_direct_gco2eq_kwh", "mean"),
            em_snapshot_lifecycle_gco2eq_kwh=("em_snapshot_lifecycle_gco2eq_kwh", "mean"),
            em_snapshot_carbon_free_energy_pct=("em_snapshot_carbon_free_energy_pct", "mean"),
            em_snapshot_renewable_energy_pct=("em_snapshot_renewable_energy_pct", "mean"),
            em_snapshot_data_estimated=("em_snapshot_data_estimated", "max"),
            em_snapshot_data_source=("em_snapshot_data_source", first_non_null),
            em_snapshot_estimation_method=("em_snapshot_estimation_method", first_non_null),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def load_lt_electricitymaps_api_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce").dt.floor("h")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["is_estimated"] = (
        df["is_estimated"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    )

    grouped = (
        df.groupby("timestamp_utc", dropna=True)
        .agg(
            em_api_carbon_direct_gco2eq_kwh=("value", "mean"),
            em_api_is_estimated=("is_estimated", "max"),
            em_api_estimation_method=("estimation_method", first_non_null),
            em_api_emission_factor_type=("emission_factor_type", first_non_null),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def build_target(snapshot_df: pd.DataFrame, api_df: pd.DataFrame) -> pd.DataFrame:
    target = hourly_skeleton()
    target = target.merge(snapshot_df, on="timestamp_utc", how="left")
    target = target.merge(api_df, on="timestamp_utc", how="left")

    target["carbon_intensity_target_gco2eq_kwh"] = target["em_snapshot_carbon_direct_gco2eq_kwh"].combine_first(
        target["em_api_carbon_direct_gco2eq_kwh"]
    )
    target["carbon_target_source"] = pd.NA
    target.loc[target["em_snapshot_carbon_direct_gco2eq_kwh"].notna(), "carbon_target_source"] = (
        "electricitymaps_snapshot_hourly"
    )
    target.loc[
        target["em_snapshot_carbon_direct_gco2eq_kwh"].isna() & target["em_api_carbon_direct_gco2eq_kwh"].notna(),
        "carbon_target_source",
    ] = "electricitymaps_api_hourly"

    target["carbon_target_flag_raw"] = pd.NA
    target.loc[target["carbon_target_source"].eq("electricitymaps_snapshot_hourly"), "carbon_target_flag_raw"] = (
        target["em_snapshot_data_estimated"].astype("string")
    )
    target.loc[target["carbon_target_source"].eq("electricitymaps_api_hourly"), "carbon_target_flag_raw"] = (
        target["em_api_estimation_method"]
    )

    target["carbon_target_quality"] = pd.NA
    target.loc[target["carbon_target_source"].eq("electricitymaps_snapshot_hourly"), "carbon_target_quality"] = (
        "snapshot_export"
    )
    target.loc[target["carbon_target_source"].eq("electricitymaps_api_hourly"), "carbon_target_quality"] = (
        target["em_api_estimation_method"].fillna("api_hourly")
    )

    target["is_electricitymaps_target"] = target["carbon_target_source"].notna()
    target["is_sandbox_target"] = target["carbon_target_quality"].eq("SANDBOX_MODE_DATA")
    target["target_is_estimated"] = target["em_snapshot_data_estimated"].combine_first(target["em_api_is_estimated"])
    return target.sort_values("timestamp_utc").reset_index(drop=True)


def load_ember_price_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO3 Code"] == LT_ISO3].copy()
    df["timestamp_utc"] = pd.to_datetime(df["Datetime (UTC)"], utc=True, errors="coerce").dt.floor("h")
    df["Price (EUR/MWhe)"] = pd.to_numeric(df["Price (EUR/MWhe)"], errors="coerce")

    grouped = (
        df.groupby("timestamp_utc", dropna=True)
        .agg(
            price_hourly_eur_mwhe=("Price (EUR/MWhe)", "mean"),
            price_obs=("Price (EUR/MWhe)", "count"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def load_legacy_lt_timeseries_hourly(path: Path) -> pd.DataFrame:
    usecols = [
        "utc_timestamp",
        "LT_load_actual_entsoe_transparency",
        "LT_load_forecast_entsoe_transparency",
        "LT_solar_generation_actual",
        "LT_wind_onshore_generation_actual",
    ]
    df = pd.read_csv(path, usecols=usecols)
    df["timestamp_utc"] = pd.to_datetime(df["utc_timestamp"], utc=True, errors="coerce").dt.floor("h")
    df["legacy_load_actual_mw"] = pd.to_numeric(df["LT_load_actual_entsoe_transparency"], errors="coerce")
    df["legacy_load_forecast_mw"] = pd.to_numeric(df["LT_load_forecast_entsoe_transparency"], errors="coerce")
    df["legacy_lt_solar_generation_mw"] = pd.to_numeric(df["LT_solar_generation_actual"], errors="coerce")
    df["legacy_lt_wind_generation_mw"] = pd.to_numeric(df["LT_wind_onshore_generation_actual"], errors="coerce")

    grouped = (
        df.groupby("timestamp_utc", dropna=True)
        .agg(
            legacy_load_actual_mw=("legacy_load_actual_mw", "mean"),
            legacy_load_forecast_mw=("legacy_load_forecast_mw", "mean"),
            legacy_lt_solar_generation_mw=("legacy_lt_solar_generation_mw", "mean"),
            legacy_lt_wind_generation_mw=("legacy_lt_wind_generation_mw", "mean"),
            legacy_hourly_obs=("legacy_load_actual_mw", "count"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def load_entsoe_lt_load_hourly(directory: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(directory.glob("monthly_hourly_load_values_*.csv")):
        delimiter = detect_delimiter(path)
        df = pd.read_csv(path, sep=delimiter, usecols=["DateUTC", "CountryCode", "Value"])
        df = df[df["CountryCode"] == LT_CODE].copy()
        if df.empty:
            continue

        df["timestamp_utc"] = pd.to_datetime(df["DateUTC"], format="%d-%m-%Y %H:%M", utc=True, errors="coerce").dt.floor("h")
        df["entsoe_load_actual_mw"] = pd.to_numeric(df["Value"], errors="coerce")
        frames.append(df[["timestamp_utc", "entsoe_load_actual_mw"]])

    if not frames:
        return pd.DataFrame(columns=["timestamp_utc", "entsoe_load_actual_mw", "entsoe_load_actual_hourly_obs"])

    combined = pd.concat(frames, ignore_index=True)
    grouped = (
        combined.groupby("timestamp_utc", dropna=True)
        .agg(
            entsoe_load_actual_mw=("entsoe_load_actual_mw", "mean"),
            entsoe_load_actual_hourly_obs=("entsoe_load_actual_mw", "count"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def combine_load_features(legacy_df: pd.DataFrame, entsoe_df: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(legacy_df, entsoe_df, on="timestamp_utc", how="outer")
    merged["load_actual_mw"] = merged["entsoe_load_actual_mw"].combine_first(merged["legacy_load_actual_mw"])
    merged["load_actual_hourly_obs"] = merged["entsoe_load_actual_hourly_obs"].combine_first(merged["legacy_hourly_obs"])
    merged["load_actual_source"] = pd.NA
    merged.loc[merged["entsoe_load_actual_mw"].notna(), "load_actual_source"] = "entsoe_load_values"
    merged.loc[
        merged["entsoe_load_actual_mw"].isna() & merged["legacy_load_actual_mw"].notna(),
        "load_actual_source",
    ] = "legacy_timeseries"
    return merged.sort_values("timestamp_utc").reset_index(drop=True)


def load_gov_hourly(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp_utc"] = pd.to_datetime(df["utc"], utc=True, errors="coerce").dt.floor("h")
    df[f"{prefix}_mw"] = pd.to_numeric(df["value"], errors="coerce")
    grouped = (
        df.groupby("timestamp_utc", dropna=True)
        .agg(
            **{
                f"{prefix}_mw": (f"{prefix}_mw", "mean"),
                f"{prefix}_hourly_obs": (f"{prefix}_mw", "count"),
            }
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["date"] = enriched["timestamp_utc"].dt.strftime("%Y-%m-%d")
    enriched["hour"] = enriched["timestamp_utc"].dt.hour
    enriched["year"] = enriched["timestamp_utc"].dt.year
    enriched["month"] = enriched["timestamp_utc"].dt.month
    enriched["day"] = enriched["timestamp_utc"].dt.day
    enriched["day_of_week"] = enriched["timestamp_utc"].dt.dayofweek
    enriched["day_of_year"] = enriched["timestamp_utc"].dt.dayofyear
    enriched["is_weekend"] = enriched["day_of_week"].isin([5, 6])
    return enriched


def build_report(df: pd.DataFrame) -> dict[str, object]:
    important_columns = [
        "carbon_intensity_target_gco2eq_kwh",
        "price_hourly_eur_mwhe",
        "load_actual_mw",
        "gov_generation_total_mw",
        "gov_consumption_mw",
    ]
    report = {
        "rows": int(len(df)),
        "expected_rows": int(len(pd.date_range(START_TS, END_TS, freq="h", tz="UTC"))),
        "first_timestamp_utc": df["timestamp_utc"].min().isoformat(),
        "last_timestamp_utc": df["timestamp_utc"].max().isoformat(),
        "carbon_source_counts": {
            str(key): int(value) for key, value in df["carbon_target_source"].value_counts(dropna=False).items()
        },
        "missingness_share": {
            column: float(df[column].isna().mean())
            for column in important_columns
            if column in df.columns
        },
        "sandbox_target_share": float(df["is_sandbox_target"].fillna(False).mean()),
        "sandbox_target_hour_count": int(df["is_sandbox_target"].fillna(False).sum()),
    }
    if report["sandbox_target_hour_count"] > 0:
        report["warning"] = (
            "Electricity Maps API-backed hourly target rows are flagged as SANDBOX_MODE_DATA. "
            "Treat those hours as non-production/demo unless you re-fetch with a real historical data entitlement."
        )
    return report


def main() -> int:
    root = repo_root()
    lt_root = root / "LT"

    snapshot = load_lt_electricitymaps_snapshot_hourly(
        lt_root / "data_raw" / "electricitymaps" / "snapshots_2026-02-10_LT-2025-hourly.csv"
    )
    api = load_lt_electricitymaps_api_hourly(
        lt_root / "data_raw" / "electricitymaps_api" / "carbon_intensity_LT_hourly_2017-01-01_2025-12-31.csv"
    )
    target = build_target(snapshot, api)

    price = load_ember_price_hourly(root / "General" / "ember-prices" / "Lithuania.csv")
    legacy = load_legacy_lt_timeseries_hourly(lt_root / "data_raw" / "2020-data" / "time_series_60min_singleindex.csv")
    entsoe = load_entsoe_lt_load_hourly(root / "General" / "entsoe-load-values")
    load_features = combine_load_features(legacy, entsoe)

    gov_root = lt_root / "data_raw" / "gov-lt"
    feature_frames = [
        price,
        load_features,
        load_gov_hourly(gov_root / "gamyba" / "gamyba-102-saules.csv", "gov_generation_solar"),
        load_gov_hourly(gov_root / "gamyba" / "gamyba-105-hidroelektriniu.csv", "gov_generation_hydro"),
        load_gov_hourly(gov_root / "gamyba" / "gamyba-106-vejo.csv", "gov_generation_wind"),
        load_gov_hourly(gov_root / "gamyba" / "gamyba-107-elektros.csv", "gov_generation_total"),
        load_gov_hourly(gov_root / "vartojimas" / "vartojimas-203.csv", "gov_consumption"),
        load_gov_hourly(
            gov_root / "vartojimas" / "suvartojimas-is-perdavimo-tinklo-1103.csv",
            "gov_grid_consumption",
        ),
    ]

    master = target.copy()
    for frame in feature_frames:
        master = master.merge(frame, on="timestamp_utc", how="left")

    master = add_calendar_columns(master)
    master = master.sort_values("timestamp_utc").reset_index(drop=True)

    report = build_report(master)
    output_dir = lt_root / "data_processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "master_lt_hourly_2015_2025.csv"
    report_path = output_dir / "master_lt_hourly_2015_2025_report.json"

    master_to_save = master.copy()
    master_to_save["timestamp_utc"] = master_to_save["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    master_to_save.to_csv(output_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {len(master)} rows to {output_path}")
    if "warning" in report:
        print(f"WARNING: {report['warning']}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
