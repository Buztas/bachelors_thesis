from __future__ import annotations

import json
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading UK hourly master builder. "
        "Install with: python -m pip install pandas\n"
        f"Original error: {exc}"
    ) from exc


START_TS = pd.Timestamp("2015-01-01 00:00:00")
END_TS = pd.Timestamp("2025-12-31 23:00:00")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def restrict_to_window(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    return df[(df[timestamp_col] >= START_TS) & (df[timestamp_col] <= END_TS)].copy()


def load_ember_price_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO3 Code"] == "GBR"].copy()
    df["timestamp_utc"] = pd.to_datetime(df["Datetime (UTC)"], errors="coerce").dt.floor("h")
    df["Price (EUR/MWhe)"] = pd.to_numeric(df["Price (EUR/MWhe)"], errors="coerce")
    grouped = (
        df.groupby("timestamp_utc")
        .agg(
            price_hourly_eur_mwhe=("Price (EUR/MWhe)", "mean"),
            price_obs=("Price (EUR/MWhe)", "count"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def load_gb_carbon_api_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp_utc"] = pd.to_datetime(df["datetime"], errors="coerce").dt.floor("h")
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    df["forecast"] = pd.to_numeric(df["forecast"], errors="coerce")
    grouped = (
        df.groupby("timestamp_utc")
        .agg(
            gb_api_carbon_actual_gco2_kwh=("actual", "mean"),
            gb_api_carbon_forecast_gco2_kwh=("forecast", "mean"),
            gb_api_halfhour_obs=("actual", "count"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def load_ckan_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp_utc"] = pd.to_datetime(df["DATETIME"], errors="coerce").dt.floor("h")

    numeric_cols = [
        "GAS",
        "COAL",
        "NUCLEAR",
        "WIND",
        "WIND_EMB",
        "HYDRO",
        "IMPORTS",
        "BIOMASS",
        "OTHER",
        "SOLAR",
        "STORAGE",
        "GENERATION",
        "CARBON_INTENSITY",
        "LOW_CARBON",
        "ZERO_CARBON",
        "RENEWABLE",
        "FOSSIL",
        "GAS_perc",
        "COAL_perc",
        "NUCLEAR_perc",
        "WIND_perc",
        "WIND_EMB_perc",
        "HYDRO_perc",
        "IMPORTS_perc",
        "BIOMASS_perc",
        "OTHER_perc",
        "SOLAR_perc",
        "STORAGE_perc",
        "LOW_CARBON_perc",
        "ZERO_CARBON_perc",
        "RENEWABLE_perc",
        "FOSSIL_perc",
    ]
    for column in numeric_cols:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    grouped = (
        df.groupby("timestamp_utc")
        .agg(
            uk_ckan_carbon_intensity_gco2_kwh=("CARBON_INTENSITY", "mean"),
            uk_generation_mw=("GENERATION", "mean"),
            uk_gas_mw=("GAS", "mean"),
            uk_coal_mw=("COAL", "mean"),
            uk_nuclear_mw=("NUCLEAR", "mean"),
            uk_wind_mw=("WIND", "mean"),
            uk_wind_emb_mw=("WIND_EMB", "mean"),
            uk_hydro_mw=("HYDRO", "mean"),
            uk_imports_mw=("IMPORTS", "mean"),
            uk_biomass_mw=("BIOMASS", "mean"),
            uk_other_mw=("OTHER", "mean"),
            uk_solar_mw=("SOLAR", "mean"),
            uk_storage_mw=("STORAGE", "mean"),
            uk_low_carbon_mw=("LOW_CARBON", "mean"),
            uk_zero_carbon_mw=("ZERO_CARBON", "mean"),
            uk_renewable_mw=("RENEWABLE", "mean"),
            uk_fossil_mw=("FOSSIL", "mean"),
            uk_gas_pct=("GAS_perc", "mean"),
            uk_coal_pct=("COAL_perc", "mean"),
            uk_nuclear_pct=("NUCLEAR_perc", "mean"),
            uk_wind_pct=("WIND_perc", "mean"),
            uk_wind_emb_pct=("WIND_EMB_perc", "mean"),
            uk_hydro_pct=("HYDRO_perc", "mean"),
            uk_imports_pct=("IMPORTS_perc", "mean"),
            uk_biomass_pct=("BIOMASS_perc", "mean"),
            uk_other_pct=("OTHER_perc", "mean"),
            uk_solar_pct=("SOLAR_perc", "mean"),
            uk_storage_pct=("STORAGE_perc", "mean"),
            uk_low_carbon_pct=("LOW_CARBON_perc", "mean"),
            uk_zero_carbon_pct=("ZERO_CARBON_perc", "mean"),
            uk_renewable_pct=("RENEWABLE_perc", "mean"),
            uk_fossil_pct=("FOSSIL_perc", "mean"),
            uk_halfhour_obs=("CARBON_INTENSITY", "count"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def build_target(ckan: pd.DataFrame, gb_api: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        ckan[["timestamp_utc", "uk_ckan_carbon_intensity_gco2_kwh"]],
        gb_api[["timestamp_utc", "gb_api_carbon_actual_gco2_kwh"]],
        on="timestamp_utc",
        how="outer",
    )
    merged["carbon_intensity_target_gco2eq_kwh"] = merged["gb_api_carbon_actual_gco2_kwh"].combine_first(
        merged["uk_ckan_carbon_intensity_gco2_kwh"]
    )
    merged["carbon_target_source"] = merged["timestamp_utc"].isin(set(gb_api["timestamp_utc"])).map(
        {True: "gb_carbon_intensity_api", False: "df_fuel_ckan"}
    )
    merged.loc[
        ~merged["timestamp_utc"].isin(set(gb_api["timestamp_utc"])) & merged["timestamp_utc"].isin(set(ckan["timestamp_utc"])),
        "carbon_target_source",
    ] = "df_fuel_ckan"
    merged["is_gb_carbon_api_target"] = merged["carbon_target_source"].eq("gb_carbon_intensity_api")
    merged = merged.drop(columns=["gb_api_carbon_actual_gco2_kwh", "uk_ckan_carbon_intensity_gco2_kwh"])
    return merged.sort_values("timestamp_utc").reset_index(drop=True)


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
        "uk_generation_mw",
        "uk_gas_mw",
        "uk_wind_mw",
    ]
    return {
        "rows": int(len(df)),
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
    }


def main() -> int:
    root = repo_root()
    ckan = load_ckan_hourly(root / "UK" / "data_raw" / "df_fuel_ckan.csv")
    gb_api = load_gb_carbon_api_hourly(root / "UK" / "data_raw" / "gb_carbon_intensity.csv")
    price = load_ember_price_hourly(root / "General" / "ember-prices" / "United Kingdom.csv")

    target = build_target(ckan, gb_api)
    master = add_calendar_columns(target)
    master = master.merge(price, on="timestamp_utc", how="left")
    master = master.merge(ckan, on="timestamp_utc", how="left")
    master = master.merge(gb_api, on="timestamp_utc", how="left")
    master = master.sort_values("timestamp_utc").reset_index(drop=True)

    report = build_report(master)
    output_dir = root / "UK" / "data_processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "master_uk_hourly_2015_2025.csv"
    report_path = output_dir / "master_uk_hourly_2015_2025_report.json"

    master_to_save = master.copy()
    master_to_save["timestamp_utc"] = master_to_save["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    master_to_save.to_csv(output_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {len(master)} rows to {output_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
