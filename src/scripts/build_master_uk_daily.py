from __future__ import annotations

import json
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading UK master dataset builder. "
        "Install with: python -m pip install pandas\n"
        f"Original error: {exc}"
    ) from exc


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_ember_price_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO3 Code"] == "GBR"].copy()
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
    return grouped


def load_uk_carbon_api_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    df["forecast"] = pd.to_numeric(df["forecast"], errors="coerce")
    df["date"] = df["datetime"].dt.normalize()

    grouped = (
        df.groupby("date")
        .agg(
            carbon_intensity_target_gco2eq_kwh=("actual", "mean"),
            gb_carbon_forecast_daily_mean=("forecast", "mean"),
            gb_halfhour_obs=("actual", "count"),
        )
        .reset_index()
    )
    grouped["carbon_target_source"] = "gb_carbon_intensity_api"
    grouped["carbon_target_flag_raw"] = "actual"
    return grouped


def load_uk_ckan_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], errors="coerce")
    df["date"] = df["DATETIME"].dt.normalize()

    absolute_columns = [
        "GAS",
        "COAL",
        "NUCLEAR",
        "WIND",
        "HYDRO",
        "IMPORTS",
        "BIOMASS",
        "OTHER",
        "SOLAR",
        "STORAGE",
        "GENERATION",
        "LOW_CARBON",
        "ZERO_CARBON",
        "RENEWABLE",
        "FOSSIL",
        "CARBON_INTENSITY",
    ]
    percentage_columns = [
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

    for column in absolute_columns + percentage_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    grouped = (
        df.groupby("date")
        .agg(
            uk_ckan_carbon_intensity_daily_mean=("CARBON_INTENSITY", "mean"),
            uk_generation_daily_mean=("GENERATION", "mean"),
            uk_gas_daily_mean=("GAS", "mean"),
            uk_coal_daily_mean=("COAL", "mean"),
            uk_nuclear_daily_mean=("NUCLEAR", "mean"),
            uk_wind_daily_mean=("WIND", "mean"),
            uk_hydro_daily_mean=("HYDRO", "mean"),
            uk_imports_daily_mean=("IMPORTS", "mean"),
            uk_biomass_daily_mean=("BIOMASS", "mean"),
            uk_other_daily_mean=("OTHER", "mean"),
            uk_solar_daily_mean=("SOLAR", "mean"),
            uk_storage_daily_mean=("STORAGE", "mean"),
            uk_low_carbon_daily_mean=("LOW_CARBON", "mean"),
            uk_zero_carbon_daily_mean=("ZERO_CARBON", "mean"),
            uk_renewable_daily_mean=("RENEWABLE", "mean"),
            uk_fossil_daily_mean=("FOSSIL", "mean"),
            uk_gas_pct_daily_mean=("GAS_perc", "mean"),
            uk_coal_pct_daily_mean=("COAL_perc", "mean"),
            uk_nuclear_pct_daily_mean=("NUCLEAR_perc", "mean"),
            uk_wind_pct_daily_mean=("WIND_perc", "mean"),
            uk_hydro_pct_daily_mean=("HYDRO_perc", "mean"),
            uk_imports_pct_daily_mean=("IMPORTS_perc", "mean"),
            uk_biomass_pct_daily_mean=("BIOMASS_perc", "mean"),
            uk_solar_pct_daily_mean=("SOLAR_perc", "mean"),
            uk_storage_pct_daily_mean=("STORAGE_perc", "mean"),
            uk_low_carbon_pct_daily_mean=("LOW_CARBON_perc", "mean"),
            uk_zero_carbon_pct_daily_mean=("ZERO_CARBON_perc", "mean"),
            uk_renewable_pct_daily_mean=("RENEWABLE_perc", "mean"),
            uk_fossil_pct_daily_mean=("FOSSIL_perc", "mean"),
            uk_halfhour_obs=("CARBON_INTENSITY", "count"),
        )
        .reset_index()
    )
    grouped["ckan_target_source"] = "df_fuel_ckan"
    return grouped


def build_carbon_target(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    gb_api = load_uk_carbon_api_daily(root / "UK" / "data_raw" / "gb_carbon_intensity.csv")
    ckan = load_uk_ckan_daily(root / "UK" / "data_raw" / "df_fuel_ckan.csv")

    gb_target = gb_api[["date", "carbon_intensity_target_gco2eq_kwh", "carbon_target_source", "carbon_target_flag_raw"]]
    ckan_target = ckan[["date", "uk_ckan_carbon_intensity_daily_mean"]].rename(
        columns={"uk_ckan_carbon_intensity_daily_mean": "carbon_intensity_target_gco2eq_kwh"}
    )
    ckan_target["carbon_target_source"] = "df_fuel_ckan"
    ckan_target["carbon_target_flag_raw"] = "carbon_intensity"

    combined = pd.concat([ckan_target, gb_target], ignore_index=True, sort=False)
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    combined["is_gb_carbon_api_target"] = combined["carbon_target_source"].eq("gb_carbon_intensity_api")
    return combined, gb_api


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
    carbon_target, gb_api = build_carbon_target(root)
    carbon_target = add_calendar_columns(carbon_target)
    ckan = load_uk_ckan_daily(root / "UK" / "data_raw" / "df_fuel_ckan.csv")
    price = load_ember_price_daily(root / "General" / "ember-prices" / "United Kingdom.csv")

    gb_aux = gb_api.drop(columns=["carbon_intensity_target_gco2eq_kwh", "carbon_target_source", "carbon_target_flag_raw"])

    master = carbon_target.merge(price, on="date", how="left")
    master = master.merge(ckan, on="date", how="left")
    master = master.merge(gb_aux, on="date", how="left")
    master = master.sort_values("date").reset_index(drop=True)
    return master


def build_report(df: pd.DataFrame) -> dict[str, object]:
    important_columns = [
        "carbon_intensity_target_gco2eq_kwh",
        "price_daily_mean_eur_mwhe",
        "uk_generation_daily_mean",
        "uk_gas_daily_mean",
        "uk_wind_daily_mean",
    ]
    return {
        "rows": int(len(df)),
        "first_date": df["date"].min().strftime("%Y-%m-%d"),
        "last_date": df["date"].max().strftime("%Y-%m-%d"),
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
    output_dir = root / "UK" / "data_processed"
    output_path = output_dir / "master_uk_daily.csv"
    report_path = output_dir / "master_uk_daily_report.json"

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
