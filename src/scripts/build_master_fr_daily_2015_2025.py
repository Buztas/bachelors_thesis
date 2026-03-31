from __future__ import annotations

import json
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading France master dataset builder. "
        "Install with: python -m pip install pandas\n"
        f"Original error: {exc}"
    ) from exc


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_existing_column(columns: list[str], candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise KeyError(f"Could not find any of the expected columns: {candidates}")


def load_ember_price_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO3 Code"] == "FRA"].copy()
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


def load_eco2mix_national_daily(path: Path) -> pd.DataFrame:
    usecols = [
        "Date",
        "Heure",
        "Consommation (MW)",
        "Prévision J-1 (MW)",
        "Prévision J (MW)",
        "Fioul (MW)",
        "Charbon (MW)",
        "Gaz (MW)",
        "Nucléaire (MW)",
        "Eolien (MW)",
        "Solaire (MW)",
        "Hydraulique (MW)",
        "Pompage (MW)",
        "Bioénergies (MW)",
        "Ech. physiques (MW)",
        "Taux de CO2 (g/kWh)",
    ]
    df = pd.read_csv(
        path,
        sep=";",
        decimal=",",
        usecols=usecols,
        na_values=["ND", "NA", ""],
        low_memory=False,
    )
    df["date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce").dt.normalize()
    grouped = (
        df.groupby("date")
        .agg(
            carbon_intensity_target_gco2eq_kwh=("Taux de CO2 (g/kWh)", "mean"),
            fr_consumption_daily_mean=("Consommation (MW)", "mean"),
            fr_consumption_daily_min=("Consommation (MW)", "min"),
            fr_consumption_daily_max=("Consommation (MW)", "max"),
            fr_forecast_day_minus_1_daily_mean=("Prévision J-1 (MW)", "mean"),
            fr_forecast_day_of_daily_mean=("Prévision J (MW)", "mean"),
            fr_fioul_daily_mean=("Fioul (MW)", "mean"),
            fr_charbon_daily_mean=("Charbon (MW)", "mean"),
            fr_gaz_daily_mean=("Gaz (MW)", "mean"),
            fr_nuclear_daily_mean=("Nucléaire (MW)", "mean"),
            fr_wind_daily_mean=("Eolien (MW)", "mean"),
            fr_solar_daily_mean=("Solaire (MW)", "mean"),
            fr_hydro_daily_mean=("Hydraulique (MW)", "mean"),
            fr_pumping_daily_mean=("Pompage (MW)", "mean"),
            fr_bioenergy_daily_mean=("Bioénergies (MW)", "mean"),
            fr_physical_exchange_daily_mean=("Ech. physiques (MW)", "mean"),
            fr_halfhour_obs=("Heure", "count"),
        )
        .reset_index()
    )
    grouped["carbon_target_source"] = "eco2mix_national"
    grouped["carbon_target_flag_raw"] = "Données définitives"
    return grouped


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

    df["date"] = pd.to_datetime(df["Datetime (UTC)"]).dt.normalize()
    df["carbon_intensity_target_gco2eq_kwh"] = pd.to_numeric(df[direct_col], errors="coerce")
    df["em_lifecycle_carbon_intensity_gco2eq_kwh"] = pd.to_numeric(df[lifecycle_col], errors="coerce")
    df["em_carbon_free_energy_pct"] = pd.to_numeric(df["Carbon-free energy percentage (CFE%)"], errors="coerce")
    df["em_renewable_energy_pct"] = pd.to_numeric(df["Renewable energy percentage (RE%)"], errors="coerce")
    df["em_data_estimated"] = (
        df["Data estimated"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    )
    df["carbon_target_source"] = "electricitymaps"
    df["carbon_target_flag_raw"] = df["Data estimated"].astype(str)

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
    ]


def build_carbon_target(root: Path) -> pd.DataFrame:
    eco2mix = load_eco2mix_national_daily(root / "FR" / "data_raw" / "eco2mix-national-cons-def.csv")
    electricitymaps = load_electricitymaps_daily_target(
        root / "FR" / "data_raw" / "snapshots_2026-02-10_FR-2025-daily.csv"
    )

    eco_target = eco2mix[["date", "carbon_intensity_target_gco2eq_kwh", "carbon_target_source", "carbon_target_flag_raw"]]
    combined = pd.concat([eco_target, electricitymaps], ignore_index=True, sort=False)
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    combined["is_electricitymaps_target"] = combined["carbon_target_source"].eq("electricitymaps")
    return combined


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
    carbon_target = build_carbon_target(root)
    carbon_target = add_calendar_columns(carbon_target)

    eco2mix_features = load_eco2mix_national_daily(root / "FR" / "data_raw" / "eco2mix-national-cons-def.csv")
    eco2mix_features = eco2mix_features.drop(
        columns=["carbon_intensity_target_gco2eq_kwh", "carbon_target_source", "carbon_target_flag_raw"]
    )
    price = load_ember_price_daily(root / "General" / "ember-prices" / "France.csv")
    em_target = load_electricitymaps_daily_target(root / "FR" / "data_raw" / "snapshots_2026-02-10_FR-2025-daily.csv")
    em_aux = em_target.drop(columns=["carbon_intensity_target_gco2eq_kwh", "carbon_target_source", "carbon_target_flag_raw"])

    master = carbon_target.merge(price, on="date", how="left")
    master = master.merge(eco2mix_features, on="date", how="left")
    master = master.merge(em_aux, on="date", how="left")
    master = master.sort_values("date").reset_index(drop=True)
    return master


def build_report(df: pd.DataFrame) -> dict[str, object]:
    important_columns = [
        "carbon_intensity_target_gco2eq_kwh",
        "price_daily_mean_eur_mwhe",
        "fr_consumption_daily_mean",
        "fr_nuclear_daily_mean",
        "fr_wind_daily_mean",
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
    output_dir = root / "FR" / "data_processed"
    output_path = output_dir / "master_fr_daily_2015_2025.csv"
    report_path = output_dir / "master_fr_daily_2015_2025_report.json"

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
