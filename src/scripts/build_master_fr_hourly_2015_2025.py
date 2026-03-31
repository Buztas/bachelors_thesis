from __future__ import annotations

import json
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing dependency while loading France hourly master builder. "
        "Install with: python -m pip install pandas\n"
        f"Original error: {exc}"
    ) from exc


START_TS = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
END_TS = pd.Timestamp("2025-12-31 23:00:00", tz="UTC")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def hourly_skeleton() -> pd.DataFrame:
    return pd.DataFrame({"timestamp_utc": pd.date_range(START_TS, END_TS, freq="h", tz="UTC")})


def find_existing_column(columns: list[str], candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise KeyError(f"Could not find any of the expected columns: {candidates}")


def restrict_to_window(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    return df[(df[timestamp_col] >= START_TS) & (df[timestamp_col] <= END_TS)].copy()


def load_ember_price_hourly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ISO3 Code"] == "FRA"].copy()
    df["timestamp_utc"] = pd.to_datetime(df["Datetime (UTC)"], utc=True).dt.floor("h")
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


def load_eco2mix_national_hourly(path: Path) -> pd.DataFrame:
    usecols = [
        "Date et Heure",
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
    df["timestamp_utc"] = pd.to_datetime(df["Date et Heure"], utc=True, errors="coerce").dt.floor("h")
    for column in usecols:
        if column != "Date et Heure":
            df[column] = pd.to_numeric(df[column], errors="coerce")

    grouped = (
        df.groupby("timestamp_utc")
        .agg(
            carbon_intensity_target_gco2eq_kwh=("Taux de CO2 (g/kWh)", "mean"),
            fr_consumption_mw=("Consommation (MW)", "mean"),
            fr_forecast_day_minus_1_mw=("Prévision J-1 (MW)", "mean"),
            fr_forecast_day_of_mw=("Prévision J (MW)", "mean"),
            fr_fioul_mw=("Fioul (MW)", "mean"),
            fr_charbon_mw=("Charbon (MW)", "mean"),
            fr_gaz_mw=("Gaz (MW)", "mean"),
            fr_nuclear_mw=("Nucléaire (MW)", "mean"),
            fr_wind_mw=("Eolien (MW)", "mean"),
            fr_solar_mw=("Solaire (MW)", "mean"),
            fr_hydro_mw=("Hydraulique (MW)", "mean"),
            fr_pumping_mw=("Pompage (MW)", "mean"),
            fr_bioenergy_mw=("Bioénergies (MW)", "mean"),
            fr_physical_exchange_mw=("Ech. physiques (MW)", "mean"),
            fr_halfhour_obs=("Taux de CO2 (g/kWh)", "count"),
        )
        .reset_index()
    )
    grouped["carbon_target_source"] = "eco2mix_national"
    grouped["carbon_target_flag_raw"] = "eco2mix_hourly"
    return restrict_to_window(grouped, "timestamp_utc")


def load_electricitymaps_hourly(path: Path) -> pd.DataFrame:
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

    df["timestamp_utc"] = pd.to_datetime(df["Datetime (UTC)"], utc=True).dt.floor("h")
    df["em_carbon_direct_gco2eq_kwh"] = pd.to_numeric(df[direct_col], errors="coerce")
    df["em_lifecycle_carbon_intensity_gco2eq_kwh"] = pd.to_numeric(df[lifecycle_col], errors="coerce")
    df["em_carbon_free_energy_pct"] = pd.to_numeric(df["Carbon-free energy percentage (CFE%)"], errors="coerce")
    df["em_renewable_energy_pct"] = pd.to_numeric(df["Renewable energy percentage (RE%)"], errors="coerce")
    df["em_data_estimated"] = (
        df["Data estimated"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    )
    grouped = (
        df.groupby("timestamp_utc")
        .agg(
            em_carbon_direct_gco2eq_kwh=("em_carbon_direct_gco2eq_kwh", "mean"),
            em_lifecycle_carbon_intensity_gco2eq_kwh=("em_lifecycle_carbon_intensity_gco2eq_kwh", "mean"),
            em_carbon_free_energy_pct=("em_carbon_free_energy_pct", "mean"),
            em_renewable_energy_pct=("em_renewable_energy_pct", "mean"),
            em_data_estimated=("em_data_estimated", "max"),
        )
        .reset_index()
    )
    return restrict_to_window(grouped, "timestamp_utc")


def build_target(eco2mix: pd.DataFrame, em: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        eco2mix[["timestamp_utc", "carbon_intensity_target_gco2eq_kwh"]],
        em[["timestamp_utc", "em_carbon_direct_gco2eq_kwh"]],
        on="timestamp_utc",
        how="outer",
    )
    merged["carbon_intensity_target_gco2eq_kwh"] = merged["carbon_intensity_target_gco2eq_kwh"].combine_first(
        merged["em_carbon_direct_gco2eq_kwh"]
    )
    merged["carbon_target_source"] = merged["timestamp_utc"].isin(set(eco2mix["timestamp_utc"])).map(
        {True: "eco2mix_national", False: "electricitymaps"}
    )
    merged.loc[
        ~merged["timestamp_utc"].isin(set(eco2mix["timestamp_utc"])) & merged["timestamp_utc"].isin(set(em["timestamp_utc"])),
        "carbon_target_source",
    ] = "electricitymaps"
    merged["is_electricitymaps_target"] = merged["carbon_target_source"].eq("electricitymaps")
    merged = merged.drop(columns=["em_carbon_direct_gco2eq_kwh"])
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
        "fr_consumption_mw",
        "fr_nuclear_mw",
        "fr_wind_mw",
    ]
    return {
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
    }


def main() -> int:
    root = repo_root()
    eco2mix = load_eco2mix_national_hourly(root / "FR" / "data_raw" / "eco2mix-national-cons-def.csv")
    em = load_electricitymaps_hourly(root / "FR" / "data_raw" / "snapshots_2026-02-10_FR-2025-hourly.csv")
    price = load_ember_price_hourly(root / "General" / "ember-prices" / "France.csv")

    target = build_target(eco2mix, em)
    master = hourly_skeleton()
    master = master.merge(target, on="timestamp_utc", how="left")
    master = master.merge(price, on="timestamp_utc", how="left")
    master = master.merge(
        eco2mix.drop(columns=["carbon_intensity_target_gco2eq_kwh", "carbon_target_source", "carbon_target_flag_raw"]),
        on="timestamp_utc",
        how="left",
    )
    master = master.merge(em, on="timestamp_utc", how="left")
    master = add_calendar_columns(master)
    master = master.sort_values("timestamp_utc").reset_index(drop=True)

    report = build_report(master)
    output_dir = root / "FR" / "data_processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "master_fr_hourly_2015_2025.csv"
    report_path = output_dir / "master_fr_hourly_2015_2025_report.json"

    master_to_save = master.copy()
    master_to_save["timestamp_utc"] = master_to_save["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    master_to_save.to_csv(output_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {len(master)} rows to {output_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
