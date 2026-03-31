from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import requests


BASE_URL = "https://api.electricitymap.org/v4"
MAX_HOURLY_RANGE_DAYS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch hourly historical Electricity Maps signals over a date range "
            "by chunking API requests into the documented 10-day hourly limit."
        )
    )
    parser.add_argument("--zone", required=True, help="Electricity Maps zone, e.g. LT, FR, GB")
    parser.add_argument("--signal", required=True, choices=["carbon-intensity", "total-reported-load", "total-load"])
    parser.add_argument("--start", required=True, help="UTC start timestamp, e.g. 2017-01-01T00:00:00Z")
    parser.add_argument("--end", required=True, help="UTC end timestamp (exclusive), e.g. 2026-01-01T00:00:00Z")
    parser.add_argument(
        "--emission-factor-type",
        default="direct",
        choices=["direct", "lifecycle"],
        help="Only used for carbon-intensity. Default: direct",
    )
    parser.add_argument(
        "--disable-estimations",
        action="store_true",
        help="Request only measured data when the endpoint supports it.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path. Defaults under the country data_raw/electricitymaps_api folder.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.25,
        help="Delay between chunk requests. Default: 0.25",
    )
    return parser.parse_args()


def parse_utc_timestamp(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def daterange_chunks(start: datetime, end: datetime, days: int) -> Iterable[tuple[datetime, datetime]]:
    current = start
    while current < end:
        chunk_end = min(current + timedelta(days=days), end)
        yield current, chunk_end
        current = chunk_end


def default_output_path(root: Path, zone: str, signal: str, start: datetime, end: datetime) -> Path:
    zone_dir = root / zone / "data_raw" / "electricitymaps_api"
    filename = (
        f"{signal.replace('-', '_')}_{zone}_hourly_"
        f"{start.strftime('%Y-%m-%d')}_{(end - timedelta(hours=1)).strftime('%Y-%m-%d')}.csv"
    )
    return zone_dir / filename


def auth_headers() -> dict[str, str]:
    token = os.getenv("ELECTRICITYMAPS_API_TOKEN") or os.getenv("ELECTRICITYMAPS_AUTH_TOKEN")
    if not token:
        raise SystemExit(
            "Missing Electricity Maps token. Set ELECTRICITYMAPS_API_TOKEN or ELECTRICITYMAPS_AUTH_TOKEN."
        )
    return {
        "auth-token": token,
        "Accept": "application/json",
        "User-Agent": "codex-thesis-fetcher/1.0",
    }


def fetch_range(
    session: requests.Session,
    zone: str,
    signal: str,
    start: datetime,
    end: datetime,
    emission_factor_type: str,
    disable_estimations: bool,
) -> dict:
    params: dict[str, str | bool] = {
        "zone": zone,
        "start": start.isoformat().replace("+00:00", "Z"),
        "end": end.isoformat().replace("+00:00", "Z"),
        "temporalGranularity": "hourly",
    }
    if signal == "carbon-intensity":
        params["emissionFactorType"] = emission_factor_type
        if disable_estimations:
            params["disableEstimations"] = True
    elif disable_estimations:
        params["disableEstimations"] = True

    response = session.get(f"{BASE_URL}/{signal}/past-range", params=params, headers=auth_headers(), timeout=60)
    response.raise_for_status()
    return response.json()


def extract_entries(payload: object) -> list[dict]:
    if isinstance(payload, list):
        return [entry for entry in payload if isinstance(entry, dict)]
    if isinstance(payload, dict):
        for key in ["history", "data", "entries", "items"]:
            value = payload.get(key)
            if isinstance(value, list):
                return [entry for entry in value if isinstance(entry, dict)]
    raise ValueError(f"Unexpected Electricity Maps response shape: {type(payload)}")


def normalize_rows(
    entries: list[dict],
    zone: str,
    signal: str,
    emission_factor_type: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for entry in entries:
        timestamp = (
            entry.get("datetime")
            or entry.get("timestamp")
            or entry.get("zoneDatetime")
            or entry.get("updatedAt")
        )
        value = entry.get("carbonIntensity")
        if value is None:
            value = entry.get("value")
        if value is None:
            value = entry.get("totalReportedLoad")
        if value is None:
            value = entry.get("totalLoad")

        rows.append(
            {
                "zone": zone,
                "signal": signal,
                "timestamp_utc": timestamp,
                "value": value,
                "is_estimated": entry.get("isEstimated"),
                "estimation_method": entry.get("estimationMethod"),
                "emission_factor_type": emission_factor_type if signal == "carbon-intensity" else "",
                "raw_json": json.dumps(entry, ensure_ascii=False),
            }
        )
    return rows


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "zone",
        "signal",
        "timestamp_utc",
        "value",
        "is_estimated",
        "estimation_method",
        "emission_factor_type",
        "raw_json",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    start = parse_utc_timestamp(args.start)
    end = parse_utc_timestamp(args.end)
    if start >= end:
        raise SystemExit("--start must be earlier than --end")

    if start < datetime(2017, 1, 1, tzinfo=timezone.utc):
        print("Warning: Electricity Maps historical coverage starts on 2017-01-01, so earlier hours will not exist.")

    output_path = args.output or default_output_path(root, args.zone, args.signal, start, end)
    session = requests.Session()
    all_rows: list[dict[str, object]] = []

    for chunk_start, chunk_end in daterange_chunks(start, end, MAX_HOURLY_RANGE_DAYS):
        payload = fetch_range(
            session=session,
            zone=args.zone,
            signal=args.signal,
            start=chunk_start,
            end=chunk_end,
            emission_factor_type=args.emission_factor_type,
            disable_estimations=args.disable_estimations,
        )
        entries = extract_entries(payload)
        all_rows.extend(normalize_rows(entries, args.zone, args.signal, args.emission_factor_type))
        time.sleep(args.sleep_seconds)

    write_rows(output_path, all_rows)
    print(f"Wrote {len(all_rows)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
