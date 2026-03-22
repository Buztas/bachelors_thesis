from __future__ import annotations

import argparse
import csv
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import requests


LOGGER = logging.getLogger("fetch_nordpool_prices")
DEFAULT_AREA = "LT"
DEFAULT_CURRENCY = "EUR"
PUBLIC_AGGREGATE_URL = "https://dataportal-api.nordpoolgroup.com/api/AggregatePrices"
UTC = ZoneInfo("UTC")
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/133.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}


def parse_args() -> argparse.Namespace:
    today = date.today()
    default_end = today - timedelta(days=1)
    default_start = date(today.year, 1, 1)

    parser = argparse.ArgumentParser(
        description=(
            "Fetch Nord Pool daily historical aggregates from the public dataportal "
            "endpoint and save them as a CSV dataset."
        )
    )
    parser.add_argument(
        "--start-date",
        type=parse_date,
        default=default_start,
        help=f"Start date in YYYY-MM-DD format. Default: {default_start.isoformat()}",
    )
    parser.add_argument(
        "--end-date",
        type=parse_date,
        default=default_end,
        help=f"End date in YYYY-MM-DD format. Default: {default_end.isoformat()}",
    )
    parser.add_argument(
        "--area",
        default=DEFAULT_AREA,
        help=f"Nord Pool delivery area code to fetch. Default: {DEFAULT_AREA}",
    )
    parser.add_argument(
        "--currency",
        default=DEFAULT_CURRENCY,
        help=f"Currency to request from Nord Pool. Default: {DEFAULT_CURRENCY}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV output path. Defaults to data_raw/nordpool/<generated-name>.csv",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP timeout in seconds for each Nord Pool request. Default: 20",
    )
    parser.add_argument(
        "--skip-missing-years",
        action="store_true",
        help="Skip years that return no usable daily aggregate data instead of failing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser.parse_args()


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def yearrange(start_date: date, end_date: date) -> Iterable[int]:
    for year in range(start_date.year, end_date.year + 1):
        yield year


def build_default_output_path(repo_root: Path, area: str, start_date: date, end_date: date) -> Path:
    output_dir = repo_root / "data_raw" / "nordpool"
    filename = f"nordpool_daily_{area.upper()}_{start_date.isoformat()}_{end_date.isoformat()}.csv"
    return output_dir / filename


def parse_any_datetime(value: str | None) -> datetime | None:
    if not value:
        return None

    normalized = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        try:
            dt = datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def fetch_year_payload(
    session: requests.Session,
    year: int,
    area: str,
    currency: str,
    timeout: float,
) -> dict:
    params = {
        "year": year,
        "market": "DayAhead",
        "deliveryArea": area,
        "currency": currency,
    }
    response = session.get(
        PUBLIC_AGGREGATE_URL,
        params=params,
        headers=REQUEST_HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def extract_daily_rows(
    payload: dict,
    area: str,
    currency: str,
    start_date: date,
    end_date: date,
) -> list[dict[str, str | float | int]]:
    daily_aggregates = payload.get("multiAreaDailyAggregates", [])
    fetched_at = datetime.now(UTC).isoformat()
    rows: list[dict[str, str | float | int]] = []

    for item in daily_aggregates:
        average_per_area = item.get("averagePerArea") or {}
        if area not in average_per_area:
            continue

        start_dt = parse_any_datetime(item.get("deliveryStart") or item.get("date"))
        end_dt = parse_any_datetime(item.get("deliveryEnd"))
        if start_dt is None:
            continue

        delivery_date = start_dt.date()
        if delivery_date < start_date or delivery_date > end_date:
            continue

        if end_dt is None or end_dt <= start_dt:
            end_dt = start_dt + timedelta(days=1)

        rows.append(
            {
                "area": area,
                "currency": payload.get("currency", currency),
                "aggregation": "daily_average",
                "fetched_at_utc": fetched_at,
                "delivery_date": delivery_date.isoformat(),
                "delivery_start_utc": start_dt.isoformat(),
                "delivery_end_utc": end_dt.isoformat(),
                "price": float(average_per_area[area]),
            }
        )

    return rows


def fetch_rows(
    start_date: date,
    end_date: date,
    area: str,
    currency: str,
    timeout: float,
    skip_missing_years: bool,
) -> list[dict[str, str | float | int]]:
    session = requests.Session()
    all_rows: list[dict[str, str | float | int]] = []

    for year in yearrange(start_date, end_date):
        LOGGER.info("Fetching %s daily aggregates for %s", area, year)
        payload = fetch_year_payload(
            session=session,
            year=year,
            area=area,
            currency=currency,
            timeout=timeout,
        )
        rows = extract_daily_rows(
            payload=payload,
            area=area,
            currency=currency,
            start_date=start_date,
            end_date=end_date,
        )

        if not rows:
            message = f"No daily aggregate rows matched area {area} for {year}"
            if skip_missing_years:
                LOGGER.warning("%s; skipping", message)
                continue
            raise RuntimeError(message)

        all_rows.extend(rows)

    all_rows.sort(key=lambda row: row["delivery_start_utc"])
    return all_rows


def write_csv(output_path: Path, rows: list[dict[str, str | float | int]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "area",
        "currency",
        "aggregation",
        "fetched_at_utc",
        "delivery_date",
        "delivery_start_utc",
        "delivery_end_utc",
        "price",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.start_date > args.end_date:
        raise ValueError("--start-date must be earlier than or equal to --end-date")

    repo_root = Path(__file__).resolve().parents[2]
    area = args.area.upper()
    output_path = args.output or build_default_output_path(
        repo_root=repo_root,
        area=area,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    rows = fetch_rows(
        start_date=args.start_date,
        end_date=args.end_date,
        area=area,
        currency=args.currency,
        timeout=args.timeout,
        skip_missing_years=args.skip_missing_years,
    )
    write_csv(output_path, rows)

    print(f"Wrote {len(rows)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
