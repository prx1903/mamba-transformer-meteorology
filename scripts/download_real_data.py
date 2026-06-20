"""Download legally documented real-data sources into data/raw/.

Supported automatic source:
- Open-Meteo Historical Weather API, no API key required for non-commercial use.

Optional source:
- Open Power System Data time-series package, direct documented CSV download.

Kaggle sources are not downloaded automatically because credentials and
dataset-specific license checks are required.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

OPEN_METEO_TERMS_URL = "https://open-meteo.com/en/terms"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPSD_TIME_SERIES_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
OPSD_PLATFORM_URL = "https://data.open-power-system-data.org/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download verified real data for the Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation.")
    parser.add_argument("--source", choices=("open_meteo", "opsd", "kaggle_instructions"), default="open_meteo")
    parser.add_argument("--latitude", type=float, default=41.0082)
    parser.add_argument("--longitude", type=float, default=28.9784)
    parser.add_argument("--location-name", default="istanbul")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2023-03-31")
    parser.add_argument("--output", default="")
    return parser.parse_args()


def print_policy_note() -> None:
    print("Data policy: use only free documented sources, no private keys, no scraping, no paywall bypass.")
    print(f"Open-Meteo terms: {OPEN_METEO_TERMS_URL}")
    print(f"OPSD data platform: {OPSD_PLATFORM_URL}")


def download_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"Request failed with HTTP {response.status}: {url}")
        return json.loads(response.read().decode("utf-8"))


def open_meteo_url(args: argparse.Namespace) -> str:
    hourly = ",".join(
        [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "surface_pressure",
            "precipitation",
        ]
    )
    query = urllib.parse.urlencode(
        {
            "latitude": args.latitude,
            "longitude": args.longitude,
            "start_date": args.start_date,
            "end_date": args.end_date,
            "hourly": hourly,
            "timezone": "UTC",
        }
    )
    return f"{OPEN_METEO_ARCHIVE_URL}?{query}"


def download_open_meteo(args: argparse.Namespace) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else RAW_DIR / "open_meteo_weather.csv"
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    payload = download_json(open_meteo_url(args))
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    rows = []
    for index, timestamp in enumerate(times):
        rows.append(
            {
                "timestamp": timestamp,
                "temperature": hourly["temperature_2m"][index],
                "humidity": hourly["relative_humidity_2m"][index],
                "wind_speed": hourly["wind_speed_10m"][index],
                "pressure": hourly["surface_pressure"][index],
                "precipitation": hourly["precipitation"][index],
                "location": args.location_name,
            }
        )
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_source_note(
        output,
        "Open-Meteo Historical Weather API",
        OPEN_METEO_TERMS_URL,
        "CC BY 4.0 data terms; free API for non-commercial use with attribution and rate limits.",
    )
    print("Downloaded Open-Meteo weather data.")
    print(f"Output: {output}")
    print("Attribution required: Open-Meteo, CC BY 4.0. Respect free API rate limits.")
    return output


def download_opsd(args: argparse.Namespace) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else RAW_DIR / "opsd_time_series_60min_singleindex.csv"
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    print("Downloading OPSD time-series CSV. This file may be large.")
    print("Check package-specific metadata and primary-source terms before publication claims.")
    urllib.request.urlretrieve(OPSD_TIME_SERIES_URL, output)
    write_source_note(
        output,
        "Open Power System Data time-series package",
        OPSD_PLATFORM_URL,
        "Free-of-charge research platform; package notes warn that some data may be subject to primary-owner rights.",
    )
    print(f"Output: {output}")
    return output


def write_source_note(output: Path, source_name: str, source_url: str, license_note: str) -> None:
    note = {
        "output_path": str(output),
        "source_name": source_name,
        "source_url": source_url,
        "license_note": license_note,
        "raw_data_commit_policy": "Do not commit raw downloaded data to version control.",
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "real_data_source_note.json").write_text(json.dumps(note, indent=2), encoding="utf-8")


def print_kaggle_instructions() -> None:
    print("Kaggle datasets are not downloaded automatically.")
    print("Use only datasets with visible permissive licenses and verified upstream provenance.")
    print("Credential handling, if used, must rely on kaggle.json or environment configuration, never hardcoded keys.")


def main() -> None:
    args = parse_args()
    print_policy_note()
    try:
        if args.source == "open_meteo":
            download_open_meteo(args)
        elif args.source == "opsd":
            download_opsd(args)
        else:
            print_kaggle_instructions()
    except Exception as error:
        print(f"Real-data download failed safely: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
