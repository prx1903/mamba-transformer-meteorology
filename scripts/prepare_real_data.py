"""Prepare verified real weather data for real-data experiments."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


REQUIRED_WEATHER_COLUMNS = ("timestamp", "temperature", "humidity", "wind_speed", "pressure", "location")
OPTIONAL_WEATHER_COLUMNS = ("precipitation",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare verified real data for the Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation.")
    parser.add_argument("--source", choices=("open_meteo", "manual_verified"), default="open_meteo")
    parser.add_argument("--input", default=str(RAW_DIR / "open_meteo_weather.csv"))
    parser.add_argument("--output", default=str(PROCESSED_DIR / "open_meteo_weather_prepared.csv"))
    parser.add_argument("--prediction-horizon", type=int, default=1)
    return parser.parse_args()


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def validate_columns(rows: List[Dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Input file is empty.")
    missing = [column for column in REQUIRED_WEATHER_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_open_meteo(input_path: Path, output_path: Path, prediction_horizon: int) -> Path:
    rows = load_rows(input_path)
    validate_columns(rows)
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("location", "__single_location__")].append(row)

    prepared: List[Dict[str, str]] = []
    dropped_missing = 0
    for location, location_rows in grouped.items():
        ordered = sorted(location_rows, key=lambda item: parse_timestamp(item["timestamp"]))
        for index, row in enumerate(ordered):
            target_index = index + prediction_horizon
            if target_index >= len(ordered):
                dropped_missing += 1
                continue
            target_row = ordered[target_index]
            prepared_row = {
                "timestamp": row["timestamp"],
                "temperature": row["temperature"],
                "humidity": row["humidity"],
                "wind_speed": row["wind_speed"],
                "pressure": row["pressure"],
                "precipitation": row.get("precipitation", "0"),
                "location": location,
                "target_temperature_next": target_row["temperature"],
            }
            prepared.append(prepared_row)

    if not prepared:
        raise ValueError("No prepared rows were created. Check horizon and input length.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(prepared[0].keys()))
        writer.writeheader()
        writer.writerows(prepared)
    write_report(input_path, output_path, rows, prepared, dropped_missing, prediction_horizon)
    return output_path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def write_report(input_path: Path, output_path: Path, raw_rows: List[Dict[str, str]], prepared: List[Dict[str, str]], dropped_missing: int, horizon: int) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamps = [parse_timestamp(row["timestamp"]) for row in raw_rows]
    locations = sorted({row.get("location", "__single_location__") for row in raw_rows})
    text = f"""# Real Data Preprocessing Report

## Source

- Input path: {display_path(input_path)}
- Output path: {display_path(output_path)}
- Source mode: Open-Meteo weather-only
- Target type: weather_only
- Regression target column: target_temperature_next
- Target construction: next-step observed temperature at horizon={horizon}

## Leakage Controls

- Rows are sorted chronologically within each location.
- The target is a future observed weather variable, not a synthetic non-weather target.
- No random split is performed in preprocessing.
- Train/calibration/test chronological splitting is handled later by `dataset.py`.

## Data Summary

- Raw rows: {len(raw_rows)}
- Prepared rows: {len(prepared)}
- Dropped rows without future target: {dropped_missing}
- Locations: {locations}
- Date range: {min(timestamps)} to {max(timestamps)}
- Columns selected: {list(prepared[0].keys())}

## Limitations

- This prepared file supports weather-only forecasting.
- It does not contain load, demand, generation, or grid-operation targets.
- Do not use it to claim deployment readiness, safety behavior, or non-weather prediction.
"""
    (REPORTS_DIR / "real_data_preprocessing_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    if not input_path.exists():
        print(f"Real data file not found: {input_path}")
        print("Run: python scripts/download_real_data.py --source open_meteo")
        print("Then rerun: python scripts/prepare_real_data.py")
        return
    try:
        if args.source == "open_meteo":
            path = prepare_open_meteo(input_path, output_path, args.prediction_horizon)
        else:
            path = prepare_open_meteo(input_path, output_path, args.prediction_horizon)
        print(f"Prepared real data: {path}")
        print("Report: outputs/reports/real_data_preprocessing_report.md")
    except Exception as error:
        print(f"Real-data preprocessing failed safely: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
