"""Run real-data experiments when a prepared verified dataset exists."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG
from train import run_all_experiments


def main() -> None:
    path = PROJECT_ROOT / CONFIG.real_data_path
    if not path.exists():
        print(f"Prepared real data file not found: {path}")
        print("Run: python scripts/download_real_data.py --source open_meteo")
        print("Then: python scripts/prepare_real_data.py")
        return
    cfg = replace(
        CONFIG,
        dataset_mode="real",
        real_data_source="open_meteo",
        real_target_type="weather_only",
        real_target_column="target_temperature_next",
        epochs=min(CONFIG.epochs, 5),
    )
    run_all_experiments(cfg)


if __name__ == "__main__":
    main()
