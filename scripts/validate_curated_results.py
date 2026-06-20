"""Validate curated benchmark tables before publishing them."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXPECTED_MODELS = {"LSTM", "GRU", "TCN", "TransformerEncoder", "Mamba"}


def _rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    predictive = _rows("same_dataset_comparison_results.csv")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in predictive:
        grouped[row["model_name"]].append(row)
        if row["status"] != "ok":
            raise AssertionError(f"Invalid predictive row status: {row}")
        if row["model_name"] == "Mamba":
            if row["uses_real_mamba"].lower() != "true":
                raise AssertionError("Published Mamba row does not use real mamba_ssm.")
            if row["benchmark_valid_for_claims"].lower() != "true":
                raise AssertionError("Published Mamba row is not valid for claims.")

    if set(grouped) != EXPECTED_MODELS:
        raise AssertionError(f"Unexpected model set: {set(grouped)}")
    if any(len(rows) != 5 for rows in grouped.values()):
        raise AssertionError("Each predictive model must have exactly five seeds.")

    complexity = _rows("complexity_benchmark.csv")
    energy = _rows("energy_benchmark.csv")
    for name, rows in (("complexity", complexity), ("energy", energy)):
        if not rows:
            raise AssertionError(f"{name} benchmark is empty.")
        for row in rows:
            if row["status"] != "ok":
                raise AssertionError(f"Invalid {name} benchmark status: {row}")
            if row["model_name"] == "Mamba" and row["uses_real_mamba"].lower() != "true":
                raise AssertionError(f"{name} benchmark contains fallback Mamba.")
            if not math.isfinite(float(row["runtime_ms"])):
                raise AssertionError(f"{name} benchmark contains invalid runtime.")

    print(
        "Curated results validated: "
        f"{len(predictive)} predictive rows, "
        f"{len(complexity)} complexity rows, "
        f"{len(energy)} energy rows."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

