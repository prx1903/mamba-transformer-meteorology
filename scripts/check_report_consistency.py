"""Strict textual and CSV consistency checks for benchmark artifacts."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "results"

TEXT_PATHS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "TECHNICAL_REPORT.md",
    *sorted((PROJECT_ROOT / "docs").glob("*.md")),
    *sorted(REPORTS_DIR.glob("*.md")),
    *sorted((PROJECT_ROOT / "scripts").glob("*.py")),
    *sorted((PROJECT_ROOT / "src").glob("*.py")),
]

PUBLIC_DOC_PATHS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "TECHNICAL_REPORT.md",
    *sorted((PROJECT_ROOT / "docs").glob("*.md")),
    *sorted(REPORTS_DIR.glob("*.md")),
]

FORBIDDEN_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = (
    ("old project title", re.compile(r"Comparative Evaluation of Mamba-Based Sequence Modeling for Meteorological Time-Series Forecasting and Efficiency", re.IGNORECASE)),
    ("old project title", re.compile(r"Mamba-Based Meteorological Time-Series Forecasting: A Same-Dataset Performance and Efficiency Comparison", re.IGNORECASE)),
    ("old benchmark-only title", re.compile(r"Mamba-Based Sequence Processing Efficiency Benchmark", re.IGNORECASE)),
    ("legacy project identity", re.compile(r"Physics-Informed|physics-informed", re.IGNORECASE)),
    ("legacy safety framing", re.compile(r"physics-informed safety|closed-loop safety|certified safety|safety system|infrastructure safety system", re.IGNORECASE)),
    ("legacy agentic framing", re.compile(r"\bAgentic\b|\bagentic\b|Agentic Safety", re.IGNORECASE)),
    ("unsupported control framing", re.compile(r"Reinforcement Learning|reinforcement learning|\bRL\b|RLPF", re.IGNORECASE)),
    ("unsupported field-use framing", re.compile(r"deployment-ready|deployment ready|operational forecasting|production-ready", re.IGNORECASE)),
    ("unsupported infrastructure framing", re.compile(r"real-world infrastructure|critical infrastructure|infrastructure safety", re.IGNORECASE)),
)

CONTRADICTORY_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = (
    ("stale real-Mamba invalid phrase", re.compile(r"real Mamba was not executed|INVALID: real Mamba", re.IGNORECASE)),
    ("stale memory contradiction", re.compile(r"did not improve peak CUDA memory|memory efficiency unsupported", re.IGNORECASE)),
    ("unbounded superiority claim", re.compile(r"universally better than Transformer", re.IGNORECASE)),
)

MAMBA_SUPERIORITY_PATTERNS: Sequence[re.Pattern[str]] = (
    re.compile(r"\bMamba\b.*\b(superior|dominates|wins|best model|outperforms all|beats all)\b", re.IGNORECASE),
    re.compile(r"\bMamba\b.*\b(universal|universally|overall)\b.*\b(superior|better|best)\b", re.IGNORECASE),
)

VOLTAGE_CLAIM_PATTERN = re.compile(r"\bvoltage\s+(prediction|forecasting|target|modeling)\b", re.IGNORECASE)
RAW_DATA_PATH_PATTERN = re.compile(r"data[/\\]raw", re.IGNORECASE)
COMMITTED_ASSET_PATTERN = re.compile(r"\b(committed|tracked|included|uploaded|asset|repository contains)\b", re.IGNORECASE)

COMPLEXITY_COLUMNS = {
    "model_name", "seq_len", "batch_size", "device", "runtime_ms",
    "peak_cuda_memory_mb", "uses_real_mamba", "status",
    "mamba_param_count", "transformer_param_count", "param_diff_abs",
    "param_diff_pct", "param_tolerance_pct", "parameter_audit_passed",
    "benchmark_valid_for_claims",
}

ENERGY_COLUMNS = COMPLEXITY_COLUMNS | {"energy_joules_per_forward"}

NEGATION_MARKERS = (
    "not ", "does not", "do not", "did not", "no ", "unsupported",
    "not support", "without", "invalid", "claim boundaries", "claims not allowed",
    "forbidden", "must not", "cannot", "excluded", "removed",
)


def is_negative_or_boundary_context(line: str) -> bool:
    lowered = line.lower()
    return any(marker in lowered for marker in NEGATION_MARKERS)


def is_allowed_context(path: Path, line: str, label: str = "") -> bool:
    relative = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    lowered = line.lower()
    if relative == "scripts/check_report_consistency.py":
        return True
    if "unsupported claims" in lowered or "claims not allowed" in lowered or "forbidden claims" in lowered:
        return True
    if "not used for current claims" in lowered:
        return True
    if label in {"unsupported field-use framing", "unsupported infrastructure framing", "unsupported control framing"} and is_negative_or_boundary_context(line):
        return True
    if "voltage" in lowered and is_negative_or_boundary_context(line):
        return True
    return False


def iter_text_issues() -> Iterable[Tuple[Path, int, str]]:
    for path in TEXT_PATHS:
        if not path.exists():
            continue
        relative = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if relative == "scripts/check_report_consistency.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line) and not is_allowed_context(path, line, label):
                    yield path, line_number, label
            for label, pattern in CONTRADICTORY_PATTERNS:
                if pattern.search(line) and not is_allowed_context(path, line, label):
                    yield path, line_number, label
            for pattern in MAMBA_SUPERIORITY_PATTERNS:
                if pattern.search(line) and not is_negative_or_boundary_context(line):
                    yield path, line_number, "unsupported Mamba superiority claim"
            if re.search(r"Mamba (is|was|proved|proves|achieved) (the )?(best|superior|universally superior)", line, re.IGNORECASE):
                if not is_negative_or_boundary_context(line):
                    yield path, line_number, "unsupported Mamba superiority claim"
            if VOLTAGE_CLAIM_PATTERN.search(line) and not is_negative_or_boundary_context(line):
                yield path, line_number, "unsupported voltage prediction claim"


def iter_absolute_path_issues() -> Iterable[Tuple[Path, int, str]]:
    pattern = re.compile(r"([A-Za-z]:\\Users\\|/Users/[^/\s]+/|/home/[^/\s]+/)")
    for path in PUBLIC_DOC_PATHS:
        if not path.exists():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if pattern.search(line):
                yield path, line_number, "public doc contains local absolute path"


def iter_real_target_issues() -> Iterable[Tuple[Path, int, str]]:
    for path in sorted(REPORTS_DIR.glob("real_data*.md")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if "voltage" in line.lower() and not is_negative_or_boundary_context(line):
                yield path, line_number, "illegal real-mode target-specific language"


def iter_raw_data_policy_issues() -> Iterable[Tuple[Path, int, str]]:
    for path in PUBLIC_DOC_PATHS:
        if not path.exists():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if RAW_DATA_PATH_PATTERN.search(line) and COMMITTED_ASSET_PATTERN.search(line) and not is_negative_or_boundary_context(line):
                yield path, line_number, "raw data path presented as committed asset"


def iter_fallback_artifact_issues() -> Iterable[Tuple[Path, int, str]]:
    results_dir = PROJECT_ROOT / "results"
    for path in sorted(results_dir.glob("*MambaFallback*")):
        if path.suffix.lower() not in {".py", ".md", ".tex"}:
            yield path, 1, "MambaFallback result artifact remains"


def read_csv_rows(path: Path) -> List[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def boolish(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def iter_csv_issues() -> Iterable[Tuple[Path, int, str]]:
    checks = [
        (REPORTS_DIR / "complexity_benchmark.csv", COMPLEXITY_COLUMNS),
        (REPORTS_DIR / "energy_benchmark.csv", ENERGY_COLUMNS),
    ]
    for path, required_columns in checks:
        rows = read_csv_rows(path)
        if not rows:
            yield path, 1, "benchmark CSV missing or empty"
            continue
        missing = sorted(required_columns.difference(rows[0].keys()))
        if missing:
            yield path, 1, f"benchmark CSV schema incomplete: {missing}"
            continue
        for index, row in enumerate(rows, start=2):
            model_name = row.get("model_name", row.get("model", ""))
            is_fallback = model_name == "MambaFallback" or row.get("status") in {"fallback_invalid_for_claims", "invalid_fallback"}
            if is_fallback and boolish(row.get("benchmark_valid_for_claims", "")):
                yield path, index, "fallback row marked valid for claims"
            if is_fallback and boolish(row.get("uses_real_mamba", "")):
                yield path, index, "fallback row marked as real Mamba"
            if model_name == "Mamba" and row.get("status") == "ok" and not boolish(row.get("uses_real_mamba", "")):
                yield path, index, "Mamba ok row lacks real-Mamba flag"


def iter_report_metadata_issues() -> Iterable[Tuple[Path, int, str]]:
    path = REPORTS_DIR / "same_dataset_comparison_report.md"
    if not path.exists():
        yield path, 1, "same-dataset comparison report missing"
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if "uses_real_mamba=True" not in text:
        yield path, 1, "missing real-Mamba validity field"
    if "threshold-derived proxy labels" not in text:
        yield path, 1, "missing classification-label limitation"


def main() -> None:
    issues = [
        *iter_text_issues(),
        *iter_absolute_path_issues(),
        *iter_real_target_issues(),
        *iter_raw_data_policy_issues(),
        *iter_fallback_artifact_issues(),
        *iter_csv_issues(),
        *iter_report_metadata_issues(),
    ]
    if issues:
        for path, line_number, issue in issues:
            print(f"{path.relative_to(PROJECT_ROOT)}:{line_number}: {issue}")
        sys.exit(1)
    print("Report consistency check passed: no outdated or unsupported benchmark-claim phrases found.")


if __name__ == "__main__":
    main()
